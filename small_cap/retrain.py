"""Train production 5d & 10d LightGBM models for A-share micro-cap / small-cap selection."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import lightgbm as lgb
import numpy as np
import pandas as pd

from small_cap.engine import CACHE_DIR, load_panels
from small_cap.train_rolling_lgb import build_feature_dict
from small_cap.update_micro_data import (
    DEFAULT_MODELS_DIR,
    DEFAULT_ROLLING_DIR,
    _write_text_atomic,
    extend_rolling_oos_preds,
    update_micro_data,
)

MODEL_DIR = DEFAULT_MODELS_DIR


def _spearman_ic(pred: np.ndarray, target: np.ndarray) -> float:
    mask = np.isfinite(pred) & np.isfinite(target)
    if mask.sum() < 20:
        return 0.0
    p = pd.Series(pred[mask]).rank().values
    y = pd.Series(target[mask]).rank().values
    p -= p.mean()
    y -= y.mean()
    den = np.sqrt((p ** 2).sum() * (y ** 2).sum())
    return float((p * y).sum() / den) if den > 1e-12 else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrain production 5d & 10d micro-cap LightGBM models")
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR, help="small_cap_cache directory")
    parser.add_argument("--models-dir", type=Path, default=MODEL_DIR, help="Output directory for production models")
    parser.add_argument("--rolling-dir", type=Path, default=DEFAULT_ROLLING_DIR, help="Rolling OOS predictions directory")
    parser.add_argument("--update-data", action="store_true", help="Run incremental micro-cap updater before training")
    args = parser.parse_args()

    t0 = time.time()
    cdir = Path(args.cache_dir).expanduser()
    mdir = Path(args.models_dir).expanduser()
    rdir = Path(args.rolling_dir).expanduser()
    mdir.mkdir(parents=True, exist_ok=True)

    if args.update_data:
        update_micro_data(cache_dir=cdir, models_dir=mdir, rolling_dir=rdir, extend_preds=False)

    panels = load_panels(cache_dir=cdir)
    cal = panels.cal
    feats = build_feature_dict(panels)
    feat_names = sorted(feats.keys())

    base_elig = (
        (panels.amount_yuan > 0)
        & (~panels.is_st)
        & (panels.listed_days >= 60)
        & panels.circ_mv.notna()
        & panels.adj_close.notna()
    )
    mv_rk = panels.circ_mv.where(base_elig).rank(axis=1, ascending=True, method="first")
    train_elig = base_elig & (mv_rk <= 2000)
    elig_stack = train_elig.stack()
    elig_idx = elig_stack[elig_stack].index
    dates_col = elig_idx.get_level_values(0)

    print(f"[retrain] Building feature matrix ({len(feat_names)} features, {len(elig_idx):,} rows)...")
    X_cols = {}
    for fn in feat_names:
        ranked = feats[fn].where(base_elig).rank(axis=1, pct=True).astype("float32")
        X_cols[fn] = ranked.stack().reindex(elig_idx).values
    X_df = pd.DataFrame(X_cols, index=elig_idx)

    params = {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.03,
        "max_depth": 6,
        "num_leaves": 63,
        "min_child_samples": 100,
        "colsample_bytree": 0.65,
        "subsample": 0.8,
        "subsample_freq": 1,
        "reg_alpha": 50.0,
        "reg_lambda": 200.0,
        "n_jobs": 4,
        "verbose": -1,
        "seed": 42,
    }

    latest_idx = len(cal) - 1
    meta: dict = {
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "latest_date": cal[latest_idx].strftime("%Y-%m-%d"),
        "n_features": len(feat_names),
        "models": {},
    }

    for horizon in [5, 10]:
        purge = horizon + 2
        val_end_pos = max(120, latest_idx - purge - 1)
        val_start_pos = max(60, val_end_pos - 60)
        tr_end_pos = max(40, val_start_pos - purge - 1)
        tr_start_pos = max(0, tr_end_pos - 750)

        fwd_ret = panels.adj_close.shift(-(horizon + 1)) / panels.adj_close.shift(-1) - 1.0
        y_norm = (fwd_ret.where(train_elig).rank(axis=1, pct=True) - 0.5).stack().reindex(elig_idx).astype("float32")

        tr_mask = (dates_col >= cal[tr_start_pos]) & (dates_col <= cal[tr_end_pos]) & y_norm.notna().values
        va_mask = (dates_col >= cal[val_start_pos]) & (dates_col <= cal[val_end_pos]) & y_norm.notna().values

        dtrain = lgb.Dataset(X_df.loc[tr_mask], label=y_norm.loc[tr_mask])
        dval = lgb.Dataset(X_df.loc[va_mask], label=y_norm.loc[va_mask], reference=dtrain)

        booster = lgb.train(
            params,
            dtrain,
            num_boost_round=600,
            valid_sets=[dval],
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
        )
        va_pred = booster.predict(X_df.loc[va_mask], num_iteration=booster.best_iteration)
        va_ic = _spearman_ic(va_pred, y_norm.loc[va_mask].values)

        model_path = mdir / f"lgb_micro_{horizon}d.txt"
        tmp_model = model_path.with_name(f".{model_path.name}.tmp.{os.getpid()}")
        booster.save_model(str(tmp_model))
        os.replace(tmp_model, model_path)
        meta["models"][f"lgb_micro_{horizon}d"] = {
            "path": str(model_path),
            "train_range": [cal[tr_start_pos].strftime("%Y-%m-%d"), cal[tr_end_pos].strftime("%Y-%m-%d")],
            "valid_range": [cal[val_start_pos].strftime("%Y-%m-%d"), cal[val_end_pos].strftime("%Y-%m-%d")],
            "purge_days": purge,
            "best_iteration": int(booster.best_iteration),
            "valid_ic": round(va_ic, 4),
            "train_rows": int(tr_mask.sum()),
            "valid_rows": int(va_mask.sum()),
        }
        print(
            f"  [lgb_micro_{horizon}d] train={cal[tr_start_pos].date()}~{cal[tr_end_pos].date()} "
            f"valid={cal[val_start_pos].date()}~{cal[val_end_pos].date()} "
            f"best_iter={booster.best_iteration} valid_IC={va_ic:+.4f}"
        )

    _write_text_atomic(mdir / "feature_names.json", json.dumps(feat_names, indent=2) + "\n")
    _write_text_atomic(mdir / "model_meta.json", json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    ext_dates = extend_rolling_oos_preds(cdir, models_dir=mdir, rolling_dir=rdir)
    if ext_dates:
        print(f"[retrain] Extended rolling OOS preds for {len(ext_dates)} dates ({ext_dates[0]}~{ext_dates[-1]})")
    print(f"[retrain] Saved micro_picker models & metadata to {mdir} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
