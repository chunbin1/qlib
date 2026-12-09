"""Leakage-free production retraining for STAR Market (`star_picker`).

Trains production models up to the latest available trading date in `cn_data_full` with
strict >= 7 trading days purge gap for 5-day forward labels:
  1. `lgb_dual20_pure_5d` (CPU, Dual-20cm 2018+ train -> STAR valid early-stop, size-neutral microstructure)
  2. `lgb_star_plus_5d`   (CPU, STAR-native train -> STAR valid early-stop, full microstructure)
  3. `tr_5d`              (GPU on win-gpu by default, or local fallback; STAR 20-feat 20-step 5d Transformer)

Saves models + `model_meta.json` into `star_picker/models/` and mirrors to `~/.qlib/models/star_picker/`.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import pickle
import shutil
import subprocess
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import lightgbm as lgb
import numpy as np
import pandas as pd
import qlib
from qlib.constant import REG_CN
from qlib.data import D
from qlib.utils import init_instance_by_config

REPO_ROOT = Path(__file__).resolve().parent.parent
QLIB_DATA_DIR = Path("~/.qlib/qlib_data/cn_data_full").expanduser()
LOCAL_MODELS_DIR = Path(__file__).resolve().parent / "models"
HOME_MODELS_DIR = Path("~/.qlib/models/star_picker").expanduser()

PURGE_TRADING_DAYS = 7  # 5d label uses T+1..T+6
VALID_TRADING_DAYS = 242  # ~1 year validation window
DROP_SIZE_PROXIES = {"LOG_AMT_1D", "LOG_AMT_20D", "CS_RANK_LOG_AMT_20D", "AMIHUD_10D", "AMIHUD_20D"}
TRANSFORMER_FEATURES: list[str] = [
    "RESI5", "WVMA5", "RSQR5", "KLEN", "RSQR10",
    "CORR5", "CORD5", "CORR10", "ROC60", "RESI10",
    "VSTD5", "RSQR60", "CORR60", "WVMA60", "STD5",
    "RSQR20", "CORD60", "CORD10", "CORR20", "KLOW",
]


def compute_strict_splits() -> dict[str, str | int]:
    cal = pd.DatetimeIndex(D.calendar(freq="day"))
    latest_idx = len(cal) - 1
    valid_end_idx = latest_idx - PURGE_TRADING_DAYS
    valid_start_idx = valid_end_idx - VALID_TRADING_DAYS + 1
    train_end_idx = valid_start_idx - PURGE_TRADING_DAYS - 1
    assert train_end_idx > 1000, "Insufficient trading history for split"
    return {
        "latest_date": cal[latest_idx].strftime("%Y-%m-%d"),
        "train_start_dual20": "2018-01-01",
        "train_start_star": "2019-07-29",
        "train_end": cal[train_end_idx].strftime("%Y-%m-%d"),
        "valid_start": cal[valid_start_idx].strftime("%Y-%m-%d"),
        "valid_end": cal[valid_end_idx].strftime("%Y-%m-%d"),
        "purge_trading_days": PURGE_TRADING_DAYS,
    }


def train_lgb_models(splits: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    sys.path.insert(0, str(REPO_ROOT / "daily_picker"))
    import train_star_lgb_experiments as lgb_exp

    out_dir.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] = {}

    # 1. lgb_dual20_pure_5d
    t0 = time.time()
    dual_df, dual_plus_cols = lgb_exp.load_panel("dual20", splits["train_start_dual20"], splits["latest_date"], include_custom=True)
    pure_cols = [c for c in dual_plus_cols if c not in DROP_SIZE_PROXIES]
    dates = dual_df.index.get_level_values(0)
    is_star = dual_df.index.get_level_values(1).str.upper().str.startswith("SH688")

    tr_m = (dates >= pd.Timestamp(splits["train_start_dual20"])) & (dates <= pd.Timestamp(splits["train_end"])) & dual_df["Y_5D_RANK"].notna()
    va_m = (dates >= pd.Timestamp(splits["valid_start"])) & (dates <= pd.Timestamp(splits["valid_end"])) & dual_df["Y_5D_RANK"].notna() & is_star

    dtr = lgb.Dataset(dual_df.loc[tr_m, pure_cols], label=dual_df.loc[tr_m, "Y_5D_RANK"], free_raw_data=True)
    dva = lgb.Dataset(dual_df.loc[va_m, pure_cols], label=dual_df.loc[va_m, "Y_5D_RANK"], reference=dtr, free_raw_data=True)
    bst = lgb.train(
        lgb_exp.LGB_TUNED_PARAMS,
        dtr,
        num_boost_round=1000,
        valid_sets=[dva],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    bst.save_model(str(out_dir / "lgb_dual20_pure_5d.txt"), num_iteration=bst.best_iteration)
    (out_dir / "lgb_dual20_pure_5d_features.json").write_text(json.dumps(pure_cols, indent=2), encoding="utf-8")
    meta["lgb_dual20_pure_5d"] = {
        "features": len(pure_cols),
        "best_iteration": int(bst.best_iteration),
        "train_rows": int(tr_m.sum()),
        "valid_rows": int(va_m.sum()),
        "elapsed_sec": round(time.time() - t0, 2),
        "device": "local-cpu",
    }
    print(f"[Retrain] lgb_dual20_pure_5d done: iter={bst.best_iteration}, {time.time()-t0:.1f}s", flush=True)
    del dual_df, dtr, dva, bst
    gc.collect()

    # 2. lgb_star_plus_5d
    t1 = time.time()
    star_df, star_plus_cols = lgb_exp.load_panel("star_market", splits["train_start_star"], splits["latest_date"], include_custom=True)
    dates_s = star_df.index.get_level_values(0)
    tr_s = (dates_s >= pd.Timestamp(splits["train_start_star"])) & (dates_s <= pd.Timestamp(splits["train_end"])) & star_df["Y_5D_RANK"].notna()
    va_s = (dates_s >= pd.Timestamp(splits["valid_start"])) & (dates_s <= pd.Timestamp(splits["valid_end"])) & star_df["Y_5D_RANK"].notna()

    dtr_s = lgb.Dataset(star_df.loc[tr_s, star_plus_cols], label=star_df.loc[tr_s, "Y_5D_RANK"], free_raw_data=True)
    dva_s = lgb.Dataset(star_df.loc[va_s, star_plus_cols], label=star_df.loc[va_s, "Y_5D_RANK"], reference=dtr_s, free_raw_data=True)
    bst_s = lgb.train(
        lgb_exp.LGB_TUNED_PARAMS,
        dtr_s,
        num_boost_round=1000,
        valid_sets=[dva_s],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    bst_s.save_model(str(out_dir / "lgb_star_plus_5d.txt"), num_iteration=bst_s.best_iteration)
    (out_dir / "lgb_star_plus_5d_features.json").write_text(json.dumps(star_plus_cols, indent=2), encoding="utf-8")
    meta["lgb_star_plus_5d"] = {
        "features": len(star_plus_cols),
        "best_iteration": int(bst_s.best_iteration),
        "train_rows": int(tr_s.sum()),
        "valid_rows": int(va_s.sum()),
        "elapsed_sec": round(time.time() - t1, 2),
        "device": "local-cpu",
    }
    print(f"[Retrain] lgb_star_plus_5d done: iter={bst_s.best_iteration}, {time.time()-t1:.1f}s", flush=True)
    del star_df, dtr_s, dva_s, bst_s
    gc.collect()
    return meta


def train_tr_5d_local(splits: dict[str, Any], out_dir: Path, n_jobs: int = 0) -> dict[str, Any]:
    import torch

    t0 = time.time()
    gpu_id = 0 if torch.cuda.is_available() else -1
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ("apple-mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[Retrain] Training tr_5d on {device_name} (GPU={gpu_id}, n_jobs={n_jobs})...", flush=True)

    dataset = init_instance_by_config(
        {
            "class": "TSDatasetH",
            "module_path": "qlib.data.dataset",
            "kwargs": {
                "handler": {
                    "class": "Alpha158",
                    "module_path": "qlib.contrib.data.handler",
                    "kwargs": {
                        "start_time": splits["train_start_star"],
                        "end_time": splits["latest_date"],
                        "fit_start_time": splits["train_start_star"],
                        "fit_end_time": splits["train_end"],
                        "instruments": "star_market",
                        "infer_processors": [
                            {"class": "FilterCol", "kwargs": {"fields_group": "feature", "col_list": list(TRANSFORMER_FEATURES)}},
                            {"class": "RobustZScoreNorm", "kwargs": {"fields_group": "feature", "clip_outlier": True}},
                            {"class": "Fillna", "kwargs": {"fields_group": "feature"}},
                        ],
                        "learn_processors": [
                            {"class": "DropnaLabel"},
                            {"class": "CSRankNorm", "kwargs": {"fields_group": "label"}},
                        ],
                        "label": ["Ref($close, -6) / Ref($close, -1) - 1"],
                    },
                },
                "segments": {
                    "train": [splits["train_start_star"], splits["train_end"]],
                    "valid": [splits["valid_start"], splits["valid_end"]],
                    "test": [splits["valid_end"], splits["latest_date"]],
                },
                "step_len": 20,
            },
        }
    )
    model = init_instance_by_config(
        {
            "class": "TransformerModel",
            "module_path": "qlib.contrib.model.pytorch_transformer_ts",
            "kwargs": {
                "d_feat": len(TRANSFORMER_FEATURES),
                "seed": 0,
                "n_jobs": n_jobs,
                "GPU": gpu_id,
            },
        }
    )
    model.fit(dataset)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Move all torch modules to CPU and drop optimizer state so weights load cleanly on macOS CPU/MPS
    if hasattr(model, "train_optimizer"):
        model.train_optimizer = None
    for attr_name in ("Transformer_model", "model"):
        mod = getattr(model, attr_name, None)
        if mod is not None and hasattr(mod, "to"):
            mod.to("cpu")
    model.device = torch.device("cpu")
    model.n_jobs = 0
    with (out_dir / "tr_5d.pkl").open("wb") as f:
        pickle.dump(model, f)
    elapsed = round(time.time() - t0, 2)
    print(f"[Retrain] tr_5d saved to {out_dir / 'tr_5d.pkl'} in {elapsed:.1f}s", flush=True)
    return {"features": len(TRANSFORMER_FEATURES), "step_len": 20, "device": device_name, "elapsed_sec": elapsed}


def try_remote_tr_5d(splits: dict[str, Any], out_dir: Path, gpu_host: str = "win-gpu") -> dict[str, Any] | None:
    try:
        chk = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", gpu_host, "echo OK"], capture_output=True, text=True, timeout=10)
        if chk.returncode != 0 or "OK" not in chk.stdout:
            return None
        subprocess.run(["ssh", "-o", "BatchMode=yes", gpu_host, "mkdir -p ~/code/qlib/star_picker ~/.qlib/models/star_picker"], check=True, timeout=15)
        subprocess.run(["scp", "-q", str(Path(__file__).resolve()), f"{gpu_host}:~/code/qlib/star_picker/retrain.py"], check=True, timeout=30)
        cmd = "cd ~/code/qlib && .venv/bin/python star_picker/retrain.py --tr-only --local --n-jobs 8"
        print(f"[Retrain] Offloading tr_5d training to {gpu_host}...", flush=True)
        t0 = time.time()
        res = subprocess.run(["ssh", "-o", "BatchMode=yes", gpu_host, cmd], check=True, timeout=900)
        if res.returncode == 0:
            out_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run(["scp", "-q", f"{gpu_host}:~/.qlib/models/star_picker/tr_5d.pkl", str(out_dir / "tr_5d.pkl")], check=True, timeout=60)
            return {"features": len(TRANSFORMER_FEATURES), "step_len": 20, "device": f"{gpu_host} (RTX 4070 Ti SUPER)", "elapsed_sec": round(time.time() - t0, 2)}
    except Exception as exc:
        print(f"[Retrain] Remote GPU tr_5d unavailable ({exc}); falling back to local.", flush=True)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrain STAR Market production models")
    parser.add_argument("--local", action="store_true", help="Force local training without SSH to win-gpu")
    parser.add_argument("--tr-only", action="store_true", help="Train only tr_5d (used on remote GPU worker)")
    parser.add_argument("--skip-tr", action="store_true", help="Train only LightGBM models")
    parser.add_argument("--n-jobs", type=int, default=0)
    args = parser.parse_args()

    qlib.init(provider_uri=str(QLIB_DATA_DIR), region=REG_CN)
    splits = compute_strict_splits()
    print(f"[Retrain] Strict splits: {splits}", flush=True)

    if args.tr_only:
        train_tr_5d_local(splits, HOME_MODELS_DIR, n_jobs=args.n_jobs)
        return

    t_all = time.time()
    # Archive existing weights
    if HOME_MODELS_DIR.is_dir() and (HOME_MODELS_DIR / "model_meta.json").is_file():
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        arch = HOME_MODELS_DIR / "archive" / stamp
        arch.mkdir(parents=True, exist_ok=True)
        for p in HOME_MODELS_DIR.glob("*"):
            if p.is_file():
                shutil.copy2(p, arch / p.name)

    lgb_meta = train_lgb_models(splits, HOME_MODELS_DIR)
    tr_meta = None
    if not args.skip_tr:
        if not args.local:
            tr_meta = try_remote_tr_5d(splits, HOME_MODELS_DIR)
        if tr_meta is None:
            tr_meta = train_tr_5d_local(splits, HOME_MODELS_DIR, n_jobs=args.n_jobs)

    meta_payload = {
        "version": f"star-rolling-{splits['latest_date']}",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "data_latest_date": splits["latest_date"],
        "train_start_dual20": splits["train_start_dual20"],
        "train_start_star": splits["train_start_star"],
        "train_end": splits["train_end"],
        "valid_start": splits["valid_start"],
        "valid_end": splits["valid_end"],
        "fit_start_time": splits["train_start_star"],
        "fit_end_time": splits["train_end"],
        "purge_trading_days": PURGE_TRADING_DAYS,
        "elapsed_sec": round(time.time() - t_all, 2),
        "device": (tr_meta or {}).get("device", "local-cpu"),
        "models": {**lgb_meta, **({"tr_5d": tr_meta} if tr_meta else {})},
    }
    (HOME_MODELS_DIR / "model_meta.json").write_text(json.dumps(meta_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Mirror to repo star_picker/models and main repo if exists
    for target in (LOCAL_MODELS_DIR, Path("/Users/lee/code/qlib/star_picker/models")):
        if target.parent.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            for p in HOME_MODELS_DIR.glob("*"):
                if p.is_file():
                    shutil.copy2(p, target / p.name)
    print(f"[Retrain] ALL DONE in {time.time() - t_all:.1f}s -> {HOME_MODELS_DIR}", flush=True)


if __name__ == "__main__":
    main()
