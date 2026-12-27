"""Leakage-free production retraining for STAR Market (`star_picker` & `star_c3_k6_catalyst_etf`).

Trains production models up to the latest available trading date in `cn_data_full` with
strict >= 7 trading days purge gap for 5-day forward labels:
  1. `lgb_dual20_pure_5d` (Dual-20cm 2018+ train -> STAR valid early-stop, size-neutral microstructure)
  2. `lgb_star_plus_5d`   (STAR-native train -> STAR valid early-stop, full microstructure)
  3. `tr_5d`              (GPU on local CUDA / win-gpu / Colab GPU; STAR 20-feat 20-step 5d Transformer)

Supports:
  - Local CUDA (`--local`)
  - Remote `win-gpu` SSH offload (default when reachable)
  - Unattended Colab GPU (`--colab-auto`, via `ColabAutoRuntime` with `L4 -> T4 -> A100`
    fallback and ironclad `DELETE` in `finally:`)
  - Never silently pegs local Mac CPU unless `--allow-cpu` is explicitly passed.

Saves models + `model_meta.json` into `~/.qlib/models/star_picker/` and mirrors to `star_picker/models/`.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import io
import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
import warnings
import zlib
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import lightgbm as lgb
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent

QLIB_DATA_DIR = Path("~/.qlib/qlib_data/cn_data_full").expanduser()
LOCAL_MODELS_DIR = Path(__file__).resolve().parent / "models"
HOME_MODELS_DIR = Path(
    os.environ.get("CBQ_STAR_MODELS_DIR", str(Path.home() / ".qlib" / "models" / "star_picker"))
).expanduser()

PURGE_TRADING_DAYS = 7  # 5d label uses T+1..T+6
PURGE_TRADING_DAYS_20D = 22  # 20d label uses T+1..T+21
VALID_TRADING_DAYS = 242  # ~1 year validation window
DROP_SIZE_PROXIES = {"LOG_AMT_1D", "LOG_AMT_20D", "CS_RANK_LOG_AMT_20D", "AMIHUD_10D", "AMIHUD_20D"}
TRANSFORMER_FEATURES: list[str] = [
    "RESI5", "WVMA5", "RSQR5", "KLEN", "RSQR10",
    "CORR5", "CORD5", "CORR10", "ROC60", "RESI10",
    "VSTD5", "RSQR60", "CORR60", "WVMA60", "STD5",
    "RSQR20", "CORD60", "CORD10", "CORR20", "KLOW",
]


def _init_qlib() -> None:
    # Ensure compiled qlib from .venv site-packages is imported rather than uncompiled repo root
    repo_str = str(REPO_ROOT)
    saved = list(sys.path)
    sys.path[:] = [p for p in sys.path if p not in ("", ".", repo_str)]
    try:
        import qlib
        from qlib.constant import REG_CN
    finally:
        sys.path[:] = saved
        if repo_str not in sys.path:
            sys.path.append(repo_str)

    qlib.init(provider_uri=str(QLIB_DATA_DIR), region=REG_CN, kernels=1)


def compute_strict_splits() -> dict[str, str | int]:
    from qlib.data import D

    cal = pd.DatetimeIndex(D.calendar(freq="day"))
    latest_idx = len(cal) - 1
    valid_end_idx = latest_idx - PURGE_TRADING_DAYS
    valid_start_idx = valid_end_idx - VALID_TRADING_DAYS + 1
    train_end_idx = valid_start_idx - PURGE_TRADING_DAYS - 1
    valid_end_20d_idx = latest_idx - PURGE_TRADING_DAYS_20D
    valid_start_20d_idx = valid_end_20d_idx - VALID_TRADING_DAYS + 1
    train_end_20d_idx = valid_start_20d_idx - PURGE_TRADING_DAYS_20D - 1
    assert train_end_idx > 1000 and train_end_20d_idx > 900, "Insufficient trading history for split"
    return {
        "latest_date": cal[latest_idx].strftime("%Y-%m-%d"),
        "train_start_dual20": "2018-01-01",
        "train_start_star": "2019-07-29",
        "train_end": cal[train_end_idx].strftime("%Y-%m-%d"),
        "valid_start": cal[valid_start_idx].strftime("%Y-%m-%d"),
        "valid_end": cal[valid_end_idx].strftime("%Y-%m-%d"),
        "train_end_20d": cal[train_end_20d_idx].strftime("%Y-%m-%d"),
        "valid_start_20d": cal[valid_start_20d_idx].strftime("%Y-%m-%d"),
        "valid_end_20d": cal[valid_end_20d_idx].strftime("%Y-%m-%d"),
        "first_valid_live_score_date": cal[latest_idx].strftime("%Y-%m-%d"),
        "purge_trading_days": PURGE_TRADING_DAYS,
        "purge_trading_days_20d": PURGE_TRADING_DAYS_20D,
    }


def _archive_existing(models_dir: Path) -> None:
    from zoneinfo import ZoneInfo

    if models_dir.is_dir() and (models_dir / "model_meta.json").is_file():
        stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S")
        arch = models_dir / "archive" / stamp
        arch.mkdir(parents=True, exist_ok=True)
        for p in models_dir.glob("*"):
            if p.is_file():
                shutil.copy2(p, arch / p.name)


def _mirror_models(models_dir: Path) -> None:
    for target in (LOCAL_MODELS_DIR, Path("~/code/qlib/star_picker/models").expanduser()):
        if target.parent.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            for p in models_dir.glob("*"):
                if p.is_file():
                    shutil.copy2(p, target / p.name)


def train_lgb_models(splits: dict[str, Any], out_dir: Path, *, device_label: str = "local-cpu") -> dict[str, Any]:
    dp_dir = str(REPO_ROOT / "daily_picker")
    if dp_dir not in sys.path:
        sys.path.append(dp_dir)
    import train_star_lgb_experiments as lgb_exp

    out_dir.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] = {}

    # 1. lgb_dual20_pure_5d
    t0 = time.time()
    dual_df, dual_plus_cols = lgb_exp.load_panel(
        "dual20", splits["train_start_dual20"], splits["latest_date"], include_custom=True
    )
    pure_cols = [c for c in dual_plus_cols if c not in DROP_SIZE_PROXIES]
    dates = dual_df.index.get_level_values(0)
    from cn_data_hub.codes import is_star as _hub_is_star

    is_star = pd.Index(dual_df.index.get_level_values(1)).map(_hub_is_star).to_numpy(dtype=bool)

    tr_m = (
        (dates >= pd.Timestamp(splits["train_start_dual20"]))
        & (dates <= pd.Timestamp(splits["train_end"]))
        & dual_df["Y_5D_RANK"].notna()
    )
    va_m = (
        (dates >= pd.Timestamp(splits["valid_start"]))
        & (dates <= pd.Timestamp(splits["valid_end"]))
        & dual_df["Y_5D_RANK"].notna()
        & is_star
    )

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
        "device": device_label,
    }
    print(f"[Retrain] lgb_dual20_pure_5d done: iter={bst.best_iteration}, {time.time()-t0:.1f}s", flush=True)
    del dtr, dva, bst
    gc.collect()

    # 1b. lgb_dual20_plus_20d (strict 22-trading-day purge!)
    t_20d = time.time()
    from qlib.data import D

    l20 = (
        D.features(
            D.instruments("dual20"),
            ["Ref($close, -21) / Ref($close, -1) - 1"],
            start_time=splits["train_start_dual20"],
            end_time=splits["latest_date"],
        )
        .swaplevel()
        .sort_index()
        .squeeze()
    )
    l20.index.names = ["datetime", "instrument"]
    dual_df["LABEL_20D"] = l20.reindex(dual_df.index).astype(np.float32)
    r20 = dual_df["LABEL_20D"].groupby(level=0).rank(pct=True)
    dual_df["Y_20D_RANK"] = ((r20 - 0.5) * 3.4641016).astype(np.float32)

    tr_20 = (
        (dates >= pd.Timestamp(splits["train_start_dual20"]))
        & (dates <= pd.Timestamp(splits["train_end_20d"]))
        & dual_df["Y_20D_RANK"].notna()
    )
    va_20 = (
        (dates >= pd.Timestamp(splits["valid_start_20d"]))
        & (dates <= pd.Timestamp(splits["valid_end_20d"]))
        & dual_df["Y_20D_RANK"].notna()
        & is_star
    )
    dtr_20 = lgb.Dataset(dual_df.loc[tr_20, dual_plus_cols], label=dual_df.loc[tr_20, "Y_20D_RANK"], free_raw_data=True)
    dva_20 = lgb.Dataset(dual_df.loc[va_20, dual_plus_cols], label=dual_df.loc[va_20, "Y_20D_RANK"], reference=dtr_20, free_raw_data=True)
    bst_20 = lgb.train(
        lgb_exp.LGB_TUNED_PARAMS,
        dtr_20,
        num_boost_round=1000,
        valid_sets=[dva_20],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    bst_20.save_model(str(out_dir / "lgb_dual20_plus_20d.txt"), num_iteration=bst_20.best_iteration)
    (out_dir / "lgb_dual20_plus_20d_features.json").write_text(json.dumps(dual_plus_cols, indent=2), encoding="utf-8")
    meta["lgb_dual20_plus_20d"] = {
        "features": len(dual_plus_cols),
        "best_iteration": int(bst_20.best_iteration),
        "train_rows": int(tr_20.sum()),
        "valid_rows": int(va_20.sum()),
        "elapsed_sec": round(time.time() - t_20d, 2),
        "device": device_label,
        "purge_trading_days": PURGE_TRADING_DAYS_20D,
    }
    print(f"[Retrain] lgb_dual20_plus_20d done: iter={bst_20.best_iteration}, {time.time()-t_20d:.1f}s", flush=True)
    del dual_df, dtr_20, dva_20, bst_20
    gc.collect()

    # 2. lgb_star_plus_5d
    t1 = time.time()
    star_df, star_plus_cols = lgb_exp.load_panel(
        "star_market", splits["train_start_star"], splits["latest_date"], include_custom=True
    )
    dates_s = star_df.index.get_level_values(0)
    tr_s = (
        (dates_s >= pd.Timestamp(splits["train_start_star"]))
        & (dates_s <= pd.Timestamp(splits["train_end"]))
        & star_df["Y_5D_RANK"].notna()
    )
    va_s = (
        (dates_s >= pd.Timestamp(splits["valid_start"]))
        & (dates_s <= pd.Timestamp(splits["valid_end"]))
        & star_df["Y_5D_RANK"].notna()
    )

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
        "device": device_label,
    }
    print(f"[Retrain] lgb_star_plus_5d done: iter={bst_s.best_iteration}, {time.time()-t1:.1f}s", flush=True)
    del star_df, dtr_s, dva_s, bst_s
    gc.collect()
    return meta


def train_tr_5d_local(splits: dict[str, Any], out_dir: Path, n_jobs: int = 0) -> dict[str, Any]:
    import torch
    from qlib.utils import init_instance_by_config

    t0 = time.time()
    gpu_id = 0 if torch.cuda.is_available() else -1
    device_name = (
        torch.cuda.get_device_name(0)
        if torch.cuda.is_available()
        else ("apple-mps" if torch.backends.mps.is_available() else "cpu")
    )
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
        chk = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", gpu_host, "echo OK"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if chk.returncode != 0 or "OK" not in chk.stdout:
            return None
        subprocess.run(
            ["ssh", "-o", "BatchMode=yes", gpu_host, "mkdir -p ~/code/qlib/star_picker ~/.qlib/models/star_picker"],
            check=True,
            timeout=15,
        )
        subprocess.run(
            ["scp", "-q", str(Path(__file__).resolve()), f"{gpu_host}:~/code/qlib/star_picker/retrain.py"],
            check=True,
            timeout=30,
        )
        cmd = "cd ~/code/qlib && .venv/bin/python star_picker/retrain.py --tr-only --local --n-jobs 8"
        print(f"[Retrain] Offloading tr_5d training to {gpu_host}...", flush=True)
        t0 = time.time()
        res = subprocess.run(["ssh", "-o", "BatchMode=yes", gpu_host, cmd], check=True, timeout=900)
        if res.returncode == 0:
            out_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["scp", "-q", f"{gpu_host}:~/.qlib/models/star_picker/tr_5d.pkl", str(out_dir / "tr_5d.pkl")],
                check=True,
                timeout=60,
            )
            return {
                "features": len(TRANSFORMER_FEATURES),
                "step_len": 20,
                "device": f"{gpu_host} (RTX 4070 Ti SUPER)",
                "elapsed_sec": round(time.time() - t0, 2),
            }
    except Exception as exc:
        print(f"[Retrain] Remote GPU tr_5d unavailable ({exc}).", flush=True)
    return None


_COLAB_STAR_TRAIN_CODE = r'''
import io, json, pathlib, subprocess, sys, time, zlib
import numpy as np
import pandas as pd

p = pathlib.Path(__REMOTE_DIR_ABS__)
status_p = p / __STATUS_NAME__
try:
    t0 = time.time()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lightgbm", "pyarrow"], check=True)
    import lightgbm as lgb

    raw_comp = b"".join((p / f"star_bundle_part_{i:03d}.bin").read_bytes() for i in range(__N_PARTS__))
    z = np.load(io.BytesIO(zlib.decompress(raw_comp)), allow_pickle=False)
    splits = json.loads(str(z["splits_json"][0]))
    lgb_params = json.loads(str(z["lgb_params_json"][0]))
    pure_cols = json.loads(str(z["pure_cols_json"][0]))
    dual_plus_cols = json.loads(str(z["dual_plus_cols_json"][0]))
    star_cols = json.loads(str(z["star_cols_json"][0]))

    dual_df = pd.read_parquet(io.BytesIO(z["dual_pq"].tobytes()))
    star_df = pd.read_parquet(io.BytesIO(z["star_pq"].tobytes()))

    out_dir = p / "exported_models"
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {}

    # 1. lgb_dual20_pure_5d
    t1 = time.time()
    dates = pd.to_datetime(dual_df["date"])
    is_star = dual_df["code"].astype(str).str.upper().str.startswith(("SH688", "SH689"))
    tr_m = (dates >= pd.Timestamp(splits["train_start_dual20"])) & (dates <= pd.Timestamp(splits["train_end"])) & dual_df["Y_5D_RANK"].notna()
    va_m = (dates >= pd.Timestamp(splits["valid_start"])) & (dates <= pd.Timestamp(splits["valid_end"])) & dual_df["Y_5D_RANK"].notna() & is_star

    dtr = lgb.Dataset(dual_df.loc[tr_m, pure_cols], label=dual_df.loc[tr_m, "Y_5D_RANK"], free_raw_data=True)
    dva = lgb.Dataset(dual_df.loc[va_m, pure_cols], label=dual_df.loc[va_m, "Y_5D_RANK"], reference=dtr, free_raw_data=True)
    bst = lgb.train(lgb_params, dtr, num_boost_round=1000, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)])
    bst.save_model(str(out_dir / "lgb_dual20_pure_5d.txt"), num_iteration=bst.best_iteration)
    (out_dir / "lgb_dual20_pure_5d_features.json").write_text(json.dumps(pure_cols, indent=2), encoding="utf-8")
    meta["lgb_dual20_pure_5d"] = {
        "features": len(pure_cols),
        "best_iteration": int(bst.best_iteration),
        "train_rows": int(tr_m.sum()),
        "valid_rows": int(va_m.sum()),
        "elapsed_sec": round(time.time() - t1, 2),
        "device": "colab-gpu-worker",
    }
    print(f"[Colab-C3] lgb_dual20_pure_5d done: iter={bst.best_iteration}, {time.time()-t1:.1f}s", flush=True)

    # 1b. lgb_dual20_plus_20d (strict 22-td purge!)
    t1b = time.time()
    tr_20 = (dates >= pd.Timestamp(splits["train_start_dual20"])) & (dates <= pd.Timestamp(splits["train_end_20d"])) & dual_df["Y_20D_RANK"].notna()
    va_20 = (dates >= pd.Timestamp(splits["valid_start_20d"])) & (dates <= pd.Timestamp(splits["valid_end_20d"])) & dual_df["Y_20D_RANK"].notna() & is_star
    dtr_20 = lgb.Dataset(dual_df.loc[tr_20, dual_plus_cols], label=dual_df.loc[tr_20, "Y_20D_RANK"], free_raw_data=True)
    dva_20 = lgb.Dataset(dual_df.loc[va_20, dual_plus_cols], label=dual_df.loc[va_20, "Y_20D_RANK"], reference=dtr_20, free_raw_data=True)
    bst_20 = lgb.train(lgb_params, dtr_20, num_boost_round=1000, valid_sets=[dva_20], callbacks=[lgb.early_stopping(50, verbose=False)])
    bst_20.save_model(str(out_dir / "lgb_dual20_plus_20d.txt"), num_iteration=bst_20.best_iteration)
    (out_dir / "lgb_dual20_plus_20d_features.json").write_text(json.dumps(dual_plus_cols, indent=2), encoding="utf-8")
    meta["lgb_dual20_plus_20d"] = {
        "features": len(dual_plus_cols),
        "best_iteration": int(bst_20.best_iteration),
        "train_rows": int(tr_20.sum()),
        "valid_rows": int(va_20.sum()),
        "elapsed_sec": round(time.time() - t1b, 2),
        "device": "colab-gpu-worker",
        "purge_trading_days": int(splits.get("purge_trading_days_20d", 22)),
    }
    print(f"[Colab-C3] lgb_dual20_plus_20d done: iter={bst_20.best_iteration}, {time.time()-t1b:.1f}s", flush=True)

    # 2. lgb_star_plus_5d
    t2 = time.time()
    dates_s = pd.to_datetime(star_df["date"])
    tr_s = (dates_s >= pd.Timestamp(splits["train_start_star"])) & (dates_s <= pd.Timestamp(splits["train_end"])) & star_df["Y_5D_RANK"].notna()
    va_s = (dates_s >= pd.Timestamp(splits["valid_start"])) & (dates_s <= pd.Timestamp(splits["valid_end"])) & star_df["Y_5D_RANK"].notna()

    dtr_s = lgb.Dataset(star_df.loc[tr_s, star_cols], label=star_df.loc[tr_s, "Y_5D_RANK"], free_raw_data=True)
    dva_s = lgb.Dataset(star_df.loc[va_s, star_cols], label=star_df.loc[va_s, "Y_5D_RANK"], reference=dtr_s, free_raw_data=True)
    bst_s = lgb.train(lgb_params, dtr_s, num_boost_round=1000, valid_sets=[dva_s], callbacks=[lgb.early_stopping(50, verbose=False)])
    bst_s.save_model(str(out_dir / "lgb_star_plus_5d.txt"), num_iteration=bst_s.best_iteration)
    (out_dir / "lgb_star_plus_5d_features.json").write_text(json.dumps(star_cols, indent=2), encoding="utf-8")
    meta["lgb_star_plus_5d"] = {
        "features": len(star_cols),
        "best_iteration": int(bst_s.best_iteration),
        "train_rows": int(tr_s.sum()),
        "valid_rows": int(va_s.sum()),
        "elapsed_sec": round(time.time() - t2, 2),
        "device": "colab-gpu-worker",
    }
    print(f"[Colab-C3] lgb_star_plus_5d done: iter={bst_s.best_iteration}, {time.time()-t2:.1f}s", flush=True)

    (out_dir / "colab_lgb_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    status_p.write_text(json.dumps({"status": "ok", "rc": 0}))
except Exception as e:
    status_p.write_text(json.dumps({"status": "err", "rc": 1, "error": str(e)}))
    raise
'''


def train_star_on_colab_auto(
    splits: dict[str, Any],
    out_dir: Path,
    *,
    gpu_order: Sequence[str] = ("L4", "T4", "A100"),
) -> dict[str, Any]:
    """Build compact dual20+star feature bundle and train STAR boosters on auto-provisioned Colab GPU."""
    from cn_data_hub.v2.colab_auto_runtime import (
        ColabAutoRuntime,
        colab_detect_prefix,
        colab_download_file,
        colab_ensure_dir,
        colab_run_kernel_code,
        colab_upload_bytes_parallel,
    )

    dp_dir = str(REPO_ROOT / "daily_picker")
    if dp_dir not in sys.path:
        sys.path.append(dp_dir)
    import train_star_lgb_experiments as lgb_exp

    t0 = time.time()
    dual_df, dual_plus_cols = lgb_exp.load_panel(
        "dual20", splits["train_start_dual20"], splits["latest_date"], include_custom=True
    )
    from qlib.data import D

    l20 = (
        D.features(
            D.instruments("dual20"),
            ["Ref($close, -21) / Ref($close, -1) - 1"],
            start_time=splits["train_start_dual20"],
            end_time=splits["latest_date"],
        )
        .swaplevel()
        .sort_index()
        .squeeze()
    )
    l20.index.names = ["datetime", "instrument"]
    dual_df["LABEL_20D"] = l20.reindex(dual_df.index).astype(np.float32)
    r20 = dual_df["LABEL_20D"].groupby(level=0).rank(pct=True)
    dual_df["Y_20D_RANK"] = ((r20 - 0.5) * 3.4641016).astype(np.float32)

    pure_cols = [c for c in dual_plus_cols if c not in DROP_SIZE_PROXIES]
    dual_keep_cols = list(dict.fromkeys(list(dual_plus_cols) + list(pure_cols)))
    dual_out = dual_df[dual_keep_cols + ["Y_5D_RANK", "Y_20D_RANK"]].reset_index()
    dual_out.columns = ["date", "code"] + dual_keep_cols + ["Y_5D_RANK", "Y_20D_RANK"]

    star_df, star_plus_cols = lgb_exp.load_panel(
        "star_market", splits["train_start_star"], splits["latest_date"], include_custom=True
    )
    star_out = star_df[star_plus_cols + ["Y_5D_RANK"]].reset_index()
    star_out.columns = ["date", "code"] + star_plus_cols + ["Y_5D_RANK"]

    dual_buf = io.BytesIO()
    dual_out.to_parquet(dual_buf, index=False, compression="zstd", compression_level=6)
    star_buf = io.BytesIO()
    star_out.to_parquet(star_buf, index=False, compression="zstd", compression_level=6)

    npz_buf = io.BytesIO()
    np.savez(
        npz_buf,
        splits_json=np.asarray([json.dumps(splits)], dtype=str),
        lgb_params_json=np.asarray([json.dumps(lgb_exp.LGB_TUNED_PARAMS)], dtype=str),
        pure_cols_json=np.asarray([json.dumps(pure_cols)], dtype=str),
        dual_plus_cols_json=np.asarray([json.dumps(dual_plus_cols)], dtype=str),
        star_cols_json=np.asarray([json.dumps(star_plus_cols)], dtype=str),
        dual_pq=np.frombuffer(dual_buf.getvalue(), dtype=np.uint8),
        star_pq=np.frombuffer(star_buf.getvalue(), dtype=np.uint8),
    )
    comp_bytes = zlib.compress(npz_buf.getvalue(), level=6)
    print(f"[Retrain-Colab] Built compact STAR bundle ({len(comp_bytes)/1e6:.2f} MB) in {time.time()-t0:.1f}s", flush=True)
    del dual_df, dual_out, star_df, star_out
    gc.collect()

    remote_dir_name = "star_c3_live_colab"
    expected_files = (
        "lgb_dual20_pure_5d.txt",
        "lgb_dual20_pure_5d_features.json",
        "lgb_dual20_plus_20d.txt",
        "lgb_dual20_plus_20d_features.json",
        "lgb_star_plus_5d.txt",
        "lgb_star_plus_5d_features.json",
    )
    with tempfile.TemporaryDirectory() as td:
        stage_dir = Path(td)
        with ColabAutoRuntime(gpu_order=gpu_order) as rt:
            sess = rt.session()
            prefix = colab_detect_prefix(rt, sess)
            remote_rel = f"{prefix}/{remote_dir_name}" if prefix else remote_dir_name
            remote_abs = f"/content/{remote_dir_name}"
            colab_ensure_dir(rt, sess, remote_rel)

            n_parts = colab_upload_bytes_parallel(
                rt,
                remote_rel,
                comp_bytes,
                prefix_name="star_bundle_part",
                part_bytes=3 * 1024 * 1024,
                max_workers=6,
            )
            status_name = f".status_star_{uuid.uuid4().hex[:8]}.json"
            code = (
                _COLAB_STAR_TRAIN_CODE
                .replace("__REMOTE_DIR_ABS__", repr(remote_abs))
                .replace("__STATUS_NAME__", repr(status_name))
                .replace("__N_PARTS__", str(n_parts))
            )
            rc = colab_run_kernel_code(
                rt,
                sess,
                code,
                status_rel_path=f"{remote_rel}/{status_name}",
                timeout_sec=1800,
            )
            if rc != 0:
                raise RuntimeError(f"Colab STAR training failed (rc={rc})")

            for fn in (*expected_files, "colab_lgb_meta.json"):
                colab_download_file(rt, sess, f"{remote_rel}/exported_models/{fn}", stage_dir / fn)

            accel_name = rt.accelerator

        for fn in expected_files:
            fp = stage_dir / fn
            if not fp.is_file() or fp.stat().st_size == 0:
                raise RuntimeError(f"Downloaded STAR artifact missing or empty: {fn}")
        colab_meta = json.loads((stage_dir / "colab_lgb_meta.json").read_text(encoding="utf-8"))

        out_dir.mkdir(parents=True, exist_ok=True)
        for fn in expected_files:
            tmp_dst = out_dir / f".{fn}.tmp.{os.getpid()}"
            shutil.copy2(stage_dir / fn, tmp_dst)
            os.replace(tmp_dst, out_dir / fn)

        return {"models": colab_meta, "device": f"colab-{accel_name}", "backend": "colab-gpu"}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Retrain STAR Market / C3 production models")
    parser.add_argument("--local", action="store_true", help="Train locally (requires CUDA unless --allow-cpu)")
    parser.add_argument("--colab-auto", action="store_true", help="Train on auto-provisioned Colab GPU (default backend unless --win-gpu/--local)")
    parser.add_argument("--win-gpu", action="store_true", help="Explicitly opt into remote win-gpu SSH training instead of Colab-first")
    parser.add_argument("--gpu-order", default="L4,T4,A100")
    parser.add_argument("--allow-cpu", action="store_true", help="Explicitly allow local CPU fallback")
    parser.add_argument("--tr-only", action="store_true", help="Train only tr_5d (used on remote GPU worker)")
    parser.add_argument("--skip-tr", action="store_true", help="Train only LightGBM dual-5d boosters")
    parser.add_argument("--backend-label", default="", help="Backend label stamped into model_meta.json")
    parser.add_argument("--out-dir", default=str(HOME_MODELS_DIR))
    parser.add_argument("--n-jobs", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true", help="Print strict splits and exit")
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out_dir).expanduser()

    _init_qlib()
    splits = compute_strict_splits()
    print(f"[Retrain] Strict splits: {splits}", flush=True)

    if args.dry_run:
        print(json.dumps({"ok": True, "dry_run": True, "out_dir": str(out_dir), "splits": splits}, indent=2), flush=True)
        return 0

    if args.tr_only:
        train_tr_5d_local(splits, out_dir, n_jobs=args.n_jobs)
        return 0

    t_all = time.time()
    _archive_existing(out_dir)

    # Colab-first default per GEMINI.md: unless --local or --win-gpu is explicitly passed, prefer Colab GPU
    prefer_colab = bool(args.colab_auto) or (
        not args.local and not args.win_gpu and os.environ.get("CBQ_PREFER_COLAB", "1") != "0"
    )
    if prefer_colab:
        gpu_order = [g.strip() for g in args.gpu_order.split(",") if g.strip()]
        res = train_star_on_colab_auto(splits, out_dir, gpu_order=gpu_order)
        meta_payload = {
            "version": f"star-rolling-{splits['latest_date']}",
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "backend": args.backend_label or res["backend"],
            "data_latest_date": splits["latest_date"],
            "train_start_dual20": splits["train_start_dual20"],
            "train_start_star": splits["train_start_star"],
            "train_end": splits["train_end"],
            "valid_start": splits["valid_start"],
            "valid_end": splits["valid_end"],
            "train_end_20d": splits["train_end_20d"],
            "valid_start_20d": splits["valid_start_20d"],
            "valid_end_20d": splits["valid_end_20d"],
            "first_valid_live_score_date": splits["first_valid_live_score_date"],
            "fit_start_time": splits["train_start_star"],
            "fit_end_time": splits["train_end"],
            "purge_trading_days": PURGE_TRADING_DAYS,
            "purge_trading_days_20d": PURGE_TRADING_DAYS_20D,
            "elapsed_sec": round(time.time() - t_all, 2),
            "device": res["device"],
            "tr_5d_skipped_on_colab": True,
            "models": res["models"],
        }
        from cn_data_hub import io as hub_io

        hub_io.save_json_atomic(out_dir / "model_meta.json", meta_payload, indent=2)
        _mirror_models(out_dir)
        print(f"[Retrain] Colab ALL DONE in {time.time() - t_all:.1f}s -> {out_dir}", flush=True)
        return 0

    import torch

    has_cuda = bool(torch.cuda.is_available())
    if args.local and not has_cuda and not args.allow_cpu:
        print(
            "[Retrain] ERROR: --local without CUDA GPU requires explicit --allow-cpu (or use --colab-auto / win-gpu).",
            file=sys.stderr,
        )
        return 2

    lgb_meta = train_lgb_models(
        splits, out_dir, device_label="local-cuda-host" if has_cuda else "local-cpu"
    )
    tr_meta = None
    backend_label = args.backend_label or ("local-cuda" if has_cuda else "local-cpu")
    if not args.skip_tr:
        if args.win_gpu and not args.local:
            tr_meta = try_remote_tr_5d(splits, out_dir)
            if tr_meta is not None:
                backend_label = "win-gpu"
        if tr_meta is None:
            if not has_cuda and not args.allow_cpu:
                print(
                    "[Retrain] ERROR: No local CUDA and win-gpu unreachable; refusing to peg Mac CPU without --allow-cpu.",
                    file=sys.stderr,
                )
                return 2
            tr_meta = train_tr_5d_local(splits, out_dir, n_jobs=args.n_jobs)

    meta_payload = {
        "version": f"star-rolling-{splits['latest_date']}",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "backend": backend_label,
        "data_latest_date": splits["latest_date"],
        "train_start_dual20": splits["train_start_dual20"],
        "train_start_star": splits["train_start_star"],
        "train_end": splits["train_end"],
        "valid_start": splits["valid_start"],
        "valid_end": splits["valid_end"],
        "train_end_20d": splits["train_end_20d"],
        "valid_start_20d": splits["valid_start_20d"],
        "valid_end_20d": splits["valid_end_20d"],
        "first_valid_live_score_date": splits["first_valid_live_score_date"],
        "fit_start_time": splits["train_start_star"],
        "fit_end_time": splits["train_end"],
        "purge_trading_days": PURGE_TRADING_DAYS,
        "purge_trading_days_20d": PURGE_TRADING_DAYS_20D,
        "elapsed_sec": round(time.time() - t_all, 2),
        "device": (tr_meta or {}).get("device", "local-cpu"),
        "models": {**lgb_meta, **({"tr_5d": tr_meta} if tr_meta else {})},
    }
    (out_dir / "model_meta.json").write_text(json.dumps(meta_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    _mirror_models(out_dir)
    print(f"[Retrain] ALL DONE in {time.time() - t_all:.1f}s -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
