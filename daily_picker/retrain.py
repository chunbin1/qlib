#!/usr/bin/env python3
"""One-click leakage-free rolling retrain for Qlib CSI300 dual models (Transformer + LightGBM).

Workflow:
1. Read latest trading date from `~/.qlib/qlib_data/cn_data_csi300/calendars/day.txt` and compute
   an expanding-window train/valid split with explicit purge-gap assertions (>= 7 calendar days AND
   >= 3 trading days between train->valid and valid->latest_date, matching label Ref($close,-2)/Ref($close,-1)-1).
2. Train LightGBM (Alpha158, 158 features) locally on Mac (`KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1`).
3. Train Transformer (20 selected features, step_len=20, seed=0, RobustZScoreNorm fit strictly on
   [train_start, train_end]):
   - By default probes `ssh -o BatchMode=yes -o ConnectTimeout=5 win-gpu`.
   - If reachable: rsyncs `~/.qlib/qlib_data/cn_data_csi300/` to `win-gpu`, trains on remote GPU,
     and pulls back `params.pkl` + audit JSON.
   - If unreachable or `--local` is specified: falls back to local Mac training (`n_jobs=0`).
4. Safely archives existing `daily_picker/models/csi300_*` into `daily_picker/models/archive/<YYYYMMDD_HHMMSS>/`,
   swaps in the newly validated weights (and syncs backup copies to `~/.qlib/models/`), writes
   `daily_picker/models/model_meta.json`, and optionally refreshes today's picks via
   `csi300_recommend.py --skip-fetch`.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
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
import warnings
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

MIN_PURGE_CALENDAR_DAYS = 7
MIN_PURGE_TRADING_DAYS = 3  # Label Ref($close, -2) / Ref($close, -1) - 1 depends on T+1 and T+2

LGB_MODEL_KWARGS: dict[str, Any] = {
    "loss": "mse",
    "colsample_bytree": 0.8879,
    "learning_rate": 0.2,
    "subsample": 0.8789,
    "lambda_l1": 205.6999,
    "lambda_l2": 580.9768,
    "max_depth": 8,
    "num_leaves": 210,
    "num_threads": 8,
}

TRANSFORMER_FEATURES: list[str] = [
    "RESI5",
    "WVMA5",
    "RSQR5",
    "KLEN",
    "RSQR10",
    "CORR5",
    "CORD5",
    "CORR10",
    "ROC60",
    "RESI10",
    "VSTD5",
    "RSQR60",
    "CORR60",
    "WVMA60",
    "STD5",
    "RSQR20",
    "CORD60",
    "CORD10",
    "CORR20",
    "KLOW",
]

TRANSFORMER_MODEL_KWARGS: dict[str, Any] = {
    "seed": 0,
    "n_jobs": 8,
}


def compute_rolling_window(
    cal_dates: list[str],
    train_start: str = "2015-01-01",
    valid_days: int = 365,
    purge_days: int = 7,
) -> dict[str, Any]:
    """Compute expanding-window train/valid dates from calendar with strict purge-gap assertions."""
    if not cal_dates:
        raise RuntimeError("Trading calendar is empty.")

    cal = pd.DatetimeIndex(sorted(set(cal_dates)))
    cal_map = {ts: i for i, ts in enumerate(cal)}
    latest_ts = cal[-1]
    latest_idx = len(cal) - 1

    eff_purge_cal = max(purge_days, MIN_PURGE_CALENDAR_DAYS)

    # 1. valid_end <= latest_date - purge_days AND >= 3 trading days before latest_date
    valid_end_candidates = [
        ts
        for ts in cal
        if (latest_ts - ts).days >= eff_purge_cal and (latest_idx - cal_map[ts]) >= MIN_PURGE_TRADING_DAYS
    ]
    if not valid_end_candidates:
        raise RuntimeError(f"Insufficient calendar history to satisfy purge gap before {latest_ts.date()}")
    valid_end_ts = valid_end_candidates[-1]

    # 2. valid_start ~= valid_end - valid_days (first trading day >= target)
    valid_start_target = valid_end_ts - pd.Timedelta(days=valid_days)
    valid_start_candidates = cal[cal >= valid_start_target]
    if len(valid_start_candidates) == 0:
        raise RuntimeError(f"Could not resolve valid_start >= {valid_start_target.date()}")
    valid_start_ts = valid_start_candidates[0]
    valid_start_idx = cal_map[valid_start_ts]

    # 3. train_end <= valid_start - purge_days AND >= 3 trading days before valid_start
    train_end_candidates = [
        ts
        for ts in cal
        if (valid_start_ts - ts).days >= eff_purge_cal and (valid_start_idx - cal_map[ts]) >= MIN_PURGE_TRADING_DAYS
    ]
    if not train_end_candidates:
        raise RuntimeError(f"Insufficient calendar history to satisfy purge gap before {valid_start_ts.date()}")
    train_end_ts = train_end_candidates[-1]

    train_start_ts = pd.Timestamp(train_start)
    assert train_start_ts < train_end_ts, f"train_start ({train_start}) must be < train_end ({train_end_ts.date()})"
    assert valid_start_ts < valid_end_ts, f"valid_start ({valid_start_ts.date()}) must be < valid_end ({valid_end_ts.date()})"

    # Explicit redline assertions
    tv_cal_gap = (valid_start_ts - train_end_ts).days
    vt_cal_gap = (latest_ts - valid_end_ts).days
    tv_td_gap = cal_map[valid_start_ts] - cal_map[train_end_ts]
    vt_td_gap = latest_idx - cal_map[valid_end_ts]

    assert tv_cal_gap >= MIN_PURGE_CALENDAR_DAYS, f"train->valid calendar gap {tv_cal_gap}d < {MIN_PURGE_CALENDAR_DAYS}d"
    assert vt_cal_gap >= MIN_PURGE_CALENDAR_DAYS, f"valid->latest calendar gap {vt_cal_gap}d < {MIN_PURGE_CALENDAR_DAYS}d"
    assert tv_td_gap >= MIN_PURGE_TRADING_DAYS, f"train->valid trading-day gap {tv_td_gap} < {MIN_PURGE_TRADING_DAYS}"
    assert vt_td_gap >= MIN_PURGE_TRADING_DAYS, f"valid->latest trading-day gap {vt_td_gap} < {MIN_PURGE_TRADING_DAYS}"

    return {
        "data_latest_date": str(latest_ts.date()),
        "train_start": str(train_start_ts.date()),
        "train_end": str(train_end_ts.date()),
        "valid_start": str(valid_start_ts.date()),
        "valid_end": str(valid_end_ts.date()),
        "fit_start_time": str(train_start_ts.date()),
        "fit_end_time": str(train_end_ts.date()),
        "purge_gap": {
            "train_to_valid_calendar_days": int(tv_cal_gap),
            "train_to_valid_trading_days": int(tv_td_gap),
            "valid_to_latest_calendar_days": int(vt_cal_gap),
            "valid_to_latest_trading_days": int(vt_td_gap),
        },
    }


def _assert_training_dataset_no_leakage(
    dataset: Any,
    train_idx: pd.MultiIndex,
    valid_idx: pd.MultiIndex,
    window: dict[str, Any],
    expect_robust_norm: bool,
) -> dict[str, Any]:
    from qlib.data import D

    cal = pd.DatetimeIndex(D.calendar(freq="day"))
    cal_map = {ts: i for i, ts in enumerate(cal)}

    handler = dataset.handler
    assert pd.Timestamp(handler.start_time) == pd.Timestamp(window["train_start"])
    assert pd.Timestamp(handler.end_time) == pd.Timestamp(window["valid_end"]), (
        f"Training handler end_time={handler.end_time} must equal valid_end={window['valid_end']}"
    )

    saw_robust = False
    for proc in list(handler.infer_processors) + list(handler.learn_processors):
        if proc.__class__.__name__ == "RobustZScoreNorm":
            saw_robust = True
        if hasattr(proc, "fit_start_time") and hasattr(proc, "fit_end_time"):
            assert pd.Timestamp(proc.fit_start_time) == pd.Timestamp(window["fit_start_time"])
            assert pd.Timestamp(proc.fit_end_time) == pd.Timestamp(window["fit_end_time"])
    if expect_robust_norm:
        assert saw_robust, "Expected RobustZScoreNorm in Transformer infer_processors"

    tr_dts = pd.DatetimeIndex(train_idx.get_level_values("datetime").unique()).sort_values()
    va_dts = pd.DatetimeIndex(valid_idx.get_level_values("datetime").unique()).sort_values()
    assert len(tr_dts) > 0 and len(va_dts) > 0
    assert tr_dts.max() <= pd.Timestamp(window["train_end"])
    assert va_dts.min() >= pd.Timestamp(window["valid_start"])
    assert va_dts.max() <= pd.Timestamp(window["valid_end"])

    tv_td_gap = cal_map[va_dts.min()] - cal_map[tr_dts.max()]
    latest_ts = pd.Timestamp(window["data_latest_date"])
    vt_td_gap = cal_map[latest_ts] - cal_map[va_dts.max()]
    assert tv_td_gap >= MIN_PURGE_TRADING_DAYS, f"Actual train->valid gap {tv_td_gap} < {MIN_PURGE_TRADING_DAYS}"
    assert vt_td_gap >= MIN_PURGE_TRADING_DAYS, f"Actual valid->latest gap {vt_td_gap} < {MIN_PURGE_TRADING_DAYS}"

    return {
        "train_rows": int(len(train_idx)),
        "valid_rows": int(len(valid_idx)),
        "actual_train_range": [str(tr_dts.min().date()), str(tr_dts.max().date())],
        "actual_valid_range": [str(va_dts.min().date()), str(va_dts.max().date())],
        "actual_train_to_valid_td_gap": int(tv_td_gap),
        "actual_valid_to_latest_td_gap": int(vt_td_gap),
    }


def train_lightgbm_single(qlib_dir: Path, window: dict[str, Any], out_pkl: Path) -> dict[str, Any]:
    import qlib
    from qlib.constant import REG_CN
    from qlib.data import D
    from qlib.data.dataset.handler import DataHandlerLP
    from qlib.utils import init_instance_by_config

    from daily_picker.csi300_recommend import _make_vwap_scale_align_processor

    t0 = time.time()
    qlib.init(provider_uri=str(qlib_dir), region=REG_CN)

    factor_s: pd.Series | None = None
    try:
        fac_df = D.features(
            D.instruments("csi300"),
            ["$factor"],
            start_time=window["train_start"],
            end_time=window["valid_end"],
        )
        if fac_df is not None and not fac_df.empty and "$factor" in fac_df.columns:
            fac_ser = fac_df["$factor"]
            if isinstance(fac_ser.index, pd.MultiIndex) and list(fac_ser.index.names) == ["instrument", "datetime"]:
                factor_s = fac_ser.swaplevel().sort_index()
            else:
                factor_s = fac_ser.sort_index()
    except Exception:
        factor_s = None

    dataset = init_instance_by_config(
        {
            "class": "DatasetH",
            "module_path": "qlib.data.dataset",
            "kwargs": {
                "handler": {
                    "class": "Alpha158",
                    "module_path": "qlib.contrib.data.handler",
                    "kwargs": {
                        "start_time": window["train_start"],
                        "end_time": window["valid_end"],
                        "fit_start_time": window["fit_start_time"],
                        "fit_end_time": window["fit_end_time"],
                        "instruments": "csi300",
                        "infer_processors": [_make_vwap_scale_align_processor(factor_s)],
                    },
                },
                "segments": {
                    "train": [window["train_start"], window["train_end"]],
                    "valid": [window["valid_start"], window["valid_end"]],
                },
            },
        }
    )

    tr_df = dataset.prepare("train", col_set=["feature", "label"], data_key=DataHandlerLP.DK_L)
    va_df = dataset.prepare("valid", col_set=["feature", "label"], data_key=DataHandlerLP.DK_L)
    audit = _assert_training_dataset_no_leakage(dataset, tr_df.index, va_df.index, window, expect_robust_norm=False)
    del tr_df, va_df

    model = init_instance_by_config(
        {
            "class": "LGBModel",
            "module_path": "qlib.contrib.model.gbdt",
            "kwargs": copy.deepcopy(LGB_MODEL_KWARGS),
        }
    )
    model.fit(dataset)

    out_pkl.parent.mkdir(parents=True, exist_ok=True)
    with out_pkl.open("wb") as f:
        pickle.dump(model, f)

    elapsed = round(time.time() - t0, 2)
    best_iter = getattr(model.model, "best_iteration", None)
    del model, dataset
    gc.collect()

    return {
        "features": 158,
        "device": "local-cpu",
        "best_iteration": int(best_iter) if best_iter is not None else None,
        "elapsed_sec": elapsed,
        **audit,
    }


def train_transformer_single(
    qlib_dir: Path,
    window: dict[str, Any],
    out_pkl: Path,
    n_jobs: int = 8,
    gpu_label: str | None = None,
) -> dict[str, Any]:
    import qlib
    import torch
    from qlib.constant import REG_CN
    from qlib.data.dataset.handler import DataHandlerLP
    from qlib.utils import init_instance_by_config

    t0 = time.time()
    qlib.init(provider_uri=str(qlib_dir), region=REG_CN)

    dataset = init_instance_by_config(
        {
            "class": "TSDatasetH",
            "module_path": "qlib.data.dataset",
            "kwargs": {
                "handler": {
                    "class": "Alpha158",
                    "module_path": "qlib.contrib.data.handler",
                    "kwargs": {
                        "start_time": window["train_start"],
                        "end_time": window["valid_end"],
                        "fit_start_time": window["fit_start_time"],
                        "fit_end_time": window["fit_end_time"],
                        "instruments": "csi300",
                        "infer_processors": [
                            {
                                "class": "FilterCol",
                                "kwargs": {
                                    "fields_group": "feature",
                                    "col_list": list(TRANSFORMER_FEATURES),
                                },
                            },
                            {
                                "class": "RobustZScoreNorm",
                                "kwargs": {
                                    "fields_group": "feature",
                                    "clip_outlier": True,
                                },
                            },
                            {
                                "class": "Fillna",
                                "kwargs": {
                                    "fields_group": "feature",
                                },
                            },
                        ],
                        "learn_processors": [
                            {"class": "DropnaLabel"},
                            {"class": "CSRankNorm", "kwargs": {"fields_group": "label"}},
                        ],
                        "label": ["Ref($close, -2) / Ref($close, -1) - 1"],
                    },
                },
                "segments": {
                    "train": [window["train_start"], window["train_end"]],
                    "valid": [window["valid_start"], window["valid_end"]],
                },
                "step_len": 20,
            },
        }
    )

    dl_train = dataset.prepare("train", col_set=["feature", "label"], data_key=DataHandlerLP.DK_L)
    dl_valid = dataset.prepare("valid", col_set=["feature", "label"], data_key=DataHandlerLP.DK_L)
    audit = _assert_training_dataset_no_leakage(
        dataset, dl_train.get_index(), dl_valid.get_index(), window, expect_robust_norm=True
    )
    del dl_train, dl_valid

    model_kwargs = copy.deepcopy(TRANSFORMER_MODEL_KWARGS)
    model_kwargs["n_jobs"] = n_jobs
    model = init_instance_by_config(
        {
            "class": "TransformerModel",
            "module_path": "qlib.contrib.model.pytorch_transformer_ts",
            "kwargs": model_kwargs,
        }
    )

    train_device = str(model.device)
    if torch.cuda.is_available() and model.device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(model.device)
        device_desc = f"{gpu_label or 'cuda'} ({gpu_name})"
    else:
        device_desc = f"local ({train_device})"

    evals_result: dict[str, Any] = {}
    out_pkl.parent.mkdir(parents=True, exist_ok=True)
    ckpt_tmp = out_pkl.parent / "transformer_best_state.pt"
    model.fit(dataset, evals_result=evals_result, save_path=str(ckpt_tmp))
    if ckpt_tmp.exists():
        ckpt_tmp.unlink()

    # Move weights to CPU before pickling so local Mac CPU inference loads cleanly
    model.model = model.model.to("cpu")
    model.device = torch.device("cpu")
    with out_pkl.open("wb") as f:
        pickle.dump(model, f)

    val_hist = evals_result.get("valid", [])
    best_epoch = int(np.argmax(val_hist)) if val_hist else None
    best_val = float(np.max(val_hist)) if val_hist else None
    elapsed = round(time.time() - t0, 2)

    del model, dataset
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    return {
        "features": len(TRANSFORMER_FEATURES),
        "step_len": 20,
        "seed": TRANSFORMER_MODEL_KWARGS["seed"],
        "device": device_desc,
        "torch_device": train_device,
        "epochs_run": int(len(val_hist)),
        "best_epoch": best_epoch,
        "best_val_score": best_val,
        "elapsed_sec": elapsed,
        **audit,
    }


def probe_remote_gpu(ssh_host: str) -> tuple[bool, str]:
    try:
        proc = subprocess.run(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=5",
                ssh_host,
                "nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return True, proc.stdout.strip()
        return False, proc.stderr.strip() or f"exit={proc.returncode}"
    except Exception as exc:
        return False, str(exc)


def train_transformer_remote(
    ssh_host: str,
    remote_qlib_dir: str,
    local_qlib_data_dir: Path,
    window: dict[str, Any],
    out_pkl: Path,
    script_path: Path,
) -> dict[str, Any]:
    remote_stage = "~/.qlib/models/.retrain_staging"
    remote_script = f"{remote_qlib_dir}/outputs/retrain_remote.py"

    print(f"[Transformer][Remote:{ssh_host}] 正在 rsync 同步最新 Qlib 数据...", flush=True)
    subprocess.run(
        [
            "rsync",
            "-az",
            "--delete",
            "-e",
            "ssh -o BatchMode=yes -o ConnectTimeout=10",
            f"{str(local_qlib_data_dir).rstrip('/')}/",
            f"{ssh_host}:~/.qlib/qlib_data/cn_data_csi300/",
        ],
        check=True,
        timeout=900,
    )

    subprocess.run(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            ssh_host,
            f"mkdir -p {remote_qlib_dir}/outputs {remote_stage}",
        ],
        check=True,
        timeout=60,
    )
    subprocess.run(
        [
            "scp",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            str(script_path),
            f"{ssh_host}:{remote_script}",
        ],
        check=True,
        timeout=120,
    )

    remote_pkl = f"{remote_stage}/transformer_params.pkl"
    remote_audit = f"{remote_stage}/transformer_audit.json"
    remote_cmd = (
        f"cd {remote_qlib_dir} && "
        f"{remote_qlib_dir}/.venv/bin/python -u {remote_script} "
        f"--remote-transformer-only "
        f"--train-start {window['train_start']} "
        f"--train-end {window['train_end']} "
        f"--valid-start {window['valid_start']} "
        f"--valid-end {window['valid_end']} "
        f"--data-latest-date {window['data_latest_date']} "
        f"--output-pkl {remote_pkl} "
        f"--audit-json {remote_audit} "
        f"--ssh-host {ssh_host} "
        f"--n-jobs 8"
    )
    print(f"[Transformer][Remote:{ssh_host}] 启动远程 GPU 训练...", flush=True)
    subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", ssh_host, remote_cmd],
        check=True,
        timeout=3600,
    )

    out_pkl.parent.mkdir(parents=True, exist_ok=True)
    local_audit = out_pkl.parent / "transformer_audit.json"
    subprocess.run(
        ["scp", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", f"{ssh_host}:{remote_pkl}", str(out_pkl)],
        check=True,
        timeout=300,
    )
    subprocess.run(
        ["scp", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", f"{ssh_host}:{remote_audit}", str(local_audit)],
        check=True,
        timeout=120,
    )
    return json.loads(local_audit.read_text(encoding="utf-8"))


class _CPUUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if module == "torch.storage" and name == "_load_from_bytes":
            import torch

            return lambda b: torch.load(io.BytesIO(b), map_location="cpu", weights_only=False)
        if module == "numpy._core" or module.startswith("numpy._core."):
            try:
                return super().find_class(module, name)
            except ModuleNotFoundError:
                mapped = "numpy.core" + module[len("numpy._core") :]
                return super().find_class(mapped, name)
        if module == "numpy.core" or module.startswith("numpy.core."):
            try:
                return super().find_class(module, name)
            except ModuleNotFoundError:
                mapped = "numpy._core" + module[len("numpy.core") :]
                return super().find_class(mapped, name)
        return super().find_class(module, name)


def verify_model_artifacts(tr_pkl: Path, lgb_pkl: Path) -> None:
    assert tr_pkl.exists() and tr_pkl.stat().st_size > 1000, f"Invalid Transformer params.pkl: {tr_pkl}"
    assert lgb_pkl.exists() and lgb_pkl.stat().st_size > 1000, f"Invalid LightGBM params.pkl: {lgb_pkl}"
    with tr_pkl.open("rb") as f:
        tr = _CPUUnpickler(f).load()
    assert getattr(tr, "fitted", False), "Loaded Transformer model is not fitted!"
    with lgb_pkl.open("rb") as f:
        lgb = _CPUUnpickler(f).load()
    assert getattr(lgb, "model", None) is not None, "Loaded LightGBM model is empty!"


def archive_and_swap_models(
    models_dir: Path,
    home_models_dir: Path,
    staged_tr_pkl: Path,
    staged_lgb_pkl: Path,
    model_meta: dict[str, Any],
) -> Path | None:
    from zoneinfo import ZoneInfo

    models_dir.mkdir(parents=True, exist_ok=True)
    ts_tag = dt.datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S")
    archive_dir = models_dir / "archive" / ts_tag

    archived_any = False
    for rel in ("csi300_transformer", "csi300_lightgbm", "model_meta.json"):
        src = models_dir / rel
        if src.exists():
            archive_dir.mkdir(parents=True, exist_ok=True)
            dst = archive_dir / rel
            if src.is_dir():
                shutil.copytree(src, dst)
            else:
                shutil.copy2(src, dst)
            archived_any = True

    tr_dir = models_dir / "csi300_transformer"
    lgb_dir = models_dir / "csi300_lightgbm"
    tr_dir.mkdir(parents=True, exist_ok=True)
    lgb_dir.mkdir(parents=True, exist_ok=True)

    # Atomic replace via temp files in target directories
    tr_tmp = tr_dir / "params.pkl.new"
    lgb_tmp = lgb_dir / "params.pkl.new"
    meta_tmp = models_dir / "model_meta.json.new"

    shutil.copy2(staged_tr_pkl, tr_tmp)
    shutil.copy2(staged_lgb_pkl, lgb_tmp)
    meta_text = json.dumps(model_meta, ensure_ascii=False, indent=2)
    meta_tmp.write_text(meta_text, encoding="utf-8")

    os.replace(tr_tmp, tr_dir / "params.pkl")
    os.replace(lgb_tmp, lgb_dir / "params.pkl")
    os.replace(meta_tmp, models_dir / "model_meta.json")

    # Sync backup copies to ~/.qlib/models/ (preserve existing ref_pred*.pkl files)
    for sub, src_pkl in (("csi300_transformer", tr_dir / "params.pkl"), ("csi300_lightgbm", lgb_dir / "params.pkl")):
        h_dir = home_models_dir / sub
        h_dir.mkdir(parents=True, exist_ok=True)
        h_tmp = h_dir / "params.pkl.new"
        shutil.copy2(src_pkl, h_tmp)
        os.replace(h_tmp, h_dir / "params.pkl")

    h_meta_tmp = home_models_dir / "model_meta.json.new"
    h_meta_tmp.write_text(meta_text, encoding="utf-8")
    os.replace(h_meta_tmp, home_models_dir / "model_meta.json")

    return archive_dir if archived_any else None


def parse_args() -> argparse.Namespace:
    picker_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="一键滚动重训 Qlib 沪深300 双模型（Transformer + LightGBM）")
    parser.add_argument("--train-start", default="2015-01-01", help="扩展训练起始日（默认 2015-01-01）")
    parser.add_argument("--valid-days", type=int, default=365, help="验证集跨度自然日数（默认 365）")
    parser.add_argument("--purge-days", type=int, default=7, help="标签防泄露最小自然日隔离间隙（默认 7，强制 ≥7 日且 ≥3 交易日）")
    parser.add_argument("--local", action="store_true", help="强制使用本地 Mac 训练 Transformer（n_jobs=0），不尝试远程 GPU")
    parser.add_argument("--win-gpu", action="store_true", help="显式启用远程 win-gpu SSH 调度（默认不自动探测 win-gpu）")
    parser.add_argument("--ssh-host", default="win-gpu", help="远程 GPU SSH 主机别名（仅 --win-gpu 时使用）")
    parser.add_argument("--remote-qlib-dir", default="~/code/qlib", help="远程主机 Qlib 目录（默认 ~/code/qlib）")
    parser.add_argument("--qlib-dir", default="~/.qlib/qlib_data/cn_data_csi300", help="本地 Qlib 数据目录")
    parser.add_argument("--models-dir", default=str(picker_dir / "models"), help="模型输出与备份目录")
    parser.add_argument(
        "--refresh-picks",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="重训完成后自动运行 csi300_recommend.py --skip-fetch 刷新当日推荐（默认开启）",
    )

    # Internal remote worker flags
    parser.add_argument("--remote-transformer-only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--train-end", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--valid-start", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--valid-end", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--data-latest-date", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--output-pkl", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--audit-json", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--n-jobs", type=int, default=8, help=argparse.SUPPRESS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    qlib_dir = Path(args.qlib_dir).expanduser()

    # Remote worker mode (runs on win-gpu)
    if args.remote_transformer_only:
        assert args.train_end and args.valid_start and args.valid_end and args.data_latest_date
        assert args.output_pkl and args.audit_json
        window = {
            "data_latest_date": args.data_latest_date,
            "train_start": args.train_start,
            "train_end": args.train_end,
            "valid_start": args.valid_start,
            "valid_end": args.valid_end,
            "fit_start_time": args.train_start,
            "fit_end_time": args.train_end,
        }
        tr_audit = train_transformer_single(
            qlib_dir=qlib_dir,
            window=window,
            out_pkl=Path(args.output_pkl).expanduser(),
            n_jobs=args.n_jobs,
            gpu_label=args.ssh_host,
        )
        audit_path = Path(args.audit_json).expanduser()
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        audit_path.write_text(json.dumps(tr_audit, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[Remote Transformer] Done in {tr_audit['elapsed_sec']}s | device={tr_audit['device']}", flush=True)
        return

    t_start = time.time()
    picker_dir = Path(__file__).resolve().parent
    models_dir = Path(args.models_dir).expanduser()
    home_models_dir = Path("~/.qlib/models").expanduser()

    cal_file = qlib_dir / "calendars" / "day.txt"
    if not cal_file.exists():
        raise FileNotFoundError(f"Qlib calendar not found: {cal_file}")
    cal_dates = [line.strip() for line in cal_file.read_text(encoding="utf-8").splitlines() if line.strip()]

    window = compute_rolling_window(
        cal_dates=cal_dates,
        train_start=args.train_start,
        valid_days=args.valid_days,
        purge_days=args.purge_days,
    )
    print(
        f"[1/4] 严格防泄露滚动窗口已计算（最新交易日={window['data_latest_date']}）：\n"
        f"      train = {window['train_start']} ~ {window['train_end']} (fit_end_time={window['fit_end_time']})\n"
        f"      valid = {window['valid_start']} ~ {window['valid_end']}\n"
        f"      purge = train→valid {window['purge_gap']['train_to_valid_calendar_days']}自然日/"
        f"{window['purge_gap']['train_to_valid_trading_days']}交易日, "
        f"valid→latest {window['purge_gap']['valid_to_latest_calendar_days']}自然日/"
        f"{window['purge_gap']['valid_to_latest_trading_days']}交易日",
        flush=True,
    )

    with tempfile.TemporaryDirectory(prefix="qlib_retrain_") as tmp_dir_str:
        stage_dir = Path(tmp_dir_str)
        staged_lgb_pkl = stage_dir / "lgb_params.pkl"
        staged_tr_pkl = stage_dir / "tr_params.pkl"

        print("[2/4] 正在本地训练 LightGBM（Alpha158 全量 158 因子）...", flush=True)
        lgb_info = train_lightgbm_single(qlib_dir=qlib_dir, window=window, out_pkl=staged_lgb_pkl)
        print(
            f"[2/4] LightGBM 训练完成：best_iter={lgb_info['best_iteration']}, "
            f"train_rows={lgb_info['train_rows']}, valid_rows={lgb_info['valid_rows']}, "
            f"耗时 {lgb_info['elapsed_sec']}s",
            flush=True,
        )

        use_remote = False
        remote_gpu_name = ""
        if args.win_gpu and not args.local:
            use_remote, remote_gpu_name = probe_remote_gpu(args.ssh_host)
            if use_remote:
                print(f"[3/4] 检测到远程 GPU 可达：{args.ssh_host} ({remote_gpu_name})", flush=True)
            else:
                print(f"[3/4] 远程 GPU ({args.ssh_host}) 不可达（{remote_gpu_name}），自动降级至本地训练...", flush=True)
        else:
            print("[3/4] 未指定 --win-gpu（默认 Colab 优先策略，不自动探测 win-gpu），使用本机训练 Transformer（n_jobs=0）...", flush=True)

        if use_remote:
            tr_info = train_transformer_remote(
                ssh_host=args.ssh_host,
                remote_qlib_dir=args.remote_qlib_dir,
                local_qlib_data_dir=qlib_dir,
                window=window,
                out_pkl=staged_tr_pkl,
                script_path=Path(__file__).resolve(),
            )
            overall_device = f"{args.ssh_host} ({remote_gpu_name})"
        else:
            tr_info = train_transformer_single(
                qlib_dir=qlib_dir,
                window=window,
                out_pkl=staged_tr_pkl,
                n_jobs=0,
            )
            overall_device = tr_info["device"]

        print(
            f"[3/4] Transformer 训练完成：device={tr_info['device']}, "
            f"epochs={tr_info['epochs_run']}, best_epoch={tr_info['best_epoch']}, "
            f"耗时 {tr_info['elapsed_sec']}s",
            flush=True,
        )

        verify_model_artifacts(staged_tr_pkl, staged_lgb_pkl)

        total_elapsed = round(time.time() - t_start, 2)
        model_meta: dict[str, Any] = {
            "version": f"rolling-{window['data_latest_date']}",
            "trained_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "data_latest_date": window["data_latest_date"],
            "train_start": window["train_start"],
            "train_end": window["train_end"],
            "valid_start": window["valid_start"],
            "valid_end": window["valid_end"],
            "fit_start_time": window["fit_start_time"],
            "fit_end_time": window["fit_end_time"],
            "device": overall_device,
            "elapsed_sec": total_elapsed,
            "purge_gap": window["purge_gap"],
            "models": {
                "transformer": tr_info,
                "lightgbm": lgb_info,
            },
        }

        archive_dir = archive_and_swap_models(
            models_dir=models_dir,
            home_models_dir=home_models_dir,
            staged_tr_pkl=staged_tr_pkl,
            staged_lgb_pkl=staged_lgb_pkl,
            model_meta=model_meta,
        )
        print(
            f"[4/4] 已安全切换新权重并写入 {models_dir / 'model_meta.json'}"
            + (f"（旧权重已归档至 {archive_dir}）" if archive_dir else ""),
            flush=True,
        )

    if args.refresh_picks:
        rec_script = picker_dir / "csi300_recommend.py"
        if rec_script.exists():
            print("[刷新] 正在使用新权重重新生成当日选股推荐（--skip-fetch）...", flush=True)
            subprocess.run(
                [
                    sys.executable,
                    str(rec_script),
                    "--skip-fetch",
                    "--date",
                    window["data_latest_date"],
                    "--qlib-dir",
                    str(qlib_dir),
                    "--models-dir",
                    str(models_dir),
                ],
                check=True,
                timeout=600,
            )

    print(
        f"\n[完成] 滚动重训全部成功：version={model_meta['version']}, "
        f"train={model_meta['train_start']}~{model_meta['train_end']}, "
        f"valid={model_meta['valid_start']}~{model_meta['valid_end']}, "
        f"device={model_meta['device']}, total_elapsed={round(time.time() - t_start, 2)}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
