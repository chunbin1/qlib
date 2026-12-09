"""Deep time-series model experiments (5d Transformer, 5d GRU, 1d GRU) for STAR Market on GPU.

Runs on win-gpu (RTX 4070 Ti SUPER) with strict 8-fold expanding window and trading-day purge gaps:
  - 1d models: purge gap >= 3 trading days & >= 7 calendar days
  - 5d models: purge gap >= 7 trading days & >= 12 calendar days (label uses T+1..T+6)
  - Feature scaling (RobustZScoreNorm) strictly fit on [train_start, train_end] per fold!
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import time
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import qlib
import torch
from qlib.constant import REG_CN
from qlib.data import D
from qlib.utils import init_instance_by_config

QLIB_DATA_DIR = Path("~/.qlib/qlib_data/cn_data_full").expanduser()
OUTPUT_DIR = Path("~/.qlib/models/rolling_star_v2").expanduser()
TRAIN_START = "2019-07-29"

TRANSFORMER_FEATURES: list[str] = [
    "RESI5", "WVMA5", "RSQR5", "KLEN", "RSQR10",
    "CORR5", "CORD5", "CORR10", "ROC60", "RESI10",
    "VSTD5", "RSQR60", "CORR60", "WVMA60", "STD5",
    "RSQR20", "CORD60", "CORD10", "CORR20", "KLOW",
]


@dataclass(frozen=True)
class RollingFold:
    fold_id: int
    name: str
    train_end: str
    valid_start: str
    valid_end: str
    test_start: str
    test_end: str


FOLDS_1D: tuple[RollingFold, ...] = (
    RollingFold(1, "2023H1", "2021-12-20", "2022-01-01", "2022-12-20", "2023-01-01", "2023-06-30"),
    RollingFold(2, "2023H2", "2022-06-20", "2022-07-01", "2023-06-20", "2023-07-01", "2023-12-31"),
    RollingFold(3, "2024H1", "2022-12-20", "2023-01-01", "2023-12-20", "2024-01-01", "2024-06-30"),
    RollingFold(4, "2024H2", "2023-06-20", "2023-07-01", "2024-06-20", "2024-07-01", "2024-12-31"),
    RollingFold(5, "2025H1", "2023-12-20", "2024-01-01", "2024-12-20", "2025-01-01", "2025-06-30"),
    RollingFold(6, "2025H2", "2024-06-20", "2024-07-01", "2025-06-20", "2025-07-01", "2025-12-31"),
    RollingFold(7, "2026H1", "2024-12-20", "2025-01-01", "2025-12-20", "2026-01-01", "2026-06-30"),
    RollingFold(8, "2026H2", "2025-06-20", "2025-07-01", "2026-06-20", "2026-07-01", "2026-11-26"),
)

FOLDS_5D: tuple[RollingFold, ...] = (
    RollingFold(1, "2023H1", "2021-12-10", "2022-01-01", "2022-12-10", "2023-01-01", "2023-06-30"),
    RollingFold(2, "2023H2", "2022-06-10", "2022-07-01", "2023-06-10", "2023-07-01", "2023-12-31"),
    RollingFold(3, "2024H1", "2022-12-10", "2023-01-01", "2023-12-10", "2024-01-01", "2024-06-30"),
    RollingFold(4, "2024H2", "2023-06-10", "2023-07-01", "2024-06-10", "2024-07-01", "2024-12-31"),
    RollingFold(5, "2025H1", "2023-12-10", "2024-01-01", "2024-12-10", "2025-01-01", "2025-06-30"),
    RollingFold(6, "2025H2", "2024-06-10", "2024-07-01", "2025-06-10", "2025-07-01", "2025-12-31"),
    RollingFold(7, "2026H1", "2024-12-10", "2025-01-01", "2025-12-10", "2026-01-01", "2026-06-30"),
    RollingFold(8, "2026H2", "2025-06-10", "2025-07-01", "2026-06-10", "2026-07-01", "2026-11-26"),
)


def build_ts_dataset_cfg(fold: RollingFold, label_expr: str) -> dict[str, Any]:
    return {
        "class": "TSDatasetH",
        "module_path": "qlib.data.dataset",
        "kwargs": {
            "handler": {
                "class": "Alpha158",
                "module_path": "qlib.contrib.data.handler",
                "kwargs": {
                    "start_time": TRAIN_START,
                    "end_time": fold.test_end,
                    "fit_start_time": TRAIN_START,
                    "fit_end_time": fold.train_end,
                    "instruments": "star_market",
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
                            "kwargs": {"fields_group": "feature", "clip_outlier": True},
                        },
                        {"class": "Fillna", "kwargs": {"fields_group": "feature"}},
                    ],
                    "learn_processors": [
                        {"class": "DropnaLabel"},
                        {"class": "CSRankNorm", "kwargs": {"fields_group": "label"}},
                    ],
                    "label": [label_expr],
                },
            },
            "segments": {
                "train": [TRAIN_START, fold.train_end],
                "valid": [fold.valid_start, fold.valid_end],
                "test": [fold.test_start, fold.test_end],
            },
            "step_len": 20,
        },
    }


def train_model_suite(exp_name: str, model_type: str, horizon: int, n_jobs: int = 8) -> Path:
    folds = FOLDS_1D if horizon == 1 else FOLDS_5D
    label_expr = (
        "Ref($close, -2) / Ref($close, -1) - 1"
        if horizon == 1
        else "Ref($close, -6) / Ref($close, -1) - 1"
    )
    gpu_id = 0 if torch.cuda.is_available() else -1
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"\n[{exp_name}] Starting {model_type} (horizon={horizon}d) on {device_name}...", flush=True)

    fold_preds: list[pd.Series] = []
    fold_audits: list[dict[str, Any]] = []
    t_total = time.time()

    for idx, f in enumerate(folds, start=1):
        t0 = time.time()
        print(f"  [{exp_name}][Fold {idx}/8 {f.name}] tr~{f.train_end} va={f.valid_start}~{f.valid_end} te={f.test_start}~{f.test_end}", flush=True)
        dataset = init_instance_by_config(build_ts_dataset_cfg(f, label_expr))

        if model_type == "gru":
            model_cfg = {
                "class": "GRU",
                "module_path": "qlib.contrib.model.pytorch_gru_ts",
                "kwargs": {
                    "d_feat": len(TRANSFORMER_FEATURES),
                    "hidden_size": 64,
                    "num_layers": 2,
                    "dropout": 0.1,
                    "n_epochs": 100,
                    "lr": 1e-3,
                    "early_stop": 10,
                    "batch_size": 4096,
                    "loss": "mse",
                    "GPU": gpu_id,
                    "n_jobs": n_jobs,
                    "seed": 0,
                },
            }
        elif model_type == "transformer":
            model_cfg = {
                "class": "TransformerModel",
                "module_path": "qlib.contrib.model.pytorch_transformer_ts",
                "kwargs": {
                    "d_feat": len(TRANSFORMER_FEATURES),
                    "seed": 0,
                    "n_jobs": n_jobs,
                    "GPU": gpu_id,
                },
            }
        else:
            raise ValueError(f"Unknown model_type: {model_type}")

        model = init_instance_by_config(model_cfg)
        model.fit(dataset)
        pred = model.predict(dataset)
        if isinstance(pred, pd.DataFrame):
            pred = pred.squeeze()
        pred = pred.rename("score")
        pred.index.names = ["datetime", "instrument"]
        fold_preds.append(pred)

        elapsed = time.time() - t0
        print(f"    -> done in {elapsed:.1f}s | rows={len(pred)}", flush=True)
        fold_audits.append({"fold_id": f.fold_id, "name": f.name, "test_rows": int(len(pred)), "elapsed_sec": round(elapsed, 2)})

        del model, dataset
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    stitched = pd.concat(fold_preds).sort_index().to_frame("score")
    stitched.index.names = ["datetime", "instrument"]
    assert not stitched.index.duplicated().any(), f"Duplicate index in {exp_name}"

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_pkl = OUTPUT_DIR / f"pred_{exp_name}.pkl"
    stitched.to_pickle(out_pkl)
    (OUTPUT_DIR / f"audit_{exp_name}.json").write_text(
        json.dumps(
            {
                "exp_name": exp_name,
                "model_type": model_type,
                "horizon": horizon,
                "device": device_name,
                "total_rows": int(len(stitched)),
                "total_elapsed_sec": round(time.time() - t_total, 2),
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "folds": fold_audits,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[{exp_name}] SAVED {out_pkl} ({len(stitched)} rows, {time.time() - t_total:.1f}s)", flush=True)
    return out_pkl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["gru_5d", "gru_1d", "tr_5d"])
    parser.add_argument("--n-jobs", type=int, default=8)
    args = parser.parse_args()

    qlib.init(provider_uri=str(QLIB_DATA_DIR), region=REG_CN)
    spec = {
        "gru_5d": ("gru", 5),
        "gru_1d": ("gru", 1),
        "tr_5d": ("transformer", 5),
    }
    for m in args.models:
        mtype, horizon = spec[m]
        train_model_suite(m, mtype, horizon, n_jobs=args.n_jobs)


if __name__ == "__main__":
    main()
