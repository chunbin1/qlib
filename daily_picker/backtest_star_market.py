"""Semi-annual expanding-window rolling backtest of the A-share strategy on STAR Market (科创板).

Mirrors `daily_picker/backtest_rolling.py` (8 folds covering 2023-01-01 ~ 2026-11-26,
strict leakage-free purge gap >= 7 calendar days & >= 3 trading days) on the
survivorship-bias-free STAR Market universe (`SH688*`, 621 stocks including delisted names,
skipping the first 5 no-price-limit IPO trading days).

Key STAR-Market-specific adaptations:
- Price limit: `limit_threshold = 0.195` (±20% STAR Market rule, vs 0.095 on main board)
- Dual benchmarks:
  1) STAR Market equal-weight daily return (pure stock-selection alpha)
  2) Official STAR 50 Index (`SH000688`, market-cap weighted)
- Liquidity stress test (filtering to top-50% turnover / >= 50M RMB daily amount)
- Decile monotonicity & fold-level Rank IC diagnostics

Usage:
    # 1) Train 8-fold LightGBM (CPU, ~1-2 min)
    KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 /Users/lee/code/qlib/.venv/bin/python \
        daily_picker/backtest_star_market.py --mode train-lgb

    # 2) Train 8-fold Transformer (GPU on win-gpu, ~5-8 min)
    python daily_picker/backtest_star_market.py --mode train-transformer --n-jobs 8

    # 3) Run full strategy matrix backtest & write JSON summary
    KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 /Users/lee/code/qlib/.venv/bin/python \
        daily_picker/backtest_star_market.py --mode backtest
"""
from __future__ import annotations

import argparse
import copy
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
from qlib.backtest import backtest, executor
from qlib.constant import REG_CN
from qlib.contrib.evaluate import risk_analysis
from qlib.contrib.strategy import TopkDropoutStrategy
from qlib.data import D
from qlib.data.dataset.handler import DataHandlerLP
from qlib.utils import init_instance_by_config

REPO_ROOT = Path(__file__).resolve().parent.parent
QLIB_DATA_DIR = Path("~/.qlib/qlib_data/cn_data_full").expanduser()
DEFAULT_OUTPUT_DIR = Path("~/.qlib/models/rolling_star_2023_2026").expanduser()
DEFAULT_SUMMARY_JSON = REPO_ROOT / "outputs" / "star_market" / "star_market_rolling_summary.json"
SH000688_CSV = REPO_ROOT / "outputs" / "star_market" / "sh000688.csv"

INSTRUMENTS_NAME = "star_market"
TRAIN_START = "2019-07-29"  # STAR Market opened 2019-07-22; +5 trading days = 2019-07-29
OOS_START = "2023-01-01"
OOS_END = "2026-11-26"
MIN_PURGE_CALENDAR_DAYS = 7
MIN_PURGE_TRADING_DAYS = 3

ANNUAL_WINDOWS: list[tuple[str, str, str]] = [
    ("2023-2026", "2023-01-01", "2026-11-26"),
    ("2023", "2023-01-01", "2023-12-31"),
    ("2024", "2024-01-01", "2024-12-31"),
    ("2025", "2025-01-01", "2025-12-31"),
    ("2026", "2026-01-01", "2026-11-26"),
]


@dataclass(frozen=True)
class RollingFold:
    fold_id: int
    name: str
    train_start: str
    train_end: str
    valid_start: str
    valid_end: str
    test_start: str
    test_end: str


ROLLING_FOLDS: tuple[RollingFold, ...] = (
    RollingFold(1, "2023H1", TRAIN_START, "2021-12-20", "2022-01-01", "2022-12-20", "2023-01-01", "2023-06-30"),
    RollingFold(2, "2023H2", TRAIN_START, "2022-06-20", "2022-07-01", "2023-06-20", "2023-07-01", "2023-12-31"),
    RollingFold(3, "2024H1", TRAIN_START, "2022-12-20", "2023-01-01", "2023-12-20", "2024-01-01", "2024-06-30"),
    RollingFold(4, "2024H2", TRAIN_START, "2023-06-20", "2023-07-01", "2024-06-20", "2024-07-01", "2024-12-31"),
    RollingFold(5, "2025H1", TRAIN_START, "2023-12-20", "2024-01-01", "2024-12-20", "2025-01-01", "2025-06-30"),
    RollingFold(6, "2025H2", TRAIN_START, "2024-06-20", "2024-07-01", "2025-06-20", "2025-07-01", "2025-12-31"),
    RollingFold(7, "2026H1", TRAIN_START, "2024-12-20", "2025-01-01", "2025-12-20", "2026-01-01", "2026-06-30"),
    RollingFold(8, "2026H2", TRAIN_START, "2025-06-20", "2025-07-01", "2026-06-20", "2026-07-01", "2026-11-26"),
)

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
    "RESI5", "WVMA5", "RSQR5", "KLEN", "RSQR10",
    "CORR5", "CORD5", "CORR10", "ROC60", "RESI10",
    "VSTD5", "RSQR60", "CORR60", "WVMA60", "STD5",
    "RSQR20", "CORD60", "CORD10", "CORR20", "KLOW",
]


def get_trading_calendar() -> tuple[pd.DatetimeIndex, dict[pd.Timestamp, int]]:
    cal = pd.DatetimeIndex(D.calendar(freq="day"))
    cal_map = {ts: i for i, ts in enumerate(cal)}
    return cal, cal_map


def assert_fold_schedule_no_leakage(
    folds: tuple[RollingFold, ...],
    cal: pd.DatetimeIndex,
    cal_map: dict[pd.Timestamp, int],
) -> list[dict[str, Any]]:
    audit_rows: list[dict[str, Any]] = []
    for f in folds:
        tr_s, tr_e = pd.Timestamp(f.train_start), pd.Timestamp(f.train_end)
        va_s, va_e = pd.Timestamp(f.valid_start), pd.Timestamp(f.valid_end)
        te_s, te_e = pd.Timestamp(f.test_start), pd.Timestamp(f.test_end)
        assert tr_s < tr_e < va_s < va_e < te_s <= te_e, f"Fold {f.name}: invalid date order"
        assert (va_s - tr_e).days >= MIN_PURGE_CALENDAR_DAYS
        assert (te_s - va_e).days >= MIN_PURGE_CALENDAR_DAYS

        tr_days = cal[(cal >= tr_s) & (cal <= tr_e)]
        va_days = cal[(cal >= va_s) & (cal <= va_e)]
        te_days = cal[(cal >= te_s) & (cal <= te_e)]
        gap_tv = cal_map[va_days[0]] - cal_map[tr_days[-1]] - 1
        gap_vt = cal_map[te_days[0]] - cal_map[va_days[-1]] - 1
        assert gap_tv >= MIN_PURGE_TRADING_DAYS, f"Fold {f.name}: train->valid gap={gap_tv}"
        assert gap_vt >= MIN_PURGE_TRADING_DAYS, f"Fold {f.name}: valid->test gap={gap_vt}"

        audit_rows.append(
            {
                "fold_id": f.fold_id,
                "name": f.name,
                "train_range": [f.train_start, f.train_end],
                "valid_range": [f.valid_start, f.valid_end],
                "test_range": [f.test_start, f.test_end],
                "train_to_valid_td_gap": int(gap_tv),
                "valid_to_test_td_gap": int(gap_vt),
            }
        )
    return audit_rows


def build_lgb_dataset_config(fold: RollingFold) -> dict[str, Any]:
    return {
        "class": "DatasetH",
        "module_path": "qlib.data.dataset",
        "kwargs": {
            "handler": {
                "class": "Alpha158",
                "module_path": "qlib.contrib.data.handler",
                "kwargs": {
                    "start_time": fold.train_start,
                    "end_time": fold.test_end,
                    "fit_start_time": fold.train_start,
                    "fit_end_time": fold.train_end,
                    "instruments": INSTRUMENTS_NAME,
                },
            },
            "segments": {
                "train": [fold.train_start, fold.train_end],
                "valid": [fold.valid_start, fold.valid_end],
                "test": [fold.test_start, fold.test_end],
            },
        },
    }


def build_transformer_dataset_config(fold: RollingFold) -> dict[str, Any]:
    return {
        "class": "TSDatasetH",
        "module_path": "qlib.data.dataset",
        "kwargs": {
            "handler": {
                "class": "Alpha158",
                "module_path": "qlib.contrib.data.handler",
                "kwargs": {
                    "start_time": fold.train_start,
                    "end_time": fold.test_end,
                    "fit_start_time": fold.train_start,
                    "fit_end_time": fold.train_end,
                    "instruments": INSTRUMENTS_NAME,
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
                            "kwargs": {"fields_group": "feature"},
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
                "train": [fold.train_start, fold.train_end],
                "valid": [fold.valid_start, fold.valid_end],
                "test": [fold.test_start, fold.test_end],
            },
            "step_len": 20,
        },
    }


def train_rolling_lightgbm(output_dir: Path) -> Path:
    cal, cal_map = get_trading_calendar()
    sched_audit = assert_fold_schedule_no_leakage(ROLLING_FOLDS, cal, cal_map)
    output_dir.mkdir(parents=True, exist_ok=True)

    fold_preds: list[pd.Series] = []
    fold_audits: list[dict[str, Any]] = []
    t_total = time.time()

    for idx, (fold, sched) in enumerate(zip(ROLLING_FOLDS, sched_audit), start=1):
        t0 = time.time()
        print(
            f"[STAR LightGBM][Fold {idx}/{len(ROLLING_FOLDS)} {fold.name}] "
            f"train={fold.train_start}~{fold.train_end}, valid={fold.valid_start}~{fold.valid_end}, "
            f"test={fold.test_start}~{fold.test_end}",
            flush=True,
        )
        dataset = init_instance_by_config(build_lgb_dataset_config(fold))
        model = init_instance_by_config(
            {
                "class": "LGBModel",
                "module_path": "qlib.contrib.model.gbdt",
                "kwargs": copy.deepcopy(LGB_MODEL_KWARGS),
            }
        )
        model.fit(dataset)
        pred = model.predict(dataset)
        if isinstance(pred, pd.DataFrame):
            pred = pred.squeeze()
        pred = pred.rename("score")
        pred.index.names = ["datetime", "instrument"]
        fold_preds.append(pred)

        elapsed = time.time() - t0
        best_iter = getattr(model.model, "best_iteration", None)
        print(f"  -> done in {elapsed:.1f}s | rows={len(pred)} | best_iter={best_iter}", flush=True)
        fold_audits.append(
            {
                **sched,
                "test_rows": int(len(pred)),
                "best_iteration": int(best_iter) if best_iter is not None else None,
                "elapsed_sec": round(elapsed, 2),
            }
        )
        del model, dataset
        gc.collect()

    stitched = pd.concat(fold_preds).sort_index().to_frame("score")
    stitched.index.names = ["datetime", "instrument"]
    assert not stitched.index.duplicated().any(), "Duplicate index in stitched LightGBM predictions!"

    out_pkl = output_dir / "pred_lightgbm.pkl"
    stitched.to_pickle(out_pkl)
    (output_dir / "audit_lightgbm.json").write_text(
        json.dumps(
            {
                "model": "LightGBM",
                "universe": INSTRUMENTS_NAME,
                "total_rows": int(len(stitched)),
                "unique_dates": int(stitched.index.get_level_values(0).nunique()),
                "total_elapsed_sec": round(time.time() - t_total, 2),
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "folds": fold_audits,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[STAR LightGBM] Saved {out_pkl} (rows={len(stitched)}, elapsed={time.time() - t_total:.1f}s)", flush=True)
    return out_pkl


def train_rolling_transformer(output_dir: Path, n_jobs: int = 8) -> Path:
    import torch

    cal, cal_map = get_trading_calendar()
    sched_audit = assert_fold_schedule_no_leakage(ROLLING_FOLDS, cal, cal_map)
    output_dir.mkdir(parents=True, exist_ok=True)

    gpu_id = 0 if torch.cuda.is_available() else -1
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu/mps"
    print(f"[STAR Transformer] Device: {device_name} (GPU={gpu_id}, n_jobs={n_jobs})", flush=True)

    fold_preds: list[pd.Series] = []
    fold_audits: list[dict[str, Any]] = []
    t_total = time.time()

    for idx, (fold, sched) in enumerate(zip(ROLLING_FOLDS, sched_audit), start=1):
        t0 = time.time()
        print(
            f"[STAR Transformer][Fold {idx}/{len(ROLLING_FOLDS)} {fold.name}] "
            f"train={fold.train_start}~{fold.train_end}, valid={fold.valid_start}~{fold.valid_end}, "
            f"test={fold.test_start}~{fold.test_end}",
            flush=True,
        )
        dataset = init_instance_by_config(build_transformer_dataset_config(fold))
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
        pred = model.predict(dataset)
        if isinstance(pred, pd.DataFrame):
            pred = pred.squeeze()
        pred = pred.rename("score")
        pred.index.names = ["datetime", "instrument"]
        fold_preds.append(pred)

        elapsed = time.time() - t0
        print(f"  -> done in {elapsed:.1f}s | rows={len(pred)}", flush=True)
        fold_audits.append(
            {
                **sched,
                "test_rows": int(len(pred)),
                "elapsed_sec": round(elapsed, 2),
            }
        )
        del model, dataset
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    stitched = pd.concat(fold_preds).sort_index().to_frame("score")
    stitched.index.names = ["datetime", "instrument"]
    assert not stitched.index.duplicated().any(), "Duplicate index in stitched Transformer predictions!"

    out_pkl = output_dir / "pred_transformer.pkl"
    stitched.to_pickle(out_pkl)
    (output_dir / "audit_transformer.json").write_text(
        json.dumps(
            {
                "model": "Transformer",
                "universe": INSTRUMENTS_NAME,
                "device": device_name,
                "total_rows": int(len(stitched)),
                "unique_dates": int(stitched.index.get_level_values(0).nunique()),
                "total_elapsed_sec": round(time.time() - t_total, 2),
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "folds": fold_audits,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[STAR Transformer] Saved {out_pkl} (rows={len(stitched)}, elapsed={time.time() - t_total:.1f}s)", flush=True)
    return out_pkl


def cs_zscore(s: pd.Series) -> pd.Series:
    def _z(x: pd.Series) -> pd.Series:
        std = x.std()
        if pd.isna(std) or std == 0:
            return x * 0.0
        return ((x - x.mean()) / std).clip(-3.0, 3.0)

    return s.groupby(level=0, group_keys=False).apply(_z)


def cs_rank_pct(s: pd.Series) -> pd.Series:
    return s.groupby(level=0, group_keys=False).rank(pct=True)


def calc_rank_ic(signal: pd.Series, label: pd.Series) -> tuple[float, float]:
    df = pd.concat([signal.rename("s"), label.rename("y")], axis=1).dropna()
    if df.empty:
        return float("nan"), float("nan")
    ics = df.groupby(level=0).apply(lambda g: g["s"].corr(g["y"], method="spearman")).dropna()
    mean_ic = float(ics.mean())
    icir = float(mean_ic / ics.std()) if ics.std() > 0 else float("nan")
    return mean_ic, icir


def calc_decile_returns(signal: pd.Series, label: pd.Series, n_bins: int = 10) -> list[dict[str, Any]]:
    df = pd.concat([signal.rename("s"), label.rename("y")], axis=1).dropna()
    if df.empty:
        return []

    def _assign(g: pd.DataFrame) -> pd.Series:
        r = g["s"].rank(method="first")
        return pd.qcut(r, n_bins, labels=False)

    df["bin"] = df.groupby(level=0, group_keys=False).apply(_assign)
    daily_bin = df.groupby([df.index.get_level_values(0), "bin"])["y"].mean().unstack("bin")
    rows = []
    for b in range(n_bins):
        col = daily_bin[b].dropna()
        ann_ret = float(col.mean() * 252)
        tot_ret = float((1.0 + col).prod() - 1.0)
        rows.append({"decile": b + 1, "ann_ret": ann_ret, "tot_ret": tot_ret})
    return rows


def load_star50_returns() -> pd.Series:
    df = pd.read_csv(SH000688_CSV)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").set_index("date")
    ret = df["close"].pct_change().dropna()
    ret.name = "star50_ret"
    return ret


def compute_star_ew_returns(start_time: str, end_time: str) -> pd.Series:
    chg_df = D.features(
        D.instruments(INSTRUMENTS_NAME),
        ["$change"],
        start_time=start_time,
        end_time=end_time,
    )
    chg_s = chg_df.swaplevel().sort_index().squeeze()
    ew = chg_s.groupby(level=0).mean().fillna(0.0)
    ew.name = "star_ew_ret"
    return ew


def compute_metrics_dual_bench(
    report_slice: pd.DataFrame,
    signal_slice: pd.Series,
    label_slice: pd.Series,
    star_ew_ret: pd.Series,
    star50_ret: pd.Series,
) -> dict[str, Any]:
    net_ret = (report_slice["return"] - report_slice["cost"]).fillna(0.0)
    ew_b = star_ew_ret.reindex(net_ret.index).fillna(0.0)
    s50_b = star50_ret.reindex(net_ret.index).fillna(0.0)

    strat_nav = (1.0 + net_ret).cumprod()
    ew_nav = (1.0 + ew_b).cumprod()
    s50_nav = (1.0 + s50_b).cumprod()

    mdd = float((strat_nav / strat_nav.cummax() - 1.0).min())
    ann_ret = float(risk_analysis(net_ret, freq="day").loc["annualized_return", "risk"])
    sharpe = float(risk_analysis(net_ret, freq="day").loc["information_ratio", "risk"])

    ra_ew = risk_analysis(net_ret - ew_b, freq="day")
    ra_s50 = risk_analysis(net_ret - s50_b, freq="day")
    rank_ic, rank_icir = calc_rank_ic(signal_slice, label_slice)

    return {
        "trading_days": int(len(report_slice)),
        "tot_ret": float(strat_nav.iloc[-1] - 1.0),
        "ann_ret": ann_ret,
        "sharpe": sharpe,
        "mdd": mdd,
        "turnover": float(report_slice["turnover"].mean()),
        "rank_ic": rank_ic,
        "rank_icir": rank_icir,
        # Benchmark 1: STAR Market Equal-Weight
        "ew_bench_ret": float(ew_nav.iloc[-1] - 1.0),
        "ann_excess_ew": float(ra_ew.loc["annualized_return", "risk"]),
        "ir_ew": float(ra_ew.loc["information_ratio", "risk"]),
        "ex_mdd_ew": float(ra_ew.loc["max_drawdown", "risk"]),
        # Benchmark 2: STAR 50 Index (SH000688)
        "star50_bench_ret": float(s50_nav.iloc[-1] - 1.0),
        "ann_excess_star50": float(ra_s50.loc["annualized_return", "risk"]),
        "ir_star50": float(ra_s50.loc["information_ratio", "risk"]),
        "ex_mdd_star50": float(ra_s50.loc["max_drawdown", "risk"]),
    }


def run_single_strategy_bt(
    signal: pd.Series,
    label: pd.Series,
    star_ew_ret: pd.Series,
    star50_ret: pd.Series,
    topk: int,
    n_drop: int,
    hold_thresh: int = 1,
    limit_threshold: float = 0.195,
) -> dict[str, dict[str, Any]]:
    strategy = TopkDropoutStrategy(
        signal=signal,
        topk=topk,
        n_drop=n_drop,
        hold_thresh=hold_thresh,
    )
    exec_obj = executor.SimulatorExecutor(time_per_step="day", generate_portfolio_metrics=True)
    portfolio_metric_dict, _ = backtest(
        start_time=OOS_START,
        end_time=OOS_END,
        strategy=strategy,
        executor=exec_obj,
        benchmark="SH000300",  # Placeholder for Qlib simulator; dual STAR benchmarks computed externally
        account=100_000_000,
        exchange_kwargs={
            "limit_threshold": limit_threshold,
            "deal_price": "close",
            "open_cost": 0.00011,
            "close_cost": 0.00061,
            "min_cost": 0,
        },
    )
    report, _ = portfolio_metric_dict["1day"]
    sig_sorted = signal.sort_index()
    lbl_sorted = label.sort_index()

    results: dict[str, dict[str, Any]] = {}
    for win_name, s_dt, e_dt in ANNUAL_WINDOWS:
        results[win_name] = compute_metrics_dual_bench(
            report.loc[s_dt:e_dt],
            sig_sorted.loc[s_dt:e_dt],
            lbl_sorted.loc[s_dt:e_dt],
            star_ew_ret,
            star50_ret,
        )
    return results


def run_backtest_suite(output_dir: Path, summary_json: Path) -> dict[str, Any]:
    tr_path = output_dir / "pred_transformer.pkl"
    lgb_path = output_dir / "pred_lightgbm.pkl"
    assert tr_path.exists(), f"Missing {tr_path}"
    assert lgb_path.exists(), f"Missing {lgb_path}"

    tr_s = pd.read_pickle(tr_path).squeeze().sort_index()
    lgb_s = pd.read_pickle(lgb_path).squeeze().sort_index()
    tr_s.index.names = ["datetime", "instrument"]
    lgb_s.index.names = ["datetime", "instrument"]

    common_idx = tr_s.index.intersection(lgb_s.index)
    tr_s = tr_s.loc[common_idx]
    lgb_s = lgb_s.loc[common_idx]
    print(f"[STAR Backtest] Aligned predictions: {len(common_idx)} rows, {tr_s.index.get_level_values(0).nunique()} dates", flush=True)

    # Compute 1d forward label matching model training target
    lbl_df = D.features(
        D.instruments(INSTRUMENTS_NAME),
        ["Ref($close, -2)/Ref($close, -1) - 1"],
        start_time=OOS_START,
        end_time="2026-11-30",
    )
    lbl_s = lbl_df.swaplevel().sort_index().squeeze()
    lbl_s.index.names = ["datetime", "instrument"]
    lbl_s = lbl_s.loc[OOS_START:OOS_END].dropna()

    # Compute daily amount (close * volume) or $amount for liquidity filter
    amt_df = D.features(
        D.instruments(INSTRUMENTS_NAME),
        ["$amount"],
        start_time=OOS_START,
        end_time=OOS_END,
    )
    amt_s = amt_df.swaplevel().sort_index().squeeze()
    amt_s.index.names = ["datetime", "instrument"]
    amt_rank = amt_s.groupby(level=0).rank(pct=True)
    liq_top50_idx = amt_rank[amt_rank >= 0.5].index.intersection(common_idx)

    star_ew_ret = compute_star_ew_returns(OOS_START, OOS_END)
    star50_ret = load_star50_returns()

    tr_z, lgb_z = cs_zscore(tr_s), cs_zscore(lgb_s)
    tr_r, lgb_r = cs_rank_pct(tr_s), cs_rank_pct(lgb_s)
    z70 = 0.7 * tr_z + 0.3 * lgb_z
    r50 = 0.5 * tr_r + 0.5 * lgb_r
    z50 = 0.5 * tr_z + 0.5 * lgb_z

    configs: list[tuple[str, str, pd.Series, int, int, int, float]] = [
        ("transformer_top50", "Transformer 单模型 (Top50, Drop5)", tr_s, 50, 5, 1, 0.195),
        ("lightgbm_top50", "LightGBM 单模型 (Top50, Drop5)", lgb_s, 50, 5, 1, 0.195),
        ("zscore70_top50", "双模型 ZScore 70/30 (Top50, Drop5)", z70, 50, 5, 1, 0.195),
        ("rank50_top50", "双模型 Rank 50/50 (Top50, Drop5)", r50, 50, 5, 1, 0.195),
        ("zscore50_top50", "双模型 ZScore 50/50 (Top50, Drop5)", z50, 50, 5, 1, 0.195),
        ("zscore70_top20_hold5", "双模型 ZScore 70/30 (Top20·持5天, 现行主推)", z70, 20, 2, 5, 0.195),
        ("zscore70_top20", "双模型 ZScore 70/30 (Top20, Drop2, 日频)", z70, 20, 2, 1, 0.195),
        ("rank50_top20", "双模型 Rank 50/50 (Top20, Drop2, 日频)", r50, 20, 2, 1, 0.195),
        ("rank50_top20_hold5", "双模型 Rank 50/50 (Top20·持5天)", r50, 20, 2, 5, 0.195),
        ("zscore70_top10_hold5", "双模型 ZScore 70/30 (Top10·持5天)", z70, 10, 1, 5, 0.195),
        ("rank50_top10", "双模型 Rank 50/50 (Top10, Drop1, 日频)", r50, 10, 1, 1, 0.195),
        # Liquidity stress test: top 50% liquid STAR stocks only
        ("zscore70_top20_hold5_liq50", "双模型 ZScore 70/30 (Top20·持5天·仅成交额前50%)", z70.loc[liq_top50_idx], 20, 2, 5, 0.195),
        ("zscore70_top50_liq50", "双模型 ZScore 70/30 (Top50·仅成交额前50%)", z70.loc[liq_top50_idx], 50, 5, 1, 0.195),
        # Price-limit sensitivity test (misusing main-board 10% limit)
        ("zscore70_top50_limit10", "[对照] 误用主板10%涨跌停 ZScore 70/30 (Top50)", z70, 50, 5, 1, 0.095),
    ]

    strategies_out: dict[str, Any] = {}
    for key, name, sig, topk, n_drop, hold_thresh, lim in configs:
        print(f"[STAR Backtest] Running {name}...", flush=True)
        res = run_single_strategy_bt(
            sig, lbl_s, star_ew_ret, star50_ret,
            topk=topk, n_drop=n_drop, hold_thresh=hold_thresh, limit_threshold=lim,
        )
        strategies_out[key] = {
            "name": name,
            "topk": topk,
            "n_drop": n_drop,
            "hold_thresh": hold_thresh,
            "limit_threshold": lim,
            "metrics": res,
        }

    # Fold-level Rank IC breakdown
    fold_ic = []
    for f in ROLLING_FOLDS:
        l_slice = lbl_s.loc[f.test_start : f.test_end]
        tr_ic, _ = calc_rank_ic(tr_s.loc[f.test_start : f.test_end], l_slice)
        lgb_ic, _ = calc_rank_ic(lgb_s.loc[f.test_start : f.test_end], l_slice)
        z70_ic, _ = calc_rank_ic(z70.loc[f.test_start : f.test_end], l_slice)
        r50_ic, _ = calc_rank_ic(r50.loc[f.test_start : f.test_end], l_slice)
        fold_ic.append(
            {
                "fold_id": f.fold_id,
                "name": f.name,
                "test_range": [f.test_start, f.test_end],
                "transformer_rank_ic": tr_ic,
                "lightgbm_rank_ic": lgb_ic,
                "zscore70_rank_ic": z70_ic,
                "rank50_rank_ic": r50_ic,
            }
        )

    # Decile monotonicity
    deciles = {
        "transformer": calc_decile_returns(tr_s, lbl_s),
        "lightgbm": calc_decile_returns(lgb_s, lbl_s),
        "zscore70": calc_decile_returns(z70, lbl_s),
        "rank50": calc_decile_returns(r50, lbl_s),
    }

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "universe": INSTRUMENTS_NAME,
        "oos_range": [OOS_START, OOS_END],
        "strategies": strategies_out,
        "fold_rank_ic": fold_ic,
        "deciles": deciles,
    }
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[STAR Backtest] Saved summary JSON to {summary_json}", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="STAR Market 8-fold rolling backtest")
    parser.add_argument("--mode", required=True, choices=["train-lgb", "train-transformer", "backtest"])
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--summary-json", type=Path, default=DEFAULT_SUMMARY_JSON)
    parser.add_argument("--n-jobs", type=int, default=8)
    args = parser.parse_args()

    qlib.init(provider_uri=str(QLIB_DATA_DIR), region=REG_CN)

    if args.mode == "train-lgb":
        train_rolling_lightgbm(args.output_dir)
    elif args.mode == "train-transformer":
        train_rolling_transformer(args.output_dir, n_jobs=args.n_jobs)
    elif args.mode == "backtest":
        run_backtest_suite(args.output_dir, args.summary_json)


if __name__ == "__main__":
    main()
