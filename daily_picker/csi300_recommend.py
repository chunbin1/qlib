#!/usr/bin/env python3
"""Daily CSI300 data updater & Qlib stock recommendation script.

Workflow:
1. Refresh current CSI300 constituent list & Chinese names via cn_data_hub (csindex primary,
   local fallback).
2. Incrementally update historical daily bars (post-adjusted OHLC + raw VWAP) via cn_data_hub
   (Hithink primary + Tencent newfqkline fallback), overwriting any previously patched dates
   once final bars arrive.
3. If target date (default: today) is a trading day whose final bars are not yet published
   (e.g. 15:00-15:35 right after market close), optionally patch today's bars from post-close
   snapshots with exact post-adjustment continuity and raw VWAP.
4. Rebuild Qlib bin data & extend active constituents' end_date in instruments/csi300.txt
   without altering historical dynamic intervals.
5. Run inference with the trained Transformer (20-factor 20-day sequence) and LightGBM
   (Alpha158) models, print actionable recommendations (Top-K, dual-model consensus,
   limit-up/liquidity flags, optional rebalance diff against current holdings), and save
   Markdown + CSV reports to outputs/daily_picks/.
"""
from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import os
import sys
import threading
import warnings
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore", category=FutureWarning)

import importlib.machinery

CN_TZ = ZoneInfo("Asia/Shanghai")
REPO_ROOT = Path(__file__).resolve().parents[1]
if "qlib" not in sys.modules and not any(
    (REPO_ROOT / "qlib" / "data" / "_libs" / f"rolling{ext}").is_file()
    for ext in importlib.machinery.EXTENSION_SUFFIXES
):
    _wt_resolved = str(REPO_ROOT.resolve())
    _saved_sys_path = list(sys.path)
    try:
        sys.path[:] = [
            p for p in sys.path if p not in ("", ".") and str(Path(p).resolve()) != _wt_resolved
        ]
        import qlib as _preloaded_qlib  # noqa: F401
        import qlib.data._libs.rolling as _preloaded_rolling  # noqa: F401
    except ImportError:
        pass
    finally:
        sys.path[:] = _saved_sys_path
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

import numpy as np
import pandas as pd
import torch

from cn_data_hub import codes as hub_codes
from cn_data_hub import io as hub_io
from cn_data_hub.chain import ProviderChain
from cn_data_hub.pipelines.csi300_csv import (
    update_csi300_store,
)

TRANSFORMER_20_COLS = [
    "RESI5", "WVMA5", "RSQR5", "KLEN", "RSQR10", "CORR5", "CORD5", "CORR10",
    "ROC60", "RESI10", "VSTD5", "RSQR60", "CORR60", "WVMA60", "STD5",
    "RSQR20", "CORD60", "CORD10", "CORR20", "KLOW",
]


def qlib_to_tx_code(qcode: str) -> str:
    return hub_codes.to_tencent(qcode)


def fetch_tencent_quotes(
    qcodes: list[str],
    batch_size: int = 60,
    *,
    chain: ProviderChain | None = None,
) -> dict[str, dict]:
    """Fetch latest daily snapshots via cn_data_hub and return legacy quote dicts."""
    hub_chain = chain if chain is not None else ProviderChain.default()
    snaps = hub_chain.snapshots(qcodes)
    return {code: snap.to_legacy_quote() for code, snap in snaps.items()}


def update_csi300_data(
    target_date: str,
    csv_dir: Path,
    qlib_dir: Path,
    repo_root: Path,
    start_history: str = "2015-01-01",
    allow_tencent_patch: bool = True,
    *,
    chain: ProviderChain | None = None,
    run_dump: bool = True,
) -> dict:
    """Incrementally update CSI300 CSVs via cn_data_hub (+ snapshot patch if needed) and dump Qlib bin."""
    return update_csi300_store(
        target_date=target_date,
        csv_dir=csv_dir,
        qlib_dir=qlib_dir,
        repo_root=repo_root,
        chain=chain,
        start_history=start_history,
        allow_snapshot_patch=allow_tencent_patch,
        run_dump=run_dump,
    )


class CPUUnpickler(hub_io.NumpyCompatUnpickler):
    def find_class(self, module: str, name: str):
        if module == "torch.storage" and name == "_load_from_bytes":
            return lambda b: torch.load(io.BytesIO(b), map_location="cpu", weights_only=False)
        return super().find_class(module, name)


def load_model_meta(models_dir: Path) -> dict:
    """Load model_meta.json (if present) for exact RobustZScoreNorm fit bounds and report metadata."""
    fallback = {
        "version": "static-2021",
        "trained_at": None,
        "data_latest_date": None,
        "train_start": "2015-01-01",
        "train_end": "2021-12-31",
        "valid_start": "2022-01-01",
        "valid_end": "2022-12-31",
        "fit_start_time": "2015-01-01",
        "fit_end_time": "2021-12-31",
        "device": "local",
        "is_fallback": True,
    }
    candidates = [
        models_dir / "model_meta.json",
        Path("~/.qlib/models/model_meta.json").expanduser(),
    ]
    for p in candidates:
        if p.exists():
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                merged = {**fallback, **raw, "is_fallback": False}
                merged["fit_start_time"] = str(merged.get("fit_start_time") or merged["train_start"])
                merged["fit_end_time"] = str(merged.get("fit_end_time") or merged["train_end"])
                return merged
            except Exception as exc:
                print(f"[警告] 读取 {p} 失败，回退默认静态拟合窗口：{exc}", file=sys.stderr)
    return fallback


def resolve_model_path(models_dir: Path, subdir: str) -> Path:
    candidates = [
        models_dir / subdir / "params.pkl",
        Path("~/.qlib/models").expanduser() / subdir / "params.pkl",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"Model params.pkl not found in {[str(c) for c in candidates]}")


def load_transformer_model(path: Path):
    with path.open("rb") as f:
        model = CPUUnpickler(f).load()
    model.device = torch.device("cpu")
    model.model = model.model.to("cpu")
    model.n_jobs = 0
    return model


def load_lightgbm_model(path: Path):
    with path.open("rb") as f:
        return hub_io.NumpyCompatUnpickler(f).load()


def align_csv_raw_price_and_vwap(df: pd.DataFrame, *, is_index: bool = False) -> tuple[float, float, float]:
    """Detect whether CSV ``vwap`` flipped from raw to post-adjusted scale and return ``(raw_close, raw_vwap, implied_factor)``.

    In ``cn_data_csi300``, OHLC are backward/post-adjusted while ``vwap`` was historically raw
    unadjusted (and ``factor`` may be ``1.0`` or the true adjustment factor). On/after
    ``2026-12-08``, some rows had ``vwap`` written on the post-adjusted scale (inside
    ``[low * 0.90, high * 1.10]``). This helper inspects ``$vwap / $close`` vs ``$factor`` and
    strictly causal prior rows to recover real unadjusted ``(raw_close, raw_vwap)``.
    """
    last = df.iloc[-1]
    close_hfq = float(last["close"])
    low_hfq = float(last["low"]) if "low" in df.columns and pd.notna(last["low"]) else close_hfq
    high_hfq = float(last["high"]) if "high" in df.columns and pd.notna(last["high"]) else close_hfq
    vwap = float(last["vwap"]) if "vwap" in df.columns and pd.notna(last["vwap"]) else float("nan")
    factor = float(last["factor"]) if "factor" in df.columns and pd.notna(last["factor"]) else 1.0

    if is_index or not (np.isfinite(close_hfq) and close_hfq > 0):
        return close_hfq, (vwap if np.isfinite(vwap) and vwap > 0 else close_hfq), 1.0

    has_vwap = np.isfinite(vwap) and vwap > 0
    in_hfq_band = bool(
        has_vwap
        and np.isfinite(low_hfq)
        and np.isfinite(high_hfq)
        and (low_hfq * 0.90 <= vwap <= high_hfq * 1.10)
    )

    # Case 1: Explicit non-unit factor column available (adj_close / raw_close)
    if np.isfinite(factor) and factor > 0 and abs(factor - 1.0) > 1e-4:
        raw_close = close_hfq / factor
        if has_vwap:
            if in_hfq_band and abs(vwap / close_hfq - 1.0) <= 0.15:
                raw_vwap = vwap / factor
            else:
                raw_vwap = vwap
        else:
            raw_vwap = raw_close
        return raw_close, raw_vwap, factor

    # Case 2: factor == 1.0 (cn_data_csi300 convention) -> infer causal scale from prior rows
    if not has_vwap:
        return close_hfq, close_hfq, 1.0

    if not in_hfq_band:
        # vwap is clearly unadjusted raw price while close is hfq
        implied_factor = close_hfq / vwap
        return vwap, vwap, implied_factor

    # vwap lies inside [0.90*low_hfq, 1.10*high_hfq]: check if prior rows were raw unadjusted
    if len(df) >= 2 and {"low", "high", "close", "vwap"}.issubset(df.columns):
        hist = df.iloc[:-1]
        h_c = pd.to_numeric(hist["close"], errors="coerce")
        h_l = pd.to_numeric(hist["low"], errors="coerce")
        h_h = pd.to_numeric(hist["high"], errors="coerce")
        h_v = pd.to_numeric(hist["vwap"], errors="coerce")
        valid_h = (h_c > 0) & (h_l > 0) & (h_h > 0) & (h_v > 0)
        raw_hist_mask = valid_h & ((h_v < h_l * 0.90) | (h_v > h_h * 1.10))
        if bool(raw_hist_mask.any()):
            ratios = (h_c[raw_hist_mask] / h_v[raw_hist_mask]).tail(20)
            implied_factor = float(ratios.median())
            if np.isfinite(implied_factor) and (implied_factor > 1.15 or implied_factor < 0.85):
                return close_hfq / implied_factor, vwap / implied_factor, implied_factor

    return vwap, vwap, 1.0


def align_vwap0_dataframe(
    df: pd.DataFrame,
    *,
    factor_series: pd.Series | None = None,
    window: int = 20,
) -> pd.DataFrame:
    """Strictly causal per-instrument alignment of Alpha158 ``VWAP0`` (``$vwap / $close``).

    Eliminates single-day or multi-day scale jumps caused when ``$vwap`` switches between raw
    and post-adjusted scales (e.g. ``2026-12-08``) while preserving intraday ``vwap / close``
    variation and zero future look-ahead.
    """
    if df is None or df.empty:
        return df

    target_col: Any = None
    if isinstance(df.columns, pd.MultiIndex):
        for col in df.columns:
            if col[-1] == "VWAP0":
                target_col = col
                break
    elif "VWAP0" in df.columns:
        target_col = "VWAP0"

    if target_col is None:
        return df

    out = df.copy()
    vwap0 = pd.to_numeric(out[target_col], errors="coerce").astype(np.float64)
    fac_aligned: pd.Series | None = None
    if factor_series is not None and not factor_series.empty:
        fac_aligned = pd.to_numeric(factor_series.reindex(out.index), errors="coerce").astype(np.float64)

    if isinstance(out.index, pd.MultiIndex) and out.index.nlevels >= 2:
        inst_level = "instrument" if "instrument" in out.index.names else 1
        groups = vwap0.groupby(level=inst_level, sort=False).indices
    else:
        groups = {"__single__": np.arange(len(out), dtype=np.int64)}

    vals = vwap0.to_numpy(copy=True)
    fac_vals = fac_aligned.to_numpy(copy=False) if fac_aligned is not None else None

    for _inst, pos_idx in groups.items():
        pos_arr = np.asarray(pos_idx, dtype=np.int64)
        hist_buf: list[float] = []
        case_b_jump_anchor: float | None = None
        for p in pos_arr:
            v = float(vals[p])
            if not (np.isfinite(v) and v > 0.0):
                continue
            f_val = float(fac_vals[p]) if (fac_vals is not None and np.isfinite(fac_vals[p]) and fac_vals[p] > 0.0) else 1.0
            if len(hist_buf) >= 3:
                prev_med = float(np.median(hist_buf[-window:]))
                rel_diff = abs(v / prev_med - 1.0) if prev_med > 0 else 0.0
                # Case A: Historical VWAP0 was raw/hfq (far from 1.0), today flipped to hfq/hfq (~1.0)
                if (prev_med < 0.80 or prev_med > 1.25) and (0.85 <= v <= 1.15) and rel_diff > 0.25:
                    if abs(f_val - 1.0) > 1e-4 and abs((v / f_val) / prev_med - 1.0) <= 0.25:
                        v = v / f_val
                    else:
                        v = v * prev_med
                    vals[p] = v
                    case_b_jump_anchor = None
                # Case B: Historical VWAP0 was hfq/hfq (~1.0), today flipped to raw/hfq (far from 1.0)
                elif (0.85 <= prev_med <= 1.15) and (v < 0.75 or v > 1.30) and rel_diff > 0.25:
                    if abs(f_val - 1.0) > 1e-4 and (0.85 <= v * f_val <= 1.15):
                        v = v * f_val
                        vals[p] = v
                    else:
                        # Factor missing/1.0 (e.g. csi300_csv rows): anchor the scale jump causally
                        # so sliding median never flips back in reverse after 11 trading days!
                        if case_b_jump_anchor is None or abs(v / case_b_jump_anchor - 1.0) > 0.35:
                            case_b_jump_anchor = v
                        v = (v / case_b_jump_anchor) * prev_med
                        vals[p] = v
                else:
                    case_b_jump_anchor = None
            hist_buf.append(v)

    out[target_col] = vals.astype(out[target_col].dtype if pd.api.types.is_float_dtype(out[target_col].dtype) else np.float32)
    return out


def _make_vwap_scale_align_processor(factor_series: pd.Series | None = None):
    from qlib.data.dataset.processor import Processor

    class VwapScaleAlignProcessor(Processor):
        def __init__(self, fac: pd.Series | None = None, window: int = 20):
            self._factor_series = fac
            self._window = window

        def __call__(self, df: pd.DataFrame) -> pd.DataFrame:
            return align_vwap0_dataframe(df, factor_series=self._factor_series, window=self._window)

    return VwapScaleAlignProcessor(fac=factor_series)


def run_models_range(
    qlib_dir: Path,
    start_date: str,
    end_date: str,
    models_root: Path,
    model_mode: str,
    model_meta: dict | None = None,
) -> dict[str, pd.Series]:
    import qlib
    from qlib.constant import REG_CN
    from qlib.utils import init_instance_by_config

    meta = model_meta if model_meta is not None else load_model_meta(models_root)
    fit_start_time = str(meta.get("fit_start_time") or "2015-01-01")
    fit_end_time = str(meta.get("fit_end_time") or "2021-12-31")
    handler_end_time = max(end_date, fit_end_time)

    qlib.init(provider_uri=str(qlib_dir), region=REG_CN, kernels=1)
    preds: dict[str, pd.Series] = {}

    if model_mode in ("both", "transformer"):
        tr_path = resolve_model_path(models_root, "csi300_transformer")
        print(
            f"      Transformer 权重={tr_path} | 版本={meta.get('version')} | "
            f"RobustZScoreNorm 拟合区间={fit_start_time}~{fit_end_time}",
            file=sys.stderr,
        )
        tr_model = load_transformer_model(tr_path)
        tr_ds = init_instance_by_config(
            {
                "class": "TSDatasetH",
                "module_path": "qlib.data.dataset",
                "kwargs": {
                    "handler": {
                        "class": "Alpha158",
                        "module_path": "qlib.contrib.data.handler",
                        "kwargs": {
                            "start_time": fit_start_time,
                            "end_time": handler_end_time,
                            "fit_start_time": fit_start_time,
                            "fit_end_time": fit_end_time,
                            "instruments": "csi300",
                            "infer_processors": [
                                {
                                    "class": "FilterCol",
                                    "kwargs": {
                                        "fields_group": "feature",
                                        "col_list": TRANSFORMER_20_COLS,
                                    },
                                },
                                {
                                    "class": "RobustZScoreNorm",
                                    "kwargs": {"fields_group": "feature", "clip_outlier": True},
                                },
                                {
                                    "class": "Fillna",
                                    "kwargs": {"fields_group": "feature"},
                                },
                            ],
                            "learn_processors": [],
                            "label": ["Ref($close, -2) / Ref($close, -1) - 1"],
                        },
                    },
                    "segments": {"test": (start_date, end_date)},
                    "step_len": 20,
                },
            }
        )
        preds["transformer"] = tr_model.predict(tr_ds)

    if model_mode in ("both", "lightgbm"):
        from qlib.data import D

        lgb_path = resolve_model_path(models_root, "csi300_lightgbm")
        lgb_model = load_lightgbm_model(lgb_path)
        lookback_start = (dt.date.fromisoformat(start_date) - dt.timedelta(days=180)).isoformat()
        factor_s: pd.Series | None = None
        try:
            fac_df = D.features(
                D.instruments("csi300"),
                ["$factor"],
                start_time=lookback_start,
                end_time=end_date,
            )
            if fac_df is not None and not fac_df.empty and "$factor" in fac_df.columns:
                fac_ser = fac_df["$factor"]
                if isinstance(fac_ser.index, pd.MultiIndex) and list(fac_ser.index.names) == ["instrument", "datetime"]:
                    factor_s = fac_ser.swaplevel().sort_index()
                else:
                    factor_s = fac_ser.sort_index()
        except Exception as exc:
            print(f"[CSI300][WARN] failed loading $factor for VWAP scale align: {exc}", file=sys.stderr)
            factor_s = None
        lgb_ds = init_instance_by_config(
            {
                "class": "DatasetH",
                "module_path": "qlib.data.dataset",
                "kwargs": {
                    "handler": {
                        "class": "Alpha158",
                        "module_path": "qlib.contrib.data.handler",
                        "kwargs": {
                            "start_time": lookback_start,
                            "end_time": end_date,
                            "fit_start_time": lookback_start,
                            "fit_end_time": end_date,
                            "instruments": "csi300",
                            "infer_processors": [_make_vwap_scale_align_processor(factor_s)],
                        },
                    },
                    "segments": {"test": (start_date, end_date)},
                },
            }
        )
        preds["lightgbm"] = lgb_model.predict(lgb_ds, segment="test")

    return preds


def run_models(
    qlib_dir: Path,
    eval_date: str,
    prev_date: str,
    models_root: Path,
    model_mode: str,
    model_meta: dict | None = None,
) -> dict[str, pd.Series]:
    return run_models_range(
        qlib_dir=qlib_dir,
        start_date=prev_date,
        end_date=eval_date,
        models_root=models_root,
        model_mode=model_mode,
        model_meta=model_meta,
    )


DEFAULT_CSI300_ROLLING_DIRS: tuple[Path, ...] = (
    Path("~/.qlib/models/rolling_2020_2026").expanduser(),
    Path("~/.qlib/models/rolling_2023_2026").expanduser(),
)
EXTENSION_META_FILENAME = "oos_extension_meta.json"


def _write_pickle_atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        df.to_pickle(tmp)
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _write_json_atomic(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _normalize_pred_df(obj: pd.DataFrame | pd.Series, dtype: np.dtype | str | None = None) -> pd.DataFrame:
    if isinstance(obj, pd.Series):
        df = obj.to_frame("score")
    else:
        df = obj.copy()
        df.columns = ["score"]
    df.index = pd.MultiIndex.from_arrays(
        [
            pd.to_datetime(df.index.get_level_values(0)),
            df.index.get_level_values(1).astype(str).str.strip().str.upper(),
        ],
        names=["datetime", "instrument"],
    )
    if dtype is not None:
        df["score"] = df["score"].astype(dtype)
    return df.sort_index()


def extend_csi300_rolling_preds(
    qlib_dir: Path,
    *,
    models_root: Path,
    rolling_dirs: list[Path] | tuple[Path, ...] | None = None,
    end_date: str | None = None,
    recompute_dates: set[str] | None = None,
    model_meta: dict | None = None,
    allow_insample: bool = False,
    allow_overwrite: bool = False,
) -> dict[str, list[str]]:
    """Incrementally append live-fold OOS predictions to CSI300 rolling `pred_{lightgbm,transformer}.pkl`.

    Strictly preserves all historical audited OOS rows (`<= oos_base_end_date`) bit-for-bit,
    writes atomically, and is idempotent when called repeatedly.
    """
    cal_path = qlib_dir / "calendars" / "day.txt"
    if not cal_path.is_file():
        return {}
    cal_strs = [d.strip() for d in cal_path.read_text(encoding="utf-8").splitlines() if d.strip()]
    if end_date is not None:
        cal_strs = [d for d in cal_strs if d <= end_date]
    if not cal_strs:
        return {}
    cal_ts = pd.DatetimeIndex(pd.to_datetime(cal_strs))

    dirs = [Path(d).expanduser() for d in (rolling_dirs if rolling_dirs is not None else DEFAULT_CSI300_ROLLING_DIRS)]
    recomp_ts = {pd.Timestamp(d).normalize() for d in (recompute_dates or set())}

    # Inspect which (dir, model) pairs need new dates
    plan: list[tuple[Path, str, Path, pd.DataFrame, pd.Timestamp, list[pd.Timestamp], dict]] = []
    needed_models: set[str] = set()
    all_target_ts: set[pd.Timestamp] = set()

    for rdir in dirs:
        if not rdir.is_dir():
            continue
        meta_path = rdir / EXTENSION_META_FILENAME
        ext_meta: dict = {}
        if meta_path.is_file():
            try:
                ext_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                print(f"[CSI300][WARN] failed reading {meta_path}: {exc}", file=sys.stderr)
                ext_meta = {}

        for model_name in ("lightgbm", "transformer"):
            pkl_path = rdir / f"pred_{model_name}.pkl"
            if not pkl_path.is_file():
                continue
            existing = _normalize_pred_df(hub_io.read_pickle_compat(pkl_path))
            if existing.empty:
                continue
            existing_dates = existing.index.get_level_values(0)
            last_ts = existing_dates.max().normalize()
            base_end_str = ext_meta.get("oos_base_end_date")
            base_end_ts = pd.Timestamp(base_end_str).normalize() if base_end_str else last_ts

            targets = [
                ts
                for ts in cal_ts
                if (ts > last_ts) or (ts in recomp_ts and ts > base_end_ts)
            ]
            if not targets:
                continue
            plan.append((rdir, model_name, pkl_path, existing, base_end_ts, targets, ext_meta))
            needed_models.add(model_name)
            all_target_ts.update(targets)

    if not plan:
        return {}

    sorted_all = sorted(all_target_ts)
    start_str = sorted_all[0].strftime("%Y-%m-%d")
    end_str = sorted_all[-1].strftime("%Y-%m-%d")
    if needed_models == {"lightgbm", "transformer"}:
        mode = "both"
    elif "transformer" in needed_models:
        mode = "transformer"
    else:
        mode = "lightgbm"

    meta = model_meta if model_meta is not None else load_model_meta(models_root)
    min_safe_ts: pd.Timestamp | None = None
    first_live_raw = meta.get("first_valid_live_score_date") or meta.get("live_start")
    if first_live_raw:
        ts_fl = pd.to_datetime(first_live_raw, errors="coerce")
        if pd.notna(ts_fl):
            min_safe_ts = pd.Timestamp(ts_fl).tz_localize(None).normalize()
    elif meta.get("valid_end"):
        ts_ve = pd.to_datetime(str(meta["valid_end"]), errors="coerce")
        if pd.notna(ts_ve):
            purge_td = int(meta.get("purge_trading_days", 2) or 2)
            ve_pos = int(cal_ts.searchsorted(pd.Timestamp(ts_ve).tz_localize(None).normalize(), side="right")) - 1
            safe_pos = ve_pos + purge_td
            if 0 <= safe_pos < len(cal_ts):
                min_safe_ts = cal_ts[safe_pos].normalize()
            else:
                min_safe_ts = pd.Timestamp(ts_ve).tz_localize(None).normalize() + pd.Timedelta(days=max(1, purge_td))
    if min_safe_ts is not None:
        overlap_dates = [ts.strftime("%Y-%m-%d") for ts in sorted_all if ts.normalize() < min_safe_ts]
        if overlap_dates and not allow_insample:
            raise ValueError(
                f"Anti-backfill hard guard blocked CSI300 rolling extension for in-sample/purge dates "
                f"{overlap_dates[:5]} (< first_valid_live_score_date={min_safe_ts.strftime('%Y-%m-%d')}); "
                "pass allow_insample=True only for explicit diagnostics."
            )
    raw_preds = run_models_range(
        qlib_dir=qlib_dir,
        start_date=start_str,
        end_date=end_str,
        models_root=models_root,
        model_mode=mode,
        model_meta=meta,
    )

    updated_by_dir: dict[str, list[str]] = {}
    dir_meta_updates: dict[Path, dict] = {}

    for rdir, model_name, pkl_path, existing, base_end_ts, targets, ext_meta in plan:
        if model_name not in raw_preds:
            continue
        orig_dtype = existing["score"].dtype
        new_df = _normalize_pred_df(raw_preds[model_name], dtype=orig_dtype)
        target_set = pd.DatetimeIndex(targets)
        new_slice = new_df.loc[new_df.index.get_level_values(0).isin(target_set)]
        if new_slice.empty:
            continue
        if int(new_slice["score"].isna().sum()) > 0:
            raise ValueError(f"NaN predictions generated for CSI300 {model_name} in {start_str}..{end_str}")

        # Append-Only: strictly preserve historical OOS & existing frozen live dates unless allow_overwrite=True
        old_dates = existing.index.get_level_values(0)
        new_slice = new_slice.loc[new_slice.index.get_level_values(0) > base_end_ts]
        if allow_overwrite:
            keep_mask = (~old_dates.isin(target_set)) | (old_dates <= base_end_ts)
            merged = pd.concat([existing.loc[keep_mask], new_slice], axis=0)
            merged = merged[~merged.index.duplicated(keep="last")].sort_index()
        else:
            merged = pd.concat([existing, new_slice], axis=0)
            merged = merged[~merged.index.duplicated(keep="first")].sort_index()
        merged["score"] = merged["score"].astype(orig_dtype)

        _write_pickle_atomic(merged, pkl_path)

        ext_dates = sorted({ts.strftime("%Y-%m-%d") for ts in new_slice.index.get_level_values(0).unique()})
        rkey = str(rdir)
        updated_by_dir[rkey] = sorted(set(updated_by_dir.get(rkey, [])) | set(ext_dates))

        cur_meta = dir_meta_updates.get(rdir, dict(ext_meta))
        base_str = base_end_ts.strftime("%Y-%m-%d")
        existing_base = cur_meta.get("oos_base_end_date")
        if existing_base:
            cur_meta["oos_base_end_date"] = min(str(existing_base), base_str)
        else:
            cur_meta.setdefault("oos_base_end_date", base_str)
        prev_ext = cur_meta.get("oos_extension_dates") or []
        cur_meta["oos_extension_dates"] = sorted({str(d) for d in prev_ext} | set(ext_dates))
        cur_meta["oos_extension_source"] = "csi300_production"
        cur_meta["model_version"] = meta.get("version")
        cur_meta["updated_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
        dir_meta_updates[rdir] = cur_meta

    for rdir, meta_payload in dir_meta_updates.items():
        _write_json_atomic(meta_payload, rdir / EXTENSION_META_FILENAME)

    return updated_by_dir


def compute_market_stats(csv_dir: Path, qcodes: list[str], eval_date: str, latest_quotes: dict[str, dict]) -> dict[str, dict]:
    """Compute unadjusted price, 1-day return, 5-day return, and turnover (亿元) per stock."""
    stats: dict[str, dict] = {}
    for qcode in qcodes:
        csv_path = csv_dir / f"{qcode}.csv"
        if not csv_path.exists():
            continue
        df = pd.read_csv(csv_path)
        df = df[df["date"] <= eval_date]
        if df.empty:
            continue
        last = df.iloc[-1]
        if str(last["date"]) != eval_date:
            continue
        close_hfq = float(last["close"])
        ret_1d = (close_hfq / float(df.iloc[-2]["close"]) - 1.0) * 100.0 if len(df) >= 2 else np.nan
        ret_5d = (close_hfq / float(df.iloc[-6]["close"]) - 1.0) * 100.0 if len(df) >= 6 else np.nan
        vol = float(last["volume"])
        aligned_raw_close, aligned_raw_vwap, _ = align_csv_raw_price_and_vwap(
            df,
            is_index=(qcode == "SH000300"),
        )
        amount_yi = (vol * aligned_raw_vwap) / 1e8

        q = latest_quotes.get(qcode)
        if q and q.get("date") == eval_date and q.get("close", 0) > 0:
            raw_close = q["close"]
            amount_yi = q["amount"] / 1e8
        else:
            raw_close = aligned_raw_close

        eff_lim_pct = hub_codes.limit_pct(qcode, trade_date=eval_date)
        limit_pct = max(0.0, eff_lim_pct - 0.5) if eff_lim_pct > 0 else 9.5
        is_limit_up = bool(pd.notna(ret_1d) and ret_1d >= limit_pct)
        is_limit_down = bool(pd.notna(ret_1d) and ret_1d <= -limit_pct)

        stats[qcode] = {
            "price": raw_close,
            "ret_1d": ret_1d,
            "ret_5d": ret_5d,
            "amount_yi": amount_yi,
            "limit_flag": "涨停" if is_limit_up else ("跌停" if is_limit_down else ""),
        }
    return stats


def cs_zscore_series(s: pd.Series) -> pd.Series:
    std = s.std()
    if pd.isna(std) or std == 0:
        return s * 0.0
    return ((s - s.mean()) / std).clip(-3.0, 3.0)


def build_ranking_table(
    preds: dict[str, pd.Series],
    eval_date: str,
    prev_date: str,
    names: dict[str, str],
    mkt_stats: dict[str, dict],
    blend: str = "zscore70",
) -> tuple[pd.DataFrame, set[str], str, str]:
    has_both = "transformer" in preds and "lightgbm" in preds

    def _compute_day_scores(dt_str: str) -> pd.DataFrame:
        recs: dict[str, dict] = {}
        for model_name, pred_s in preds.items():
            if dt_str not in pred_s.index.get_level_values(0):
                continue
            day_s = pred_s.loc[dt_str].squeeze().dropna()
            z_s = cs_zscore_series(day_s)
            r_s = day_s.rank(pct=True)
            sorted_codes = day_s.sort_values(ascending=False).index.tolist()
            for rank, code in enumerate(sorted_codes, start=1):
                rec = recs.setdefault(code, {"code": code, "name": names.get(code, "")})
                rec[f"{model_name}_score"] = float(day_s.loc[code])
                rec[f"{model_name}_z"] = float(z_s.loc[code])
                rec[f"{model_name}_pct"] = float(r_s.loc[code])
                rec[f"{model_name}_rank"] = rank
        out = pd.DataFrame(recs.values())
        if out.empty:
            return out
        if has_both and "transformer_z" in out.columns and "lightgbm_z" in out.columns:
            out["zscore70_score"] = 0.7 * out["transformer_z"] + 0.3 * out["lightgbm_z"]
            out["zscore50_score"] = 0.5 * out["transformer_z"] + 0.5 * out["lightgbm_z"]
            out["rank50_score"] = 0.5 * out["transformer_pct"] + 0.5 * out["lightgbm_pct"]
            out["rank70_score"] = 0.7 * out["transformer_pct"] + 0.3 * out["lightgbm_pct"]
            for k in ("zscore70", "zscore50", "rank50", "rank70"):
                out[f"{k}_rank"] = out[f"{k}_score"].rank(ascending=False, method="first").astype(int)
            out["avg_rank"] = (out["transformer_rank"] + out["lightgbm_rank"]) / 2.0
            out["consensus"] = (out["transformer_rank"] <= 50) & (out["lightgbm_rank"] <= 50)
        return out

    df = _compute_day_scores(eval_date)
    prev_df = _compute_day_scores(prev_date)

    if has_both and blend in ("zscore70", "zscore50", "rank50", "rank70"):
        primary_col = f"{blend}_rank"
        primary_score_col = f"{blend}_score"
    elif has_both and blend == "v3_v1_open50":
        primary_col = "zscore70_rank"
        primary_score_col = "zscore70_score"
    elif "transformer_rank" in df.columns and blend != "lightgbm":
        primary_col = "transformer_rank"
        primary_score_col = "transformer_score"
    else:
        primary_col = "lightgbm_rank"
        primary_score_col = "lightgbm_score"

    if "consensus" not in df.columns:
        df["consensus"] = False
    if "avg_rank" not in df.columns:
        df["avg_rank"] = df[primary_col].astype(float)

    df = df.sort_values([primary_col, "avg_rank"]).reset_index(drop=True)
    prev_top50: set[str] = set()
    if not prev_df.empty and primary_col in prev_df.columns:
        prev_top50 = set(prev_df.sort_values(primary_col).head(50)["code"].tolist())

    df["price"] = df["code"].map(lambda c: mkt_stats.get(c, {}).get("price", np.nan))
    df["ret_1d"] = df["code"].map(lambda c: mkt_stats.get(c, {}).get("ret_1d", np.nan))
    df["ret_5d"] = df["code"].map(lambda c: mkt_stats.get(c, {}).get("ret_5d", np.nan))
    df["amount_yi"] = df["code"].map(lambda c: mkt_stats.get(c, {}).get("amount_yi", np.nan))
    df["limit_flag"] = df["code"].map(lambda c: mkt_stats.get(c, {}).get("limit_flag", ""))
    df["in_prev_top50"] = df["code"].isin(prev_top50)
    return df, prev_top50, primary_col, primary_score_col


def load_holdings(explicit_path: str | None, picker_dir: Path) -> list[str]:
    candidates = []
    if explicit_path:
        candidates.append(Path(explicit_path).expanduser())
    else:
        candidates.extend([picker_dir / "holdings.txt", Path("~/.qlib/holdings.txt").expanduser()])
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        return []
    codes = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        token = raw.strip().split()[0] if raw.strip() else ""
        if not token or token.startswith("#"):
            continue
        token = token.upper().replace(".", "")
        if len(token) == 6 and token.isdigit():
            token = ("SH" if token.startswith(("6", "9")) else "SZ") + token
        codes.append(token)
    return list(dict.fromkeys(codes))


def compute_topk_dropout_orders(
    df: pd.DataFrame,
    holdings: list[str],
    topk: int = 50,
    n_drop: int = 5,
    rank_col: str = "transformer_rank",
) -> tuple[list[str], list[str]]:
    """Mirror Qlib TopkDropoutStrategy(topk, n_drop) sell/buy suggestions given current holdings.

    Never sells a held stock that ranks higher than every available unheld buy candidate.
    """
    ordered = df.sort_values(rank_col)["code"].tolist()
    rank_map = {c: i for i, c in enumerate(ordered, start=1)}
    held_set = set(holdings)
    held_valid = sorted([c for c in holdings if c in rank_map], key=lambda c: rank_map[c])
    held_delisted = [c for c in holdings if c not in rank_map]
    unheld = [c for c in ordered if c not in held_set]

    # 1. Delisted / removed from universe always sold first
    sells = list(held_delisted)

    # 2. If valid holdings exceed topk, trim worst-ranked excess first
    if len(held_valid) > topk:
        excess = len(held_valid) - topk
        sells.extend(list(reversed(held_valid))[:excess])
        held_pool = held_valid[:topk]
    else:
        held_pool = list(held_valid)

    # 3. Swap remaining valid holdings only against better-ranked unheld candidates, capped by n_drop
    remaining_swap_cap = max(0, n_drop - len(sells))
    if remaining_swap_cap > 0 and held_pool and unheld:
        n_cand = max(0, remaining_swap_cap + topk - len(held_pool))
        today_cands = unheld[:n_cand]
        comb = sorted([*held_pool, *today_cands], key=lambda c: rank_map[c])
        drop_n = min(remaining_swap_cap, max(0, len(comb) - topk))
        if drop_n > 0:
            drop_zone = set(comb[-drop_n:])
            sells.extend(c for c in reversed(held_pool) if c in drop_zone)

    remaining_count = max(0, len(holdings) - len(sells))
    buy_slots = max(0, topk - remaining_count)
    buys = unheld[:buy_slots]
    return sells, buys


BLEND_LABELS = {
    "zscore70_rank": "双模型综合评分 ZScore 70/30（70% Transformer + 30% LightGBM）",
    "zscore50_rank": "双模型综合评分 ZScore 50/50（等权截面标准化）",
    "rank50_rank": "双模型综合评分 Rank 50/50（等权排名百分位）",
    "rank70_rank": "双模型综合评分 Rank 70/30（70% Transformer + 30% LightGBM）",
    "transformer_rank": "Transformer 单模型（20因子×20日序列）",
    "lightgbm_rank": "LightGBM 单模型（Alpha158 全量158因子）",
    "v3_v1_open50_rank": "V3+V1 Open 50/50（进攻稳健主力 · 次日开盘）",
}


def format_markdown_report(
    eval_date: str,
    fetch_info: dict,
    df: pd.DataFrame,
    idx_stat: dict,
    topk: int,
    n_drop: int,
    holdings: list[str],
    primary_col: str,
    primary_score_col: str,
    model_meta: dict | None = None,
) -> str:
    lines: list[str] = []
    providers = fetch_info.get("providers") or []
    primary_provider = providers[0] if providers else "cn_data_hub"
    official_dt = fetch_info.get("official_end_date") or fetch_info.get("baostock_latest_date") or ""
    if fetch_info.get("skipped"):
        data_src = f"本地现有数据至 `{eval_date}`（本次跳过拉取）"
    elif fetch_info.get("tencent_patched_today"):
        data_src = (
            f"{primary_provider} 官方至 `{official_dt}` + 盘后收盘价补齐 `{eval_date}`"
            f"（{fetch_info['tencent_patched_stocks']} 只，已严格后复权对齐）"
        )
    else:
        data_src = f"{primary_provider} 官方日线至 `{eval_date}`"

    primary_label = BLEND_LABELS.get(primary_col, primary_col)
    has_both = "transformer_rank" in df.columns and "lightgbm_rank" in df.columns

    lines.append(f"# A股沪深300 Qlib 每日选股推荐（{eval_date}）\n")
    lines.append(f"- **信号基准日**：`{eval_date}`（适用于下一交易日尾盘参考）")
    lines.append(f"- **数据口径**：{data_src}")
    if model_meta:
        lines.append(
            f"- **模型版本**：`{model_meta.get('version', 'static-2021')}`"
            f"（训练区间 `{model_meta.get('train_start', '2015-01-01')} ~ {model_meta.get('train_end', '2021-12-31')}`"
            f" · 验证区间 `{model_meta.get('valid_start', '2022-01-01')} ~ {model_meta.get('valid_end', '2022-12-31')}`"
            f" · 设备 `{model_meta.get('device', 'local')}`）"
        )
    if idx_stat:
        lines.append(
            f"- **沪深300（SH000300）**：收盘 `{idx_stat['price']:.2f}` | 今日 `{idx_stat['ret_1d']:+.2f}%` | 近5日 `{idx_stat['ret_5d']:+.2f}%` | 成交额 `{idx_stat['amount_yi']:.1f}` 亿元"
        )
    lines.append(f"- **主排序策略**：**{primary_label}**")
    lines.append(
        "- **历史回测参考**（动态无偏差沪深300，万一免五费率，`topk=50, n_drop=5`）："
        "`ZScore 70/30` 在 2023–2026 扣费年化超额 `+10.46%`（IR `1.20`，最大回撤 `-16.45%`），"
        "在 2020–2022 熊市年化超额 `+9.95%`（IR `1.33`）；`Rank 50/50` 在 Top20 集中持仓 2023–2026 年化超额 `+13.71%`（IR `1.11`）。\n"
    )

    show_n = min(topk, 25)
    lines.append(f"## 一、主榜 Top {show_n} 推荐清单（按 {primary_label}）\n")
    if has_both:
        lines.append("| 综合排 | 代码 | 名称 | 收盘价 | 今日涨跌 | 近5日 | 成交额(亿) | 综合分 | TR排 | LGB排 | Rank50排 | 状态 |")
        lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    else:
        lines.append("| 排名 | 代码 | 名称 | 收盘价 | 今日涨跌 | 近5日 | 成交额(亿) | 模型分 | 状态 |")
        lines.append("|---:|---|---|---:|---:|---:|---:|---:|---|")

    for r in df.head(show_n).itertuples():
        tags = []
        if getattr(r, "consensus", False):
            tags.append("双模型共振")
        if r.limit_flag:
            tags.append(f"⚠️{r.limit_flag}")
        if not r.in_prev_top50:
            tags.append("新晋Top50")
        tag_str = " / ".join(tags) if tags else "延续Top50"
        rank = int(getattr(r, primary_col))
        score = float(getattr(r, primary_score_col))
        if has_both:
            r50 = int(getattr(r, "rank50_rank", rank))
            lines.append(
                f"| {rank} | `{r.code}` | {r.name} | {r.price:.2f} | {r.ret_1d:+.2f}% | "
                f"{r.ret_5d:+.2f}% | {r.amount_yi:.1f} | {score:+.3f} | #{int(r.transformer_rank)} | "
                f"#{int(r.lightgbm_rank)} | #{r50} | {tag_str} |"
            )
        else:
            lines.append(
                f"| {rank} | `{r.code}` | {r.name} | {r.price:.2f} | {r.ret_1d:+.2f}% | "
                f"{r.ret_5d:+.2f}% | {r.amount_yi:.1f} | {score:+.4f} | {tag_str} |"
            )
    lines.append("")

    if has_both and "consensus" in df.columns and df["consensus"].any():
        cons = df[df["consensus"]].sort_values("rank50_rank")
        lines.append(f"## 二、双模型共振精选（同时进入 Transformer 与 LightGBM Top 50，共 {len(cons)} 只）\n")
        lines.append("| Rank50序 | 代码 | 名称 | 收盘价 | 今日涨跌 | 近5日 | 成交额(亿) | Transformer排/分 | LightGBM排/分 | 备注 |")
        lines.append("|---:|---|---|---:|---:|---:|---:|---|---|---|")
        for r in cons.head(20).itertuples():
            note = []
            if r.limit_flag:
                note.append(f"⚠️{r.limit_flag}")
            if not r.in_prev_top50:
                note.append("新晋")
            lines.append(
                f"| #{int(r.rank50_rank)} | `{r.code}` | {r.name} | {r.price:.2f} | {r.ret_1d:+.2f}% | {r.ret_5d:+.2f}% | "
                f"{r.amount_yi:.1f} | #{int(r.transformer_rank)} ({r.transformer_score:+.4f}) | "
                f"#{int(r.lightgbm_rank)} ({r.lightgbm_score:+.4f}) | {' '.join(note) or '-'} |"
            )
        lines.append("")

    if has_both:
        lgb_top = df.sort_values("lightgbm_rank").head(10)
        lines.append("## 三、LightGBM（Alpha158 全量158因子）Top 10 独立参考\n")
        lines.append("| 排名 | 代码 | 名称 | 收盘价 | 今日涨跌 | 近5日 | LightGBM分 | Transformer排 | 状态 |")
        lines.append("|---:|---|---|---:|---:|---:|---:|---:|---|")
        for r in lgb_top.itertuples():
            tags = []
            if r.consensus:
                tags.append("双模型共振")
            if r.limit_flag:
                tags.append(f"⚠️{r.limit_flag}")
            lines.append(
                f"| {int(r.lightgbm_rank)} | `{r.code}` | {r.name} | {r.price:.2f} | {r.ret_1d:+.2f}% | "
                f"{r.ret_5d:+.2f}% | {r.lightgbm_score:+.4f} | #{int(r.transformer_rank)} | {' / '.join(tags) or '-'} |"
            )
        lines.append("")

    curr_top50 = set(df.head(topk)["code"].tolist())
    newly_entered = df[df["code"].isin(curr_top50) & (~df["in_prev_top50"])]
    if not newly_entered.empty:
        lines.append(f"## 四、相比上一交易日新晋 Top {topk} 标的（共 {len(newly_entered)} 只）\n")
        items = [f"`{r.code}` {r.name} (#{int(getattr(r, primary_col))}, 今日{r.ret_1d:+.2f}%)" for r in newly_entered.head(15).itertuples()]
        lines.append("、".join(items) + "\n")

    if holdings:
        sells, buys = compute_topk_dropout_orders(df, holdings, topk=topk, n_drop=n_drop, rank_col=primary_col)
        name_map = dict(zip(df["code"], df["name"]))
        lines.append(f"## 五、基于当前持仓的 TopkDropout(topk={topk}, n_drop={n_drop}) 调仓建议\n")
        lines.append(f"- 当前持仓数：`{len(holdings)}` 只")
        lines.append("- **建议卖出**：" + ("、".join(f"`{c}` {name_map.get(c, '')}" for c in sells) if sells else "无"))
        lines.append("- **建议买入**：" + ("、".join(f"`{c}` {name_map.get(c, '')}" for c in buys) if buys else "无"))
        lines.append("")

    lines.append("> 风险提示：模型基于历史量价因子（Alpha158 / 精选20因子）生成日频截面打分，回测超额对应分散持仓（`topk=50, n_drop=5` 或双模型 `topk=20, n_drop=2`）；单票/极度集中持仓波动显著放大，涨停股注意次日成交可行性。")
    return "\n".join(lines)


def _picks_csv_has_valid_v3(csv_path: Path) -> bool:
    """检查指定 picks CSV 是否已包含非空的 v3_v1_open50_rank 与 v3_v1_open50_score。"""
    if not csv_path.is_file():
        return False
    try:
        df_chk = pd.read_csv(csv_path, encoding="utf-8-sig", usecols=["v3_v1_open50_rank", "v3_v1_open50_score"])
    except (OSError, ValueError, KeyError):
        return False
    return (
        not df_chk.empty
        and int(df_chk["v3_v1_open50_rank"].notna().sum()) > 0
        and int(df_chk["v3_v1_open50_score"].notna().sum()) > 0
    )


def _plan_backfill_dates(
    cal_dates: list[str],
    *,
    eval_date: str,
    out_dir: Path,
    backfill_missing_days: int = 0,
    backfill_from: str | None = None,
    require_v3: bool = False,
) -> list[str]:
    """筛选窗口内 `< eval_date` 且缺失 CSV（或缺失 V3 回填列）的历史交易日。"""
    eligible = [d for d in cal_dates if d <= eval_date]
    if not eligible:
        return []
    cand_set: set[str] = set()
    if backfill_missing_days > 0:
        cand_set.update(eligible[-int(backfill_missing_days) :])
    if backfill_from:
        bf_start = str(backfill_from).strip()[:10]
        cand_set.update(d for d in eligible if d >= bf_start)
    if not cand_set:
        return []

    missing: list[str] = []
    for d in sorted(cand_set):
        if d >= eval_date:
            continue
        p = out_dir / f"picks_{d}.csv"
        if not p.is_file() or (require_v3 and not _picks_csv_has_valid_v3(p)):
            missing.append(d)
    return missing


def _write_csv_atomic_local(df: pd.DataFrame, dst: Path) -> None:
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    try:
        df.to_csv(tmp, index=False, encoding="utf-8-sig")
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def main() -> None:
    picker_dir = Path(__file__).resolve().parent
    repo_root = picker_dir.parent

    parser = argparse.ArgumentParser(description="每日更新沪深300数据并运行 Qlib A股选股策略")
    parser.add_argument(
        "--date",
        default=dt.datetime.now(CN_TZ).date().isoformat(),
        help="目标日期 YYYY-MM-DD（默认今天）",
    )
    parser.add_argument("--skip-fetch", action="store_true", help="跳过拉取数据，直接用本地最新数据推理")
    parser.add_argument("--no-tencent-patch", action="store_true", help="禁用盘后快照当日补齐（仅用最终日线数据）")
    parser.add_argument("--model", choices=["both", "transformer", "lightgbm"], default="both", help="运行的模型（默认 both）")
    parser.add_argument(
        "--blend",
        choices=["zscore70", "rank50", "zscore50", "rank70", "transformer", "lightgbm", "v3_v1_open50"],
        default="zscore70",
        help="主排序综合评分方式（默认 zscore70；Top20 进攻稳健主力推荐 v3_v1_open50）",
    )
    parser.add_argument("--topk", type=int, default=50, help="组合持股数（默认 50，与动态池最优回测口径一致）")
    parser.add_argument("--n-drop", type=int, default=5, help="单日最大换股数（默认 5）")
    parser.add_argument("--holdings", default=None, help="可选：当前持仓文件路径（默认读 daily_picker/holdings.txt）")
    parser.add_argument("--csv-dir", default="~/.qlib/stock_data/baostock_csi300")
    parser.add_argument("--qlib-dir", default="~/.qlib/qlib_data/cn_data_csi300")
    parser.add_argument("--models-dir", default=str(picker_dir / "models"))
    parser.add_argument("--rolling-dir", default=None, help="可选：自定义滚动预测目录（未传时使用默认 rolling_2020_2026 / rolling_2023_2026）")
    parser.add_argument("--out-dir", default="outputs/daily_picks")
    parser.add_argument("--skip-extend-rolling", action="store_true", help="跳过自动增量续接 rolling_2020_2026 / rolling_2023_2026 预测")
    parser.add_argument("--extend-rolling-only", action="store_true", help="仅增量续接本地滚动预测文件并退出")
    parser.add_argument(
        "--backfill-missing-days",
        type=int,
        default=0,
        help="可选：顺带补导出最近 N 个交易日中缺失的 picks_YYYY-MM-DD.csv（用于多日离线补跑）",
    )
    parser.add_argument(
        "--backfill-from",
        default=None,
        help="可选：从指定日期 YYYY-MM-DD 起补导出至目标日缺失的 picks_YYYY-MM-DD.csv",
    )
    args = parser.parse_args()

    csv_dir = Path(args.csv_dir).expanduser()
    qlib_dir = Path(args.qlib_dir).expanduser()
    models_dir = Path(args.models_dir).expanduser()
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = repo_root / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    fetch_info: dict = {
        "skipped": args.skip_fetch,
        "latest_date": "",
        "baostock_latest_date": "",
        "tencent_patched_today": False,
        "tencent_patched_stocks": 0,
        "latest_quotes": {},
    }

    if not args.skip_fetch and not args.extend_rolling_only:
        print(f"[1/3] 正在更新沪深300数据至 {args.date} ...", file=sys.stderr)
        fetch_info = update_csi300_data(
            target_date=args.date,
            csv_dir=csv_dir,
            qlib_dir=qlib_dir,
            repo_root=repo_root,
            allow_tencent_patch=not args.no_tencent_patch,
        )
        official_dt = fetch_info.get("official_end_date") or fetch_info.get("baostock_latest_date") or ""
        print(
            f"[1/3] 数据更新完成：最新交易日={fetch_info['latest_date']} "
            f"(官方最新={official_dt}, providers={fetch_info.get('providers', [])}, "
            f"盘后补齐今日={fetch_info['tencent_patched_today']} [{fetch_info['tencent_patched_stocks']}只])",
            file=sys.stderr,
        )
    else:
        print("[1/3] 已跳过数据拉取，使用本地现有数据。", file=sys.stderr)

    cal_lines = (qlib_dir / "calendars" / "day.txt").read_text(encoding="utf-8").strip().splitlines()
    cal_dates = [d.strip() for d in cal_lines if d.strip() <= args.date]
    if len(cal_dates) < 2:
        raise RuntimeError(f"交易日历数据不足，无法推理：{qlib_dir / 'calendars' / 'day.txt'}")
    eval_date = cal_dates[-1]
    prev_date = cal_dates[-2]

    model_meta = load_model_meta(models_dir)
    custom_rolling_dir = Path(args.rolling_dir).expanduser() if args.rolling_dir else None
    rolling_dirs_arg = [custom_rolling_dir] if custom_rolling_dir is not None else None
    v3_rolling_dir = custom_rolling_dir if custom_rolling_dir is not None else Path("~/.qlib/models/rolling_2020_2026").expanduser()
    v3_models_dir = Path(os.environ.get("CSI300_V3_MODELS_DIR", "~/.qlib/csi300_v2_models")).expanduser()
    v3_cache_dir = Path(os.environ.get("CSI300_V3_CACHE_DIR", "~/.qlib/csi300_v2_cache")).expanduser()
    v3_script = repo_root / "csi300_v2" / "export_v3_live.py"

    if args.extend_rolling_only:
        ext_res = extend_csi300_rolling_preds(
            qlib_dir=qlib_dir,
            models_root=models_dir,
            rolling_dirs=rolling_dirs_arg,
            end_date=eval_date,
            model_meta=model_meta,
        )
        print(f"[Rolling] CSI300 V1 增量续接完成: {ext_res}", file=sys.stderr)
        if (v3_models_dir / "v3_live_meta.json").is_file() and v3_script.is_file():
            from csi300_v2 import export_v3_live as ev3

            v3_res = ev3.run_export(
                qlib_data_dir=qlib_dir,
                cache_dir=v3_cache_dir,
                models_dir=v3_models_dir,
                rolling_dir=v3_rolling_dir,
                small_cap_panels_dir=Path("~/.qlib/qlib_data/cn_data_full/small_cap_cache/panels").expanduser(),
                picks_dir=out_dir,
                end_date=eval_date,
                enrich_picks=False,
            )
            print(
                f"[V3] 已同步 V3+V1 Open50/50 实时信号至 {v3_res['date_max']} "
                f"（耗时 {v3_res['elapsed_sec']}s）",
                file=sys.stderr,
            )
        return

    _out_str = str(out_dir.resolve())
    _is_tmp_out = _out_str.startswith(("/tmp/", "/private/tmp/", "/var/folders/"))
    _require_v3 = args.blend == "v3_v1_open50"

    backfill_dates = _plan_backfill_dates(
        cal_dates,
        eval_date=eval_date,
        out_dir=out_dir,
        backfill_missing_days=max(0, int(args.backfill_missing_days or 0)),
        backfill_from=args.backfill_from,
        require_v3=_require_v3,
    )
    names = json.loads((qlib_dir / "stock_names.json").read_text(encoding="utf-8"))

    if backfill_dates:
        first_idx = cal_dates.index(backfill_dates[0])
        range_start = cal_dates[max(0, first_idx - 1)]
        print(
            f"[2/3] 正在批量运行 Qlib 模型推理（{args.model}，补齐 {len(backfill_dates)} 个缺失日 + {eval_date}，"
            f"区间={range_start}..{eval_date}，模型={model_meta.get('version')}）...",
            file=sys.stderr,
        )
        preds = run_models_range(
            qlib_dir=qlib_dir,
            start_date=range_start,
            end_date=eval_date,
            models_root=models_dir,
            model_mode=args.model,
            model_meta=model_meta,
        )
        for bf_date in backfill_dates:
            bf_idx = cal_dates.index(bf_date)
            bf_prev = cal_dates[max(0, bf_idx - 1)]
            bf_codes = sorted(
                {
                    c
                    for s in preds.values()
                    if bf_date in s.index.get_level_values(0)
                    for c in s.loc[bf_date].index.tolist()
                }
            )
            bf_stats = compute_market_stats(csv_dir, ["SH000300"] + bf_codes, bf_date, {})
            bf_df, _, _, _ = build_ranking_table(preds, bf_date, bf_prev, names, bf_stats, blend=args.blend)
            _write_csv_atomic_local(bf_df, out_dir / f"picks_{bf_date}.csv")
    else:
        print(f"[2/3] 正在运行 Qlib 模型推理（{args.model}，信号日={eval_date}，模型={model_meta.get('version')}）...", file=sys.stderr)
        preds = run_models(
            qlib_dir=qlib_dir,
            eval_date=eval_date,
            prev_date=prev_date,
            models_root=models_dir,
            model_mode=args.model,
            model_meta=model_meta,
        )

    all_pred_codes = sorted({c for s in preds.values() for c in s.loc[eval_date].index.tolist()})
    mkt_stats = compute_market_stats(csv_dir, ["SH000300"] + all_pred_codes, eval_date, fetch_info.get("latest_quotes", {}))
    idx_stat = mkt_stats.get("SH000300", {})

    df, _, primary_col, primary_score_col = build_ranking_table(
        preds, eval_date, prev_date, names, mkt_stats, blend=args.blend
    )
    holdings = load_holdings(args.holdings, picker_dir)

    md_path = out_dir / f"picks_{eval_date}.md"
    csv_path = out_dir / f"picks_{eval_date}.csv"
    _write_csv_atomic_local(df, csv_path)

    # Refresh V3+V1 Open50/50 live signals & enrich picks CSV when V3 live-fold models are installed

    if not args.skip_extend_rolling and not _is_tmp_out:
        try:
            ext_res = extend_csi300_rolling_preds(
                qlib_dir=qlib_dir,
                models_root=models_dir,
                rolling_dirs=rolling_dirs_arg,
                end_date=eval_date,
                recompute_dates={eval_date} if not args.skip_fetch else None,
                model_meta=model_meta,
            )
            if ext_res:
                print(f"[Rolling] 已自动增量续接 CSI300 V1 滚动预测: {ext_res}", file=sys.stderr)
        except Exception as exc:
            print(f"[警告] CSI300 V1 滚动预测增量续接失败（不影响今日推荐）：{exc}", file=sys.stderr)

    if _require_v3 or (not _is_tmp_out and (v3_models_dir / "v3_live_meta.json").is_file() and v3_script.is_file()):
        if _require_v3 and not ((v3_models_dir / "v3_live_meta.json").is_file() and v3_script.is_file()):
            raise RuntimeError(
                f"--blend v3_v1_open50 需要已安装的 V3 实盘模型与导出脚本，但缺失: "
                f"meta={v3_models_dir / 'v3_live_meta.json'}, script={v3_script}"
            )
        try:
            from csi300_v2 import export_v3_live as ev3

            v3_res = ev3.run_export(
                qlib_data_dir=qlib_dir,
                cache_dir=v3_cache_dir,
                models_dir=v3_models_dir,
                rolling_dir=v3_rolling_dir,
                small_cap_panels_dir=Path("~/.qlib/qlib_data/cn_data_full/small_cap_cache/panels").expanduser(),
                picks_dir=out_dir,
                end_date=eval_date,
                enrich_picks=True,
            )
            print(
                f"[V3] 已同步 V3+V1 Open50/50 实时信号至 {v3_res['date_max']} "
                f"（耗时 {v3_res['elapsed_sec']}s，已补齐 {len(v3_res['enriched_picks_dates'])} 日 CSV）",
                file=sys.stderr,
            )
        except Exception as exc:
            if _require_v3:
                raise RuntimeError(f"--blend v3_v1_open50 实时信号同步失败，禁止静默降级为 V1：{exc}") from exc
            print(f"[警告] V3+V1 Open50/50 实时信号同步失败（不影响 V1 推荐）：{exc}", file=sys.stderr)

    if _require_v3:
        from cn_data_hub import io as hub_io

        for bf_date in backfill_dates:
            bf_csv = out_dir / f"picks_{bf_date}.csv"
            bf_enriched = pd.read_csv(bf_csv, encoding="utf-8-sig")
            if (
                "v3_v1_open50_rank" not in bf_enriched.columns
                or "v3_v1_open50_score" not in bf_enriched.columns
                or bf_enriched["v3_v1_open50_rank"].notna().sum() == 0
            ):
                raise RuntimeError(
                    f"--blend v3_v1_open50 补导出后 {bf_csv.name} 仍缺少有效 v3_v1_open50_rank/score，禁止静默降级！"
                    "（请检查 --backfill-from / --date 是否落在 v3_live_signals live 覆盖区间内）"
                )
            bf_sorted = bf_enriched.sort_values(["v3_v1_open50_rank", "avg_rank"]).reset_index(drop=True)
            hub_io.write_csv_atomic(bf_csv, bf_sorted, index=False, encoding="utf-8-sig")

        enriched_df = pd.read_csv(csv_path, encoding="utf-8-sig")
        if (
            "v3_v1_open50_rank" not in enriched_df.columns
            or "v3_v1_open50_score" not in enriched_df.columns
            or enriched_df["v3_v1_open50_rank"].notna().sum() == 0
        ):
            raise RuntimeError(
                f"--blend v3_v1_open50 导出后 {csv_path.name} 仍缺少有效 v3_v1_open50_rank/score，禁止静默降级！"
            )
        df = enriched_df.sort_values(["v3_v1_open50_rank", "avg_rank"]).reset_index(drop=True)
        primary_col = "v3_v1_open50_rank"
        primary_score_col = "v3_v1_open50_score"
        # Persist the final --blend re-sorted table atomically back to picks_{eval_date}.csv!
        hub_io.write_csv_atomic(csv_path, df, index=False, encoding="utf-8-sig")

    report_md = format_markdown_report(
        eval_date=eval_date,
        fetch_info=fetch_info,
        df=df,
        idx_stat=idx_stat,
        topk=args.topk,
        n_drop=args.n_drop,
        holdings=holdings,
        primary_col=primary_col,
        primary_score_col=primary_score_col,
        model_meta=model_meta,
    )
    tmp_md = md_path.with_name(f".{md_path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    try:
        tmp_md.write_text(report_md, encoding="utf-8")
        os.replace(tmp_md, md_path)
    except BaseException:
        tmp_md.unlink(missing_ok=True)
        raise

    print(f"[3/3] 已生成报告：\n  - {md_path}\n  - {csv_path}\n", file=sys.stderr)
    print(report_md)


if __name__ == "__main__":
    main()
