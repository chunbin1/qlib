"""Fit & Export Live Production `M1` (`micro_m1_focal_k6_etf`) Fold Weights on GPU.

Supports three GPU execution backends cleanly without duplicating training logic:
  1. Local CUDA (`--local-gpu --backend-label local-cuda`)
  2. Remote `win-gpu` SSH (`--build-bundle-only` on Mac -> `--local-gpu --bundle-path` on win-gpu -> `--verify-only` on Mac)
  3. Unattended Colab GPU (`--colab-auto`, via `cn_data_hub.v2.colab_auto_runtime.ColabAutoRuntime`
     with automatic `L4 -> T4 -> A100` fallback and guaranteed `DELETE` in `finally:`)

Cutoffs are computed dynamically from `HubStore` equity calendar with a strict
`>= 16` trading-day purge gap for 10-day forward open labels (`strict_td_gap_to_live >= 16`).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import uuid
import zlib
from typing import Any, Sequence

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cn_data_hub.v2.colab_auto_runtime import (
    ColabAutoRuntime,
    DEFAULT_GPU_FALLBACK_ORDER,
    colab_detect_prefix,
    colab_download_file,
    colab_ensure_dir,
    colab_run_kernel_code,
    colab_upload_bytes_parallel,
    scrub_secrets,
)
from cn_data_hub.v2.features import MODEL_FEATURES_106
from cn_data_hub.v2.query import HubStore

HUB_ROOT_DEFAULT = Path(
    os.environ.get("CBQ_HUB_V2_ROOT", str(Path.home() / ".qlib" / "hub_v2"))
).expanduser()
REMOTE_DIR_NAME = "micro_m1_live_colab"
MIN_PURGE_TD = 16


def _scrub(msg: Any) -> str:
    return scrub_secrets(msg)


def compute_dynamic_m1_cutoffs(
    cal: pd.DatetimeIndex | Sequence[Any],
    *,
    min_purge_td: int = MIN_PURGE_TD,
    min_calib_valid_td: int = 85,
) -> dict[str, Any]:
    """Compute strictly leak-free dynamic M1 live-fold cutoffs from equity trading calendar.

    Ensures ``strict_td_gap_to_live = live_pos - cut_pos - 1 >= min_purge_td`` (>= 16 trading days
    strictly between ``train_cutoff`` and ``latest_date`` so 10-day forward open labels never leak).
    """
    idx = pd.DatetimeIndex(pd.to_datetime(list(cal))).sort_values().unique()
    if len(idx) < min_calib_valid_td + min_purge_td + 60:
        raise ValueError(f"Insufficient trading calendar length ({len(idx)}) for M1 live split")

    live_pos = len(idx) - 1
    cut_pos = live_pos - int(min_purge_td) - 1
    strict_td_gap = live_pos - cut_pos - 1
    assert strict_td_gap >= int(min_purge_td), (
        f"Expected >= {min_purge_td} td purge gap, got {strict_td_gap}"
    )

    # Keep only <= train_cutoff + small held-out slice (strictly < latest_date) in bundle
    bundle_pos = min(live_pos - 1, cut_pos + 5)
    latest_ts = idx[live_pos]
    cutoff_ts = idx[cut_pos]
    bundle_max_ts = idx[bundle_pos]
    return {
        "train_start": str(idx[0].date()),
        "train_cutoff": str(cutoff_ts.date()),
        "bundle_max_date": str(bundle_max_ts.date()),
        "latest_date": str(latest_ts.date()),
        "strict_td_purge_gap": int(strict_td_gap),
        "cal_day_purge_gap": int((latest_ts - cutoff_ts).days),
    }


def quantize_domain_features_u8(df: pd.DataFrame, feat_cols: list[str]) -> np.ndarray:
    """Strictly per-date cross-sectional rank inside `df` (pre-sorted by `date, code`) -> uint8 [1..250], 0=NaN."""
    dates_ns = pd.DatetimeIndex(df["date"]).asi8
    n_rows = len(dates_ns)
    if n_rows == 0:
        return np.zeros((0, len(feat_cols)), dtype=np.uint8)
    chg = np.flatnonzero(dates_ns[1:] != dates_ns[:-1]) + 1
    starts = np.concatenate(([0], chg))
    ends = np.concatenate((chg, [n_rows]))

    X_f32 = df[feat_cols].to_numpy(dtype=np.float32, copy=False)
    X_u8 = np.zeros(X_f32.shape, dtype=np.uint8)
    for s, e in zip(starts, ends):
        blk = X_f32[s:e]
        out_blk = X_u8[s:e]
        valid = np.isfinite(blk)
        cnt = valid.sum(axis=0).astype(np.float32)
        has_2 = cnt >= 2
        if np.any(has_2):
            sub = np.where(valid[:, has_2], blk[:, has_2], np.inf)
            ord_s = np.argsort(sub, axis=0, kind="mergesort")
            rk = np.empty_like(sub, dtype=np.float32)
            cols_idx = np.arange(sub.shape[1])[None, :]
            rk[ord_s, cols_idx] = np.arange(1, sub.shape[0] + 1, dtype=np.float32)[:, None]
            pct = rk / cnt[has_2][None, :]
            bins = np.clip(np.ceil(pct * 250.0), 1.0, 250.0).astype(np.uint8)
            out_blk[:, has_2] = np.where(valid[:, has_2], bins, np.uint8(0))
    return X_u8


def build_hub_live_training_bundle(
    hub_root: Path = HUB_ROOT_DEFAULT,
    *,
    min_purge_td: int = MIN_PURGE_TD,
) -> tuple[bytes, dict[str, Any], list[str]]:
    """Build zlib-compressed dynamic training bundle directly from `HubStore`."""
    t0 = time.time()
    hs = HubStore(hub_root)
    feat_cols = list(MODEL_FEATURES_106)
    assert len(feat_cols) == 106, f"Expected 106 features, got {len(feat_cols)}"

    eq_df = hs.load_bars(
        "equities",
        columns=["adj_open", "listed_days", "is_st", "exact_pit_fin_risk"],
        start="2019-01-02",
    )
    assert isinstance(eq_df, pd.DataFrame) and not eq_df.empty
    eq_df["date"] = pd.to_datetime(eq_df["date"]).dt.tz_localize(None)
    cal = pd.DatetimeIndex(np.sort(eq_df["date"].unique()))
    cutoffs = compute_dynamic_m1_cutoffs(cal, min_purge_td=min_purge_td)

    ao_piv = eq_df.pivot(index="date", columns="code", values="adj_open").reindex(cal)
    ao_pos = ao_piv.where(ao_piv > 0.0)
    y5_piv = (ao_pos.shift(-6) / ao_pos.shift(-1) - 1.0).astype("float32")
    y10_piv = (ao_pos.shift(-11) / ao_pos.shift(-1) - 1.0).astype("float32")

    fg_df = hs.load_features(
        columns=feat_cols + ["in_bot400", "in_bot800", "in_bot1500"],
        start=cutoffs["train_start"],
        end=cutoffs["latest_date"],
        universe_mask="in_bot1500",
    )
    assert isinstance(fg_df, pd.DataFrame)
    fg_df["date"] = pd.to_datetime(fg_df["date"]).dt.tz_localize(None)

    eq_meta = eq_df[["date", "code", "listed_days", "is_st", "exact_pit_fin_risk"]].copy()
    merged = fg_df.merge(eq_meta, on=["date", "code"], how="inner")
    del eq_df, eq_meta, fg_df

    dom = (
        (merged["listed_days"] >= 1095.0)
        & (~merged["is_st"].fillna(False).astype(bool))
        & (~merged["exact_pit_fin_risk"].fillna(False).astype(bool))
    )
    merged = merged.loc[dom].sort_values(["date", "code"], kind="mergesort").reset_index(drop=True)

    cal_ns = cal.values.astype("datetime64[ns]").astype(np.int64)
    piv_codes = np.asarray(list(ao_piv.columns), dtype=str)
    d_idx = np.searchsorted(cal_ns, merged["date"].values.astype("datetime64[ns]").astype(np.int64))
    c_idx = np.searchsorted(piv_codes, merged["code"].to_numpy(dtype=str))
    y5_vals = y5_piv.to_numpy(dtype=np.float32, copy=False)[d_idx, c_idx]
    y10_vals = y10_piv.to_numpy(dtype=np.float32, copy=False)[d_idx, c_idx]
    del ao_piv, ao_pos, y5_piv, y10_piv

    bundle_max_ts = pd.Timestamp(cutoffs["bundle_max_date"])
    keep_m = (merged["date"] <= bundle_max_ts).to_numpy()
    train_bundle_df = merged.loc[keep_m].reset_index(drop=True)
    y5_vals = y5_vals[keep_m]
    y10_vals = y10_vals[keep_m]
    del merged

    X_u8 = quantize_domain_features_u8(train_bundle_df, feat_cols)
    meta_out = pd.DataFrame(
        {
            "date": train_bundle_df["date"].values,
            "code": train_bundle_df["code"].astype(str).values,
            "in_bot400": train_bundle_df["in_bot400"].fillna(False).astype(bool).values,
            "in_bot800": train_bundle_df["in_bot800"].fillna(False).astype(bool).values,
            "y_5d_open": y5_vals,
            "y_10d_open": y10_vals,
        }
    )

    meta_buf = io.BytesIO()
    meta_out.to_parquet(meta_buf, index=False, compression="zstd", compression_level=9)

    npz_buf = io.BytesIO()
    np.savez(
        npz_buf,
        X_u8=X_u8,
        feat_cols=np.asarray(feat_cols, dtype=str),
        cal_dates=np.asarray([str(d.date()) for d in cal], dtype=str),
        meta_pq=np.frombuffer(meta_buf.getvalue(), dtype=np.uint8),
        cutoffs_json=np.asarray([json.dumps(cutoffs)], dtype=str),
    )
    comp = zlib.compress(npz_buf.getvalue(), level=6)
    print(
        f"[Prep] Built dynamic u8 HubStore live bundle (cutoff={cutoffs['train_cutoff']}, "
        f"latest={cutoffs['latest_date']}, purge={cutoffs['strict_td_purge_gap']}td): "
        f"rows={len(meta_out)}, feats={len(feat_cols)}, size={len(comp)/1e6:.2f} MB in {time.time()-t0:.1f}s",
        flush=True,
    )
    return comp, cutoffs, feat_cols


def train_live_fold_from_compressed_bundle(
    comp_bytes: bytes,
    out_models: Path,
    *,
    backend_label: str = "local-gpu",
    n_jobs: int = 8,
    min_purge_td: int = MIN_PURGE_TD,
) -> dict[str, Any]:
    """Train all 8 Focal LightGBM + GPU CatBoost models directly from compressed bundle bytes."""
    import lightgbm as lgb
    from catboost import CatBoostRegressor
    from catboost.utils import get_gpu_device_count
    from scipy.stats import rankdata

    t0 = time.time()
    has_gpu = int(get_gpu_device_count()) > 0
    print(f"[M1-Train:{backend_label}] GPU available={has_gpu}, gpu_count={get_gpu_device_count()}", flush=True)

    z = np.load(io.BytesIO(zlib.decompress(comp_bytes)), allow_pickle=False)
    X_u8 = z["X_u8"]
    feat_cols = [str(x) for x in z["feat_cols"].tolist()]
    cal_dates = pd.DatetimeIndex(pd.to_datetime([str(x) for x in z["cal_dates"].tolist()]))
    meta_df = pd.read_parquet(io.BytesIO(z["meta_pq"].tobytes()))
    meta_df["date"] = pd.to_datetime(meta_df["date"])

    if "cutoffs_json" in z:
        cutoffs = json.loads(str(z["cutoffs_json"][0]))
    else:
        cutoffs = compute_dynamic_m1_cutoffs(cal_dates, min_purge_td=min_purge_td)

    X_all = np.where(X_u8 == 0, np.nan, X_u8.astype(np.float32) / 250.0).astype(np.float32)
    dates_dt = pd.DatetimeIndex(meta_df["date"])
    dates_ns = dates_dt.asi8

    def _slices(dns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        chg = np.flatnonzero(dns[1:] != dns[:-1]) + 1
        return np.concatenate(([0], chg)), np.concatenate((chg, [len(dns)]))

    def cs_zscore_1d(dns: np.ndarray, arr: np.ndarray, clip: float = 3.5) -> np.ndarray:
        out = np.full(len(arr), np.nan, dtype=np.float32)
        st, en = _slices(dns)
        for s, e in zip(st, en):
            v = arr[s:e].astype(np.float64)
            fin = np.isfinite(v)
            if fin.sum() >= 5:
                mu = float(np.mean(v[fin]))
                sd = float(np.std(v[fin]))
                if sd > 1e-10:
                    zv = np.clip((v[fin] - mu) / sd, -clip, clip) if clip > 0 else (v[fin] - mu) / sd
                    out[s:e][fin] = zv.astype(np.float32)
                else:
                    out[s:e][fin] = 0.0
        return out

    y5_raw = meta_df["y_5d_open"].to_numpy(dtype=np.float32)
    y10_raw = meta_df["y_10d_open"].to_numpy(dtype=np.float32)

    z5 = cs_zscore_1d(dates_ns, y5_raw, clip=3.5)
    y5_asym = np.where(
        np.isfinite(z5), np.minimum(z5, 1.8) - 0.65 * (np.maximum(0.0, -z5) ** 1.5), np.nan
    ).astype(np.float32)
    z10 = cs_zscore_1d(dates_ns, y10_raw, clip=3.5)
    y10_ms = np.where(
        np.isfinite(z10), np.minimum(z10, 0.6) - 0.85 * (np.maximum(0.0, -z10) ** 1.4), np.nan
    ).astype(np.float32)

    cutoff_ts = pd.Timestamp(cutoffs["train_cutoff"])
    live_first_ts = pd.Timestamp(cutoffs["latest_date"])
    cut_pos = int(cal_dates.get_loc(cutoff_ts))
    live_pos = int(cal_dates.get_loc(live_first_ts))
    strict_td_gap_to_live = live_pos - cut_pos - 1
    cal_gap_to_live = int((live_first_ts - cutoff_ts).days)
    assert strict_td_gap_to_live >= min_purge_td, (
        f"Expected >={min_purge_td} td purge gap, got {strict_td_gap_to_live}"
    )

    va_e_i = cut_pos
    va_s_i = va_e_i - 85 + 1
    tr_e_i = va_s_i - 1 - min_purge_td
    while (cal_dates[va_s_i] - cal_dates[tr_e_i]).days < 22:
        tr_e_i -= 1
    tv_td_gap = va_s_i - tr_e_i - 1
    tv_cal_gap = int((cal_dates[va_s_i] - cal_dates[tr_e_i]).days)

    tr_cal_m = dates_dt <= cal_dates[tr_e_i]
    va_cal_m = (dates_dt >= cal_dates[va_s_i]) & (dates_dt <= cal_dates[va_e_i])
    full_live_m = dates_dt <= cutoff_ts

    print(
        f"[Split] calib_train={cutoffs['train_start']}..{cal_dates[tr_e_i].date()} "
        f"(gap={tv_td_gap}td/{tv_cal_gap}cal) -> "
        f"calib_valid={cal_dates[va_s_i].date()}..{cal_dates[va_e_i].date()} | "
        f"final_live_train={cutoffs['train_start']}..{cutoff_ts.date()} "
        f"(purge_to_{live_first_ts.date()}={strict_td_gap_to_live}td/{cal_gap_to_live}cal)",
        flush=True,
    )

    out_models.mkdir(parents=True, exist_ok=True)
    seeds = (42, 2024)
    model_files: list[dict[str, Any]] = []
    calib_preds_va: dict[str, np.ndarray] = {}

    va_idx_all = np.flatnonzero(va_cal_m)
    X_va_all = X_all[va_idx_all]
    va_dns_all = dates_ns[va_idx_all]

    for tgt_tag, y_arr in [("minesweep_10d", y10_ms), ("asym_5d", y5_asym)]:
        tr_i = np.flatnonzero(tr_cal_m & np.isfinite(y_arr))
        va_i = np.flatnonzero(va_cal_m & np.isfinite(y_arr))
        full_i = np.flatnonzero(full_live_m & np.isfinite(y_arr))

        y_tr64 = y_arr[tr_i].astype(np.float64)
        y_va64 = y_arr[va_i].astype(np.float64)
        y_full64 = y_arr[full_i].astype(np.float64)
        mad_tr = float(np.nanmedian(np.abs(y_tr64 - np.nanmedian(y_tr64))))
        alpha_tr = float(np.clip(1.5 * 1.4826 * mad_tr, 0.02, 0.30))
        mad_full = float(np.nanmedian(np.abs(y_full64 - np.nanmedian(y_full64))))
        alpha_full = float(np.clip(1.5 * 1.4826 * mad_full, 0.02, 0.30))

        lgb_va_pred = np.zeros(len(va_idx_all), dtype=np.float64)
        for sd in seeds:
            m_cal = lgb.LGBMRegressor(
                objective="huber",
                alpha=alpha_tr,
                metric="huber",
                learning_rate=0.045,
                num_leaves=31,
                max_depth=6,
                min_child_samples=200,
                max_bin=63,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.60,
                reg_alpha=15.0,
                reg_lambda=80.0,
                n_estimators=650,
                random_state=sd,
                n_jobs=n_jobs,
                force_col_wise=True,
                verbose=-1,
            )
            m_cal.fit(
                X_all[tr_i],
                y_tr64,
                eval_set=[(X_all[va_i], y_va64)],
                callbacks=[lgb.early_stopping(45, verbose=False)],
            )
            bi = int(max(120, min(650, round((m_cal.best_iteration_ or 300) * 1.05))))
            lgb_va_pred += m_cal.predict(X_va_all) / len(seeds)
            del m_cal

            m_full = lgb.LGBMRegressor(
                objective="huber",
                alpha=alpha_full,
                metric="huber",
                learning_rate=0.045,
                num_leaves=31,
                max_depth=6,
                min_child_samples=200,
                max_bin=63,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.60,
                reg_alpha=15.0,
                reg_lambda=80.0,
                n_estimators=bi,
                random_state=sd,
                n_jobs=n_jobs,
                force_col_wise=True,
                verbose=-1,
            )
            m_full.fit(X_all[full_i], y_full64)
            fn_lgb = f"focal_lgb_{tgt_tag}_s{sd}.txt"
            fp_lgb = out_models / fn_lgb
            m_full.booster_.save_model(str(fp_lgb))
            model_files.append(
                {
                    "file": fn_lgb,
                    "family": "lightgbm",
                    "target": tgt_tag,
                    "seed": sd,
                    "n_trees": bi,
                    "sha256": hashlib.sha256(fp_lgb.read_bytes()).hexdigest(),
                    "size_bytes": int(fp_lgb.stat().st_size),
                }
            )
            del m_full
        calib_preds_va[f"focal_lgb_{tgt_tag}"] = lgb_va_pred

        cat_va_pred = np.zeros(len(va_idx_all), dtype=np.float64)
        for sd in seeds:
            kw_base = dict(
                loss_function="RMSE",
                eval_metric="RMSE",
                learning_rate=0.045,
                depth=6,
                border_count=32,
                l2_leaf_reg=15.0,
                random_strength=1.5,
                bootstrap_type="Bernoulli",
                subsample=0.8,
                random_seed=sd,
                allow_writing_files=False,
                verbose=False,
                task_type="GPU" if has_gpu else "CPU",
            )
            m_cal = CatBoostRegressor(iterations=900, **kw_base)
            m_cal.fit(
                X_all[tr_i],
                y_arr[tr_i].astype(np.float32),
                eval_set=(X_all[va_i], y_arr[va_i].astype(np.float32)),
                early_stopping_rounds=60,
                verbose=False,
            )
            bi_c = int(max(150, min(900, round((m_cal.get_best_iteration() or 400) * 1.05))))
            cat_va_pred += np.asarray(m_cal.predict(X_va_all), dtype=np.float64) / len(seeds)
            del m_cal

            m_full = CatBoostRegressor(iterations=bi_c, **kw_base)
            m_full.fit(X_all[full_i], y_arr[full_i].astype(np.float32), verbose=False)
            fn_cat = f"focal_cat_{tgt_tag}_s{sd}.cbm"
            fp_cat = out_models / fn_cat
            m_full.save_model(str(fp_cat))
            model_files.append(
                {
                    "file": fn_cat,
                    "family": "catboost",
                    "target": tgt_tag,
                    "seed": sd,
                    "n_trees": bi_c,
                    "sha256": hashlib.sha256(fp_cat.read_bytes()).hexdigest(),
                    "size_bytes": int(fp_cat.stat().st_size),
                }
            )
            del m_full
        calib_preds_va[f"focal_cat_{tgt_tag}"] = cat_va_pred
        print(f"  [Fit] Completed {tgt_tag} (LGB + GPU CatBoost, 2 seeds each)", flush=True)

    z_va = {
        k: np.nan_to_num(cs_zscore_1d(va_dns_all, v, clip=3.0), nan=0.0)
        for k, v in calib_preds_va.items()
    }
    blend_va = sum(z_va.values()) / float(len(z_va))
    y10_va = y10_raw[va_idx_all]
    b400_va = meta_df["in_bot400"].to_numpy(dtype=bool)[va_idx_all]
    keep = b400_va & np.isfinite(blend_va) & np.isfinite(y10_va)
    dk, sk, yk = va_dns_all[keep], blend_va[keep], y10_va[keep]
    st_k, en_k = _slices(dk)
    ics: list[float] = []
    for s, e in zip(st_k, en_k):
        if e - s >= 25:
            sr, yr = rankdata(sk[s:e]), rankdata(yk[s:e])
            sc, yc = sr - sr.mean(), yr - yr.mean()
            den = math.sqrt(float(np.dot(sc, sc) * np.dot(yc, yc)))
            if den > 1e-12:
                ics.append(float(np.dot(sc, yc) / den))
    val_ic_bot400 = round(float(np.mean(ics)), 4) if ics else 0.0
    print(f"[Validation] Purged Bot400 10d Rank IC = {val_ic_bot400:+.4f} ({len(ics)} days)", flush=True)

    trained_at_iso = datetime.now(timezone.utc).isoformat()
    live_meta = {
        "schema_version": "micro_m1_focal_live_v2",
        "strategy_key": "micro_m1_focal_k6_etf",
        "trained_at": trained_at_iso,
        "trained_at_utc": trained_at_iso,
        "backend": backend_label,
        "trained_on_gpu": has_gpu,
        "train_start": cutoffs["train_start"],
        "train_cutoff": cutoffs["train_cutoff"],
        "train_end": cutoffs["train_cutoff"],
        "latest_date": cutoffs["latest_date"],
        "first_valid_live_score_date": cutoffs["latest_date"],
        "strict_td_purge_gap": strict_td_gap_to_live,
        "cal_day_purge_gap": cal_gap_to_live,
        "internal_calib_train_end": str(cal_dates[tr_e_i].date()),
        "internal_calib_valid_start": str(cal_dates[va_s_i].date()),
        "internal_calib_valid_end": str(cal_dates[va_e_i].date()),
        "internal_calib_td_gap": tv_td_gap,
        "internal_calib_bot400_10d_rank_ic": val_ic_bot400,
        "domain_filter": "in_bot1500 & (listed_days >= 1095) & (~is_st) & (~exact_pit_fin_risk)",
        "feature_normalization": "per_date_cs_rank_u8_1_250_div_250",
        "n_features": len(feat_cols),
        "feature_cols": feat_cols,
        "blend_components": [
            "focal_lgb_minesweep_10d",
            "focal_cat_minesweep_10d",
            "focal_lgb_asym_5d",
            "focal_cat_asym_5d",
        ],
        "models": model_files,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_models / "live_meta.json").write_text(json.dumps(live_meta, indent=2), encoding="utf-8")
    print(f"[M1-Train:{backend_label}] Exported {len(model_files)} models + live_meta.json in {time.time()-t0:.1f}s", flush=True)
    return live_meta


REMOTE_TRAINER_CODE_TEMPLATE = r'''
import hashlib, io, json, math, pathlib, subprocess, sys, time, zlib
from datetime import datetime, timezone
import numpy as np
import pandas as pd

p = pathlib.Path(__REMOTE_DIR_ABS__)
status_p = p / __STATUS_NAME__
try:
    t0 = time.time()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lightgbm", "catboost", "pyarrow", "scipy"], check=True)
    import lightgbm as lgb
    from catboost import CatBoostRegressor
    from catboost.utils import get_gpu_device_count
    from scipy.stats import rankdata

    has_gpu = int(get_gpu_device_count()) > 0
    print(f"[Colab-GPU] GPU available={has_gpu}, gpu_count={get_gpu_device_count()}", flush=True)

    raw_comp = b"".join((p / f"live_m1_part_{i:03d}.bin").read_bytes() for i in range(__N_PARTS__))
    z = np.load(io.BytesIO(zlib.decompress(raw_comp)), allow_pickle=False)
    X_u8 = z["X_u8"]
    feat_cols = [str(x) for x in z["feat_cols"].tolist()]
    cal_dates = pd.DatetimeIndex(pd.to_datetime([str(x) for x in z["cal_dates"].tolist()]))
    meta_df = pd.read_parquet(io.BytesIO(z["meta_pq"].tobytes()))
    meta_df["date"] = pd.to_datetime(meta_df["date"])

    X_all = np.where(X_u8 == 0, np.nan, X_u8.astype(np.float32) / 250.0).astype(np.float32)
    dates_dt = pd.DatetimeIndex(meta_df["date"])
    dates_ns = dates_dt.asi8

    def _slices(dns):
        chg = np.flatnonzero(dns[1:] != dns[:-1]) + 1
        return np.concatenate(([0], chg)), np.concatenate((chg, [len(dns)]))

    def cs_zscore_1d(dns, arr, clip=3.5):
        out = np.full(len(arr), np.nan, dtype=np.float32)
        st, en = _slices(dns)
        for s, e in zip(st, en):
            v = arr[s:e].astype(np.float64)
            fin = np.isfinite(v)
            if fin.sum() >= 5:
                mu = float(np.mean(v[fin]))
                sd = float(np.std(v[fin]))
                if sd > 1e-10:
                    zv = np.clip((v[fin] - mu) / sd, -clip, clip) if clip > 0 else (v[fin] - mu) / sd
                    out[s:e][fin] = zv.astype(np.float32)
                else:
                    out[s:e][fin] = 0.0
        return out

    y5_raw = meta_df["y_5d_open"].to_numpy(dtype=np.float32)
    y10_raw = meta_df["y_10d_open"].to_numpy(dtype=np.float32)

    z5 = cs_zscore_1d(dates_ns, y5_raw, clip=3.5)
    y5_asym = np.where(np.isfinite(z5), np.minimum(z5, 1.8) - 0.65 * (np.maximum(0.0, -z5) ** 1.5), np.nan).astype(np.float32)
    z10 = cs_zscore_1d(dates_ns, y10_raw, clip=3.5)
    y10_ms = np.where(np.isfinite(z10), np.minimum(z10, 0.6) - 0.85 * (np.maximum(0.0, -z10) ** 1.4), np.nan).astype(np.float32)

    cutoff_str = __TRAIN_CUTOFF__
    latest_str = __LATEST_DATE__
    train_start_str = __TRAIN_START__
    backend_label = __BACKEND_LABEL__
    cutoff_ts = pd.Timestamp(cutoff_str)
    live_first_ts = pd.Timestamp(latest_str)
    cut_pos = int(cal_dates.get_loc(cutoff_ts))
    live_pos = int(cal_dates.get_loc(live_first_ts))
    strict_td_gap_to_live = live_pos - cut_pos - 1
    cal_gap_to_live = int((live_first_ts - cutoff_ts).days)
    assert strict_td_gap_to_live >= 16, f"Expected >=16 td purge gap, got {strict_td_gap_to_live}"

    va_e_i = cut_pos
    va_s_i = va_e_i - 85 + 1
    tr_e_i = va_s_i - 1 - 16
    while (cal_dates[va_s_i] - cal_dates[tr_e_i]).days < 22:
        tr_e_i -= 1
    tv_td_gap = va_s_i - tr_e_i - 1
    tv_cal_gap = int((cal_dates[va_s_i] - cal_dates[tr_e_i]).days)

    tr_cal_m = dates_dt <= cal_dates[tr_e_i]
    va_cal_m = (dates_dt >= cal_dates[va_s_i]) & (dates_dt <= cal_dates[va_e_i])
    full_live_m = dates_dt <= cutoff_ts

    print(
        f"[Split] calib_train={train_start_str}..{cal_dates[tr_e_i].date()} (gap={tv_td_gap}td/{tv_cal_gap}cal) -> "
        f"calib_valid={cal_dates[va_s_i].date()}..{cal_dates[va_e_i].date()} | "
        f"final_live_train={train_start_str}..{cutoff_str} (purge_to_{latest_str}={strict_td_gap_to_live}td/{cal_gap_to_live}cal)",
        flush=True,
    )

    out_models = p / "exported_models"
    out_models.mkdir(parents=True, exist_ok=True)
    seeds = (42, 2024)
    model_files = []
    calib_preds_va = {}

    va_idx_all = np.flatnonzero(va_cal_m)
    X_va_all = X_all[va_idx_all]
    va_dns_all = dates_ns[va_idx_all]

    for tgt_tag, y_arr in [("minesweep_10d", y10_ms), ("asym_5d", y5_asym)]:
        tr_i = np.flatnonzero(tr_cal_m & np.isfinite(y_arr))
        va_i = np.flatnonzero(va_cal_m & np.isfinite(y_arr))
        full_i = np.flatnonzero(full_live_m & np.isfinite(y_arr))

        y_tr64 = y_arr[tr_i].astype(np.float64)
        y_va64 = y_arr[va_i].astype(np.float64)
        y_full64 = y_arr[full_i].astype(np.float64)
        mad_tr = float(np.nanmedian(np.abs(y_tr64 - np.nanmedian(y_tr64))))
        alpha_tr = float(np.clip(1.5 * 1.4826 * mad_tr, 0.02, 0.30))
        mad_full = float(np.nanmedian(np.abs(y_full64 - np.nanmedian(y_full64))))
        alpha_full = float(np.clip(1.5 * 1.4826 * mad_full, 0.02, 0.30))

        lgb_va_pred = np.zeros(len(va_idx_all), dtype=np.float64)
        for sd in seeds:
            m_cal = lgb.LGBMRegressor(
                objective="huber", alpha=alpha_tr, metric="huber",
                learning_rate=0.045, num_leaves=31, max_depth=6, min_child_samples=200,
                max_bin=63, subsample=0.8, subsample_freq=1, colsample_bytree=0.60,
                reg_alpha=15.0, reg_lambda=80.0, n_estimators=650,
                random_state=sd, n_jobs=8, force_col_wise=True, verbose=-1,
            )
            m_cal.fit(X_all[tr_i], y_tr64, eval_set=[(X_all[va_i], y_va64)], callbacks=[lgb.early_stopping(45, verbose=False)])
            bi = int(max(120, min(650, round((m_cal.best_iteration_ or 300) * 1.05))))
            lgb_va_pred += m_cal.predict(X_va_all) / len(seeds)
            del m_cal

            m_full = lgb.LGBMRegressor(
                objective="huber", alpha=alpha_full, metric="huber",
                learning_rate=0.045, num_leaves=31, max_depth=6, min_child_samples=200,
                max_bin=63, subsample=0.8, subsample_freq=1, colsample_bytree=0.60,
                reg_alpha=15.0, reg_lambda=80.0, n_estimators=bi,
                random_state=sd, n_jobs=8, force_col_wise=True, verbose=-1,
            )
            m_full.fit(X_all[full_i], y_full64)
            fn_lgb = f"focal_lgb_{tgt_tag}_s{sd}.txt"
            m_full.booster_.save_model(str(out_models / fn_lgb))
            model_files.append({"file": fn_lgb, "family": "lightgbm", "target": tgt_tag, "seed": sd, "n_trees": bi})
            del m_full
        calib_preds_va[f"focal_lgb_{tgt_tag}"] = lgb_va_pred

        cat_va_pred = np.zeros(len(va_idx_all), dtype=np.float64)
        for sd in seeds:
            kw_base = dict(
                loss_function="RMSE", eval_metric="RMSE",
                learning_rate=0.045, depth=6, border_count=32,
                l2_leaf_reg=15.0, random_strength=1.5,
                bootstrap_type="Bernoulli", subsample=0.8,
                random_seed=sd, allow_writing_files=False, verbose=False,
                task_type="GPU" if has_gpu else "CPU",
            )
            m_cal = CatBoostRegressor(iterations=900, **kw_base)
            m_cal.fit(X_all[tr_i], y_arr[tr_i].astype(np.float32), eval_set=(X_all[va_i], y_arr[va_i].astype(np.float32)), early_stopping_rounds=60, verbose=False)
            bi_c = int(max(150, min(900, round((m_cal.get_best_iteration() or 400) * 1.05))))
            cat_va_pred += np.asarray(m_cal.predict(X_va_all), dtype=np.float64) / len(seeds)
            del m_cal

            m_full = CatBoostRegressor(iterations=bi_c, **kw_base)
            m_full.fit(X_all[full_i], y_arr[full_i].astype(np.float32), verbose=False)
            fn_cat = f"focal_cat_{tgt_tag}_s{sd}.cbm"
            m_full.save_model(str(out_models / fn_cat))
            model_files.append({"file": fn_cat, "family": "catboost", "target": tgt_tag, "seed": sd, "n_trees": bi_c})
            del m_full
        calib_preds_va[f"focal_cat_{tgt_tag}"] = cat_va_pred
        print(f"  [Fit] Completed {tgt_tag} (LGB + GPU CatBoost, 2 seeds each)", flush=True)

    z_va = {k: np.nan_to_num(cs_zscore_1d(va_dns_all, v, clip=3.0), nan=0.0) for k, v in calib_preds_va.items()}
    blend_va = sum(z_va.values()) / float(len(z_va))
    y10_va = y10_raw[va_idx_all]
    b400_va = meta_df["in_bot400"].to_numpy(dtype=bool)[va_idx_all]
    keep = b400_va & np.isfinite(blend_va) & np.isfinite(y10_va)
    dk, sk, yk = va_dns_all[keep], blend_va[keep], y10_va[keep]
    st_k, en_k = _slices(dk)
    ics = []
    for s, e in zip(st_k, en_k):
        if e - s >= 25:
            sr, yr = rankdata(sk[s:e]), rankdata(yk[s:e])
            sc, yc = sr - sr.mean(), yr - yr.mean()
            den = math.sqrt(float(np.dot(sc, sc) * np.dot(yc, yc)))
            if den > 1e-12:
                ics.append(float(np.dot(sc, yc) / den))
    val_ic_bot400 = round(float(np.mean(ics)), 4) if ics else 0.0
    print(f"[Validation] Purged Bot400 10d Rank IC = {val_ic_bot400:+.4f} ({len(ics)} days)", flush=True)

    trained_at_iso = datetime.now(timezone.utc).isoformat()
    live_meta = {
        "schema_version": "micro_m1_focal_live_v2",
        "strategy_key": "micro_m1_focal_k6_etf",
        "trained_at": trained_at_iso,
        "trained_at_utc": trained_at_iso,
        "backend": backend_label,
        "trained_on_gpu": has_gpu,
        "train_start": train_start_str,
        "train_cutoff": cutoff_str,
        "train_end": cutoff_str,
        "latest_date": latest_str,
        "first_valid_live_score_date": latest_str,
        "strict_td_purge_gap": strict_td_gap_to_live,
        "cal_day_purge_gap": cal_gap_to_live,
        "internal_calib_train_end": str(cal_dates[tr_e_i].date()),
        "internal_calib_valid_start": str(cal_dates[va_s_i].date()),
        "internal_calib_valid_end": str(cal_dates[va_e_i].date()),
        "internal_calib_td_gap": tv_td_gap,
        "internal_calib_bot400_10d_rank_ic": val_ic_bot400,
        "domain_filter": "in_bot1500 & (listed_days >= 1095) & (~is_st) & (~exact_pit_fin_risk)",
        "feature_normalization": "per_date_cs_rank_u8_1_250_div_250",
        "n_features": len(feat_cols),
        "feature_cols": feat_cols,
        "blend_components": [
            "focal_lgb_minesweep_10d",
            "focal_cat_minesweep_10d",
            "focal_lgb_asym_5d",
            "focal_cat_asym_5d",
        ],
        "models": model_files,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_models / "live_meta.json").write_text(json.dumps(live_meta, indent=2), encoding="utf-8")
    status_p.write_text(json.dumps({"status": "ok", "rc": 0, "files": [m["file"] for m in model_files] + ["live_meta.json"]}))
    print(f"[Colab-GPU] Exported {len(model_files)} model files + live_meta.json in {time.time()-t0:.1f}s", flush=True)
except Exception as e:
    status_p.write_text(json.dumps({"status": "err", "rc": 1, "error": str(e)}))
    raise
'''


def verify_local_inference(
    model_dir: Path,
    hub_root: Path = HUB_ROOT_DEFAULT,
    target_date: str | None = None,
) -> dict[str, Any]:
    """Smoke-verify `< 1s` local inference of exported `.txt`/`.cbm` weights on latest date."""
    import lightgbm as lgb
    from catboost import CatBoostRegressor

    t0 = time.time()
    meta = json.loads((model_dir / "live_meta.json").read_text(encoding="utf-8"))
    feat_cols: list[str] = list(meta["feature_cols"])
    score_date = target_date or meta.get("latest_date") or meta.get("first_valid_live_score_date")
    if not score_date:
        raise ValueError("Missing latest_date in live_meta.json for smoke verification")
    hs = HubStore(hub_root)

    fg_1d = hs.load_features(
        columns=feat_cols + ["in_bot400", "in_bot800", "in_bot1500"],
        start=score_date,
        end=score_date,
        universe_mask="in_bot1500",
    )
    eq_1d = hs.load_bars(
        "equities",
        columns=["listed_days", "is_st", "exact_pit_fin_risk", "amount_yuan", "raw_close", "circ_mv"],
        start=score_date,
        end=score_date,
    )
    df = fg_1d.merge(eq_1d, on=["date", "code"], how="inner")
    dom = (
        (df["listed_days"] >= 1095.0)
        & (~df["is_st"].fillna(False).astype(bool))
        & (~df["exact_pit_fin_risk"].fillna(False).astype(bool))
    )
    df = df.loc[dom].sort_values(["date", "code"], kind="mergesort").reset_index(drop=True)
    X_u8 = quantize_domain_features_u8(df, feat_cols)
    X = np.where(X_u8 == 0, np.nan, X_u8.astype(np.float32) / 250.0).astype(np.float32)

    comp_preds: dict[str, np.ndarray] = {}
    for comp in meta["blend_components"]:
        comp_models = [
            m
            for m in meta["models"]
            if f"focal_{'lgb' if m['family'] == 'lightgbm' else 'cat'}_{m['target']}" == comp
        ]
        acc = np.zeros(len(df), dtype=np.float64)
        for m in comp_models:
            fp = model_dir / m["file"]
            if m["family"] == "lightgbm":
                bst = lgb.Booster(model_file=str(fp))
                acc += bst.predict(X) / len(comp_models)
            else:
                cb = CatBoostRegressor()
                cb.load_model(str(fp))
                acc += np.asarray(cb.predict(X), dtype=np.float64) / len(comp_models)
        mu = float(np.mean(acc))
        sd = float(np.std(acc))
        comp_preds[comp] = np.clip((acc - mu) / max(sd, 1e-10), -3.0, 3.0)

    blend = sum(comp_preds.values()) / float(len(comp_preds))
    el_sec = round(time.time() - t0, 3)
    assert len(df) >= 800 and np.all(np.isfinite(blend)), f"Invalid live predictions on {score_date}!"
    print(
        f"[Verify-Local] {score_date} live inference OK in {el_sec:.3f}s: n_scored={len(df)}, "
        f"score_range=[{blend.min():+.3f}, {blend.max():+.3f}]",
        flush=True,
    )
    return {"date": score_date, "n_scored": int(len(df)), "inference_sec": el_sec}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Fit & Export Live M1 Focal Ensemble on GPU")
    ap.add_argument("--hub-root", default=str(HUB_ROOT_DEFAULT))
    ap.add_argument("--out-dir", default="", help="Output model dir (default: <hub-root>/models/micro_m1_focal_live)")
    ap.add_argument("--local-gpu", action="store_true", help="Train directly on local CUDA / win-gpu")
    ap.add_argument("--colab-auto", action="store_true", help="Train on Colab GPU (auto-provision & auto-delete)")
    ap.add_argument("--gpu-order", default=",".join(DEFAULT_GPU_FALLBACK_ORDER))
    ap.add_argument("--backend-label", default="", help="Backend label stamped into live_meta.json")
    ap.add_argument("--bundle-path", default="", help="Pre-built compressed bundle path (for win-gpu worker)")
    ap.add_argument("--build-bundle-only", default="", help="Write compressed bundle to this path and exit")
    ap.add_argument("--skip-local-smoke", action="store_true", help="Skip HubStore local smoke verification")
    ap.add_argument("--verify-only", action="store_true", help="Only run local smoke check on --out-dir")
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true", help="Compute dynamic cutoffs and exit without training")
    return ap.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    hub_root = Path(args.hub_root).expanduser()
    out_dir = Path(args.out_dir).expanduser() if args.out_dir else (hub_root / "models" / "micro_m1_focal_live")

    if args.verify_only:
        smoke = verify_local_inference(out_dir, hub_root)
        meta_path = out_dir / "live_meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["local_smoke"] = smoke
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return 0

    if args.dry_run:
        hs = HubStore(hub_root)
        eq_dates = hs.load_bars("equities", columns=["raw_close"], start="2019-01-02")
        cal = pd.DatetimeIndex(np.sort(pd.to_datetime(eq_dates["date"]).dt.tz_localize(None).unique()))
        cutoffs = compute_dynamic_m1_cutoffs(cal)
        print(
            json.dumps(
                {
                    "ok": True,
                    "dry_run": True,
                    "hub_root": str(hub_root),
                    "out_dir": str(out_dir),
                    "cutoffs": cutoffs,
                },
                indent=2,
            ),
            flush=True,
        )
        return 0

    if args.build_bundle_only:
        bundle_bytes, cutoffs, _ = build_hub_live_training_bundle(hub_root)
        dst = Path(args.build_bundle_only).expanduser()
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(bundle_bytes)
        dst.with_suffix(".cutoffs.json").write_text(json.dumps(cutoffs, indent=2), encoding="utf-8")
        return 0

    if args.local_gpu:
        backend = args.backend_label or "local-cuda"
        if args.bundle_path:
            bundle_bytes = Path(args.bundle_path).expanduser().read_bytes()
        else:
            bundle_bytes, _, _ = build_hub_live_training_bundle(hub_root)
        meta = train_live_fold_from_compressed_bundle(
            bundle_bytes,
            out_dir,
            backend_label=backend,
            n_jobs=args.n_jobs,
        )
        if not args.skip_local_smoke and hub_root.is_dir():
            meta["local_smoke"] = verify_local_inference(out_dir, hub_root, target_date=meta["latest_date"])
            (out_dir / "live_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return 0

    # Default / --colab-auto: Unattended Colab GPU via ColabAutoRuntime (ironclad DELETE in finally)
    # Download & verify into an isolated TemporaryDirectory first so partial downloads never corrupt out_dir.
    bundle_bytes, cutoffs, _ = build_hub_live_training_bundle(hub_root)
    backend = args.backend_label or "colab-gpu"
    gpu_order = [g.strip() for g in args.gpu_order.split(",") if g.strip()]

    with tempfile.TemporaryDirectory() as td:
        stage_dir = Path(td)
        with ColabAutoRuntime(gpu_order=gpu_order) as rt:
            sess = rt.session()
            prefix = colab_detect_prefix(rt, sess)
            remote_rel = f"{prefix}/{REMOTE_DIR_NAME}" if prefix else REMOTE_DIR_NAME
            remote_abs = f"/content/{REMOTE_DIR_NAME}"
            colab_ensure_dir(rt, sess, remote_rel)
            print(f"[Colab] Connected to {rt.accelerator} runtime (remote_dir={REMOTE_DIR_NAME})", flush=True)

            n_parts = colab_upload_bytes_parallel(
                rt,
                remote_rel,
                bundle_bytes,
                prefix_name="live_m1_part",
                part_bytes=3 * 1024 * 1024,
                max_workers=8,
            )
            status_name = f".status_live_{uuid.uuid4().hex[:8]}.json"
            remote_code = (
                REMOTE_TRAINER_CODE_TEMPLATE
                .replace("__REMOTE_DIR_ABS__", repr(remote_abs))
                .replace("__STATUS_NAME__", repr(status_name))
                .replace("__N_PARTS__", str(n_parts))
                .replace("__TRAIN_CUTOFF__", repr(cutoffs["train_cutoff"]))
                .replace("__LATEST_DATE__", repr(cutoffs["latest_date"]))
                .replace("__TRAIN_START__", repr(cutoffs["train_start"]))
                .replace("__BACKEND_LABEL__", repr(backend))
            )
            rc = colab_run_kernel_code(
                rt,
                sess,
                remote_code,
                status_rel_path=f"{remote_rel}/{status_name}",
                timeout_sec=1800,
            )
            if rc != 0:
                raise SystemExit(f"Colab live M1 training failed (rc={rc})")

            colab_download_file(rt, sess, f"{remote_rel}/exported_models/live_meta.json", stage_dir / "live_meta.json")
            meta = json.loads((stage_dir / "live_meta.json").read_text(encoding="utf-8"))
            for m in meta["models"]:
                fn = m["file"]
                dst_p = stage_dir / fn
                colab_download_file(rt, sess, f"{remote_rel}/exported_models/{fn}", dst_p)
                if not dst_p.is_file() or dst_p.stat().st_size == 0:
                    raise RuntimeError(f"Downloaded M1 model file missing or empty: {fn}")
                m["sha256"] = hashlib.sha256(dst_p.read_bytes()).hexdigest()
                m["size_bytes"] = int(dst_p.stat().st_size)

        if not args.skip_local_smoke:
            meta["local_smoke"] = verify_local_inference(stage_dir, hub_root, target_date=meta["latest_date"])
        (stage_dir / "live_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        out_dir.mkdir(parents=True, exist_ok=True)
        for item in stage_dir.iterdir():
            if item.is_file():
                tmp_dst = out_dir / f".{item.name}.tmp.{os.getpid()}"
                shutil.copy2(item, tmp_dst)
                os.replace(tmp_dst, out_dir / item.name)
    print(f"[Done] Live production M1 weights saved & verified at {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
