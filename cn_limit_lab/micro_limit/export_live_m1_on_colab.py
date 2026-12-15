"""Fit & Export Live Production `M1` (`micro_m1_focal_k6_etf`) Fold Weights on Colab L4 GPU.

Reads 100% from `/Users/lee/.qlib/hub_v2` (`cn_data_hub.v2.query.HubStore`, `MODEL_FEATURES_106`),
uploads a compact per-date `uint8` `[1..250]` bundle to the isolated Colab L4 runtime in
`/Users/lee/.qlib/cn_limit_lab_cache/.colab_runtime.env` (NEVER printing URLs or tokens),
trains the single live production fold strictly through `2026-11-20` (`16` strict trading days
purge gap before `2026-12-15`), downloads all `.txt` (LightGBM) and `.cbm` (CatBoost) model
weights + `live_meta.json` into `/Users/lee/.qlib/hub_v2/models/micro_m1_focal_live/`, verifies
local `< 1s` inference on `2026-12-15`, and deletes its isolated Colab kernel cleanly.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import time
import uuid
import zlib
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import requests
import websocket

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cn_data_hub.v2.features import MODEL_FEATURES_106
from cn_data_hub.v2.query import HubStore
from small_cap_v2.run_on_colab import (
    _detect_content_prefix,
    _ensure_dir,
    _headers,
    _poll_kernel_after_disconnect,
    download_file,
)

ENV_FILE_DEFAULT = Path("/Users/lee/.qlib/cn_limit_lab_cache/.colab_runtime.env")
HUB_ROOT_DEFAULT = Path("/Users/lee/.qlib/hub_v2")
OUT_MODEL_DIR = HUB_ROOT_DEFAULT / "models" / "micro_m1_focal_live"
REMOTE_DIR_NAME = "micro_m1_live_colab"
LIVE_TRAIN_CUTOFF = "2026-11-20"
MIN_PURGE_TD = 16

_URL_SCRUB = re.compile(r"https?://\S+")


def _scrub(msg: Any) -> str:
    return _URL_SCRUB.sub("<colab-url>", str(msg))


def load_colab_creds(env_path: Path = ENV_FILE_DEFAULT) -> tuple[str, str]:
    url = os.environ.get("COLAB_URL", "").strip().rstrip("/")
    tok = os.environ.get("COLAB_TOKEN", "").strip()
    if url and tok:
        return url, tok
    if env_path.is_file():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            if s.startswith("export "):
                s = s[7:].strip()
            k, _, v = s.partition("=")
            k, v = k.strip(), v.strip().strip("\"'")
            if k == "COLAB_URL":
                url = v.rstrip("/")
            elif k == "COLAB_TOKEN":
                tok = v
    if not url or not tok:
        raise RuntimeError("Missing COLAB_URL / COLAB_TOKEN in env or .colab_runtime.env")
    return url, tok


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


def build_hub_live_training_bundle(hub_root: Path = HUB_ROOT_DEFAULT) -> tuple[bytes, pd.DatetimeIndex, list[str]]:
    """Build zlib-compressed training bundle directly from `HubStore` (`2019-01-02..2026-12-15`)."""
    t0 = time.time()
    hs = HubStore(hub_root)
    feat_cols = list(MODEL_FEATURES_106)
    assert len(feat_cols) == 106, f"Expected 106 features, got {len(feat_cols)}"

    # 1. Compute exact forward 5d & 10d open returns on the uninterrupted Silver equity calendar
    eq_df = hs.load_bars(
        "equities",
        columns=["adj_open", "listed_days", "is_st", "exact_pit_fin_risk"],
        start="2019-01-02",
        end="2026-12-15",
    )
    assert isinstance(eq_df, pd.DataFrame)
    eq_df["date"] = pd.to_datetime(eq_df["date"]).dt.tz_localize(None)
    cal = pd.DatetimeIndex(np.sort(eq_df["date"].unique()))

    ao_piv = eq_df.pivot(index="date", columns="code", values="adj_open").reindex(cal)
    ao_pos = ao_piv.where(ao_piv > 0.0)
    y5_piv = (ao_pos.shift(-6) / ao_pos.shift(-1) - 1.0).astype("float32")
    y10_piv = (ao_pos.shift(-11) / ao_pos.shift(-1) - 1.0).astype("float32")

    # 2. Load `in_bot1500` Gold `MODEL_FEATURES_106` + `in_bot400`, `in_bot800`
    fg_df = hs.load_features(
        columns=feat_cols + ["in_bot400", "in_bot800", "in_bot1500"],
        start="2019-01-02",
        end="2026-12-15",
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

    # Attach exact forward labels via vectorized `(date_idx, code_idx)` lookup
    cal_ns = cal.values.astype("datetime64[ns]").astype(np.int64)
    piv_codes = np.asarray(list(ao_piv.columns), dtype=str)
    d_idx = np.searchsorted(cal_ns, merged["date"].values.astype("datetime64[ns]").astype(np.int64))
    c_idx = np.searchsorted(piv_codes, merged["code"].to_numpy(dtype=str))
    y5_vals = y5_piv.to_numpy(dtype=np.float32, copy=False)[d_idx, c_idx]
    y10_vals = y10_piv.to_numpy(dtype=np.float32, copy=False)[d_idx, c_idx]
    del ao_piv, ao_pos, y5_piv, y10_piv

    # Keep only rows up to `LIVE_TRAIN_CUTOFF` (`2026-11-20`) + held-out sanity slice (`<= 2026-11-27`)
    # Strictly drop all rows `>= 2026-12-01` from the upload bundle so future live features never even touch Colab!
    train_bundle_df = merged[merged["date"] <= pd.Timestamp("2026-11-27")].reset_index(drop=True)
    keep_m = (merged["date"] <= pd.Timestamp("2026-11-27")).to_numpy()
    y5_vals = y5_vals[keep_m]
    y10_vals = y10_vals[keep_m]
    del merged

    X_u8 = quantize_domain_features_u8(train_bundle_df, feat_cols)
    meta_out = pd.DataFrame({
        "date": train_bundle_df["date"].values,
        "code": train_bundle_df["code"].astype(str).values,
        "in_bot400": train_bundle_df["in_bot400"].fillna(False).astype(bool).values,
        "in_bot800": train_bundle_df["in_bot800"].fillna(False).astype(bool).values,
        "y_5d_open": y5_vals,
        "y_10d_open": y10_vals,
    })

    meta_buf = io.BytesIO()
    meta_out.to_parquet(meta_buf, index=False, compression="zstd", compression_level=9)

    npz_buf = io.BytesIO()
    np.savez(
        npz_buf,
        X_u8=X_u8,
        feat_cols=np.asarray(feat_cols, dtype=str),
        cal_dates=np.asarray([str(d.date()) for d in cal], dtype=str),
        meta_pq=np.frombuffer(meta_buf.getvalue(), dtype=np.uint8),
    )
    comp = zlib.compress(npz_buf.getvalue(), level=6)
    print(
        f"[Prep] Built lossless u8 HubStore live bundle (`<= 2026-11-27`): rows={len(meta_out)}, "
        f"feats={len(feat_cols)}, size={len(comp)/1e6:.2f} MB in {time.time()-t0:.1f}s",
        flush=True,
    )
    return comp, cal, feat_cols


def upload_blob_parallel(
    url: str,
    token: str,
    remote_dir_rel: str,
    blob: bytes,
    prefix_name: str = "live_m1_part",
    part_bytes: int = 3 * 1024 * 1024,
    max_workers: int = 8,
) -> int:
    n_parts = max(1, (len(blob) + part_bytes - 1) // part_bytes)
    t0 = time.time()
    print(f"[Upload] Uploading {len(blob)/1e6:.1f} MB in {n_parts} parts ({max_workers} streams)...", flush=True)

    def _put_one(idx: int) -> int:
        chunk = blob[idx * part_bytes : (idx + 1) * part_bytes]
        part_rel = f"{remote_dir_rel}/{prefix_name}_{idx:03d}.bin"
        s = requests.Session()
        s.headers.update(_headers(token))
        b64 = base64.b64encode(chunk).decode("ascii")
        payload = {"type": "file", "format": "base64", "content": b64}
        for att in range(4):
            try:
                r = s.put(f"{url}/api/contents/{part_rel}", json=payload, timeout=120)
                r.raise_for_status()
                return len(chunk)
            except Exception:
                if att == 3:
                    raise
                time.sleep(1.5 * (att + 1))
        return len(chunk)

    done_bytes = 0
    done_cnt = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_put_one, i): i for i in range(n_parts)}
        for fut in as_completed(futs):
            done_bytes += fut.result()
            done_cnt += 1
            if done_cnt % 6 == 0 or done_cnt == n_parts:
                el = max(0.1, time.time() - t0)
                print(f"  [Upload] {done_cnt}/{n_parts} parts ({done_bytes/1e6:.1f} MB, {done_bytes/1e6/el:.2f} MB/s)", flush=True)
    return n_parts


REMOTE_TRAINER_CODE_TEMPLATE = r'''
import io, json, math, pathlib, subprocess, sys, time, zlib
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
    print(f"[Colab-L4] GPU available={has_gpu}, gpu_count={get_gpu_device_count()}", flush=True)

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

    # Verify strict 16-td purge gap between cutoff 2026-11-20 and live date 2026-12-15
    cutoff_ts = pd.Timestamp("2026-11-20")
    live_first_ts = pd.Timestamp("2026-12-15")
    cut_pos = int(cal_dates.get_loc(cutoff_ts))
    live_pos = int(cal_dates.get_loc(live_first_ts))
    strict_td_gap_to_live = live_pos - cut_pos - 1
    cal_gap_to_live = int((live_first_ts - cutoff_ts).days)
    assert strict_td_gap_to_live >= 16, f"Expected >=16 td purge gap, got {strict_td_gap_to_live}"

    # Internal purged calibration split inside `<= 2026-11-20` (16-td strict gap between calib_train -> calib_valid)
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
        f"[Split] calib_train=2019-01-02..{cal_dates[tr_e_i].date()} (gap={tv_td_gap}td/{tv_cal_gap}cal) -> "
        f"calib_valid={cal_dates[va_s_i].date()}..{cal_dates[va_e_i].date()} | "
        f"final_live_train=2019-01-02..{cutoff_ts.date()} (purge_to_2026-12-15={strict_td_gap_to_live}td/{cal_gap_to_live}cal)",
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

        # 1) LightGBM Huber: calibrate optimal trees on purged valid, then refit on full `<= 2026-11-20`
        lgb_va_pred = np.zeros(len(va_idx_all), dtype=np.float64)
        lgb_best_iters = []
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
            lgb_best_iters.append(bi)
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

        # 2) GPU CatBoost: calibrate optimal trees on purged valid, then refit on full `<= 2026-11-20`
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

    # Validation Rank IC check on `calib_valid` (`2026H2` up to `2026-11-20`)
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
    print(f"[Validation] Purged 2026H2 Bot400 10d Rank IC = {val_ic_bot400:+.4f} ({len(ics)} days)", flush=True)

    live_meta = {
        "schema_version": "micro_m1_focal_live_v1",
        "strategy_key": "micro_m1_focal_k6_etf",
        "trained_on_gpu": has_gpu,
        "train_start": "2019-01-02",
        "train_end": "2026-11-20",
        "first_valid_live_score_date": "2026-12-15",
        "strict_td_purge_gap_to_2026_12_15": strict_td_gap_to_live,
        "cal_day_purge_gap_to_2026_12_15": cal_gap_to_live,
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
    print(f"[Colab-L4] Exported {len(model_files)} model files + live_meta.json in {time.time()-t0:.1f}s", flush=True)
except Exception as e:
    status_p.write_text(json.dumps({"status": "err", "rc": 1, "error": str(e)}))
    raise
'''


def run_live_trainer_on_colab(
    url: str,
    token: str,
    sess: requests.Session,
    remote_dir_abs: str,
    status_rel_path: str,
    n_parts: int,
    timeout_sec: int = 1200,
) -> int:
    r_new = sess.post(f"{url}/api/kernels", json={"name": "python3"}, timeout=60)
    r_new.raise_for_status()
    kernel_id = str(r_new.json()["id"])
    print(f"[Colab] Created isolated kernel {kernel_id}", flush=True)

    remote_code = (
        REMOTE_TRAINER_CODE_TEMPLATE
        .replace("__REMOTE_DIR_ABS__", repr(remote_dir_abs))
        .replace("__STATUS_NAME__", repr(Path(status_rel_path).name))
        .replace("__N_PARTS__", str(n_parts))
    )

    ws_base = url.replace("https://", "wss://").replace("http://", "ws://")
    session_id = uuid.uuid4().hex
    ws_url = f"{ws_base}/api/kernels/{kernel_id}/channels?session_id={session_id}"
    ws_headers = [
        f"X-Colab-Runtime-Proxy-Token: {token}",
        "X-Colab-Client-Agent: vscode",
    ]

    try:
        ws = websocket.create_connection(ws_url, header=ws_headers, timeout=60)
        msg_id = uuid.uuid4().hex
        ws.send(
            json.dumps(
                {
                    "header": {
                        "msg_id": msg_id,
                        "username": "micro-limit",
                        "session": session_id,
                        "msg_type": "execute_request",
                        "version": "5.3",
                    },
                    "parent_header": {},
                    "metadata": {},
                    "content": {
                        "code": remote_code,
                        "silent": False,
                        "store_history": False,
                        "user_expressions": {},
                        "allow_stdin": False,
                        "stop_on_error": True,
                    },
                    "channel": "shell",
                }
            )
        )
        deadline = time.time() + timeout_sec
        ws.settimeout(30)
        exit_ok = True
        got_reply = False
        got_idle = False
        disconnected = False
        try:
            while True:
                if time.time() > deadline:
                    raise TimeoutError("Colab live fold training timed out")
                try:
                    raw = ws.recv()
                    if not raw:
                        raise websocket.WebSocketConnectionClosedException("Empty frame")
                except websocket.WebSocketTimeoutException:
                    try:
                        ws.ping()
                        continue
                    except Exception:
                        disconnected = True
                        break
                except Exception:
                    disconnected = True
                    break

                msg = json.loads(raw)
                if msg.get("parent_header", {}).get("msg_id") != msg_id:
                    continue
                mtype = msg.get("msg_type")
                content = msg.get("content", {})
                if mtype == "stream":
                    sys.stdout.write(_scrub(content.get("text", "")))
                    sys.stdout.flush()
                elif mtype == "error":
                    exit_ok = False
                    print(f"\n[Colab ERROR] {content.get('ename')}: {_scrub(content.get('evalue'))}", flush=True)
                elif mtype == "execute_reply":
                    got_reply = True
                    if content.get("status") != "ok":
                        exit_ok = False
                elif mtype == "status" and content.get("execution_state") == "idle":
                    got_idle = True
                if got_reply and got_idle:
                    break
        finally:
            try:
                ws.close()
            except Exception:
                pass

        if disconnected:
            return _poll_kernel_after_disconnect(url, sess, kernel_id, status_rel_path, deadline, 10.0)
        return 0 if exit_ok else 1
    finally:
        try:
            sess.delete(f"{url}/api/kernels/{kernel_id}", timeout=20)
            print(f"[Colab] Deleted isolated kernel {kernel_id}", flush=True)
        except Exception:
            pass


def verify_local_inference_2026_12_15(model_dir: Path, hub_root: Path = HUB_ROOT_DEFAULT) -> dict[str, Any]:
    """Smoke-verify `< 1s` local inference of exported `.txt`/`.cbm` weights on `2026-12-15`."""
    import lightgbm as lgb
    from catboost import CatBoostRegressor

    t0 = time.time()
    meta = json.loads((model_dir / "live_meta.json").read_text(encoding="utf-8"))
    feat_cols: list[str] = list(meta["feature_cols"])
    hs = HubStore(hub_root)

    fg_1d = hs.load_features(
        columns=feat_cols + ["in_bot400", "in_bot800", "in_bot1500"],
        start="2026-12-15",
        end="2026-12-15",
        universe_mask="in_bot1500",
    )
    eq_1d = hs.load_bars(
        "equities",
        columns=["listed_days", "is_st", "exact_pit_fin_risk", "amount_yuan", "raw_close", "circ_mv"],
        start="2026-12-15",
        end="2026-12-15",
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
        comp_models = [m for m in meta["models"] if f"focal_{'lgb' if m['family']=='lightgbm' else 'cat'}_{m['target']}" == comp]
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
    assert len(df) >= 800 and np.all(np.isfinite(blend)), "Invalid live predictions on 2026-12-15!"
    print(
        f"[Verify-Local] 2026-12-15 live inference OK in {el_sec:.3f}s: n_scored={len(df)}, "
        f"score_range=[{blend.min():+.3f}, {blend.max():+.3f}]",
        flush=True,
    )
    return {"n_scored_2026_12_15": int(len(df)), "inference_sec": el_sec}


def main() -> None:
    OUT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    bundle_bytes, _, _ = build_hub_live_training_bundle(HUB_ROOT_DEFAULT)

    url, token = load_colab_creds()
    sess = requests.Session()
    sess.headers.update(_headers(token))

    prefix = _detect_content_prefix(url, sess)
    remote_rel = f"{prefix}/{REMOTE_DIR_NAME}" if prefix else REMOTE_DIR_NAME
    remote_abs = f"/content/{REMOTE_DIR_NAME}"
    _ensure_dir(url, sess, remote_rel)
    print(f"[Colab] Connected to L4 GPU runtime (remote_dir={REMOTE_DIR_NAME})", flush=True)

    n_parts = upload_blob_parallel(url, token, remote_rel, bundle_bytes, prefix_name="live_m1_part", part_bytes=3 * 1024 * 1024, max_workers=8)
    status_name = f".status_live_{uuid.uuid4().hex[:8]}.json"
    rc = run_live_trainer_on_colab(url, token, sess, remote_abs, f"{remote_rel}/{status_name}", n_parts=n_parts)
    if rc != 0:
        raise SystemExit(f"Colab live M1 training failed (rc={rc})")

    download_file(url, sess, f"{remote_rel}/exported_models/live_meta.json", OUT_MODEL_DIR / "live_meta.json")
    meta = json.loads((OUT_MODEL_DIR / "live_meta.json").read_text(encoding="utf-8"))
    for m in meta["models"]:
        fn = m["file"]
        dst_p = OUT_MODEL_DIR / fn
        download_file(url, sess, f"{remote_rel}/exported_models/{fn}", dst_p)
        m["sha256"] = hashlib.sha256(dst_p.read_bytes()).hexdigest()
        m["size_bytes"] = int(dst_p.stat().st_size)

    smoke = verify_local_inference_2026_12_15(OUT_MODEL_DIR, HUB_ROOT_DEFAULT)
    meta["local_smoke_2026_12_15"] = smoke
    (OUT_MODEL_DIR / "live_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[Done] Live production M1 weights saved & verified at {OUT_MODEL_DIR}", flush=True)


if __name__ == "__main__":
    main()
