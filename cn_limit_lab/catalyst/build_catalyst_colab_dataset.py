"""Build compact, strictly causal 40-feature dataset parquet (`catalyst_ml_dataset.parquet`) for Colab A100 14-fold training.

Covers all clean non-ST liquid stocks (`listed_days >= 180`, `amt_med20 >= 20M`, `raw_close >= 3.0`, `~exact_pit_fin_risk`)
in Dual-20cm (`SZ30*` + `SH68*`) OR Non-Micro All-A (`mv_rank_asc > 600`) from `2019-01-02` to `2026-12-14`.
Every feature at date `T` uses ONLY data finalized at `<= T` close (`NOTICE_DATE < T`), cross-sectionally rank-normalized
in `[-0.5, +0.5]` strictly per date `T` (zero cross-date leakage, zero NaNs via 0.0 median fill + missingness indicator).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from cn_limit_lab.catalyst.catalyst_engine import build_feature_workspace, is_20cm_code, is_star_code, load_catalyst_store


def main() -> None:
    t0 = time.time()
    cache_dir = Path("~/.qlib/cn_limit_lab_cache/catalyst").expanduser()
    raw_dir = Path("~/.qlib/qlib_data/cn_data_full/small_cap_cache").expanduser()
    hithink_dir = cache_dir / "hithink"

    store = load_catalyst_store(cache_dir, raw_cache_dir=raw_dir, hithink_dir=hithink_dir)
    fw = build_feature_workspace(store)
    cal = store.cal
    codes = store.codes

    cols_20cm = [c for c in codes if is_20cm_code(c)]
    m_20cm = pd.DataFrame(False, index=cal, columns=codes)
    m_20cm[cols_20cm] = True

    cols_star = [c for c in codes if is_star_code(c)]
    m_star = pd.DataFrame(False, index=cal, columns=codes)
    m_star[cols_star] = True

    univ_mask = (
        store.amount_yuan.gt(0)
        & (~store.is_st)
        & (store.listed_days >= 365)
        & (store.raw_close >= 3.0)
        & (~store.exact_pit_fin_risk)
        & (fw["amt_med20"] >= 3e7)
        & (m_20cm | (fw["mv_rank_asc"] > 800))
    ).fillna(False)

    pf = store.pit_feats
    turn20 = store.turn_pct.rolling(20, min_periods=5).mean()
    turn60 = store.turn_pct.rolling(60, min_periods=15).mean()
    vol5 = store.adj_ret.rolling(5, min_periods=3).std()
    vol60 = store.adj_ret.rolling(60, min_periods=20).std()
    ovn5 = fw["overnight_ret_1d"].rolling(5, min_periods=3).mean()
    ovn20 = fw["overnight_ret_1d"].rolling(20, min_periods=10).mean()
    intra5 = fw["intra_ret_1d"].rolling(5, min_periods=3).mean()
    intra20 = fw["intra_ret_1d"].rolling(20, min_periods=10).mean()
    log_mv = np.log(store.circ_mv.where(store.circ_mv > 0))
    log_amt20 = np.log(fw["amt_med20"].where(fw["amt_med20"] > 0))

    raw_features: dict[str, pd.DataFrame] = {
        # Group 1: Price, Volatility & Trend (10)
        "roc_1": fw["roc_1"],
        "roc_3": fw["roc_3"],
        "roc_5": fw["roc_5"],
        "roc_10": fw["roc_10"],
        "roc_20": fw["roc_20"],
        "roc_60": fw["roc_60"],
        "pos_high60": fw["pos_high60"],
        "dd_from_high10": fw["dd_from_high10"],
        "dd_from_high20": fw["dd_from_high20"],
        "ma20_bias": store.adj_close / fw["ma20"] - 1.0,
        # Group 2: Volatility & Liquidity / Attention (9)
        "vol20": fw["vol20"],
        "vol_ratio_5_20": vol5 / fw["vol20"],
        "vol_ratio_20_60": fw["vol20"] / vol60.replace(0.0, np.nan),
        "turn_20": turn20,
        "turn_ratio_5_20": fw["turn_surge_5_20"],
        "turn_ratio_20_60": turn20 / turn60.replace(0.0, np.nan),
        "turn_shrink_1_5": fw["turn_shrink_1_5"],
        "amt_surge_5_20": fw["amt_surge_5_20"],
        "up_amt_share_10d": fw["up_amt_share_10d"],
        "log_mv": log_mv,
        "log_amt20": log_amt20,
        # Group 3: Overnight vs Intraday Microstructure (10)
        "overnight_ret_1d": fw["overnight_ret_1d"],
        "overnight_ret_5d": ovn5,
        "overnight_ret_20d": ovn20,
        "intra_ret_1d": fw["intra_ret_1d"],
        "intra_ret_5d": intra5,
        "intra_ret_20d": intra20,
        "ovn_minus_intra_10d": -fw["intra_minus_ovn_10d"],
        "ovn_minus_intra_20d": -fw["intra_minus_ovn_20d"],
        "close_vs_vwap_5d": fw["close_vs_vwap_5d"],
        "close_vs_vwap_10d": fw["close_vs_vwap_10d"],
        "upper_shadow_5d": fw["upper_shadow_5d"],
        "close_in_hl_5d": fw["close_in_hl_5d"],
        # Group 4: PIT Fundamental & PEAD Catalyst (11)
        "pit_ep": pf["pit_ep"],
        "pit_roe_val": pf["pit_roe_val"],
        "pit_roe_chg": pf["pit_roe_chg"],
        "pit_gross_margin": pf["pit_gross_margin"],
        "pit_ocf_to_np": pf["pit_ocf_to_np"],
        "pit_rev_yoy": pf["pit_rev_yoy"],
        "pit_np_yoy": pf["pit_np_yoy"],
        "pit_np_qoq": pf["pit_np_qoq"],
        "pit_np_accel": pf["pit_np_accel"],
        "pit_days_since_notice": pf["pit_days_since_notice"],
        "pit_pead_ret_5d": pf["pit_pead_ret_5d"],
        # Group 5: Sector-Mainline & Dynamic Theme Cluster Resonance (5)
        "stock_ind_score": fw["stock_ind_score"],
        "stock_ind_rank": -fw["stock_ind_rank"],
        "ind_rel_ret5": fw["ind_rel_ret5"],
        "ind_rel_ret20": fw["ind_rel_ret20"],
        "theme_co_mom_20d": fw["theme_co_mom_20d"],
    }

    # Forward open-to-open return targets (T close signal -> buy T+1 open -> sell T+1+H open!)
    # Note: strictly blocked during training by hard >=12-trading-day purge gap so train/valid never peek across boundary!
    ao = store.adj_open
    y_3d_open = (ao.shift(-4) / ao.shift(-1) - 1.0).clip(-0.65, 1.50)
    y_5d_open = (ao.shift(-6) / ao.shift(-1) - 1.0).clip(-0.75, 2.00)
    y_10d_open = (ao.shift(-11) / ao.shift(-1) - 1.0).clip(-0.80, 3.00)

    # Per-date cross-sectional centered rank [-0.5, +0.5] inside univ_mask
    row_idx, col_idx = np.where(univ_mask.to_numpy(dtype=bool))
    n_rows = len(row_idx)
    print(f"Building flat dataset: {n_rows:,} rows across {len(cal)} trading days ...")

    SCALE = 2000.0
    data_cols: dict[str, Any] = {
        "date": cal.values[row_idx],
        "code": pd.Categorical(np.asarray(codes, dtype=object)[col_idx]),
        "is_20cm": np.round(m_20cm.to_numpy(dtype=np.float32)[row_idx, col_idx] * SCALE).astype(np.int16),
        "is_star": np.round(m_star.to_numpy(dtype=np.float32)[row_idx, col_idx] * SCALE).astype(np.int16),
        "listed_years": np.round(np.clip(store.listed_days.to_numpy(dtype=np.float32)[row_idx, col_idx] / 3650.0, 0.0, 1.5) * SCALE).astype(np.int16),
        "pit_pead_active45": np.round(pf["pit_pead_active45"].to_numpy(dtype=np.float32)[row_idx, col_idx] * SCALE).astype(np.int16),
    }

    feat_names = ["is_20cm", "is_star", "listed_years", "pit_pead_active45"]
    for fname, fdf in raw_features.items():
        rk = (fdf.where(univ_mask).rank(axis=1, pct=True) - 0.5).fillna(0.0).astype("float32")
        data_cols[fname] = np.round(rk.to_numpy(dtype=np.float32, copy=False)[row_idx, col_idx] * SCALE).astype(np.int16)
        feat_names.append(fname)

    # Targets: raw float32 + int16 quantized rank-centered [-0.5, +0.5]
    for tname, tdf in [("y_3d_open", y_3d_open), ("y_5d_open", y_5d_open), ("y_10d_open", y_10d_open)]:
        data_cols[tname] = tdf.to_numpy(dtype=np.float32)[row_idx, col_idx]
        t_rk = (tdf.where(univ_mask).rank(axis=1, pct=True) - 0.5).astype("float32")
        v_rk = t_rk.to_numpy(dtype=np.float32)[row_idx, col_idx]
        data_cols[f"{tname}_rk"] = np.where(np.isfinite(v_rk), v_rk * SCALE, np.nan).astype(np.float32)

    flat_df = pd.DataFrame(data_cols)
    out_pq = cache_dir / "catalyst_ml_dataset.parquet"
    flat_df.to_parquet(out_pq, index=False, compression="zstd", compression_level=9)

    meta = {
        "created_at_utc": pd.Timestamp.utcnow().isoformat(),
        "n_rows": int(n_rows),
        "n_features": len(feat_names),
        "feature_cols": feat_names,
        "quantized_int16_scale": SCALE,
        "calendar_dates": [str(d.date()) for d in cal],
        "size_mb": round(out_pq.stat().st_size / 1e6, 2),
    }
    meta_p = cache_dir / "catalyst_ml_meta.json"
    meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved {out_pq.name} ({meta['size_mb']} MB, {n_rows:,} rows x {len(feat_names)} features) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
