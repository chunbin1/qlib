"""CBOE IV feature engineering and fault-isolated Stage-3 Opt-IV incremental inference for US Apex."""
from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

_QLIB_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_QLIB_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_QLIB_REPO_ROOT))

from us_apex._refresh_common import (
    CACHE_DIR,
    CBOE_IV_URLS,
    MODELS_DIR,
    OPT_IV_EXCLUDED_ETFS,
    OPT_IV_MIN_LATEST_COVERAGE,
    OPT_IV_MKT_COLS,
    OPT_IV_PRED_COLS,
    OPT_IV_STOCK_COLS,
    QLIB_REPO_ROOT,
    _atomic_to_parquet,
    _atomic_write_bytes,
    _has_opt_iv_models,
    _merge_predictions,
    _write_opt_iv_status,
)


def _refresh_cboe_csvs(
    raw_dir: Path,
    *,
    timeout_sec: float = 15.0,
    fetch_remote: bool = True,
    seed_dir: Path | None = None,
    urlopen_fn: Callable[..., Any] | None = None,
) -> dict[str, str]:
    """Incrementally refresh the 5 official CBOE historical IV CSVs with fault isolation.

    Network failures only emit a warning and preserve existing local CSVs so daily refresh is never blocked.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    fallback_seed = seed_dir or Path("~/.qlib/us_opt_roadmap/stage3/raw_cboe").expanduser()
    opener = urlopen if urlopen_fn is None else urlopen_fn
    status: dict[str, str] = {}
    for name, url in CBOE_IV_URLS.items():
        dst = raw_dir / f"{name}_History.csv"
        if not dst.is_file() and fallback_seed.is_dir():
            cand = fallback_seed / f"{name}_History.csv"
            if cand.is_file() and cand.stat().st_size > 100:
                _atomic_write_bytes(cand.read_bytes(), dst)

        if not fetch_remote:
            status[name] = "local" if dst.is_file() else "missing"
            continue

        try:
            req = Request(url, headers={"User-Agent": "cb-quant/us-apex-daily-refresh"})
            with opener(req, timeout=timeout_sec) as resp:  # noqa: S310
                body = resp.read()
            lines = body.decode("utf-8", errors="ignore").splitlines()
            if len(lines) < 50 or "DATE" not in lines[0].upper():
                raise ValueError(f"unexpected CSV payload ({len(lines)} lines)")
            _atomic_write_bytes(body, dst)
            status[name] = "fetched"
        except Exception as exc:
            print(f"[WARN] CBOE {name} refresh failed ({exc}); keeping local cache", file=sys.stderr, flush=True)
            status[name] = "cached" if dst.is_file() else "missing"
    return status


def _load_cboe_series(csv_path: Path, name: str) -> pd.Series:
    df = pd.read_csv(csv_path)
    df.columns = [str(c).strip().upper() for c in df.columns]
    dt = pd.to_datetime(df["DATE"], format="mixed")
    val_col = "CLOSE" if "CLOSE" in df.columns else df.columns[-1]
    ser = pd.Series(pd.to_numeric(df[val_col], errors="coerce").to_numpy(), index=dt, name=name.lower())
    ser = ser[~ser.index.duplicated(keep="last")].sort_index()
    return ser.where(ser > 0.0, np.nan)


def _build_opt_iv_features_for_refresh(
    wide_close: pd.DataFrame,
    cboe_dir: Path,
    *,
    min_stock_date: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict[str, str | None]]:
    """Build strictly D-1 lagged CBOE macro IV table, orthogonal stock IV betas, and raw per-series last dates.

    Matches `stage3/scripts/03_build_opt_iv.py` and `us_data_hub.v1.pit_orthogonal.rolling_bivariate_beta_x2`
    identically (`max_diff == 0.0`) with zero lookahead.
    """
    if str(QLIB_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(QLIB_REPO_ROOT))
    from us_data_hub.v1.pit_orthogonal import rolling_bivariate_beta_x2

    wc = wide_close.copy()
    wc.index = pd.DatetimeIndex(pd.to_datetime(wc.index))
    wc = wc.sort_index()
    cal = wc.index

    raw_series: dict[str, pd.Series] = {}
    raw_last_dates: dict[str, str | None] = {}
    for name in ("VIX", "VIX3M", "VVIX", "SKEW", "VIX9D"):
        csv_p = cboe_dir / f"{name}_History.csv"
        if not csv_p.is_file():
            raise FileNotFoundError(f"Missing CBOE CSV: {csv_p}")
        ser = _load_cboe_series(csv_p, name)
        valid_ser = ser.dropna()
        raw_last_dates[name] = valid_ser.index.max().strftime("%Y-%m-%d") if not valid_ser.empty else None
        raw_series[name.lower()] = ser.reindex(cal).ffill(limit=5)

    spy_ret = wc["SPY"].pct_change(fill_method=None)
    spy_rv20 = spy_ret.rolling(20, min_periods=15).std() * np.sqrt(252.0) * 100.0

    vix = raw_series["vix"]
    vix3m = raw_series["vix3m"]
    vix9d = raw_series["vix9d"]
    vvix = raw_series["vvix"]
    skew = raw_series["skew"]

    raw_mkt = pd.DataFrame(index=cal)
    raw_mkt["vix"] = vix
    raw_mkt["vix3m"] = vix3m
    raw_mkt["vix9d"] = vix9d
    raw_mkt["vvix"] = vvix
    raw_mkt["skew"] = skew
    raw_mkt["vix_term_ratio"] = vix / vix3m
    raw_mkt["vix_short_slope"] = vix9d / vix
    raw_mkt["spy_rv20"] = spy_rv20
    raw_mkt["vrp"] = vix - spy_rv20
    raw_mkt["vrp_log_ratio"] = np.log(vix / np.maximum(spy_rv20, 1.0))

    raw_mkt["dvix"] = vix.diff(1)
    raw_mkt["dvix_log"] = np.log(vix / vix.shift(1))
    raw_mkt["dvrp"] = raw_mkt["vrp"].diff(1)
    raw_mkt["dterm"] = raw_mkt["vix_term_ratio"].diff(1)
    raw_mkt["dskew"] = skew.diff(1)

    for col in ("vix", "vix_term_ratio", "vvix", "skew", "vrp"):
        mu60 = raw_mkt[col].rolling(60, min_periods=30).mean()
        sd60 = raw_mkt[col].rolling(60, min_periods=30).std()
        raw_mkt[f"{col}_z60"] = (raw_mkt[col] - mu60) / (sd60 + 1e-6)

    # STRICT D-1 LAG on ALL CBOE macro IV columns (CBOE settles 16:15 ET > equity 16:00 ET close)
    mkt_d1 = raw_mkt.shift(1).add_prefix("opt_")

    # Compute stock-level 60d FWL orthogonal betas over the minimal trailing slice needed
    if min_stock_date is not None:
        pos0 = int(cal.searchsorted(pd.Timestamp(min_stock_date)))
        start_pos = max(0, pos0 - 100)
    else:
        start_pos = 0
    cal_sl = cal[start_pos:]
    stock_cols = [c for c in wc.columns if c not in OPT_IV_EXCLUDED_ETFS]
    ret_s = wc.iloc[start_pos:][stock_cols].pct_change(fill_method=None)
    spy_sl = spy_ret.iloc[start_pos:]
    rm_sl = raw_mkt.iloc[start_pos:]
    mkt_sl = mkt_d1.iloc[start_pos:]

    beta_dvix_raw = rolling_bivariate_beta_x2(ret_s, spy_sl, rm_sl["dvix_log"], win=60, min_periods=40)
    beta_vrp_raw = rolling_bivariate_beta_x2(ret_s, spy_sl, rm_sl["dvrp"] / 100.0, win=60, min_periods=40)
    beta_term_raw = rolling_bivariate_beta_x2(ret_s, spy_sl, rm_sl["dterm"], win=60, min_periods=40)
    beta_skew_raw = rolling_bivariate_beta_x2(ret_s, spy_sl, rm_sl["dskew"] / 100.0, win=60, min_periods=40)

    # STRICT D-1 SHIFT on all stock-level IV features
    opt_beta_dvix_60 = beta_dvix_raw.shift(1).clip(-2.0, 2.0).astype(np.float32)
    opt_beta_vrp_60 = beta_vrp_raw.shift(1).clip(-5.0, 5.0).astype(np.float32)
    opt_beta_term_60 = beta_term_raw.shift(1).clip(-2.0, 2.0).astype(np.float32)
    opt_beta_skew_60 = beta_skew_raw.shift(1).clip(-5.0, 5.0).astype(np.float32)

    stock_rv20_raw = ret_s.rolling(20, min_periods=15).std() * np.sqrt(252.0) * 100.0
    rv_to_vix_raw = np.log(
        np.maximum(stock_rv20_raw, 1.0) / np.maximum(rm_sl["vix"].to_numpy()[:, None], 1.0)
    )
    opt_rv20_to_vix = (
        pd.DataFrame(rv_to_vix_raw, index=cal_sl, columns=stock_cols)
        .shift(1)
        .clip(-3.0, 3.0)
        .astype(np.float32)
    )

    vrp_z60_d1 = mkt_sl["opt_vrp_z60"].to_numpy()[:, None]
    term_inv_d1 = (mkt_sl["opt_vix_term_ratio"] - 1.0).to_numpy()[:, None]
    opt_beta_dvix_x_vrp = (opt_beta_dvix_60 * vrp_z60_d1).clip(-5.0, 5.0).astype(np.float32)
    opt_beta_dvix_x_term = (opt_beta_dvix_60 * term_inv_d1).clip(-2.0, 2.0).astype(np.float32)

    wide_feats: dict[str, pd.DataFrame] = {
        "opt_beta_dvix_60": opt_beta_dvix_60.reindex(cal_sl),
        "opt_beta_vrp_60": opt_beta_vrp_60.reindex(cal_sl),
        "opt_beta_term_60": opt_beta_term_60.reindex(cal_sl),
        "opt_beta_skew_60": opt_beta_skew_60.reindex(cal_sl),
        "opt_rv20_to_vix": opt_rv20_to_vix.reindex(cal_sl),
        "opt_beta_dvix_x_vrp": opt_beta_dvix_x_vrp.reindex(cal_sl),
        "opt_beta_dvix_x_term": opt_beta_dvix_x_term.reindex(cal_sl),
    }
    return mkt_d1, wide_feats, raw_last_dates


def _incremental_infer_opt_iv(
    *,
    cache_dir: Path | None = None,
    models_dir: Path | None = None,
    panel: pd.DataFrame | None = None,
    mkt_raw: pd.DataFrame | None = None,
    fetch_remote_cboe: bool = True,
    cboe_timeout_sec: float = 15.0,
    min_latest_coverage: float = OPT_IV_MIN_LATEST_COVERAGE,
    urlopen_fn: Callable[..., Any] | None = None,
) -> dict[str, Any] | None:
    """Optional, fault-isolated incremental forward inference for Stage-3 `3_G3_Opt_IV`.

    Updates `market_opt_iv_d1.parquet` and `pred_opt_iv.parquet` atomically through `us_apex_panel.parquet`'s
    latest signal date whenever `opt_iv_*` checkpoints are installed in `models_dir`.
    Fails closed (never writes degraded predictions) on missing features, stale CBOE series (< D-1),
    or low latest-day Opt-IV coverage, while recording `opt_iv_refresh_status.json` for observability.
    """
    cdir = Path(cache_dir or CACHE_DIR).expanduser()
    mdir = Path(models_dir or MODELS_DIR).expanduser()
    if not _has_opt_iv_models(mdir):
        return None

    import lightgbm as lgb
    import torch
    import torch.nn as nn
    from catboost import CatBoostRegressor

    t0 = time.time()

    def _fail(reason: str, **extra: Any) -> dict[str, Any]:
        payload: dict[str, Any] = {"ok": False, "reason": reason, **extra}
        print(f"[WARN] Opt-IV incremental inference aborted ({reason}): {extra}", file=sys.stderr, flush=True)
        _write_opt_iv_status(cdir, payload)
        return payload

    cboe_dir = cdir / "raw_cboe"
    cboe_status = _refresh_cboe_csvs(
        cboe_dir,
        timeout_sec=cboe_timeout_sec,
        fetch_remote=fetch_remote_cboe,
        urlopen_fn=urlopen_fn,
    )
    if any(v == "missing" for v in cboe_status.values()):
        missing = [k for k, v in cboe_status.items() if v == "missing"]
        return _fail(f"missing_cboe:{','.join(missing)}", cboe_status=cboe_status)

    meta = json.loads((mdir / "opt_iv_meta.json").read_text(encoding="utf-8"))
    mg_ckpt = torch.load(mdir / "opt_iv_master_gate_5s.pt", map_location="cpu", weights_only=False)

    tree_spec: list[tuple[str, int]] = [(str(f), int(s)) for f, s in meta["tree_spec"]]
    mg_spec: list[tuple[str, int]] = [(str(f), int(s)) for f, s in mg_ckpt["mono_spec"]]
    mkt_cols: list[str] = [str(c) for c in mg_ckpt["mkt_cols"]]
    train_start_date = str(mg_ckpt.get("train_start_date") or "2015-06-01")
    tree_fold_start = pd.Timestamp(str(meta["fold_start"]))
    mg_fold_start = pd.Timestamp(str(mg_ckpt.get("fold_start") or meta["fold_start"]))
    min_date = min(tree_fold_start, mg_fold_start)

    panel_df = panel if panel is not None else pd.read_parquet(cdir / "us_apex_panel.parquet")
    if not pd.api.types.is_datetime64_any_dtype(panel_df["date"]):
        panel_df = panel_df.copy()
        panel_df["date"] = pd.to_datetime(panel_df["date"])

    sub = panel_df.loc[panel_df["date"] >= min_date].sort_values(["date", "symbol"]).reset_index(drop=True)
    if sub.empty:
        return _fail("empty_sub_panel", min_date=str(min_date.date()), cboe_status=cboe_status)

    # Fail-closed check: all required non-opt_ panel features MUST exist (never silently fill 0!)
    tree_feats = [f for f, _ in tree_spec]
    mg_feats = [f for f, _ in mg_spec]
    all_feats = sorted(set(tree_feats) | set(mg_feats))
    opt_stock_set = set(OPT_IV_STOCK_COLS)
    missing_panel_feats = [c for c in all_feats if c not in opt_stock_set and c not in sub.columns]
    if missing_panel_feats:
        return _fail(
            f"missing_panel_features:{','.join(missing_panel_feats)}",
            missing_features=missing_panel_feats,
            cboe_status=cboe_status,
        )

    wc = pd.read_parquet(cdir / "wide_close.parquet")
    mkt_d1, wide_feats, raw_last_dates = _build_opt_iv_features_for_refresh(wc, cboe_dir, min_stock_date=min_date)
    cal = mkt_d1.index
    if len(cal) < 2:
        return _fail("wide_close_too_short", cboe_status=cboe_status)

    # Strict D-1 freshness check for EVERY ONE of the 5 CBOE series (no silent 1-5d ffill masking staleness!)
    latest_panel_ts = pd.Timestamp(sub["date"].max())
    prev_cal_dates = cal[cal < latest_panel_ts]
    if len(prev_cal_dates) == 0:
        return _fail("no_prior_calendar_day", latest_panel_date=str(latest_panel_ts.date()), cboe_status=cboe_status)
    required_d1_str = prev_cal_dates[-1].strftime("%Y-%m-%d")
    stale_series = [
        name
        for name, last_d in raw_last_dates.items()
        if last_d is None or last_d < required_d1_str
    ]
    if stale_series:
        return _fail(
            f"stale_cboe_series:{','.join(stale_series)}",
            required_d1=required_d1_str,
            cboe_last_dates=raw_last_dates,
            cboe_status=cboe_status,
        )

    # Verify latest-day D-1 macro IV columns are all finite (no NaN)
    if latest_panel_ts not in mkt_d1.index:
        return _fail(
            "wide_close_lags_panel",
            wide_close_latest=cal[-1].strftime("%Y-%m-%d"),
            panel_latest=latest_panel_ts.strftime("%Y-%m-%d"),
            cboe_status=cboe_status,
        )
    latest_iv_row = mkt_d1.loc[latest_panel_ts, list(OPT_IV_MKT_COLS)]
    bad_iv_cols = [c for c in OPT_IV_MKT_COLS if pd.isna(latest_iv_row[c]) or not np.isfinite(float(latest_iv_row[c]))]
    if bad_iv_cols:
        return _fail(
            f"nonfinite_latest_opt_iv_mkt:{','.join(bad_iv_cols)}",
            cboe_last_dates=raw_last_dates,
            cboe_status=cboe_status,
        )

    mkt_base = mkt_raw.copy() if mkt_raw is not None else pd.read_parquet(cdir / "market_state.parquet")
    mkt_base.index = pd.DatetimeIndex(pd.to_datetime(mkt_base.index))

    # Vectorized attachment of the 6 strictly D-1 orthogonal stock Opt-IV features
    ref_w = wide_feats[OPT_IV_STOCK_COLS[0]]
    w_d_idx = {d: i for i, d in enumerate(ref_w.index)}
    w_s_idx = {s: j for j, s in enumerate(ref_w.columns)}
    r_di = np.array([w_d_idx.get(d, -1) for d in sub["date"]], dtype=np.int32)
    r_si = np.array([w_s_idx.get(s, -1) for s in sub["symbol"]], dtype=np.int32)
    valid_lookup = (r_di >= 0) & (r_si >= 0)
    for col in OPT_IV_STOCK_COLS:
        mat = wide_feats[col].to_numpy(dtype=np.float32)
        vals = np.full(len(sub), np.nan, dtype=np.float32)
        vals[valid_lookup] = mat[r_di[valid_lookup], r_si[valid_lookup]]
        sub[col] = vals

    # Fail-closed check: latest-day stock Opt-IV feature coverage MUST meet threshold
    latest_sub = sub[sub["date"] == latest_panel_ts]
    cov_by_col = {col: float(latest_sub[col].notna().mean()) for col in OPT_IV_STOCK_COLS}
    min_cov = min(cov_by_col.values()) if cov_by_col else 0.0
    if min_cov < float(min_latest_coverage):
        return _fail(
            "low_latest_opt_iv_coverage",
            min_coverage=round(min_cov, 4),
            threshold=float(min_latest_coverage),
            coverage_by_col={k: round(v, 4) for k, v in cov_by_col.items()},
            cboe_status=cboe_status,
        )

    # Cross-sectional per-date rank normalization matching stage3_train_ablation_colab.py identically
    rk_df = pd.DataFrame(index=sub.index)
    for col in all_feats:
        rk = sub.groupby("date")[col].rank(pct=True)
        rk_df[col] = (rk * 2.0 - 1.0).fillna(0.0).astype(np.float32)

    X_tree = rk_df[tree_feats].to_numpy(dtype=np.float32)
    booster = lgb.Booster(model_file=str(mdir / "opt_iv_lgb.txt"))
    pred_lgb = np.asarray(booster.predict(X_tree), dtype=np.float32)

    cat_model = CatBoostRegressor()
    cat_model.load_model(str(mdir / "opt_iv_cat.cbm"))
    pred_cat = np.asarray(cat_model.predict(X_tree), dtype=np.float32)

    # 5-seed MASTER-FactorGate inference with full-history causal expanding(20) market Z-score
    class _OptIvMasterGateNet(nn.Module):
        def __init__(self, d_feat: int, d_mkt: int, d_model: int = 32, nhead: int = 4, dropout: float = 0.2) -> None:
            super().__init__()
            self.mkt_gate = nn.Sequential(
                nn.Linear(d_mkt, 32),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(32, d_feat),
            )
            self.in_proj = nn.Linear(d_feat, d_model)
            self.inter_attn = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=d_model * 2,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.res_head = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, 1),
            )

        def forward(self, x_b: torch.Tensor, mkt_b: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
            w = torch.softmax(self.mkt_gate(mkt_b), dim=-1)
            base_score = (x_b * w.unsqueeze(1)).sum(dim=-1)
            h = self.in_proj(x_b)
            h_cross = self.inter_attn(h, src_key_padding_mask=pad_mask)
            res = 0.25 * torch.tanh(self.res_head(h_cross).squeeze(-1))
            return base_score + res

    all_panel_dates = pd.DatetimeIndex(
        np.sort(panel_df.loc[panel_df["date"] >= pd.Timestamp(train_start_date), "date"].unique())
    )
    mkt_join = mkt_base.reindex(all_panel_dates).ffill().fillna(0.0)
    # No unbounded ffill on iv_aligned: mkt_d1 is already calendar-aligned with strict D-1 freshness verified above
    iv_aligned = mkt_d1.reindex(all_panel_dates)
    for col in OPT_IV_MKT_COLS:
        if col in iv_aligned.columns:
            mkt_join[col] = iv_aligned[col]
    missing_mkt_cols = [c for c in mkt_cols if c not in mkt_join.columns]
    if missing_mkt_cols:
        return _fail(f"missing_mkt_cols:{','.join(missing_mkt_cols)}", cboe_status=cboe_status)
    m_df = mkt_join[mkt_cols]
    mkt_z_full = (
        (m_df - m_df.expanding(20).mean())
        / (m_df.expanding(20).std().replace(0, 1.0) + 1e-6)
    ).clip(-3.0, 3.0).fillna(0.0)

    sub_dates = pd.DatetimeIndex(np.sort(sub["date"].unique()))
    sub_syms = sorted(sub["symbol"].unique())
    T_sub, N_sub = len(sub_dates), len(sub_syms)
    d_map = {d: i for i, d in enumerate(sub_dates)}
    s_map = {s: j for j, s in enumerate(sub_syms)}
    ti = np.array([d_map[d] for d in sub["date"]], dtype=np.int32)
    si = np.array([s_map[s] for s in sub["symbol"]], dtype=np.int32)

    X_mg_grid = np.zeros((T_sub, N_sub, len(mg_spec)), dtype=np.float32)
    Active_grid = np.zeros((T_sub, N_sub), dtype=bool)
    X_mg_mat = np.column_stack([rk_df[f].to_numpy(dtype=np.float32) * float(sgn) for f, sgn in mg_spec])
    X_mg_grid[ti, si, :] = X_mg_mat
    Active_grid[ti, si] = True

    M_sub = mkt_z_full.reindex(sub_dates).fillna(0.0).to_numpy(dtype=np.float32)
    X_t = torch.from_numpy(X_mg_grid)
    M_t = torch.from_numpy(M_sub)
    Pad_t = torch.from_numpy(~Active_grid)

    state_dicts = list(mg_ckpt["state_dicts"])
    p_mg_grid = np.zeros((T_sub, N_sub), dtype=np.float64)
    model = _OptIvMasterGateNet(d_feat=len(mg_spec), d_mkt=len(mkt_cols))
    for sd in state_dicts:
        model.load_state_dict(sd)
        model.eval()
        with torch.inference_mode():
            p_mg_grid += model(X_t, M_t, Pad_t).numpy() / len(state_dicts)
    pred_mg5 = p_mg_grid[ti, si].astype(np.float32)

    if not (np.isfinite(pred_lgb).all() and np.isfinite(pred_cat).all() and np.isfinite(pred_mg5).all()):
        return _fail("nonfinite_opt_iv_predictions", cboe_status=cboe_status)

    new_df = pd.DataFrame(
        {
            "date": sub["date"],
            "symbol": sub["symbol"].astype(str),
            "pred_opt_iv_lgb": pred_lgb,
            "pred_opt_iv_cat": pred_cat,
            "pred_opt_iv_mg5": pred_mg5,
        }
    )

    out_path = cdir / "pred_opt_iv.parquet"
    if out_path.is_file():
        old_df = pd.read_parquet(out_path)
        merged = _merge_predictions(old_df, new_df, keep_cols=list(OPT_IV_PRED_COLS))
    else:
        merged = new_df[list(OPT_IV_PRED_COLS)].sort_values(["date", "symbol"]).reset_index(drop=True)

    # Atomic publish ONLY after all computations & checks pass (keeps market_opt_iv_d1 & pred_opt_iv synchronized)
    _atomic_to_parquet(mkt_d1, cdir / "market_opt_iv_d1.parquet", index=True)
    _atomic_to_parquet(merged, out_path, index=False)

    latest_str = pd.to_datetime(merged["date"]).max().strftime("%Y-%m-%d")
    summary = {
        "ok": True,
        "stale": False,
        "latest_date": latest_str,
        "rows_updated": int(len(new_df)),
        "total_rows": int(len(merged)),
        "cboe_status": cboe_status,
        "cboe_last_dates": raw_last_dates,
        "min_latest_coverage": round(min_cov, 4),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    _write_opt_iv_status(cdir, summary)
    return summary


def _run_opt_iv_infer_safe(
    *,
    panel: pd.DataFrame | None = None,
    mkt_raw: pd.DataFrame | None = None,
    cache_dir: Path | None = None,
    models_dir: Path | None = None,
    urlopen_fn: Callable[..., Any] | None = None,
) -> dict[str, Any] | None:
    """Fault-isolated wrapper for `_incremental_infer_opt_iv` used by both incremental and retrain paths."""
    cdir = Path(cache_dir or CACHE_DIR).expanduser()
    try:
        opt_res = _incremental_infer_opt_iv(
            panel=panel,
            mkt_raw=mkt_raw,
            cache_dir=cache_dir,
            models_dir=models_dir,
            urlopen_fn=urlopen_fn,
        )
        if opt_res and opt_res.get("ok"):
            print(
                f"[Refresh] Opt-IV incremental inference updated pred_opt_iv.parquet through "
                f"{opt_res['latest_date']} ({opt_res['rows_updated']} rows in {opt_res['elapsed_sec']}s, "
                f"cboe={opt_res.get('cboe_status')})",
                flush=True,
            )
        return opt_res
    except Exception as exc:
        print(f"[WARN] Opt-IV incremental inference failed (non-blocking): {exc}", file=sys.stderr, flush=True)
        try:
            _write_opt_iv_status(cdir, {"ok": False, "reason": f"exception:{str(exc)[:200]}"})
        except OSError as status_exc:
            print(f"[WARN] Failed to write opt-iv status file: {status_exc}", file=sys.stderr, flush=True)
        return {"ok": False, "reason": f"exception:{exc}"}
