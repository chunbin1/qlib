"""US SuperCore 100 (`us_supercore`) isolated data installation & daily incremental inference pipeline.

Strict Architecture & Safety Guarantees:
1. Physical Isolation:
   - NEVER mutates `~/.qlib/us_apex_cache/`, `~/.qlib/us_apex_models/`,
     `~/.qlib/us_centurion_cache/`, `~/.qlib/us_centurion_models/`, `/Users/lee/code/`,
     `cb_quant.db`, or `private/`.
   - All production artifacts live strictly inside:
     - `~/.qlib/us_supercore_cache/`
     - `~/.qlib/us_supercore_models/`
     - `~/.qlib/us_hub_v1/gold/us_supercore/` & `views/us_supercore_cache/`
   - Every disk write is atomic (`tmp` + `os.replace`).

2. Strict Point-in-Time (PIT) & Zero-Lookahead Guarantees:
   - `insider/us`: effective_date = next_td_strictly_after(filing_date); transaction_date never used.
   - `earnings/us`: effective_date = next_td_strictly_after(date); split-invariant relative SUE.
   - `kline/1d/us` (`ats_*`): strictly D-1 lagged (`.shift(1)`).
   - `treasury/1d/us`, `macro/1d/us`, CBOE `market_opt_iv_d1`: strictly D-1 lagged.
   - `post_close` 5m `be_a50_f10` exit simulation: strictly pessimistic bar-by-bar order
     (stop-loss checked BEFORE breakeven arming on the same bar); causal expanding `ml_z`
     strictly `< target_d`.

3. Fail-Closed Guarantees:
   - Network download failure, stale upstream data, missing required columns, or any NaN/Inf
     in model weights or predictions raises `SuperCoreRefreshError`, refuses to overwrite
     production Parquet shards, and records detailed diagnostics in `supercore_refresh_status.json`.
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence
from zoneinfo import ZoneInfo

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

_QLIB_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_QLIB_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_QLIB_REPO_ROOT))

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from catboost import CatBoostRegressor

from us_apex.daily_refresh import _build_opt_iv_features_for_refresh
from us_centurion.experiments.stage4_vanguard_v25 import (
    EXIT_SPEC_BY_NAME,
    CenturionEventGateNet,
    _cs_rank_norm,
    add_v25_0935_features,
    build_post_close_day_events,
    compute_causal_expanding_ml_z,
    compute_causal_z_for_day,
    compute_v25_trigger_masks,
)
from us_data_hub.v1.alphapilot_us import (
    ALPHAPILOT_BASE_URL,
    build_earnings_sue_features,
    build_insider_features,
    build_one_sided_quality_veto,
    build_tradesize_features_from_wide,
    build_treasury_macro_d1,
)
from us_data_hub.v1.hub import (
    DEFAULT_US_HUB_ROOT,
    LEGACY_APEX_CACHE,
    LEGACY_CENTURION_CACHE,
    LEGACY_SUPERCORE_CACHE,
    SUPERCORE_FILE_MAP,
    build_us_hub,
    verify_us_manifest,
)
from us_supercore.fundamental_demand import (
    DEFAULT_STAGE3_CIK_MAP_PATH,
    DEFAULT_STAGE3_FACTS_DIR,
    FUNDAMENTAL_SIGNAL_COLS,
    PIT_DEMAND_RAW_COLS,
    build_pit_demand_panel,
    compute_supply_chain_resonance,
)
from us_supercore.supply_chain_graph import export_supply_chain_map, load_supply_chain_map

# ---------------------------------------------------------------------------
# Paths & Frozen Data Contract Constants
# ---------------------------------------------------------------------------

DEFAULT_STAGE4_ROOT = Path("~/.qlib/us_opt_roadmap/stage4_100cagr").expanduser()
DEFAULT_STAGE3_ORTH_PATH = Path("~/.qlib/us_opt_roadmap/stage3/processed/stage3_orthogonal_panel.parquet").expanduser()
DEFAULT_SUPERCORE_CACHE_DIR = Path(
    os.environ.get("CBQ_US_SUPERCORE_CACHE_DIR", str(LEGACY_SUPERCORE_CACHE))
).expanduser()
DEFAULT_SUPERCORE_MODELS_DIR = Path(
    os.environ.get("CBQ_US_SUPERCORE_MODELS_DIR", str(Path.home() / ".qlib" / "us_supercore_models"))
).expanduser()
DEFAULT_CENTURION_MODELS_DIR = Path("~/.qlib/us_centurion_models").expanduser()
DEFAULT_BACKUP_DIR = Path("~/.qlib/backups/pre_supercore_20261222").expanduser()

SCHEMA_META_VERSION = "us_supercore.model_meta.v1"
SCHEMA_STATUS_VERSION = "us_supercore.refresh_status.v1"
SCHEMA_LIVE_META_VERSION = "us_supercore.live_meta.v1"

OVERNIGHT_START_DATE = "2018-01-02"
INTRADAY_ML_Z_FLOOR = -0.50
V2_DEFAULT_ML_THR = -0.20
V25_DEFAULT_ML_THR = 0.50
BE_ARM_PCT = 0.05
BE_LOCK_PCT = 0.01

OVERNIGHT_SIGNAL_COLS: tuple[str, ...] = (
    "date",
    "symbol",
    "score_supercore",
    "score_raw_pre_veto",
    "z_rule_35",
    "z_tree_mh_35",
    "z_mg20_ap_30",
    "is_quality_vetoed",
    "pit_fragile_score",
    "sue_std_8q",
    "ins_buy_owners_60d",
    "ins_net_dollar_to_dv_90d",
    "ats_ratio_5_60",
    "opt_beta_skew_60",
)

MACRO_GATE_COLS: tuple[str, ...] = (
    "date",
    "ust_2y",
    "ust_10y",
    "yc_2s10s",
    "yc_3m10y",
    "yc_butterfly_2_5_10",
    "d_ust2y_20d",
    "d_ust2y_60d",
    "rate_shock_flag",
    "vix_d1",
    "vix3m_d1",
    "skew_d1",
    "vrp_d1",
)

INTRADAY_SIGNAL_COLS: tuple[str, ...] = (
    "d",
    "symbol",
    "side",
    "trigger",
    "open_0940",
    "ret_exec",
    "stop_pct",
    "be_arm_pct",
    "be_lock_pct",
    "ml_z",
    "gap_z",
    "prio",
    "gap",
    "dv20",
    "vol20",
    "b1_ret",
    "cloc5",
    "pre_cnt",
    "pre_qm",
    "pre_qmin",
    "pre_qmax",
    "mom_5d",
    "pos_20d",
    "ib_exit_name",
    "ib_exit_mode",
)

OVERNIGHT_MODEL_GROUPS: tuple[str, ...] = (
    "s4_g0_optiv_h40",
    "s4_g3_optiv_h20",
    "s4_g5_ap_full_h20",
)

OPT_IV_STOCK_COLS: tuple[str, ...] = (
    "opt_beta_dvix_60",
    "opt_beta_vrp_60",
    "opt_beta_term_60",
    "opt_beta_skew_60",
    "opt_rv20_to_vix",
    "opt_beta_dvix_x_vrp",
    "opt_beta_dvix_x_term",
)

ZERO_ML_RULE_COLS: tuple[str, ...] = (
    "m5_amihud_20d_fill",
    "idio_mom_120d",
    "fip_cont_60d",
    "anal_fb_60d",
    "fb_sent_20d",
)


class SuperCoreRefreshError(RuntimeError):
    """Fail-closed error raised when upstream sources, weights, or inference fail validation."""


# ---------------------------------------------------------------------------
# MASTER-FactorGate Model Architecture (Exact match to stage4_supercore_colab)
# ---------------------------------------------------------------------------


class MASTERFactorGateNet(nn.Module):
    def __init__(self, d_feat: int, d_mkt: int, d_model: int = 32, nhead: int = 4, dropout: float = 0.2):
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


# ---------------------------------------------------------------------------
# Atomic File I/O & Checkpoint Safety Audit Helpers
# ---------------------------------------------------------------------------


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _norm_iso(d: str | dt.date | pd.Timestamp) -> str:
    if isinstance(d, pd.Timestamp):
        return d.strftime("%Y-%m-%d")
    if isinstance(d, dt.date):
        return d.isoformat()
    s = str(d).strip()
    if len(s) == 8 and s.isdigit():
        return f"{s[:4]}-{s[4:6]}-{s[6:8]}"
    if len(s) >= 10 and s[4] == "-" and s[7] == "-":
        return s[:10]
    raise ValueError(f"Invalid date format: {d!r}")


def _norm_ymd(d: str | dt.date | pd.Timestamp) -> str:
    return _norm_iso(d).replace("-", "")


def _atomic_to_parquet(df: pd.DataFrame, path: Path) -> None:
    target = path.resolve() if path.is_symlink() else path
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    try:
        df.to_parquet(tmp, index=False)
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _atomic_write_json(payload: dict[str, Any], path: Path) -> None:
    target = path.resolve() if path.is_symlink() else path
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    try:
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _atomic_copy_file(src: Path, dst: Path) -> None:
    if not src.is_file():
        raise FileNotFoundError(f"Source file missing: {src}")
    target = dst.resolve() if dst.is_symlink() else dst
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _publish_to_cache_and_hub(
    df_or_json: pd.DataFrame | dict[str, Any],
    filename: str,
    *,
    cache_dir: Path,
    hub_root: Path | None,
) -> None:
    """Atomically write contract artifact to `cache_dir` and mirror to `hub_root/gold/us_supercore/`."""
    dsts = [cache_dir / filename]
    if hub_root is not None and filename in SUPERCORE_FILE_MAP:
        dsts.append(hub_root / SUPERCORE_FILE_MAP[filename])
    for dst in dsts:
        if isinstance(df_or_json, pd.DataFrame):
            _atomic_to_parquet(df_or_json, dst)
        else:
            _atomic_write_json(df_or_json, dst)


def verify_pt_checkpoint_finite(pt_path: Path) -> dict[str, int]:
    """Assert 100% finite (zero NaN/Inf) across EVERY tensor in a `.pt` checkpoint."""
    if not pt_path.is_file():
        raise SuperCoreRefreshError(f"Missing checkpoint file: {pt_path}")
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise SuperCoreRefreshError(f"Invalid checkpoint payload in {pt_path}: expected dict")

    sds = ckpt.get("state_dicts") or ckpt.get("states") or []
    if not sds and ckpt.get("state_dict"):
        sds = [ckpt["state_dict"]]
    if not sds and all(isinstance(v, torch.Tensor) for v in ckpt.values()):
        sds = [ckpt]
    if not sds:
        raise SuperCoreRefreshError(f"No state_dicts/states found in {pt_path}")

    total_params = 0
    non_finite = 0
    for idx, sd in enumerate(sds):
        if not isinstance(sd, dict) or not sd:
            raise SuperCoreRefreshError(f"Empty/invalid state_dict[{idx}] in {pt_path}")
        for name, tensor in sd.items():
            if not isinstance(tensor, torch.Tensor):
                continue
            n = int(tensor.numel())
            total_params += n
            bad = int((~torch.isfinite(tensor)).sum().item())
            if bad > 0:
                non_finite += bad
                raise SuperCoreRefreshError(
                    f"Non-finite weights detected in {pt_path.name} seed[{idx}] param '{name}': {bad}/{n}"
                )
    if total_params <= 0:
        raise SuperCoreRefreshError(f"Zero parameters found in {pt_path}")
    return {"n_seeds": len(sds), "total_params": total_params, "non_finite": non_finite}


def _cs_z_series_by_date(df: pd.DataFrame, col: str, date_col: str = "date") -> pd.Series:
    """Exact cross-sectional Z-score per date matching `stage4_centurion_100_eval._cs_z_mat` (ddof=0)."""
    vals = pd.to_numeric(df[col], errors="coerce").astype(np.float64)
    grp = vals.groupby(df[date_col], sort=False)
    mu = grp.transform("mean")
    sd = grp.transform(lambda s: float(np.nanstd(s.to_numpy(dtype=np.float64))))
    sd = sd.where((sd > 0.0) & np.isfinite(sd), np.nan)
    out = (vals - mu) / (sd + 1e-9)
    return out.where(np.isfinite(out), np.nan)


def _compute_zero_ml_rule(df: pd.DataFrame, date_col: str = "date") -> pd.Series:
    """Canonical 5-factor zero-ML rule anchor (cross-sectional percentile ranks per date)."""
    missing = [c for c in ZERO_ML_RULE_COLS if c not in df.columns]
    if missing:
        raise SuperCoreRefreshError(f"Missing required zero_ml_rule columns: {missing}")
    rks: dict[str, pd.Series] = {}
    grp = df.groupby(date_col, sort=False)
    for c in ZERO_ML_RULE_COLS:
        rks[c] = grp[c].rank(pct=True).fillna(0.5)
    return (
        (1.0 - rks["m5_amihud_20d_fill"])
        + rks["idio_mom_120d"]
        + rks["fip_cont_60d"]
        + 0.5 * rks["anal_fb_60d"]
        + 0.5 * rks["fb_sent_20d"]
    ).astype(np.float64)


def _compute_mkt_z_matrix(mkt_raw: pd.DataFrame, dates: pd.DatetimeIndex, mkt_cols: Sequence[str]) -> np.ndarray:
    """Exact expanding Z-score normalization matching `stage4_supercore_colab._compute_mkt_z`."""
    m_df = mkt_raw.copy()
    m_df.index = pd.to_datetime(m_df.index)
    m_df = m_df.reindex(dates).ffill().fillna(0.0)
    for col in mkt_cols:
        if col not in m_df.columns:
            m_df[col] = 0.0
    m_df = m_df[list(mkt_cols)]
    mkt_z = (
        (m_df - m_df.expanding(20).mean())
        / (m_df.expanding(20).std().replace(0, 1.0) + 1e-6)
    ).clip(-3.0, 3.0).fillna(0.0)
    arr = mkt_z.to_numpy(dtype=np.float32)
    return np.nan_to_num(arr, nan=0.0, posinf=3.0, neginf=-3.0)


def _record_status(
    *,
    cache_dir: Path,
    hub_root: Path | None,
    mode: str,
    status: str,
    latest_signal_date: str | None = None,
    latest_macro_date: str | None = None,
    latest_intraday_date: str | None = None,
    sources_freshness: dict[str, Any] | None = None,
    details: dict[str, Any] | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    """Atomically persist `supercore_refresh_status.json` preserving prior known dates on failure."""
    prev_p = cache_dir / "supercore_refresh_status.json"
    prev: dict[str, Any] = {}
    if prev_p.is_file():
        try:
            prev = json.loads(prev_p.read_text(encoding="utf-8"))
        except Exception:
            prev = {}

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_STATUS_VERSION,
        "updated_at_utc": _utc_now(),
        "mode": mode,
        "status": status,
        "latest_signal_date": latest_signal_date or prev.get("latest_signal_date"),
        "latest_macro_date": latest_macro_date or prev.get("latest_macro_date"),
        "latest_intraday_date": latest_intraday_date or prev.get("latest_intraday_date"),
        "sources_freshness": sources_freshness if sources_freshness is not None else prev.get("sources_freshness", {}),
        "details": details if details is not None else prev.get("details", {}),
        "error": error,
    }
    _publish_to_cache_and_hub(payload, "supercore_refresh_status.json", cache_dir=cache_dir, hub_root=hub_root)
    return payload


# ---------------------------------------------------------------------------
# Formatting Helpers for Canonical 4 Parquet Contracts
# ---------------------------------------------------------------------------


def _build_macro_gate_df(
    treasury_macro_d1: pd.DataFrame,
    market_opt_iv_d1: pd.DataFrame,
    start_date: str = OVERNIGHT_START_DATE,
) -> pd.DataFrame:
    """Build strictly D-1 aligned `supercore_macro_gate_d1.parquet`."""
    tm = treasury_macro_d1.copy()
    if "date" in tm.columns:
        tm["date"] = pd.to_datetime(tm["date"])
        tm = tm.set_index("date")
    else:
        tm.index = pd.to_datetime(tm.index)
    tm = tm.sort_index()

    iv = market_opt_iv_d1.copy()
    if "date" in iv.columns:
        iv["date"] = pd.to_datetime(iv["date"])
        iv = iv.set_index("date")
    else:
        iv.index = pd.to_datetime(iv.index)
    iv = iv.sort_index()

    req_tm = ("ust_2y", "ust_10y", "yc_2s10s", "yc_3m10y", "yc_butterfly_2_5_10", "d_ust2y_20d", "d_ust2y_60d")
    missing_tm = [c for c in req_tm if c not in tm.columns]
    if missing_tm:
        raise SuperCoreRefreshError(f"Missing Treasury columns in market_treasury_macro_d1: {missing_tm}")

    req_iv = ("opt_vix", "opt_vix3m", "opt_skew", "opt_vrp")
    missing_iv = [c for c in req_iv if c not in iv.columns]
    if missing_iv:
        raise SuperCoreRefreshError(f"Missing Opt-IV columns in market_opt_iv_d1: {missing_iv}")

    dates_idx = tm.index[tm.index >= pd.Timestamp(start_date)]
    if len(dates_idx) == 0:
        raise SuperCoreRefreshError(f"No macro dates >= {start_date}")

    tm_s = tm.reindex(dates_idx).ffill()
    iv_s = iv.reindex(dates_idx).ffill()

    d20 = pd.to_numeric(tm_s["d_ust2y_20d"], errors="coerce")
    d60 = pd.to_numeric(tm_s["d_ust2y_60d"], errors="coerce")
    rate_shock = ((d20 > 0.40) | (d60 > 0.75)).fillna(False).astype(bool)

    out = pd.DataFrame(
        {
            "date": dates_idx.strftime("%Y-%m-%d"),
            "ust_2y": pd.to_numeric(tm_s["ust_2y"], errors="coerce").astype(np.float64),
            "ust_10y": pd.to_numeric(tm_s["ust_10y"], errors="coerce").astype(np.float64),
            "yc_2s10s": pd.to_numeric(tm_s["yc_2s10s"], errors="coerce").astype(np.float64),
            "yc_3m10y": pd.to_numeric(tm_s["yc_3m10y"], errors="coerce").astype(np.float64),
            "yc_butterfly_2_5_10": pd.to_numeric(tm_s["yc_butterfly_2_5_10"], errors="coerce").astype(np.float64),
            "d_ust2y_20d": d20.astype(np.float64),
            "d_ust2y_60d": d60.astype(np.float64),
            "rate_shock_flag": rate_shock,
            "vix_d1": pd.to_numeric(iv_s["opt_vix"], errors="coerce").astype(np.float64),
            "vix3m_d1": pd.to_numeric(iv_s["opt_vix3m"], errors="coerce").astype(np.float64),
            "skew_d1": pd.to_numeric(iv_s["opt_skew"], errors="coerce").astype(np.float64),
            "vrp_d1": pd.to_numeric(iv_s["opt_vrp"], errors="coerce").astype(np.float64),
        }
    )
    num_cols = [c for c in MACRO_GATE_COLS if c not in ("date", "rate_shock_flag")]
    for c in num_cols:
        if not np.isfinite(out[c].to_numpy(dtype=np.float64)).all():
            bad_cnt = int((~np.isfinite(out[c].to_numpy(dtype=np.float64))).sum())
            raise SuperCoreRefreshError(f"Non-finite values in supercore_macro_gate_d1.{c}: {bad_cnt}")
    return out[list(MACRO_GATE_COLS)].reset_index(drop=True)


def _format_intraday_short_signals(
    wf_df: pd.DataFrame,
    *,
    ml_z_series: pd.Series | np.ndarray,
    ret_col: str = "ret_sh_ib_be_a50_f10",
    ml_z_floor: float = INTRADAY_ML_Z_FLOOR,
) -> pd.DataFrame:
    """Format strictly causal SHORT candidate signals (`be_a50_f10`) matching frozen schema."""
    df = wf_df.copy()
    df["d"] = df["d"].astype(str).str.replace("-", "", regex=False).str.slice(0, 8)
    if "is_event_0940" in df.columns:
        df = df[df["is_event_0940"].fillna(False).astype(bool)].copy()
    if df.empty:
        return pd.DataFrame(columns=list(INTRADAY_SIGNAL_COLS))

    ml_z_arr = np.asarray(ml_z_series, dtype=np.float32)
    if len(ml_z_arr) != len(df):
        raise SuperCoreRefreshError(f"ml_z length mismatch: {len(ml_z_arr)} != {len(df)}")
    if not np.isfinite(ml_z_arr).all():
        raise SuperCoreRefreshError("Non-finite ml_z detected in intraday short signal builder")

    df["ml_z_short"] = ml_z_arr
    if "open_0940" not in df.columns:
        df["open_0940"] = (df["open_1d"] * (1.0 + df["b1_ret"].fillna(0.0))).astype(np.float32)
    df["stop_pct"] = np.maximum(0.025, 2.0 * df["vol20"].fillna(0.02).to_numpy(dtype=np.float64)).astype(np.float32)

    masks = compute_v25_trigger_masks(df)
    m_sh = masks["c_short"] & (df["ml_z_short"] >= float(ml_z_floor))
    if not m_sh.any():
        return pd.DataFrame(columns=list(INTRADAY_SIGNAL_COLS))

    sub = df.loc[m_sh].copy()
    c_s2_sub = masks["c_s2"].loc[m_sh]
    c_s3_sub = masks["c_s3"].loc[m_sh]

    sym_col = "symbol" if "symbol" in sub.columns else "sym"
    pre_qmin_s = sub["pre_qmin"].fillna(0.0) if "pre_qmin" in sub.columns else 0.0
    ml_z_v = sub["ml_z_short"].astype(np.float32)
    prio = (
        sub["gap_z"].abs()
        * (1.0 + (-pre_qmin_s).clip(0.0, 1.0))
        * (1.0 + 0.4 * ml_z_v.clip(-1.0, 3.0))
    ).astype(np.float32)
    trigger = np.where(c_s2_sub, "S2_Overheat", np.where(c_s3_sub, "S3_ExtGap", "S1_BadNews"))

    if ret_col not in sub.columns:
        raise SuperCoreRefreshError(f"Missing intraday exit return column {ret_col!r}")
    ret_exec = pd.to_numeric(sub[ret_col], errors="coerce").astype(np.float32)
    if not np.isfinite(ret_exec.to_numpy(dtype=np.float64)).all():
        raise SuperCoreRefreshError(f"Non-finite ret_exec values in {ret_col!r}")

    out = pd.DataFrame(
        {
            "d": sub["d"].astype(str),
            "symbol": sub[sym_col].astype(str),
            "side": "SHORT",
            "trigger": trigger,
            "open_0940": pd.to_numeric(sub["open_0940"], errors="coerce").astype(np.float32),
            "ret_exec": ret_exec,
            "stop_pct": sub["stop_pct"].astype(np.float32),
            "be_arm_pct": np.float32(BE_ARM_PCT),
            "be_lock_pct": np.float32(BE_LOCK_PCT),
            "ml_z": ml_z_v,
            "gap_z": pd.to_numeric(sub["gap_z"], errors="coerce").astype(np.float32),
            "prio": prio,
            "gap": pd.to_numeric(sub.get("gap", 0.0), errors="coerce").fillna(0.0).astype(np.float32),
            "dv20": pd.to_numeric(sub.get("dv20", 0.0), errors="coerce").fillna(0.0).astype(np.float32),
            "vol20": pd.to_numeric(sub.get("vol20", 0.02), errors="coerce").fillna(0.02).astype(np.float32),
            "b1_ret": pd.to_numeric(sub.get("b1_ret", 0.0), errors="coerce").fillna(0.0).astype(np.float32),
            "cloc5": pd.to_numeric(sub.get("cloc5", 0.5), errors="coerce").fillna(0.5).astype(np.float32),
            "pre_cnt": pd.to_numeric(sub.get("pre_cnt", 0.0), errors="coerce").fillna(0.0).astype(np.float32),
            "pre_qm": pd.to_numeric(sub.get("pre_qm", 0.0), errors="coerce").fillna(0.0).astype(np.float32),
            "pre_qmin": pd.to_numeric(sub.get("pre_qmin", 0.0), errors="coerce").fillna(0.0).astype(np.float32),
            "pre_qmax": pd.to_numeric(sub.get("pre_qmax", 0.0), errors="coerce").fillna(0.0).astype(np.float32),
            "mom_5d": pd.to_numeric(sub.get("mom_5d", 0.0), errors="coerce").fillna(0.0).astype(np.float32),
            "pos_20d": pd.to_numeric(sub.get("pos_20d", 0.5), errors="coerce").fillna(0.5).astype(np.float32),
            "ib_exit_name": "be_a50_f10",
            "ib_exit_mode": "breakeven",
        }
    )
    out = (
        out.sort_values(["d", "prio", "symbol"], ascending=[True, False, True])
        .drop_duplicates(subset=["d", "symbol"], keep="first")
        .reset_index(drop=True)
    )
    return out[list(INTRADAY_SIGNAL_COLS)]


def _predict_intraday_short_single_day(
    day_df: pd.DataFrame,
    *,
    feats_short: Sequence[str],
    mkt_cols: Sequence[str],
    mkt_scale_div: Sequence[float] | None,
    lgb_path: Path,
    cat_path: Path,
    gate_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run LGB + CatBoost + 5-seed Gate inference for a single trading day with fail-closed feature & weight checks."""
    verify_pt_checkpoint_finite(gate_path)
    req_cols = sorted(set(feats_short) | set(mkt_cols))
    missing_cols = [c for c in req_cols if c not in day_df.columns]
    if missing_cols:
        raise SuperCoreRefreshError(
            f"Missing required intraday feature/market columns for {gate_path.name} (fail-closed): {missing_cols}"
        )

    df_d = day_df.copy()
    for c in mkt_cols:
        vals = pd.to_numeric(df_d[c], errors="coerce")
        if vals.isna().all():
            raise SuperCoreRefreshError(
                f"Intraday market feature {c!r} is 100% NaN for {gate_path.name} (fail-closed)"
            )
        df_d[c] = vals.fillna(0.0).astype(np.float32)
    for c in feats_short:
        df_d[c] = pd.to_numeric(df_d[c], errors="coerce").fillna(0.0).astype(np.float32)

    scale = np.asarray(mkt_scale_div if mkt_scale_div else [1.0] * len(mkt_cols), dtype=np.float32)
    mkt_mat_day = np.clip(df_d[list(mkt_cols)].to_numpy(dtype=np.float32) / scale[None, :], -5.0, 5.0).astype(
        np.float32
    )
    x_mat = _cs_rank_norm(df_d, list(feats_short), "d")

    m_lgb = lgb.Booster(model_file=str(lgb_path))
    m_cat = CatBoostRegressor()
    m_cat.load_model(str(cat_path))
    p_lgb = np.asarray(m_lgb.predict(x_mat), dtype=np.float32)
    p_cat = np.asarray(m_cat.predict(x_mat), dtype=np.float32)

    ckpt = torch.load(gate_path, map_location="cpu", weights_only=False)
    states = list(ckpt.get("states") or ckpt.get("state_dicts") or [])
    xt = torch.from_numpy(x_mat).float().unsqueeze(0)
    mt = torch.from_numpy(mkt_mat_day[0:1]).float()
    pad = torch.zeros((1, len(df_d)), dtype=torch.bool)
    p_gate = np.zeros(len(df_d), dtype=np.float32)
    with torch.no_grad():
        for st in states:
            net = CenturionEventGateNet(int(ckpt["d_feat"]), int(ckpt["d_mkt"]), d_model=32, nhead=4, dropout=0.25)
            net.load_state_dict(st)
            net.eval()
            p_gate += net(xt, mt, pad).squeeze(0).cpu().numpy().astype(np.float32) / float(len(states))

    if not (np.isfinite(p_cat).all() and np.isfinite(p_lgb).all() and np.isfinite(p_gate).all()):
        raise SuperCoreRefreshError(f"Non-finite intraday predictions from {gate_path.name}")
    return p_cat, p_lgb, p_gate


# ---------------------------------------------------------------------------
# Overnight Model Inference Helpers (Last-Fold Trees + 5-Seed MASTER-Gate)
# ---------------------------------------------------------------------------


def _infer_overnight_models_on_dates(
    panel_df: pd.DataFrame,
    mkt_all: pd.DataFrame,
    target_dates: Sequence[pd.Timestamp],
    *,
    models_dir: Path,
) -> pd.DataFrame:
    """Run last-fold `s4_g0_optiv_h40`, `s4_g3_optiv_h20`, and `s4_g5_ap_full_h20` on `target_dates`.

    Strictly causal:
    - Cross-sectional feature ranks computed strictly within each individual `date` (zero cross-day leak).
    - Market-state Z-scores computed via expanding window strictly `<= date` on `mkt_all`.
    - Enforces 100% finite weights & predictions (zero silent fallback).
    """
    t_set = {pd.Timestamp(d).normalize() for d in target_dates}
    sub = panel_df[panel_df["date"].isin(t_set)].sort_values(["date", "symbol"]).reset_index(drop=True)
    if sub.empty:
        raise SuperCoreRefreshError("No panel rows found for requested target_dates")

    # Load metas & verify all checkpoints first (fail fast before compute)
    g_cfgs: dict[str, dict[str, Any]] = {}
    all_feat_cols: set[str] = set()
    for gname in ("s4_g0_optiv_h40", "s4_g3_optiv_h20"):
        gdir = models_dir / gname
        tmeta = json.loads((gdir / "trees_meta.json").read_text(encoding="utf-8"))
        tree_spec = [(str(f), int(s)) for f, s in tmeta["tree_spec"]]
        g_cfgs[gname] = {"tree_spec": tree_spec, "dir": gdir}
        all_feat_cols.update(f for f, _ in tree_spec)

    g5_dir = models_dir / "s4_g5_ap_full_h20"
    g5_pt = g5_dir / "master_gate_5s.pt"
    verify_pt_checkpoint_finite(g5_pt)
    g5_ckpt = torch.load(g5_pt, map_location="cpu", weights_only=False)
    mg_spec = [(str(f), int(s)) for f, s in g5_ckpt["mono_spec"]]
    mg_mkt_cols = [str(c) for c in g5_ckpt["mkt_cols"]]
    all_feat_cols.update(f for f, _ in mg_spec)

    missing_feats = [c for c in sorted(all_feat_cols) if c not in sub.columns]
    if missing_feats:
        raise SuperCoreRefreshError(f"Missing required overnight model feature columns: {missing_feats}")

    # Cross-sectional rank-normalization strictly within each target date
    rk_df = pd.DataFrame(index=sub.index)
    grp = sub.groupby("date", sort=False)
    for c in sorted(all_feat_cols):
        rk = grp[c].rank(pct=True)
        rk_df[c] = (rk * 2.0 - 1.0).fillna(0.0).astype(np.float32)

    out = sub[["date", "symbol"]].copy()

    # 1. Compact 22f Opt-IV H40 & H20 Monotone Trees (LGB + CatBoost)
    for gname in ("s4_g0_optiv_h40", "s4_g3_optiv_h20"):
        gdir = g_cfgs[gname]["dir"]
        t_feats = [f for f, _ in g_cfgs[gname]["tree_spec"]]
        x_tree = rk_df[t_feats].to_numpy(dtype=np.float32)
        m_lgb = lgb.Booster(model_file=str(gdir / "lgb_seed0.txt"))
        m_cat = CatBoostRegressor()
        m_cat.load_model(str(gdir / "cat_seed0.cbm"))
        p_lgb = np.asarray(m_lgb.predict(x_tree), dtype=np.float32)
        p_cat = np.asarray(m_cat.predict(x_tree), dtype=np.float32)
        if not (np.isfinite(p_lgb).all() and np.isfinite(p_cat).all()):
            raise SuperCoreRefreshError(f"Non-finite tree predictions in {gname}")
        out[f"{gname}_lgb"] = p_lgb
        out[f"{gname}_cat"] = p_cat

    # 2. Treasury-Gated AlphaPilot 5-seed MASTER-Gate H20 (`s4_g5_ap_full_h20`)
    train_start = pd.Timestamp(g5_ckpt.get("train_start_date", "2015-06-01"))
    max_t = max(t_set)
    mkt_hist = mkt_all.copy()
    mkt_hist.index = pd.to_datetime(mkt_hist.index)
    mkt_hist = mkt_hist.sort_index()
    # Strictly <= max_t so expanding Z-score is 100% causal (truncation invariant!)
    mkt_cal = mkt_hist.index[(mkt_hist.index >= train_start) & (mkt_hist.index <= max_t)]
    if len(mkt_cal) == 0:
        raise SuperCoreRefreshError("Empty market state calendar for MASTER-Gate inference")
    mkt_z_all = _compute_mkt_z_matrix(mkt_hist.loc[mkt_cal], mkt_cal, mg_mkt_cols)
    mkt_z_by_date = {pd.Timestamp(d).normalize(): mkt_z_all[i] for i, d in enumerate(mkt_cal)}

    states = list(g5_ckpt["state_dicts"])
    models: list[MASTERFactorGateNet] = []
    for sd in states:
        net = MASTERFactorGateNet(d_feat=len(mg_spec), d_mkt=len(mg_mkt_cols), d_model=32, nhead=4, dropout=0.2)
        net.load_state_dict(sd)
        net.eval()
        models.append(net)

    mg_preds = np.full(len(sub), np.nan, dtype=np.float32)
    x_mg_all = np.column_stack([rk_df[f].to_numpy(dtype=np.float32) * float(sgn) for f, sgn in mg_spec])

    with torch.no_grad():
        for d_val, idxs in sub.groupby("date", sort=True).groups.items():
            d_ts = pd.Timestamp(d_val).normalize()
            if d_ts not in mkt_z_by_date:
                raise SuperCoreRefreshError(f"Market state missing date {d_ts.strftime('%Y-%m-%d')} for MASTER-Gate")
            pos = np.asarray(idxs, dtype=np.int64)
            xt = torch.from_numpy(x_mg_all[pos]).float().unsqueeze(0)
            mt = torch.from_numpy(mkt_z_by_date[d_ts]).float().unsqueeze(0)
            pad = torch.zeros((1, len(pos)), dtype=torch.bool)
            acc = np.zeros(len(pos), dtype=np.float64)
            for net in models:
                acc += net(xt, mt, pad).squeeze(0).cpu().numpy().astype(np.float64) / float(len(models))
            if not np.isfinite(acc).all():
                raise SuperCoreRefreshError(f"Non-finite MASTER-Gate predictions on {d_ts.strftime('%Y-%m-%d')}")
            mg_preds[pos] = acc.astype(np.float32)

    out["s4_g5_ap_full_h20_mg5"] = mg_preds
    return out


def _infer_fundamental_models_on_dates(
    panel_df: pd.DataFrame,
    mkt_all: pd.DataFrame,
    target_dates: Sequence[pd.Timestamp],
    *,
    models_dir: Path,
    model_subdir: str = "fund_v1",
    file_prefix: str = "fund_v1",
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Run last-fold `fund_v1` or `dyn_v2` (H40/H20 conditioned-liquidity + PIT demand trees & 5-seed MASTER-Gate).

    Strictly causal:
    - Cross-sectional feature ranks computed strictly within each individual `date` (zero cross-day leak).
    - Market-state Z-scores computed via expanding window strictly `<= max(target_dates)`.
    - Enforces 100% finite checkpoint weights & predictions (fail-closed).
    """
    t_set = {pd.Timestamp(d).normalize() for d in target_dates}
    sub = panel_df[panel_df["date"].isin(t_set)].sort_values(["date", "symbol"]).reset_index(drop=True)
    if sub.empty:
        raise SuperCoreRefreshError("No panel rows found for requested fundamental target_dates")

    fdir = Path(models_dir).expanduser() / model_subdir
    meta_p = fdir / f"{file_prefix}_meta.json"
    if not meta_p.is_file():
        raise SuperCoreRefreshError(f"Missing {file_prefix} model metadata: {meta_p}")
    fmeta = json.loads(meta_p.read_text(encoding="utf-8"))
    tree_spec = [(str(f), int(s)) for f, s in fmeta["tree_spec"]]
    ens_w = {str(k): float(v) for k, v in (fmeta.get("ensemble_weights") or {}).items()}
    if not ens_w:
        ens_w = {"z_rule_35": 0.30, "z_tree_cond": 0.35, "z_mg_fund": 0.20, "z_demand_fund": 0.15}

    mg_pt = fdir / f"{file_prefix}_mg_5s.pt"
    verify_pt_checkpoint_finite(mg_pt)
    mg_ckpt = torch.load(mg_pt, map_location="cpu", weights_only=False)
    mg_spec = [(str(f), int(s)) for f, s in mg_ckpt["mono_spec"]]
    mg_mkt_cols = [str(c) for c in mg_ckpt["mkt_cols"]]

    all_feat_cols = sorted({f for f, _ in tree_spec} | {f for f, _ in mg_spec})
    rk_df = pd.DataFrame(index=sub.index)
    grp = sub.groupby("date", sort=False)
    for c in all_feat_cols:
        if c not in sub.columns:
            rk_df[c] = np.float32(0.0)
        else:
            rk = grp[c].rank(pct=True)
            rk_df[c] = (rk * 2.0 - 1.0).fillna(0.0).astype(np.float32)

    out = sub[["date", "symbol"]].copy()

    # 1. H40 & H20 Conditioned-Liquidity + PIT Demand Trees (LGB + CatBoost)
    t_feats = [f for f, _ in tree_spec]
    x_tree = rk_df[t_feats].to_numpy(dtype=np.float32)
    for horizon in ("h40", "h20"):
        lgb_p = fdir / f"{file_prefix}_{horizon}_lgb.txt"
        cat_p = fdir / f"{file_prefix}_{horizon}_cat.cbm"
        if not lgb_p.is_file() or not cat_p.is_file():
            raise SuperCoreRefreshError(f"Missing {file_prefix} {horizon} tree weights in {fdir}")
        m_lgb = lgb.Booster(model_file=str(lgb_p))
        m_cat = CatBoostRegressor()
        m_cat.load_model(str(cat_p))
        p_lgb = np.asarray(m_lgb.predict(x_tree), dtype=np.float32)
        p_cat = np.asarray(m_cat.predict(x_tree), dtype=np.float32)
        if not (np.isfinite(p_lgb).all() and np.isfinite(p_cat).all()):
            raise SuperCoreRefreshError(f"Non-finite {file_prefix} {horizon} tree predictions")
        out[f"{file_prefix}_{horizon}_lgb"] = p_lgb
        out[f"{file_prefix}_{horizon}_cat"] = p_cat

    # 2. 5-Seed MASTER-FactorGate (`fund_v1_mg_5s.pt`)
    train_start = pd.Timestamp(mg_ckpt.get("train_start_date", "2015-06-01"))
    max_t = max(t_set)
    mkt_hist = mkt_all.copy()
    mkt_hist.index = pd.to_datetime(mkt_hist.index).normalize()
    mkt_hist = mkt_hist.sort_index()
    mkt_cal = mkt_hist.index[(mkt_hist.index >= train_start) & (mkt_hist.index <= max_t)]
    if len(mkt_cal) == 0:
        raise SuperCoreRefreshError(f"Empty market state calendar for {file_prefix} MASTER-Gate inference")
    mkt_z_all = _compute_mkt_z_matrix(mkt_hist.loc[mkt_cal], mkt_cal, mg_mkt_cols)
    mkt_z_by_date = {pd.Timestamp(d).normalize(): mkt_z_all[i] for i, d in enumerate(mkt_cal)}

    states = list(mg_ckpt["state_dicts"])
    models: list[MASTERFactorGateNet] = []
    for sd in states:
        net = MASTERFactorGateNet(
            d_feat=len(mg_spec),
            d_mkt=len(mg_mkt_cols),
            d_model=int(mg_ckpt.get("d_model", 32)),
            nhead=int(mg_ckpt.get("nhead", 4)),
            dropout=float(mg_ckpt.get("dropout", 0.2)),
        )
        net.load_state_dict(sd)
        net.eval()
        models.append(net)

    mg_preds = np.full(len(sub), np.nan, dtype=np.float32)
    x_mg_all = np.column_stack([rk_df[f].to_numpy(dtype=np.float32) * float(sgn) for f, sgn in mg_spec])

    with torch.no_grad():
        for d_val, idxs in sub.groupby("date", sort=True).groups.items():
            d_ts = pd.Timestamp(d_val).normalize()
            if d_ts not in mkt_z_by_date:
                raise SuperCoreRefreshError(
                    f"Market state missing date {d_ts.strftime('%Y-%m-%d')} for {file_prefix} MASTER-Gate"
                )
            pos = np.asarray(idxs, dtype=np.int64)
            xt = torch.from_numpy(x_mg_all[pos]).float().unsqueeze(0)
            mt = torch.from_numpy(mkt_z_by_date[d_ts]).float().unsqueeze(0)
            pad = torch.zeros((1, len(pos)), dtype=torch.bool)
            acc = np.zeros(len(pos), dtype=np.float64)
            for net in models:
                acc += net(xt, mt, pad).squeeze(0).cpu().numpy().astype(np.float64) / float(len(models))
            if not np.isfinite(acc).all():
                raise SuperCoreRefreshError(f"Non-finite {file_prefix} MASTER-Gate predictions on {d_ts.strftime('%Y-%m-%d')}")
            mg_preds[pos] = acc.astype(np.float32)

    out[f"{file_prefix}_mg_5s"] = mg_preds
    return out, ens_w


def _compose_fundamental_signals_df(
    panel_with_sc: pd.DataFrame,
    preds_df: pd.DataFrame,
    *,
    ensemble_weights: dict[str, float] | None = None,
    file_prefix: str = "fund_v1",
    extra_cols: Sequence[str] = (),
) -> pd.DataFrame:
    """Assemble exact frozen contract `supercore_fundamental_signals.parquet` (or `supercore_dynamic_signals.parquet`)."""
    w = ensemble_weights or {"z_rule_35": 0.30, "z_tree_cond": 0.35, "z_mg_fund": 0.20, "z_demand_fund": 0.15}
    df = panel_with_sc.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()

    p = preds_df.copy()
    p["date"] = pd.to_datetime(p["date"]).dt.normalize()
    p["symbol"] = p["symbol"].astype(str).str.strip().str.upper()

    merged = df.merge(
        p[
            [
                "date",
                "symbol",
                f"{file_prefix}_h40_lgb",
                f"{file_prefix}_h40_cat",
                f"{file_prefix}_h20_lgb",
                f"{file_prefix}_h20_cat",
                f"{file_prefix}_mg_5s",
            ]
        ],
        on=["date", "symbol"],
        how="left",
    ).sort_values(["date", "symbol"]).reset_index(drop=True)

    t40 = 0.5 * (
        _cs_z_series_by_date(merged, f"{file_prefix}_h40_lgb")
        + _cs_z_series_by_date(merged, f"{file_prefix}_h40_cat")
    )
    t20 = 0.5 * (
        _cs_z_series_by_date(merged, f"{file_prefix}_h20_lgb")
        + _cs_z_series_by_date(merged, f"{file_prefix}_h20_cat")
    )
    z_tree_cond = (0.5 * t40 + 0.5 * t20).astype(np.float64)
    z_mg_fund = _cs_z_series_by_date(merged, f"{file_prefix}_mg_5s").astype(np.float64)

    if "z_rule_35" in merged.columns and merged["z_rule_35"].notna().all():
        z_rule = pd.to_numeric(merged["z_rule_35"], errors="coerce").astype(np.float64)
    else:
        merged["_zero_ml_rule"] = _compute_zero_ml_rule(merged, date_col="date")
        z_rule = _cs_z_series_by_date(merged, "_zero_ml_rule").astype(np.float64)

    z_demand = pd.to_numeric(merged["z_demand_fund"], errors="coerce").fillna(0.0).astype(np.float64)

    score_raw = (
        float(w.get("z_rule_35", 0.30)) * z_rule
        + float(w.get("z_tree_cond", 0.35)) * z_tree_cond
        + float(w.get("z_mg_fund", 0.20)) * z_mg_fund
        + float(w.get("z_demand_fund", 0.15)) * z_demand
    ).astype(np.float64)

    pit_qv_fb = pd.to_numeric(merged.get("pit_quality_veto", 0.0), errors="coerce").fillna(0.0) > 0.5
    if "is_quality_vetoed" in merged.columns:
        qv_raw = merged["is_quality_vetoed"]
        qv = qv_raw.where(qv_raw.notna(), pit_qv_fb).astype(bool)
    else:
        qv = pit_qv_fb.astype(bool)
    blowoff = merged["is_blowoff_reversal"].fillna(False).astype(bool)
    veto_any = (qv | blowoff).to_numpy(dtype=bool)
    score_final = np.where(veto_any, -9.0, score_raw.to_numpy(dtype=np.float64)).astype(np.float64)

    for col_name, arr in (
        ("z_tree_cond", z_tree_cond.to_numpy(dtype=np.float64)),
        ("z_demand_fund", z_demand.to_numpy(dtype=np.float64)),
        ("score_fund_raw_pre_veto", score_raw.to_numpy(dtype=np.float64)),
        ("score_supercore_fund", score_final),
    ):
        bad = int((~np.isfinite(arr)).sum())
        if bad > 0:
            raise SuperCoreRefreshError(f"Non-finite values in fundamental signal column {col_name!r}: {bad}/{len(arr)}")

    def _f32(col: str) -> np.ndarray:
        if col in merged.columns:
            return pd.to_numeric(merged[col], errors="coerce").to_numpy(dtype=np.float32)
        return np.full(len(merged), np.nan, dtype=np.float32)

    out = pd.DataFrame(
        {
            "date": merged["date"].dt.strftime("%Y-%m-%d"),
            "symbol": merged["symbol"].astype(str),
            "score_supercore_fund": score_final,
            "score_fund_raw_pre_veto": score_raw.to_numpy(dtype=np.float64),
            "z_demand_fund": z_demand.to_numpy(dtype=np.float32),
            "z_tree_cond": z_tree_cond.to_numpy(dtype=np.float32),
            "is_blowoff_reversal": blowoff.to_numpy(dtype=bool),
            "demand_cycle_stage": merged["demand_cycle_stage"].astype(str),
            "sc_ecosystem": merged["sc_ecosystem"].astype(str),
            "sc_ecosystem_label": merged["sc_ecosystem_label"].astype(str),
            "pit_inv_tightness": _f32("pit_inv_tightness"),
            "pit_dio_days": _f32("pit_dio_days"),
            "pit_dio_yoy_delta": _f32("pit_dio_yoy_delta"),
            "pit_gm_ttm": _f32("pit_gm_ttm"),
            "pit_gm_qoq_delta": _f32("pit_gm_qoq_delta"),
            "pit_rev_yoy": _f32("pit_rev_yoy"),
            "pit_rev_accel": _f32("pit_rev_accel"),
            "pit_backlog_yoy": _f32("pit_backlog_yoy"),
            "pit_capex_yoy": _f32("pit_capex_yoy"),
            "sc_customer_capex_pull": _f32("sc_customer_capex_pull"),
            "sc_upstream_confirm": _f32("sc_upstream_confirm"),
            "sc_peer_breadth": _f32("sc_peer_breadth"),
            **{ec: _f32(ec) for ec in extra_cols},
        }
    )
    return out[[*FUNDAMENTAL_SIGNAL_COLS, *extra_cols]].reset_index(drop=True)


def _compose_overnight_signals_df(
    base_df: pd.DataFrame,
    preds_df: pd.DataFrame,
    orth_df: pd.DataFrame,
    opt_beta_skew_df: pd.DataFrame,
) -> pd.DataFrame:
    """Assemble exact `supercore_overnight_signals.parquet` schema (`Het_G5MG20_VetoHard`)."""
    base_keep = ["date", "symbol", *[c for c in ZERO_ML_RULE_COLS if c in base_df.columns]]
    df = base_df[base_keep].copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["symbol"] = df["symbol"].astype(str)

    p = preds_df.copy()
    p["date"] = pd.to_datetime(p["date"]).dt.normalize()
    p["symbol"] = p["symbol"].astype(str)

    merged = df.merge(
        p[
            [
                "date",
                "symbol",
                "s4_g0_optiv_h40_lgb",
                "s4_g0_optiv_h40_cat",
                "s4_g3_optiv_h20_lgb",
                "s4_g3_optiv_h20_cat",
                "s4_g5_ap_full_h20_mg5",
            ]
        ],
        on=["date", "symbol"],
        how="left",
    )

    orth = orth_df.copy()
    orth["date"] = pd.to_datetime(orth["date"]).dt.normalize()
    orth["symbol"] = orth["symbol"].astype(str)
    orth_cols = [
        "date",
        "symbol",
        "pit_quality_veto",
        "pit_fragile_score",
        "sue_std_8q",
        "ins_buy_owners_60d",
        "ins_net_dollar_to_dv_90d",
        "ats_ratio_5_60",
    ]
    orth_avail = [c for c in orth_cols if c in orth.columns]
    merged = merged.merge(
        orth[orth_avail].drop_duplicates(["date", "symbol"], keep="last"),
        on=["date", "symbol"],
        how="left",
    )

    obs = opt_beta_skew_df.copy()
    obs["date"] = pd.to_datetime(obs["date"]).dt.normalize()
    obs["symbol"] = obs["symbol"].astype(str)
    merged = merged.merge(
        obs[["date", "symbol", "opt_beta_skew_60"]].drop_duplicates(["date", "symbol"], keep="last"),
        on=["date", "symbol"],
        how="left",
    )

    merged = merged.sort_values(["date", "symbol"]).reset_index(drop=True)

    def _num_col(col: str, default: float) -> pd.Series:
        if col in merged.columns:
            return pd.to_numeric(merged[col], errors="coerce")
        return pd.Series(default, index=merged.index, dtype=np.float64)

    # 1. Zero-ML rule anchor (35%)
    merged["_zero_ml_rule"] = _compute_zero_ml_rule(merged, date_col="date")
    z_rule = _cs_z_series_by_date(merged, "_zero_ml_rule")

    # 2. Compact 22f Opt-IV H40 + H20 monotone trees (35%)
    t40 = 0.5 * (
        _cs_z_series_by_date(merged, "s4_g0_optiv_h40_lgb")
        + _cs_z_series_by_date(merged, "s4_g0_optiv_h40_cat")
    )
    t20 = 0.5 * (
        _cs_z_series_by_date(merged, "s4_g3_optiv_h20_lgb")
        + _cs_z_series_by_date(merged, "s4_g3_optiv_h20_cat")
    )
    z_tree_mh = 0.5 * t40 + 0.5 * t20

    # 3. Treasury-gated AlphaPilot 5-seed MASTER-Gate H20 (30%)
    z_mg20 = _cs_z_series_by_date(merged, "s4_g5_ap_full_h20_mg5")

    score_raw = (0.35 * z_rule + 0.35 * z_tree_mh + 0.30 * z_mg20).astype(np.float64)
    veto_flag = (_num_col("pit_quality_veto", 0.0).fillna(0.0) > 0.5).astype(bool)
    score_sc = np.where(veto_flag.to_numpy(dtype=bool), -9.0, score_raw.to_numpy(dtype=np.float64))

    for name, arr in (
        ("z_rule_35", z_rule.to_numpy(dtype=np.float64)),
        ("z_tree_mh_35", z_tree_mh.to_numpy(dtype=np.float64)),
        ("z_mg20_ap_30", z_mg20.to_numpy(dtype=np.float64)),
        ("score_raw_pre_veto", score_raw.to_numpy(dtype=np.float64)),
        ("score_supercore", score_sc),
    ):
        bad = int((~np.isfinite(arr)).sum())
        if bad > 0:
            raise SuperCoreRefreshError(f"Non-finite values in overnight signal column {name!r}: {bad}/{len(arr)}")

    out = pd.DataFrame(
        {
            "date": merged["date"].dt.strftime("%Y-%m-%d"),
            "symbol": merged["symbol"].astype(str),
            "score_supercore": score_sc.astype(np.float64),
            "score_raw_pre_veto": score_raw.to_numpy(dtype=np.float64),
            "z_rule_35": z_rule.to_numpy(dtype=np.float32),
            "z_tree_mh_35": z_tree_mh.to_numpy(dtype=np.float32),
            "z_mg20_ap_30": z_mg20.to_numpy(dtype=np.float32),
            "is_quality_vetoed": veto_flag.to_numpy(dtype=bool),
            "pit_fragile_score": _num_col("pit_fragile_score", 0.0).fillna(0.0).astype(np.float32),
            "sue_std_8q": _num_col("sue_std_8q", np.nan).astype(np.float32),
            "ins_buy_owners_60d": _num_col("ins_buy_owners_60d", 0.0).fillna(0.0).astype(np.float32),
            "ins_net_dollar_to_dv_90d": _num_col("ins_net_dollar_to_dv_90d", 0.0).fillna(0.0).astype(np.float32),
            "ats_ratio_5_60": _num_col("ats_ratio_5_60", np.nan).astype(np.float32),
            "opt_beta_skew_60": _num_col("opt_beta_skew_60", np.nan).astype(np.float32),
        }
    )
    return out[list(OVERNIGHT_SIGNAL_COLS)].reset_index(drop=True)


# ---------------------------------------------------------------------------
# AlphaPilot Incremental Download (Isolated inside us_supercore_cache)
# ---------------------------------------------------------------------------


_ET_TZ = ZoneInfo("America/New_York")


class _AlphaPilotYearNotFoundError(SuperCoreRefreshError):
    """Raised when an AlphaPilot shard returns HTTP 404 (e.g. brand-new calendar year before first settle)."""


def download_alphapilot_incremental(
    raw_dir: Path,
    *,
    seed_raw_dir: Path | None = None,
    years_to_refresh: Sequence[int] | None = None,
    timeout_sec: int = 180,
    fetch_fn: Callable[[str, Path, int], None] | None = None,
    now_et: dt.datetime | None = None,
) -> dict[str, Any]:
    """Incrementally download latest AlphaPilot no-key Parquets into isolated `raw_dir`.

    - Uses US Eastern (`America/New_York`) date to prevent UTC+8 New Year's Eve (12-31 16:34 ET) premature rollover.
    - During Jan 1..14 ET, refreshes BOTH `[et_year - 1, et_year]` so late-December bars settle cleanly, and
      tolerates HTTP 404 on not-yet-published `et_year.parquet` when `(et_year - 1).parquet` is valid.
    - Uses conditional `curl -z` (`If-Modified-Since`) when a local regular file exists to skip 81 MB re-downloads.
    - Any other network/HTTP/corrupt-parquet error raises `SuperCoreRefreshError` (fail-closed).
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    et_now = (now_et or dt.datetime.now(_ET_TZ)).astimezone(_ET_TZ)
    et_today = et_now.date()
    is_early_jan = et_today.month == 1 and et_today.day <= 14
    if years_to_refresh is not None:
        refresh_yrs = list(years_to_refresh)
    elif is_early_jan:
        refresh_yrs = [et_today.year - 1, et_today.year]
    else:
        refresh_yrs = [et_today.year]

    # Seed historical read-only files from stage4 raw dir when available
    if seed_raw_dir is not None and seed_raw_dir.is_dir():
        for single in ("ciks_us.parquet", "shares_us.parquet", "splits_us.parquet", "dividends_us.parquet", "profile_us.parquet"):
            src = seed_raw_dir / single
            dst = raw_dir / single
            if src.is_file() and not dst.exists():
                os.symlink(src.resolve(), dst)
        for sub_name in ("treasury_1d_us", "macro_1d_us", "insider_us", "kline_1d_us"):
            sdir = seed_raw_dir / sub_name
            ddir = raw_dir / sub_name
            ddir.mkdir(parents=True, exist_ok=True)
            if not sdir.is_dir():
                continue
            for p in sorted(sdir.glob("*.parquet")):
                yr_str = p.stem
                dst = ddir / p.name
                if yr_str.isdigit() and int(yr_str) in refresh_yrs:
                    # Copy historical seed as regular local file if absent (so curl -z works without touching stage4!)
                    if dst.is_symlink():
                        dst.unlink()
                    if not dst.exists() and p.is_file():
                        _atomic_copy_file(p.resolve(), dst)
                    continue
                if not dst.exists():
                    os.symlink(p.resolve(), dst)

    def _default_fetch(url: str, dst: Path, timeout: int) -> None:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_symlink():
            dst.unlink()
        tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
        has_local = dst.is_file() and dst.stat().st_size > 0
        cmd = [
            "curl",
            "-fSL",
            "--connect-timeout",
            "15",
            "--max-time",
            str(timeout),
            "--retry",
            "3",
            "--retry-delay",
            "2",
            "-w",
            "%{http_code}",
        ]
        if has_local:
            cmd.extend(["-z", str(dst)])
        cmd.extend(["-o", str(tmp), url])
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=False,
            )
            http_code = (proc.stdout or "").strip()[-3:]
            if proc.returncode != 0:
                err_txt = (proc.stderr or "").strip()
                if http_code == "404" or "404" in err_txt:
                    raise _AlphaPilotYearNotFoundError(
                        f"AlphaPilot shard 404 Not Found for {url}: rc={proc.returncode} err={err_txt[:200]}"
                    )
                raise SuperCoreRefreshError(
                    f"AlphaPilot download failed for {url}: rc={proc.returncode} http={http_code} err={err_txt[:200]}"
                )
            # 304 Not Modified with curl -z leaves `tmp` uncreated or empty while `dst` remains valid
            if (not tmp.is_file() or tmp.stat().st_size == 0) and has_local and http_code in ("304", "200", ""):
                pf_existing = pq.ParquetFile(dst)
                if pf_existing.metadata is None or pf_existing.metadata.num_rows <= 0:
                    raise SuperCoreRefreshError(f"Local cached Parquet corrupt for {url}: {dst}")
                tmp.unlink(missing_ok=True)
                return
            if not tmp.is_file() or tmp.stat().st_size == 0:
                raise SuperCoreRefreshError(
                    f"AlphaPilot download produced empty file for {url}: http={http_code}"
                )
            # Validate readable Parquet footer before replacing
            pf = pq.ParquetFile(tmp)
            if pf.metadata is None or pf.metadata.num_rows <= 0:
                raise SuperCoreRefreshError(f"Downloaded empty/invalid Parquet from {url}")
            os.replace(tmp, dst)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    fetcher = fetch_fn or _default_fetch
    tasks: list[tuple[str, str, Path, int | None]] = [
        ("earnings/us", f"{ALPHAPILOT_BASE_URL}/earnings/us.parquet", raw_dir / "earnings_us.parquet", None),
    ]
    for part in ("treasury/1d/us", "macro/1d/us", "insider/us", "kline/1d/us"):
        for yr in refresh_yrs:
            tasks.append(
                (
                    f"{part}/{yr}",
                    f"{ALPHAPILOT_BASE_URL}/{part}/{yr}.parquet",
                    raw_dir / part.replace("/", "_") / f"{yr}.parquet",
                    yr,
                )
            )

    downloaded: dict[str, dict[str, Any]] = {}
    for label, url, dst, yr_opt in tasks:
        try:
            fetcher(url, dst, timeout_sec)
        except BaseException as exc:
            is_404 = isinstance(exc, _AlphaPilotYearNotFoundError) or "404" in str(exc)
            prev_dst = dst.with_name(f"{et_today.year - 1}.parquet") if yr_opt == et_today.year else None
            if (
                is_404
                and is_early_jan
                and yr_opt == et_today.year
                and years_to_refresh is None
                and prev_dst is not None
                and prev_dst.is_file()
            ):
                downloaded[label] = {
                    "path": str(dst),
                    "rows": 0,
                    "size_bytes": 0,
                    "skipped_new_year_404": True,
                }
                continue
            raise
        pf = pq.ParquetFile(dst)
        downloaded[label] = {
            "path": str(dst),
            "rows": int(pf.metadata.num_rows) if pf.metadata is not None else 0,
            "size_bytes": int(dst.stat().st_size),
        }
    return downloaded


# ---------------------------------------------------------------------------
# 1. Production Bootstrap / Atomic Installation from Audited Stage-4 Artifacts
# ---------------------------------------------------------------------------


def install_supercore_from_stage4(
    *,
    stage4_root: Path = DEFAULT_STAGE4_ROOT,
    apex_cache_dir: Path = LEGACY_APEX_CACHE,
    centurion_cache_dir: Path = LEGACY_CENTURION_CACHE,
    centurion_models_dir: Path = DEFAULT_CENTURION_MODELS_DIR,
    stage3_orth_path: Path = DEFAULT_STAGE3_ORTH_PATH,
    cache_dir: Path = DEFAULT_SUPERCORE_CACHE_DIR,
    models_dir: Path = DEFAULT_SUPERCORE_MODELS_DIR,
    hub_root: Path | None = DEFAULT_US_HUB_ROOT,
    backup_dir: Path = DEFAULT_BACKUP_DIR,
    sync_hub: bool = True,
) -> dict[str, Any]:
    """Atomically install Stage-4 audited models & 5 read-only contracts into isolated SuperCore stores."""
    t0 = time.time()
    cache_dir = Path(cache_dir).expanduser()
    models_dir = Path(models_dir).expanduser()
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "internal").mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    # 0. Backup us_hub_v1/manifest.json before any hub modification
    if hub_root is not None:
        mpath = Path(hub_root).expanduser() / "manifest.json"
        if mpath.is_file():
            backup_dir.mkdir(parents=True, exist_ok=True)
            bpath = backup_dir / "manifest.json"
            if not bpath.is_file():
                _atomic_copy_file(mpath, bpath)

    # 1. Atomically install & verify last-fold production weights into `~/.qlib/us_supercore_models/`
    weight_audit: dict[str, dict[str, int]] = {}
    ckpt_src_root = stage4_root / "overnight" / "checkpoints"
    for gname in OVERNIGHT_MODEL_GROUPS:
        src_g = ckpt_src_root / gname
        dst_g = models_dir / gname
        dst_g.mkdir(parents=True, exist_ok=True)
        if gname == "s4_g5_ap_full_h20":
            # g5 trees are deprecated in production; only master_gate_5s.pt is mandatory for s4_g5
            _atomic_copy_file(src_g / "master_gate_5s.pt", dst_g / "master_gate_5s.pt")
            for opt_fn in ("lgb_seed0.txt", "cat_seed0.cbm", "trees_meta.json"):
                if (src_g / opt_fn).is_file():
                    _atomic_copy_file(src_g / opt_fn, dst_g / opt_fn)
        else:
            for fname in ("lgb_seed0.txt", "cat_seed0.cbm", "master_gate_5s.pt", "trees_meta.json"):
                _atomic_copy_file(src_g / fname, dst_g / fname)
        weight_audit[f"{gname}/master_gate_5s.pt"] = verify_pt_checkpoint_finite(dst_g / "master_gate_5s.pt")

    # V2.5 Short models (55f)
    intra_models_src = stage4_root / "intraday" / "models"
    for fname in (
        "vanguard_v25_short_lgb.txt",
        "vanguard_v25_short_cat.cbm",
        "vanguard_v25_short_gate_5s.pt",
        "vanguard_v25_live_meta.json",
    ):
        _atomic_copy_file(intra_models_src / fname, models_dir / fname)
    weight_audit["vanguard_v25_short_gate_5s.pt"] = verify_pt_checkpoint_finite(
        models_dir / "vanguard_v25_short_gate_5s.pt"
    )

    # V2 Short models (28f, read-only copy from us_centurion_models so SuperCore is 100% self-contained)
    for src_fn, dst_fn in (
        ("vanguard_short_lgb.txt", "vanguard_v2_short_lgb.txt"),
        ("vanguard_short_cat.cbm", "vanguard_v2_short_cat.cbm"),
        ("vanguard_short_gate_5s.pt", "vanguard_v2_short_gate_5s.pt"),
        ("vanguard_live_meta.json", "vanguard_v2_live_meta.json"),
    ):
        _atomic_copy_file(centurion_models_dir / src_fn, models_dir / dst_fn)
    weight_audit["vanguard_v2_short_gate_5s.pt"] = verify_pt_checkpoint_finite(
        models_dir / "vanguard_v2_short_gate_5s.pt"
    )

    # Build supercore_live_meta.json inside models_dir
    train_meta_src = json.loads((stage4_root / "overnight" / "stage4_supercore_train_meta.json").read_text("utf-8"))
    v25_live_meta = json.loads((models_dir / "vanguard_v25_live_meta.json").read_text("utf-8"))
    v2_live_meta = json.loads((models_dir / "vanguard_v2_live_meta.json").read_text("utf-8"))
    g5_ckpt = torch.load(models_dir / "s4_g5_ap_full_h20" / "master_gate_5s.pt", map_location="cpu", weights_only=False)
    live_meta = {
        "schema_version": SCHEMA_LIVE_META_VERSION,
        "installed_at_utc": _utc_now(),
        "overnight_groups": list(OVERNIGHT_MODEL_GROUPS),
        "overnight_weights": {"z_rule_35": 0.35, "z_tree_mh_35": 0.35, "z_mg20_ap_30": 0.30},
        "quality_veto_penalty": -9.0,
        "g5_fold_start": g5_ckpt.get("fold_start"),
        "g5_train_end_date": g5_ckpt.get("train_end_date"),
        "g5_mg_feats": [f for f, _ in g5_ckpt["mono_spec"]],
        "g5_mkt_cols": list(g5_ckpt["mkt_cols"]),
        "intraday_v2_short_exit": {"name": "be_a50_f10", "arm_pct": BE_ARM_PCT, "lock_pct": BE_LOCK_PCT},
        "intraday_v2_default_ml_thr": V2_DEFAULT_ML_THR,
        "intraday_v25_default_ml_thr": V25_DEFAULT_ML_THR,
        "intraday_ml_z_floor": INTRADAY_ML_Z_FLOOR,
        "v2_feats_short": list(v2_live_meta["feats_short"]),
        "v2_mkt_cols": list(v2_live_meta["mkt_cols"]),
        "v25_feats_short": list(v25_live_meta["feats_short"]),
        "v25_mkt_cols": list(v25_live_meta["mkt_cols"]),
        "weight_audit": weight_audit,
    }
    _atomic_write_json(live_meta, models_dir / "supercore_live_meta.json")

    # 2. Build Contract #1: `supercore_overnight_signals.parquet`
    panel_cols = ["date", "symbol", *ZERO_ML_RULE_COLS]
    apex_panel = pd.read_parquet(apex_cache_dir / "us_apex_panel.parquet", columns=panel_cols)
    apex_panel["date"] = pd.to_datetime(apex_panel["date"]).dt.normalize()
    apex_panel = apex_panel[apex_panel["date"] >= pd.Timestamp(OVERNIGHT_START_DATE)].copy()

    wf_preds = pd.read_parquet(
        stage4_root / "overnight" / "stage4_supercore_preds_wf.parquet",
        columns=[
            "date",
            "symbol",
            "s4_g0_optiv_h40_lgb",
            "s4_g0_optiv_h40_cat",
            "s4_g3_optiv_h20_lgb",
            "s4_g3_optiv_h20_cat",
            "s4_g5_ap_full_h20_mg5",
        ],
    )
    orth_panel = pd.read_parquet(
        stage4_root / "alphapilot" / "stage4_stock_orth_panel.parquet",
        columns=[
            "date",
            "symbol",
            "pit_quality_veto",
            "pit_fragile_score",
            "sue_std_8q",
            "ins_buy_owners_60d",
            "ins_net_dollar_to_dv_90d",
            "ats_ratio_5_60",
        ],
    )

    # Load opt_beta_skew_60 & SEC PIT fundamentals from stage3_orthogonal_panel
    # and causally extend any dates > max_s3_d (e.g. 2026-12-21) with zero lookahead!
    s3_src = stage3_orth_path if stage3_orth_path.is_file() else (apex_cache_dir / "stage3_orthogonal_panel.parquet")
    s3_all_cols = [
        "date",
        "symbol",
        "opt_beta_skew_60",
        "pit_fcf_to_assets",
        "pit_accruals_quality",
        "pit_op_margin_ttm",
        "pit_gross_margin_stability",
        "pit_leverage_delta",
    ]
    s3_full = pd.read_parquet(s3_src, columns=s3_all_cols)
    s3_full["date"] = pd.to_datetime(s3_full["date"]).dt.normalize()
    s3_full["symbol"] = s3_full["symbol"].astype(str)
    s3_obs = s3_full[s3_full["date"] >= pd.Timestamp(OVERNIGHT_START_DATE)][["date", "symbol", "opt_beta_skew_60"]].copy()
    max_s3_d = s3_full["date"].max()
    max_panel_d = apex_panel["date"].max()

    tm_d1 = pd.read_parquet(stage4_root / "alphapilot" / "market_treasury_macro_d1.parquet")
    if "date" in tm_d1.columns:
        tm_d1["date"] = pd.to_datetime(tm_d1["date"]).dt.normalize()
        tm_d1 = tm_d1.set_index("date")
    else:
        tm_d1.index = pd.to_datetime(tm_d1.index).normalize()

    if pd.notna(max_s3_d) and max_panel_d > max_s3_d:
        wide_close = pd.read_parquet(apex_cache_dir / "wide_close.parquet")
        _, wide_iv_feats, _ = _build_opt_iv_features_for_refresh(
            wide_close,
            apex_cache_dir / "raw_cboe",
            min_stock_date=max_s3_d + pd.Timedelta(days=1),
        )
        skew_wide = wide_iv_feats["opt_beta_skew_60"]
        skew_tail = skew_wide.loc[skew_wide.index > max_s3_d]
        if not skew_tail.empty:
            tail_long = (
                skew_tail.stack()
                .rename("opt_beta_skew_60")
                .reset_index()
                .rename(columns={"level_0": "date", "level_1": "symbol"})
            )
            tail_long.columns = ["date", "symbol", "opt_beta_skew_60"]
            tail_long["date"] = pd.to_datetime(tail_long["date"]).dt.normalize()
            s3_obs = pd.concat([s3_obs, tail_long], ignore_index=True)

        # Causally forward-fill slow quarterly SEC PIT fundamentals onto tail dates > max_s3_d
        tail_keys = apex_panel.loc[apex_panel["date"] > max_s3_d, ["date", "symbol"]].copy()
        if not tail_keys.empty:
            sec_cols = [
                "pit_fcf_to_assets",
                "pit_accruals_quality",
                "pit_op_margin_ttm",
                "pit_gross_margin_stability",
                "pit_leverage_delta",
            ]
            last_sec = (
                s3_full.sort_values(["symbol", "date"])
                .groupby("symbol", sort=False)[sec_cols]
                .last()
                .reset_index()
            )
            tail_s3 = tail_keys.merge(last_sec, on="symbol", how="left")
            tail_qv = build_one_sided_quality_veto(tail_s3, tm_d1)
            orth_panel["date"] = pd.to_datetime(orth_panel["date"]).dt.normalize()
            orth_panel["symbol"] = orth_panel["symbol"].astype(str)
            orth_panel = orth_panel.merge(
                tail_qv[["date", "symbol", "pit_fragile_score", "pit_quality_veto"]],
                on=["date", "symbol"],
                how="left",
                suffixes=("", "_tail"),
            )
            is_tail = orth_panel["date"] > max_s3_d
            orth_panel["pit_fragile_score"] = np.where(
                is_tail & orth_panel["pit_fragile_score_tail"].notna(),
                orth_panel["pit_fragile_score_tail"],
                orth_panel["pit_fragile_score"],
            )
            orth_panel["pit_quality_veto"] = np.where(
                is_tail & orth_panel["pit_quality_veto_tail"].notna(),
                orth_panel["pit_quality_veto_tail"],
                orth_panel["pit_quality_veto"],
            )
            orth_panel = orth_panel.drop(columns=["pit_fragile_score_tail", "pit_quality_veto_tail"])

    overnight_df = _compose_overnight_signals_df(apex_panel, wf_preds, orth_panel, s3_obs)

    # 3. Build Contract #2: `supercore_macro_gate_d1.parquet`
    iv_d1 = pd.read_parquet(apex_cache_dir / "market_opt_iv_d1.parquet")
    macro_df = _build_macro_gate_df(tm_d1, iv_d1, start_date=OVERNIGHT_START_DATE)

    # 4. Build Contract #3 & #4: `supercore_intraday_be_signals.parquet` (V2 + be_a50_f10) & `supercore_v25_short_signals.parquet`
    v25_wf = pd.read_parquet(stage4_root / "intraday" / "cache" / "vanguard_preds_wf.parquet")
    v25_wf["d"] = v25_wf["d"].astype(str).str.replace("-", "", regex=False).str.slice(0, 8)
    v25_wf = v25_wf.sort_values(["d", "sym"]).reset_index(drop=True)
    if "is_event_0940" in v25_wf.columns:
        v25_wf = v25_wf[v25_wf["is_event_0940"].fillna(False).astype(bool)].reset_index(drop=True)

    # V2.5 SHORT signals (preserving ml_z >= -0.50; exact 100% match at ml_z >= 0.15)
    v25_ml_z = compute_causal_expanding_ml_z(
        v25_wf, ("pred_cat_short", "pred_lgb_short", "pred_gate_short")
    )
    v25_sig_df = _format_intraday_short_signals(
        v25_wf, ml_z_series=v25_ml_z, ret_col="ret_sh_ib_be_a50_f10", ml_z_floor=INTRADAY_ML_Z_FLOOR
    )

    # Verify exact row-for-row & numeric parity vs Stage-4 vanguard_v25_short_signals.parquet at its trained ml_thr
    ref_v25_p = stage4_root / "intraday" / "cache" / "vanguard_v25_short_signals.parquet"
    if ref_v25_p.is_file():
        ref_v25 = pd.read_parquet(ref_v25_p)
        v25_ref_thr = float(v25_live_meta.get("ml_thr_short", V25_DEFAULT_ML_THR))
        chk_v25 = v25_sig_df[v25_sig_df["ml_z"] >= v25_ref_thr]
        if len(chk_v25) != len(ref_v25):
            raise SuperCoreRefreshError(f"V2.5 parity mismatch: {len(chk_v25)} != {len(ref_v25)}")
        cmp_v25 = ref_v25[["d", "sym", "ret_exec", "ml_z"]].rename(columns={"sym": "symbol"}).merge(
            chk_v25[["d", "symbol", "ret_exec", "ml_z"]], on=["d", "symbol"], suffixes=("_ref", "_new")
        )
        if len(cmp_v25) != len(ref_v25):
            raise SuperCoreRefreshError(f"V2.5 key mismatch: {len(cmp_v25)} != {len(ref_v25)}")
        max_ret_diff_25 = float((cmp_v25["ret_exec_ref"] - cmp_v25["ret_exec_new"]).abs().max())
        max_mlz_diff_25 = float((cmp_v25["ml_z_ref"] - cmp_v25["ml_z_new"]).abs().max())
        if max_ret_diff_25 > 1e-6 or max_mlz_diff_25 > 1e-5:
            raise SuperCoreRefreshError(
                f"V2.5 numeric parity drift: ret_diff={max_ret_diff_25}, mlz_diff={max_mlz_diff_25}"
            )

    # V2 SHORT signals (`L6` champion: V2 predictions + be_a50_f10 exits, backfilled through v25_wf max date!)
    v2_wf = pd.read_parquet(centurion_cache_dir / "vanguard_preds_wf.parquet")
    v2_wf["d"] = v2_wf["d"].astype(str).str.replace("-", "", regex=False).str.slice(0, 8)
    v2_wf = v2_wf.sort_values(["d", "sym"]).reset_index(drop=True)
    if "is_event_0940" in v2_wf.columns:
        v2_wf = v2_wf[v2_wf["is_event_0940"].fillna(False).astype(bool)].reset_index(drop=True)

    v2_wf = v2_wf.merge(
        v25_wf[["d", "sym", "ret_sh_ib_be_a50_f10"]].drop_duplicates(["d", "sym"], keep="last"),
        on=["d", "sym"],
        how="left",
    )
    # Fallback only if any ancient row lacks ret_sh_ib_be_a50_f10 (verified 0 missing in Stage-4)
    v2_wf["ret_sh_ib_be_a50_f10"] = v2_wf["ret_sh_ib_be_a50_f10"].fillna(v2_wf["sh_0940_20"])

    max_v2_d = str(v2_wf["d"].max())
    extra_days = sorted(d for d in v25_wf["d"].unique() if str(d) > max_v2_d)
    v2_extra_parts: list[pd.DataFrame] = []
    for d_ex in extra_days:
        sub_ex = v25_wf[v25_wf["d"] == d_ex].sort_values("sym").reset_index(drop=True)
        if sub_ex.empty:
            continue
        p_cat, p_lgb, p_gate = _predict_intraday_short_single_day(
            sub_ex,
            feats_short=v2_live_meta["feats_short"],
            mkt_cols=v2_live_meta["mkt_cols"],
            mkt_scale_div=None,
            lgb_path=models_dir / "vanguard_v2_short_lgb.txt",
            cat_path=models_dir / "vanguard_v2_short_cat.cbm",
            gate_path=models_dir / "vanguard_v2_short_gate_5s.pt",
        )
        sub_ex = sub_ex.copy()
        sub_ex["pred_cat_short"] = p_cat
        sub_ex["pred_lgb_short"] = p_lgb
        sub_ex["pred_gate_short"] = p_gate
        v2_extra_parts.append(sub_ex)

    v2_keep_cols = [
        c
        for c in (
            "d", "sym", "open_1d", "open_0940", "gap", "gap_z", "dv20", "vol20", "b1_ret", "cloc5",
            "pre_cnt", "pre_qm", "pre_qmin", "pre_qmax", "mom_5d", "pos_20d", "is_event_0940",
            "ret_sh_ib_be_a50_f10", "sh_0940_20", "pred_cat_short", "pred_lgb_short", "pred_gate_short",
        )
        if c in v2_wf.columns
    ]
    if v2_extra_parts:
        v2_extra = pd.concat(v2_extra_parts, ignore_index=True)
        for c in v2_keep_cols:
            if c not in v2_extra.columns:
                v2_extra[c] = np.nan
        v2_full = pd.concat([v2_wf[v2_keep_cols], v2_extra[v2_keep_cols]], ignore_index=True)
    else:
        v2_full = v2_wf[v2_keep_cols].copy()
    v2_full = v2_full.sort_values(["d", "sym"]).drop_duplicates(["d", "sym"], keep="last").reset_index(drop=True)

    v2_ml_z = compute_causal_expanding_ml_z(
        v2_full, ("pred_cat_short", "pred_lgb_short", "pred_gate_short")
    )
    v2_sig_df = _format_intraday_short_signals(
        v2_full, ml_z_series=v2_ml_z, ret_col="ret_sh_ib_be_a50_f10", ml_z_floor=INTRADAY_ML_Z_FLOOR
    )

    # Verify exact L6 parity on <= max_v2_d at ml_z >= -0.20
    ref_v2_p = stage4_root / "intraday" / "cache" / "vanguard_v2_short_be_a50_f10_signals.parquet"
    if ref_v2_p.is_file():
        ref_v2 = pd.read_parquet(ref_v2_p)
        chk_v2 = v2_sig_df[(v2_sig_df["d"] <= max_v2_d) & (v2_sig_df["ml_z"] >= V2_DEFAULT_ML_THR)]
        if len(chk_v2) != len(ref_v2):
            raise SuperCoreRefreshError(f"V2 be_a50_f10 L6 parity mismatch: {len(chk_v2)} != {len(ref_v2)}")
        cmp_v2 = ref_v2[["d", "sym", "ret_exec", "ml_z"]].rename(columns={"sym": "symbol"}).merge(
            chk_v2[["d", "symbol", "ret_exec", "ml_z"]], on=["d", "symbol"], suffixes=("_ref", "_new")
        )
        if len(cmp_v2) != len(ref_v2):
            raise SuperCoreRefreshError(f"V2 be_a50_f10 key mismatch: {len(cmp_v2)} != {len(ref_v2)}")
        max_ret_diff = float((cmp_v2["ret_exec_ref"] - cmp_v2["ret_exec_new"]).abs().max())
        max_mlz_diff = float((cmp_v2["ml_z_ref"] - cmp_v2["ml_z_new"]).abs().max())
        if max_ret_diff > 1e-6 or max_mlz_diff > 1e-5:
            raise SuperCoreRefreshError(
                f"V2 be_a50_f10 numeric parity drift: ret_diff={max_ret_diff}, mlz_diff={max_mlz_diff}"
            )

    # Persist internal minimal WF prediction histories (for strictly causal future post_close ml_z)
    hist_cols = ["d", "sym", "pred_cat_short", "pred_lgb_short", "pred_gate_short"]
    _atomic_to_parquet(v2_full[hist_cols].copy(), cache_dir / "internal" / "v2_short_wf_hist.parquet")
    _atomic_to_parquet(v25_wf[hist_cols].copy(), cache_dir / "internal" / "v25_short_wf_hist.parquet")

    # 5. Build Contract #5: `supercore_model_meta.json` & `supercore_refresh_status.json`
    latest_sig_date = str(overnight_df["date"].max())
    latest_macro_date = str(macro_df["date"].max())
    latest_intra_wf_date = _norm_iso(str(v25_wf["d"].max()))
    latest_v2_sig_d = str(v2_sig_df["d"].max()) if not v2_sig_df.empty else ""
    latest_v25_sig_d = str(v25_sig_df["d"].max()) if not v25_sig_df.empty else ""

    model_meta = {
        "schema_version": SCHEMA_META_VERSION,
        "generated_at_utc": _utc_now(),
        "n_folds": int(train_meta_src["groups"]["s4_g5_ap_full_h20"]["n_folds"]),
        "overnight_architecture": {
            "name": "Het_G5MG20_VetoHard",
            "blend": {"z_rule_35": 0.35, "z_tree_mh_35": 0.35, "z_mg20_ap_30": 0.30},
            "tree_models": ["s4_g0_optiv_h40 (22f Opt-IV LGB+Cat)", "s4_g3_optiv_h20 (22f Opt-IV LGB+Cat)"],
            "neural_gate_model": "s4_g5_ap_full_h20 (32f AlphaPilot + 33m Treasury/Macro 5-seed MASTER-Gate)",
            "quality_veto": "One-sided bottom-10% SEC PIT fragility veto (pit_fragile_score >= 3 -> score=-9.0)",
        },
        "intraday_architecture": {
            "champion_v2_be": "V2 Short (28f LGB+Cat+5s Gate) + IB native be_a50_f10 (+5.0% arm -> +1.0% STP lock)",
            "antislip_v25_short": (
                f"V2.5 Short ({len(v25_live_meta['feats_short'])}f Opt-IV + AlphaPilot LGB+Cat+5s Gate) + be_a50_f10"
            ),
            "stored_ml_z_floor": INTRADAY_ML_Z_FLOOR,
            "v2_default_ml_thr": V2_DEFAULT_ML_THR,
            "v25_default_ml_thr": V25_DEFAULT_ML_THR,
        },
        "date_range": {
            "start_date": str(overnight_df["date"].min()),
            "end_date": latest_sig_date,
            "trading_days": int(overnight_df["date"].nunique()),
        },
        "universe_size": int(overnight_df["symbol"].nunique()),
        "latest_signal_date": latest_sig_date,
        "latest_macro_date": latest_macro_date,
        "latest_intraday_date": latest_intra_wf_date,
        "latest_v2_short_signal_date": latest_v2_sig_d,
        "latest_v25_short_signal_date": latest_v25_sig_d,
        "models_dir": str(models_dir),
        "weight_audit": weight_audit,
    }

    sources_freshness = {
        "us_apex_panel": latest_sig_date,
        "market_opt_iv_d1": latest_macro_date,
        "alphapilot_treasury_macro_d1": latest_macro_date,
        "intraday_wf_5m": latest_intra_wf_date,
        "v2_short_signals_last_row": latest_v2_sig_d,
        "v25_short_signals_last_row": latest_v25_sig_d,
    }

    # Publish all 6 files atomically to BOTH cache_dir and hub_root/gold/us_supercore
    _publish_to_cache_and_hub(overnight_df, "supercore_overnight_signals.parquet", cache_dir=cache_dir, hub_root=hub_root)
    _publish_to_cache_and_hub(macro_df, "supercore_macro_gate_d1.parquet", cache_dir=cache_dir, hub_root=hub_root)
    _publish_to_cache_and_hub(v2_sig_df, "supercore_intraday_be_signals.parquet", cache_dir=cache_dir, hub_root=hub_root)
    _publish_to_cache_and_hub(v25_sig_df, "supercore_v25_short_signals.parquet", cache_dir=cache_dir, hub_root=hub_root)
    _publish_to_cache_and_hub(model_meta, "supercore_model_meta.json", cache_dir=cache_dir, hub_root=hub_root)
    _record_status(
        cache_dir=cache_dir,
        hub_root=hub_root,
        mode="install",
        status="ok",
        latest_signal_date=latest_sig_date,
        latest_macro_date=latest_macro_date,
        latest_intraday_date=latest_intra_wf_date,
        sources_freshness=sources_freshness,
        details={
            "overnight_rows": int(len(overnight_df)),
            "macro_rows": int(len(macro_df)),
            "v2_short_rows": int(len(v2_sig_df)),
            "v25_short_rows": int(len(v25_sig_df)),
            "v2_extra_days_scored": extra_days,
            "elapsed_sec": round(time.time() - t0, 2),
        },
        error=None,
    )

    hub_verify: dict[str, Any] | None = None
    if sync_hub and hub_root is not None:
        build_us_hub(hub_root, supercore_cache=cache_dir, use_lock=True)
        hub_verify = verify_us_manifest(hub_root)
        if not hub_verify.get("ok"):
            raise SuperCoreRefreshError(f"us_hub_v1 manifest verification failed: {hub_verify}")

    return {
        "ok": True,
        "mode": "install",
        "cache_dir": str(cache_dir),
        "models_dir": str(models_dir),
        "latest_signal_date": latest_sig_date,
        "latest_macro_date": latest_macro_date,
        "latest_intraday_date": latest_intra_wf_date,
        "overnight_rows": int(len(overnight_df)),
        "macro_rows": int(len(macro_df)),
        "v2_short_rows": int(len(v2_sig_df)),
        "v25_short_rows": int(len(v25_sig_df)),
        "v2_extra_days_scored": extra_days,
        "hub_verified": bool(hub_verify.get("ok")) if hub_verify else None,
        "elapsed_sec": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 2. Daily Incremental Refresh: OVERNIGHT Mode
# ---------------------------------------------------------------------------


def _next_us_trading_day(d: dt.date) -> dt.date:
    """Return the next US stock market trading day strictly after `d`."""
    cbq_src = Path(os.environ.get("CBQ_ROOT", "/Users/lee/code/cb-quant")).expanduser() / "src"
    if cbq_src.is_dir() and str(cbq_src) not in sys.path:
        sys.path.insert(0, str(cbq_src))
    try:
        from cb_quant import ib_data  # type: ignore[import-not-found]

        def _is_td(day_d: dt.date) -> bool:
            return bool(ib_data.is_trading_day(day_d.strftime("%Y%m%d")))
    except Exception:
        def _is_td(day_d: dt.date) -> bool:
            return day_d.weekday() < 5

    cur = d + dt.timedelta(days=1)
    for _ in range(15):
        if _is_td(cur):
            return cur
        cur += dt.timedelta(days=1)
    return d + dt.timedelta(days=1)


def _sync_model_meta_dates(
    *,
    cache_dir: Path,
    hub_root: Path | None,
    latest_signal_date: str | None = None,
    trading_days: int | None = None,
    latest_macro_date: str | None = None,
    latest_intraday_date: str | None = None,
    latest_v2_short_signal_date: str | None = None,
    latest_v25_short_signal_date: str | None = None,
) -> None:
    """Synchronize freshness date fields in `supercore_model_meta.json` after incremental refresh."""
    meta_p = cache_dir / "supercore_model_meta.json"
    if not meta_p.is_file():
        return
    try:
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
    except Exception:
        return
    if not isinstance(meta, dict):
        return
    meta["generated_at_utc"] = _utc_now()
    if latest_signal_date:
        meta["latest_signal_date"] = latest_signal_date
        dr = meta.get("date_range")
        if isinstance(dr, dict):
            dr["end_date"] = latest_signal_date
            if trading_days is not None and trading_days > 0:
                dr["trading_days"] = int(trading_days)
    if latest_macro_date:
        meta["latest_macro_date"] = latest_macro_date
    if latest_intraday_date:
        meta["latest_intraday_date"] = latest_intraday_date
    if latest_v2_short_signal_date:
        meta["latest_v2_short_signal_date"] = latest_v2_short_signal_date
    if latest_v25_short_signal_date:
        meta["latest_v25_short_signal_date"] = latest_v25_short_signal_date
    _publish_to_cache_and_hub(meta, "supercore_model_meta.json", cache_dir=cache_dir, hub_root=hub_root)


def _build_incremental_alphapilot_features(
    *,
    raw_dir: Path,
    apex_panel_keys: pd.DataFrame,
    wide_close: pd.DataFrame,
    wide_vol: pd.DataFrame,
    stage3_orth_panel: pd.DataFrame,
    cutoff_date: dt.date | None = None,
    tradesize_min_date: pd.Timestamp | None = None,
    max_treasury_lag_cal_days: int = 5,
    include_next_td: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Build strictly PIT AlphaPilot stock features & Treasury/Macro D-1 panel on `apex_panel_keys` calendar.

    When `include_next_td` is supplied (strictly > latest observed trading day), appends one causal next-trading-day
    effective row computed strictly from `<= latest_obs_date` (or `<= cutoff_date`) EOD inputs so live 09:35 ET
    morning inference on T+1 reads true D-1 (not D-2) features with zero lookahead.
    """
    obs_cal_ts = sorted(pd.to_datetime(apex_panel_keys["date"]).dt.normalize().unique())
    if cutoff_date is not None:
        obs_cal_ts = [t for t in obs_cal_ts if pd.Timestamp(t).date() <= cutoff_date]
    if not obs_cal_ts:
        raise SuperCoreRefreshError("Empty calendar in _build_incremental_alphapilot_features")
    obs_calendar_dates = [pd.Timestamp(t).date() for t in obs_cal_ts]
    eff_raw_cutoff = cutoff_date if cutoff_date is not None else obs_calendar_dates[-1]

    next_ts_norm: pd.Timestamp | None = None
    if include_next_td is not None:
        cand_next = pd.Timestamp(include_next_td).normalize()
        if cand_next > obs_cal_ts[-1]:
            next_ts_norm = cand_next

    cal_ts = list(obs_cal_ts) + ([next_ts_norm] if next_ts_norm is not None else [])
    calendar_dates = [pd.Timestamp(t).date() for t in cal_ts]
    cal_index = pd.DatetimeIndex(cal_ts, name="date")
    apex_symbols = sorted(apex_panel_keys["symbol"].astype(str).unique().tolist())

    def _concat_dir(sub_name: str) -> pd.DataFrame:
        pdir = raw_dir / sub_name
        files = sorted(pdir.glob("*.parquet")) if pdir.is_dir() else []
        if not files:
            raise SuperCoreRefreshError(f"Missing AlphaPilot raw directory/files: {pdir}")
        return pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)

    treasury_df = _concat_dir("treasury_1d_us")
    macro_df = _concat_dir("macro_1d_us")
    insider_df = _concat_dir("insider_us")
    earn_p = raw_dir / "earnings_us.parquet"
    if not earn_p.is_file():
        raise SuperCoreRefreshError(f"Missing AlphaPilot raw file: {earn_p}")
    earnings_df = pd.read_parquet(earn_p)

    # Freshness audit on raw AlphaPilot Treasury trade_date (prevent silent stale ffill)
    tr_dates_s = pd.to_datetime(treasury_df["trade_date"], errors="coerce").dropna()
    tr_dates_s = tr_dates_s[tr_dates_s.dt.date <= eff_raw_cutoff]
    if tr_dates_s.empty:
        raise SuperCoreRefreshError("AlphaPilot treasury_1d_us has no valid trade_date rows (fail-closed)")
    tr_raw_max = tr_dates_s.max().date()
    ref_d_prev = obs_calendar_dates[-2] if len(obs_calendar_dates) >= 2 else obs_calendar_dates[-1]
    min_ok_tr_date = ref_d_prev - dt.timedelta(days=int(max_treasury_lag_cal_days))
    if tr_raw_max < min_ok_tr_date:
        raise SuperCoreRefreshError(
            f"AlphaPilot treasury_1d_us stale: raw_max={tr_raw_max.isoformat()} < required>={min_ok_tr_date.isoformat()} "
            f"(latest_td={obs_calendar_dates[-1].isoformat()}, prev_td={ref_d_prev.isoformat()})"
        )

    # 1. Treasury & Macro strictly D-1 (raw inputs capped <= eff_raw_cutoff; shifted onto next_ts_norm causally)
    tm_d1 = build_treasury_macro_d1(treasury_df, macro_df, calendar_dates, cutoff_date=eff_raw_cutoff)

    # 2. Insider & SUE strictly PIT
    wc = wide_close.copy()
    wv = wide_vol.copy()
    wc.index = pd.to_datetime(wc.index).normalize()
    wv.index = pd.to_datetime(wv.index).normalize()
    wc = wc[wc.index <= pd.Timestamp(eff_raw_cutoff)]
    wv = wv[wv.index <= pd.Timestamp(eff_raw_cutoff)]
    wc_a = wc.reindex(index=cal_index, columns=apex_symbols)
    wv_a = wv.reindex(index=cal_index, columns=apex_symbols)
    adv20_d1 = (wc_a * wv_a).rolling(20, min_periods=10).mean().shift(1)
    dd60_d1 = (wc_a / wc_a.rolling(60, min_periods=20).max() - 1.0).shift(1)

    fg_insider = build_insider_features(
        insider_df,
        calendar_dates,
        apex_symbols,
        adv20_d1_wide=adv20_d1,
        drawdown60_d1_wide=dd60_d1,
        cutoff_date=eff_raw_cutoff,
    )
    fg_sue = build_earnings_sue_features(earnings_df, calendar_dates, apex_symbols, cutoff_date=eff_raw_cutoff)

    # 3. Trade-size microstructure strictly D-1 (max window 60td + 1td lag -> 180 calendar days buffer is exact)
    kline_dir = raw_dir / "kline_1d_us"
    kfiles = sorted(kline_dir.glob("*.parquet")) if kline_dir.is_dir() else []
    if not kfiles:
        raise SuperCoreRefreshError(f"Missing AlphaPilot kline_1d_us files in {kline_dir}")
    sym_set = set(apex_symbols)
    kl_parts: list[pd.DataFrame] = []
    min_kline_ts = (
        tradesize_min_date - pd.Timedelta(days=180)
        if tradesize_min_date is not None
        else cal_index[0] - pd.Timedelta(days=120)
    )
    for kf in kfiles:
        if kf.stem.isdigit() and int(kf.stem) < min_kline_ts.year:
            continue
        kdf = pd.read_parquet(kf, columns=["datetime", "coin", "close", "volume", "trade_count", "vwap"])
        kdf = kdf[kdf["coin"].isin(sym_set)].copy()
        if kdf.empty:
            continue
        kdf["date"] = pd.to_datetime(kdf["datetime"]).dt.normalize()
        if tradesize_min_date is not None:
            kdf = kdf[kdf["date"] >= min_kline_ts]
        kdf = kdf[kdf["date"] <= pd.Timestamp(eff_raw_cutoff)]
        if not kdf.empty:
            kl_parts.append(kdf[["date", "coin", "close", "volume", "trade_count", "vwap"]])

    if not kl_parts:
        raise SuperCoreRefreshError("No matching Apex symbols found in AlphaPilot kline_1d_us")
    kl = pd.concat(kl_parts, ignore_index=True).drop_duplicates(["date", "coin"], keep="last")
    kl["dv"] = np.where(
        np.isfinite(kl["vwap"]) & (kl["vwap"] > 0),
        kl["vwap"] * kl["volume"],
        kl["close"] * kl["volume"],
    )
    dv_wide = kl.pivot(index="date", columns="coin", values="dv").reindex(index=cal_index, columns=apex_symbols)
    tc_wide = kl.pivot(index="date", columns="coin", values="trade_count").reindex(index=cal_index, columns=apex_symbols)
    adj_ret_wide = wc_a.pct_change(fill_method=None)
    fg_ts = build_tradesize_features_from_wide(dv_wide, tc_wide, adj_ret_wide)

    # Assemble long stock table matching apex_panel_keys (+ causal next_ts_norm keys for live morning D-1)
    keys = apex_panel_keys[["date", "symbol"]].copy()
    keys["date"] = pd.to_datetime(keys["date"]).dt.normalize()
    keys["symbol"] = keys["symbol"].astype(str)
    keys = keys[keys["date"] <= pd.Timestamp(eff_raw_cutoff)].reset_index(drop=True)
    if next_ts_norm is not None:
        last_obs_syms = sorted(keys.loc[keys["date"] == obs_cal_ts[-1], "symbol"].unique().tolist())
        if last_obs_syms:
            next_keys = pd.DataFrame({"date": next_ts_norm, "symbol": last_obs_syms})
            keys = pd.concat([keys, next_keys], ignore_index=True)

    d_pos = {ts: i for i, ts in enumerate(cal_index)}
    s_pos = {s: j for j, s in enumerate(apex_symbols)}
    ti = keys["date"].map(d_pos).to_numpy(dtype=np.int64)
    si = keys["symbol"].map(s_pos).to_numpy(dtype=np.int64)

    stock_orth = keys.copy()
    for feat_dict in (fg_insider, fg_sue, fg_ts):
        for col, wdf in feat_dict.items():
            arr = wdf.to_numpy(dtype=np.float32)
            stock_orth[col] = arr[ti, si]

    # 4. One-sided PIT quality veto (causal forward-fill of quarterly SEC filings <= eff_raw_cutoff)
    s3_cols = [
        "date",
        "symbol",
        "pit_fcf_to_assets",
        "pit_accruals_quality",
        "pit_op_margin_ttm",
        "pit_gross_margin_stability",
        "pit_leverage_delta",
    ]
    s3 = stage3_orth_panel[s3_cols].copy()
    s3["date"] = pd.to_datetime(s3["date"]).dt.normalize()
    s3["symbol"] = s3["symbol"].astype(str)
    s3 = s3[s3["date"] <= pd.Timestamp(eff_raw_cutoff)]

    # Align s3 fundamentals onto keys with strictly causal per-symbol ffill
    s3_merged = keys.merge(s3.drop_duplicates(["date", "symbol"], keep="last"), on=["date", "symbol"], how="left")
    s3_merged = s3_merged.sort_values(["symbol", "date"])
    for fc in s3_cols[2:]:
        s3_merged[fc] = s3_merged.groupby("symbol", sort=False)[fc].ffill()
    s3_merged = s3_merged.sort_values(["date", "symbol"]).reset_index(drop=True)

    qv = build_one_sided_quality_veto(s3_merged, tm_d1)
    stock_orth = stock_orth.merge(qv, on=["date", "symbol"], how="left")
    return stock_orth, tm_d1, tr_raw_max.isoformat()


def run_overnight_refresh(
    *,
    as_of: str | None = None,
    skip_download: bool = False,
    recompute_dates: Sequence[str] | None = None,
    cache_dir: Path = DEFAULT_SUPERCORE_CACHE_DIR,
    models_dir: Path = DEFAULT_SUPERCORE_MODELS_DIR,
    apex_cache_dir: Path = LEGACY_APEX_CACHE,
    stage4_root: Path = DEFAULT_STAGE4_ROOT,
    stage3_orth_path: Path = DEFAULT_STAGE3_ORTH_PATH,
    alphapilot_raw_dir: Path | None = None,
    hub_root: Path | None = DEFAULT_US_HUB_ROOT,
    sync_hub: bool = True,
    fetch_fn: Callable[[str, Path, int], None] | None = None,
) -> dict[str, Any]:
    """Incremental overnight refresh: AlphaPilot download -> PIT features -> Last-fold inference -> Atomic merge."""
    t0 = time.time()
    cache_dir = Path(cache_dir).expanduser()
    models_dir = Path(models_dir).expanduser()
    cache_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = Path(alphapilot_raw_dir).expanduser() if alphapilot_raw_dir is not None else (cache_dir / "alphapilot_raw")
    seed_raw_dir = stage4_root / "alphapilot" / "raw"

    ov_path = cache_dir / "supercore_overnight_signals.parquet"
    macro_path = cache_dir / "supercore_macro_gate_d1.parquet"

    try:
        # 1. Download AlphaPilot incremental data (fail-closed on network/parquet error; NO silent stage4 raw fallback!)
        dl_info: dict[str, Any] = {}
        if not skip_download:
            dl_info = download_alphapilot_incremental(raw_dir, seed_raw_dir=seed_raw_dir, fetch_fn=fetch_fn)
        else:
            if not (raw_dir / "earnings_us.parquet").is_file():
                raise SuperCoreRefreshError(
                    f"Missing local AlphaPilot raw cache in {raw_dir} under --skip-download (refusing silent fallback to stage4 raw)"
                )

        # 2. Load read-only upstream Apex panel, wide bars, market_state, market_opt_iv_d1
        panel_p = apex_cache_dir / "us_apex_panel.parquet"
        wc_p = apex_cache_dir / "wide_close.parquet"
        wv_p = apex_cache_dir / "wide_vol.parquet"
        ms_p = apex_cache_dir / "market_state.parquet"
        iv_p = apex_cache_dir / "market_opt_iv_d1.parquet"
        s3_p = stage3_orth_path if stage3_orth_path.is_file() else (apex_cache_dir / "stage3_orthogonal_panel.parquet")
        for req_p in (panel_p, wc_p, wv_p, ms_p, iv_p, s3_p):
            if not req_p.is_file():
                raise SuperCoreRefreshError(f"Missing required upstream file: {req_p}")

        base_cols = [
            "date", "symbol", "vol_20d", "log_dv_20d",
            "idio_mom_120d", "fip_cont_60d", "fip_cont_120d", "mom_252_21", "sharpe_mom_120d",
            "high_252_ratio", "m5_late_early_diff_20d_fill", "anal_fb_60d", "fb_sent_20d",
            "fb_sent_accel", "earn_pead_score", "earn_fb_decay", "m5_amihud_20d_fill",
            "ivol_60d", "max_ret_20d",
        ]
        avail_panel = set(pq.read_schema(panel_p).names)
        missing_base = [c for c in base_cols if c not in avail_panel]
        if missing_base:
            raise SuperCoreRefreshError(f"Upstream us_apex_panel missing required columns: {missing_base}")

        apex_panel = pd.read_parquet(panel_p, columns=base_cols)
        apex_panel["date"] = pd.to_datetime(apex_panel["date"]).dt.normalize()
        apex_panel["symbol"] = apex_panel["symbol"].astype(str)
        cutoff_dt = pd.Timestamp(_norm_iso(as_of)).date() if as_of else None
        if cutoff_dt is not None:
            apex_panel = apex_panel[apex_panel["date"] <= pd.Timestamp(cutoff_dt)].copy()
        if apex_panel.empty:
            raise SuperCoreRefreshError(f"Upstream us_apex_panel empty after cutoff {cutoff_dt}")

        latest_apex_d = apex_panel["date"].max().strftime("%Y-%m-%d")
        if as_of and latest_apex_d < _norm_iso(as_of):
            raise SuperCoreRefreshError(
                f"Upstream us_apex_panel stale: latest={latest_apex_d} < requested as_of={_norm_iso(as_of)}"
            )

        wide_close = pd.read_parquet(wc_p)
        wide_vol = pd.read_parquet(wv_p)
        ms = pd.read_parquet(ms_p)
        ms.index = pd.to_datetime(ms.index).normalize()
        iv_d1 = pd.read_parquet(iv_p)
        iv_d1.index = pd.to_datetime(iv_d1.index).normalize()
        if cutoff_dt is not None:
            ms = ms[ms.index <= pd.Timestamp(cutoff_dt)]
            iv_d1 = iv_d1[iv_d1.index <= pd.Timestamp(cutoff_dt)]

        latest_iv_d = iv_d1.index.max().strftime("%Y-%m-%d") if not iv_d1.empty else ""
        if latest_iv_d < latest_apex_d:
            raise SuperCoreRefreshError(
                f"Upstream market_opt_iv_d1 stale: latest={latest_iv_d} < us_apex_panel={latest_apex_d}"
            )

        # Determine target dates needing incremental inference
        ov_old = pd.read_parquet(ov_path) if ov_path.is_file() else pd.DataFrame(columns=list(OVERNIGHT_SIGNAL_COLS))
        max_existing_d = str(ov_old["date"].max()) if not ov_old.empty else ""
        all_panel_dates = sorted(d for d in apex_panel["date"].unique() if d >= pd.Timestamp(OVERNIGHT_START_DATE))

        if recompute_dates:
            req_set = {pd.Timestamp(_norm_iso(d)).normalize() for d in recompute_dates}
            target_dates = [d for d in all_panel_dates if d in req_set]
            if not target_dates:
                raise SuperCoreRefreshError(f"None of requested recompute_dates found in panel: {recompute_dates}")
        elif not max_existing_d:
            target_dates = all_panel_dates
        else:
            target_dates = [d for d in all_panel_dates if d.strftime("%Y-%m-%d") > max_existing_d]

        # Build strictly PIT AlphaPilot stock features & Treasury/Macro D-1
        # Extend internal D-1 panels by +1 US trading day (`next_td_ts`) computed strictly from <= latest_apex_d EOD
        # so live 09:35 ET morning inference on T+1 reads true D-1 (not D-2) features with zero lookahead.
        s3_orth = pd.read_parquet(s3_p)
        latest_apex_ts = pd.Timestamp(latest_apex_d).normalize()
        next_td_ts = pd.Timestamp(_next_us_trading_day(latest_apex_ts.date())).normalize()
        ts_min_date = min(target_dates) if target_dates else latest_apex_ts
        stock_orth, tm_d1, treasury_raw_max = _build_incremental_alphapilot_features(
            raw_dir=raw_dir,
            apex_panel_keys=apex_panel[["date", "symbol"]],
            wide_close=wide_close,
            wide_vol=wide_vol,
            stage3_orth_panel=s3_orth,
            cutoff_date=cutoff_dt,
            tradesize_min_date=ts_min_date,
            include_next_td=next_td_ts,
        )

        # Persist fresh strictly-D-1 orthogonal & Opt-IV panels (including next_td_ts) into cache_dir/internal/
        internal_dir = cache_dir / "internal"
        internal_dir.mkdir(parents=True, exist_ok=True)
        _atomic_to_parquet(stock_orth, internal_dir / "alphapilot_stock_orth_d1.parquet")
        _atomic_to_parquet(tm_d1.reset_index(), internal_dir / "market_treasury_macro_d1.parquet")

        internal_oiv_p = internal_dir / "opt_iv_stock_d1.parquet"
        internal_mkt_iv_p = internal_dir / "market_opt_iv_d1.parquet"
        oiv_cols_avail = [c for c in OPT_IV_STOCK_COLS if c in s3_orth.columns]
        if internal_oiv_p.is_file():
            oiv_hist = pd.read_parquet(internal_oiv_p)
        else:
            oiv_hist = s3_orth[["date", "symbol", *oiv_cols_avail]].copy()
        oiv_hist["date"] = pd.to_datetime(oiv_hist["date"]).dt.normalize()
        oiv_hist["symbol"] = oiv_hist["symbol"].astype(str)
        max_oiv_ts = oiv_hist["date"].max() if not oiv_hist.empty else pd.NaT
        oiv_need_dates = sorted(
            set(target_dates)
            | {d for d in all_panel_dates if pd.isna(max_oiv_ts) or d > max_oiv_ts}
            | {next_td_ts}
        )
        wide_iv_feats: dict[str, pd.DataFrame] | None = None
        if oiv_need_dates:
            wc_cut = wide_close.copy()
            wc_cut.index = pd.to_datetime(wc_cut.index).normalize()
            wc_cut = wc_cut[wc_cut.index <= latest_apex_ts]
            # Append one NaN-close row at next_td_ts so `.shift(1)` in _build_opt_iv_features_for_refresh
            # materializes the strictly causal D-1 row for T+1 morning 09:35 ET without reading any T+1 prices.
            wc_ext = wc_cut.reindex(wc_cut.index.union(pd.DatetimeIndex([next_td_ts])))
            mkt_iv_ext, wide_iv_feats, _ = _build_opt_iv_features_for_refresh(
                wc_ext,
                apex_cache_dir / "raw_cboe",
                min_stock_date=min(oiv_need_dates),
            )
            mkt_iv_ext.index.name = "date"
            _atomic_to_parquet(mkt_iv_ext.reset_index(), internal_mkt_iv_p)

            oiv_need_set = set(oiv_need_dates)
            oiv_obs_keys = apex_panel[apex_panel["date"].isin(oiv_need_set)][["date", "symbol"]].drop_duplicates()
            latest_syms = sorted(
                apex_panel.loc[apex_panel["date"] == latest_apex_ts, "symbol"].astype(str).unique().tolist()
            )
            if latest_syms:
                next_oiv_keys = pd.DataFrame({"date": next_td_ts, "symbol": latest_syms})
                oiv_new = (
                    next_oiv_keys.copy()
                    if oiv_obs_keys.empty
                    else pd.concat([oiv_obs_keys, next_oiv_keys], ignore_index=True).drop_duplicates(["date", "symbol"])
                )
            else:
                oiv_new = oiv_obs_keys.copy()
            for col in OPT_IV_STOCK_COLS:
                wdf_o = wide_iv_feats[col]
                ls_o = wdf_o.loc[wdf_o.index.isin(oiv_need_set)].stack().rename(col).reset_index()
                ls_o.columns = ["date", "symbol", col]
                ls_o["date"] = pd.to_datetime(ls_o["date"]).dt.normalize()
                ls_o["symbol"] = ls_o["symbol"].astype(str)
                oiv_new = oiv_new.merge(ls_o, on=["date", "symbol"], how="left")
            oiv_keep = oiv_hist[~oiv_hist["date"].isin(oiv_need_set)]
            oiv_hist = (
                pd.concat([oiv_keep, oiv_new], ignore_index=True)
                .sort_values(["date", "symbol"])
                .drop_duplicates(["date", "symbol"], keep="last")
                .reset_index(drop=True)
            )
            _atomic_to_parquet(oiv_hist, internal_oiv_p)
        elif not internal_oiv_p.is_file():
            _atomic_to_parquet(oiv_hist, internal_oiv_p)

        # Build updated macro gate table (strictly <= latest_apex_d, excluding T+1 morning-only row)
        tm_d1_obs = tm_d1[tm_d1.index <= latest_apex_ts]
        macro_new = _build_macro_gate_df(tm_d1_obs, iv_d1, start_date=OVERNIGHT_START_DATE)
        if cutoff_dt is not None:
            macro_new = macro_new[macro_new["date"] <= cutoff_dt.isoformat()].reset_index(drop=True)

        # If target_dates is empty (already fresh through latest_apex_d), still verify & update macro/status cleanly
        appended_rows = 0
        if target_dates:
            # Reuse wide_iv_feats computed above (strictly causal D-1 <= cutoff_dt)
            assert wide_iv_feats is not None
            t_set = set(target_dates)
            sub_panel = apex_panel[apex_panel["date"].isin(t_set)].copy()
            # Map each opt_beta_* feature cleanly
            for col in OPT_IV_STOCK_COLS:
                wdf = wide_iv_feats[col]
                long_s = (
                    wdf.loc[wdf.index.isin(t_set)]
                    .stack()
                    .rename(col)
                    .reset_index()
                )
                long_s.columns = ["date", "symbol", col]
                long_s["date"] = pd.to_datetime(long_s["date"]).dt.normalize()
                long_s["symbol"] = long_s["symbol"].astype(str)
                sub_panel = sub_panel.merge(long_s, on=["date", "symbol"], how="left")

            # Merge AlphaPilot stock orthogonal features for target_dates
            orth_sub = stock_orth[stock_orth["date"].isin(t_set)].drop_duplicates(["date", "symbol"], keep="last")
            orth_new_cols = ["date", "symbol"] + [c for c in orth_sub.columns if c not in sub_panel.columns]
            sub_panel = sub_panel.merge(orth_sub[orth_new_cols], on=["date", "symbol"], how="left")

            # Assemble combined market state strictly <= max(target_dates)
            tm_new_cols = [c for c in tm_d1.columns if c not in ms.columns and c not in iv_d1.columns]
            mkt_all = ms.join(iv_d1, how="left").join(tm_d1[tm_new_cols], how="left").astype(np.float32)

            preds_new = _infer_overnight_models_on_dates(
                sub_panel, mkt_all, target_dates, models_dir=models_dir
            )
            ov_new_slice = _compose_overnight_signals_df(
                sub_panel[["date", "symbol", *ZERO_ML_RULE_COLS]],
                preds_new,
                orth_sub,
                sub_panel[["date", "symbol", "opt_beta_skew_60"]],
            )
            appended_rows = int(len(ov_new_slice))

            target_iso_set = {d.strftime("%Y-%m-%d") for d in target_dates}
            if not ov_old.empty:
                ov_keep = ov_old[~ov_old["date"].isin(target_iso_set)]
                ov_merged = pd.concat([ov_keep, ov_new_slice], ignore_index=True)
            else:
                ov_merged = ov_new_slice
            ov_merged = (
                ov_merged.sort_values(["date", "symbol"])
                .drop_duplicates(["date", "symbol"], keep="last")
                .reset_index(drop=True)
            )
            _publish_to_cache_and_hub(
                ov_merged, "supercore_overnight_signals.parquet", cache_dir=cache_dir, hub_root=hub_root
            )
            latest_sig_out = str(ov_merged["date"].max())
            ov_trading_days = int(ov_merged["date"].nunique())
        else:
            latest_sig_out = max_existing_d or latest_apex_d
            ov_trading_days = int(ov_old["date"].nunique()) if not ov_old.empty else None

        _publish_to_cache_and_hub(
            macro_new, "supercore_macro_gate_d1.parquet", cache_dir=cache_dir, hub_root=hub_root
        )
        latest_macro_out = str(macro_new["date"].max())
        _sync_model_meta_dates(
            cache_dir=cache_dir,
            hub_root=hub_root,
            latest_signal_date=latest_sig_out,
            trading_days=ov_trading_days,
            latest_macro_date=latest_macro_out,
        )

        # Automatically sync supercore_fundamental_signals.parquet when BOTH fund_v1 models AND walk-forward OOS seed exist
        # (100% isolated from supercore_overnight_signals.parquet; never backfills history with last-fold weights!)
        fund_refresh_summary: dict[str, Any] | None = None
        if (models_dir / "fund_v1" / "fund_v1_meta.json").is_file() and (
            cache_dir / "supercore_fundamental_signals.parquet"
        ).is_file():
            fund_refresh_summary = run_fundamental_refresh(
                as_of=as_of,
                recompute_dates=recompute_dates,
                cache_dir=cache_dir,
                models_dir=models_dir,
                apex_cache_dir=apex_cache_dir,
                hub_root=hub_root,
                sync_hub=False,
            )

        sources_freshness = {
            "us_apex_panel": latest_apex_d,
            "market_opt_iv_d1": latest_iv_d,
            "alphapilot_treasury_raw_max": treasury_raw_max,
            "alphapilot_treasury_macro_d1": latest_macro_out,
            "alphapilot_downloaded": list(dl_info.keys()),
        }
        _record_status(
            cache_dir=cache_dir,
            hub_root=hub_root,
            mode="overnight",
            status="ok",
            latest_signal_date=latest_sig_out,
            latest_macro_date=latest_macro_out,
            sources_freshness=sources_freshness,
            details={
                "target_dates": [d.strftime("%Y-%m-%d") for d in target_dates],
                "appended_rows": appended_rows,
                "macro_rows": int(len(macro_new)),
                "fundamental_refresh": fund_refresh_summary,
                "elapsed_sec": round(time.time() - t0, 2),
            },
            error=None,
        )

        if sync_hub and hub_root is not None:
            build_us_hub(hub_root, supercore_cache=cache_dir, use_lock=True)
            ver = verify_us_manifest(hub_root)
            if not ver.get("ok"):
                raise SuperCoreRefreshError(f"us_hub_v1 manifest verification failed: {ver}")

        return {
            "ok": True,
            "mode": "overnight",
            "target_dates": [d.strftime("%Y-%m-%d") for d in target_dates],
            "appended_rows": appended_rows,
            "latest_signal_date": latest_sig_out,
            "latest_macro_date": latest_macro_out,
            "elapsed_sec": round(time.time() - t0, 2),
        }
    except BaseException as exc:
        _record_status(
            cache_dir=cache_dir,
            hub_root=hub_root,
            mode="overnight",
            status="failed",
            error=f"{type(exc).__name__}: {exc}",
        )
        if isinstance(exc, SuperCoreRefreshError):
            raise
        raise SuperCoreRefreshError(f"Overnight refresh failed: {exc}") from exc


# ---------------------------------------------------------------------------
# 2b. Daily Incremental Refresh: FUNDAMENTAL DEMAND (`fund_v1`)
# ---------------------------------------------------------------------------


def _resolve_model_oos_safe_start(
    models_dir: Path,
    *,
    model_subdir: str = "fund_v1",
    file_prefix: str = "fund_v1",
) -> str:
    """Return strict OOS floor (`max(last_fold.fold_start)` across H40/H20/MG) so production weights never score in-sample history."""
    meta_p = Path(models_dir).expanduser() / model_subdir / f"{file_prefix}_meta.json"
    if not meta_p.is_file():
        raise SuperCoreRefreshError(f"Missing {file_prefix} model metadata: {meta_p}")
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    folds = meta.get("folds") or {}
    starts: list[str] = []
    req_keys = (f"{file_prefix}_h40", f"{file_prefix}_h20", f"{file_prefix}_mg_5s")
    for key in req_keys:
        lf = (folds.get(key) or {}).get("last_fold") or {}
        fs = str(lf.get("fold_start") or "").strip()
        if fs:
            starts.append(_norm_iso(fs))
    if len(starts) < len(req_keys):
        raise SuperCoreRefreshError(
            f"{file_prefix}_meta.json missing last_fold.fold_start across {req_keys} "
            f"(fail-closed to prevent in-sample history backfill): {meta_p}"
        )
    return max(starts)


def _resolve_fund_v1_oos_safe_start(models_dir: Path) -> str:
    return _resolve_model_oos_safe_start(models_dir, model_subdir="fund_v1", file_prefix="fund_v1")


def run_fundamental_refresh(
    *,
    as_of: str | None = None,
    recompute_dates: Sequence[str] | None = None,
    allow_insample: bool = False,
    cache_dir: Path = DEFAULT_SUPERCORE_CACHE_DIR,
    models_dir: Path = DEFAULT_SUPERCORE_MODELS_DIR,
    apex_cache_dir: Path = LEGACY_APEX_CACHE,
    hub_root: Path | None = DEFAULT_US_HUB_ROOT,
    stage3_facts_dir: Path = DEFAULT_STAGE3_FACTS_DIR,
    stage3_cik_map_path: Path = DEFAULT_STAGE3_CIK_MAP_PATH,
    sync_hub: bool = True,
) -> dict[str, Any]:
    """Incremental idempotent refresh of `supercore_fundamental_signals.parquet` & `supercore_supply_chain_map.json`.

    Strictly isolated & fail-closed against in-sample leakage:
    - NEVER mutates `supercore_overnight_signals.parquet` or any upstream Apex/Centurion cache.
    - Refuses to backfill full history with last-fold production weights when the walk-forward OOS seed
      `supercore_fundamental_signals.parquet` is absent (`SuperCoreRefreshError`).
    - Refuses to overwrite any date `< max(last_fold.fold_start)` unless `allow_insample=True` is explicitly passed.
    """
    t0 = time.time()
    cache_dir = Path(cache_dir).expanduser()
    models_dir = Path(models_dir).expanduser()
    apex_cache_dir = Path(apex_cache_dir).expanduser()
    cache_dir.mkdir(parents=True, exist_ok=True)

    oos_safe_start = _resolve_fund_v1_oos_safe_start(models_dir)

    fund_path = cache_dir / "supercore_fundamental_signals.parquet"
    ov_path = cache_dir / "supercore_overnight_signals.parquet"
    internal_dir = cache_dir / "internal"
    orth_p = internal_dir / "alphapilot_stock_orth_d1.parquet"
    oiv_p = internal_dir / "opt_iv_stock_d1.parquet"
    tm_p = internal_dir / "market_treasury_macro_d1.parquet"
    panel_p = apex_cache_dir / "us_apex_panel.parquet"
    ms_p = apex_cache_dir / "market_state.parquet"
    iv_p = apex_cache_dir / "market_opt_iv_d1.parquet"

    if not fund_path.is_file() and not allow_insample:
        raise SuperCoreRefreshError(
            f"缺少 Colab 18折 walk-forward 样本外种子表 {fund_path}，拒绝使用 last-fold 生产权重回填历史样本内日期（fail-closed）；"
            f"请先部署 Colab 样本外种子表后再执行增量刷新（safe_oos_start={oos_safe_start}）。"
        )

    for req_p in (panel_p, orth_p, oiv_p, tm_p, ms_p, iv_p):
        if not req_p.is_file():
            raise SuperCoreRefreshError(f"Missing required upstream file for fundamental refresh: {req_p}")

    # Export / verify supply-chain graph map atomically (cache + hub gold + compat views)
    sc_map = export_supply_chain_map(cache_dir=cache_dir, hub_root=hub_root)

    base_cols = [
        "date", "symbol", "vol_20d", "log_dv_20d",
        "idio_mom_120d", "fip_cont_60d", "fip_cont_120d", "mom_252_21", "sharpe_mom_120d",
        "high_252_ratio", "m5_late_early_diff_20d_fill", "anal_fb_60d", "fb_sent_20d",
        "fb_sent_accel", "earn_pead_score", "earn_fb_decay", "m5_amihud_20d_fill",
        "ivol_60d", "max_ret_20d",
    ]
    apex_panel = pd.read_parquet(panel_p, columns=base_cols)
    apex_panel["date"] = pd.to_datetime(apex_panel["date"]).dt.normalize()
    apex_panel["symbol"] = apex_panel["symbol"].astype(str).str.strip().str.upper()

    cutoff_dt = pd.Timestamp(_norm_iso(as_of)).date() if as_of else None
    if cutoff_dt is not None:
        apex_panel = apex_panel[apex_panel["date"] <= pd.Timestamp(cutoff_dt)].copy()
    if apex_panel.empty:
        raise SuperCoreRefreshError(f"Upstream us_apex_panel empty after cutoff {cutoff_dt}")

    fund_old = (
        pd.read_parquet(fund_path)
        if fund_path.is_file()
        else pd.DataFrame(columns=list(FUNDAMENTAL_SIGNAL_COLS))
    )
    max_existing_d = str(fund_old["date"].max()) if not fund_old.empty else ""
    if not max_existing_d and not allow_insample:
        raise SuperCoreRefreshError(
            f"样本外种子表 {fund_path} 为空，拒绝使用 last-fold 生产权重回填历史样本内日期（fail-closed）"
        )

    all_panel_dates = sorted(d for d in apex_panel["date"].unique() if d >= pd.Timestamp(OVERNIGHT_START_DATE))

    if recompute_dates:
        req_isos = sorted({_norm_iso(d) for d in recompute_dates})
        if not allow_insample:
            insample_bad = [d for d in req_isos if d < oos_safe_start]
            if insample_bad:
                raise SuperCoreRefreshError(
                    f"拒绝使用 last-fold 生产权重重算样本内历史日期 {insample_bad} "
                    f"(< last_fold.fold_start={oos_safe_start}，防回测前瞻泄漏 fail-closed；如需调试请显式传 --allow-insample)"
                )
        req_set = {pd.Timestamp(d).normalize() for d in req_isos}
        target_dates = [d for d in all_panel_dates if d in req_set]
        if not target_dates:
            raise SuperCoreRefreshError(f"None of requested recompute_dates found in panel: {recompute_dates}")
    elif not max_existing_d:
        target_dates = [d for d in all_panel_dates if d.strftime("%Y-%m-%d") >= oos_safe_start]
    else:
        target_dates = [d for d in all_panel_dates if d.strftime("%Y-%m-%d") > max_existing_d]
        if not allow_insample:
            insample_bad = [d.strftime("%Y-%m-%d") for d in target_dates if d.strftime("%Y-%m-%d") < oos_safe_start]
            if insample_bad:
                raise SuperCoreRefreshError(
                    f"现有种子表最新日 {max_existing_d} 早于 last_fold.fold_start={oos_safe_start}，"
                    f"拒绝使用生产权重补写样本内日期 {insample_bad[:5]}（fail-closed）"
                )

    appended_rows = 0
    if target_dates:
        t_set = set(target_dates)
        sub_panel = apex_panel[apex_panel["date"].isin(t_set)].copy()

        # Merge read-only D-1 Opt-IV & AlphaPilot stock orthogonal features
        oiv = pd.read_parquet(oiv_p)
        oiv["date"] = pd.to_datetime(oiv["date"]).dt.normalize()
        oiv["symbol"] = oiv["symbol"].astype(str).str.strip().str.upper()
        oiv_sub = oiv[oiv["date"].isin(t_set)].drop_duplicates(["date", "symbol"], keep="last")
        oiv_new_cols = ["date", "symbol"] + [c for c in oiv_sub.columns if c not in sub_panel.columns]
        sub_panel = sub_panel.merge(oiv_sub[oiv_new_cols], on=["date", "symbol"], how="left")

        orth = pd.read_parquet(orth_p)
        orth["date"] = pd.to_datetime(orth["date"]).dt.normalize()
        orth["symbol"] = orth["symbol"].astype(str).str.strip().str.upper()
        orth_sub = orth[orth["date"].isin(t_set)].drop_duplicates(["date", "symbol"], keep="last")
        orth_new_cols = ["date", "symbol"] + [c for c in orth_sub.columns if c not in sub_panel.columns]
        sub_panel = sub_panel.merge(orth_sub[orth_new_cols], on=["date", "symbol"], how="left")

        # Align z_rule_35 & is_quality_vetoed from read-only overnight signals when available
        if ov_path.is_file():
            ov_ref = pd.read_parquet(ov_path, columns=["date", "symbol", "z_rule_35", "is_quality_vetoed"])
            ov_ref["date"] = pd.to_datetime(ov_ref["date"]).dt.normalize()
            ov_ref["symbol"] = ov_ref["symbol"].astype(str).str.strip().str.upper()
            ov_ref = ov_ref[ov_ref["date"].isin(t_set)].drop_duplicates(["date", "symbol"], keep="last")
            sub_panel = sub_panel.merge(ov_ref, on=["date", "symbol"], how="left")

        # Build strictly causal PIT SEC demand features (filed + 1td, truncated <= max(target_dates))
        pit_df, audit_meta, _pit_stats = build_pit_demand_panel(
            sub_panel[["date", "symbol"]],
            end_date=max(target_dates),
            stage3_facts_dir=stage3_facts_dir,
            stage3_cik_map_path=stage3_cik_map_path,
            ciks_parquet_path=cache_dir / "alphapilot_raw" / "ciks_us.parquet",
            allow_network=False,
            allow_cache_write=False,
        )
        has_f = audit_meta["last_filed_ord"] > 0
        if int((audit_meta.loc[has_f, "date_ord"] <= audit_meta.loc[has_f, "last_filed_ord"]).sum()) > 0:
            raise SuperCoreRefreshError("PIT zero-lookahead violation detected in fundamental refresh (fail-closed)")

        sub_panel = sub_panel.merge(pit_df, on=["date", "symbol"], how="left")
        sub_panel = compute_supply_chain_resonance(sub_panel, sc_map=sc_map)

        def _load_mkt_df(p: Path) -> pd.DataFrame:
            m = pd.read_parquet(p)
            if "date" in m.columns:
                m["date"] = pd.to_datetime(m["date"]).dt.normalize()
                m = m.set_index("date")
            else:
                m.index = pd.to_datetime(m.index).normalize()
            return m[~m.index.duplicated(keep="last")].sort_index()

        ms = _load_mkt_df(ms_p)
        iv_d1 = _load_mkt_df(iv_p)
        tm_d1 = _load_mkt_df(tm_p)
        iv_new = [c for c in iv_d1.columns if c not in ms.columns]
        tm_new = [c for c in tm_d1.columns if c not in ms.columns and c not in iv_d1.columns]
        mkt_all = ms.join(iv_d1[iv_new], how="left").join(tm_d1[tm_new], how="left").sort_index()
        mkt_all = mkt_all[mkt_all.index <= max(target_dates)].astype(np.float32)

        preds_f, ens_w = _infer_fundamental_models_on_dates(
            sub_panel, mkt_all, target_dates, models_dir=models_dir
        )
        fund_new_slice = _compose_fundamental_signals_df(sub_panel, preds_f, ensemble_weights=ens_w)
        appended_rows = int(len(fund_new_slice))

        target_iso_set = {d.strftime("%Y-%m-%d") for d in target_dates}
        if not fund_old.empty:
            fund_keep = fund_old[~fund_old["date"].isin(target_iso_set)]
            fund_merged = pd.concat([fund_keep, fund_new_slice], ignore_index=True)
        else:
            fund_merged = fund_new_slice
        fund_merged = (
            fund_merged.sort_values(["date", "symbol"])
            .drop_duplicates(["date", "symbol"], keep="last")
            .reset_index(drop=True)
        )
        _publish_to_cache_and_hub(
            fund_merged, "supercore_fundamental_signals.parquet", cache_dir=cache_dir, hub_root=hub_root
        )
        latest_fund_out = str(fund_merged["date"].max())
    else:
        if fund_path.is_file() and hub_root is not None:
            # Ensure hub mirror stays in sync even when no new trading day was appended
            _publish_to_cache_and_hub(
                fund_old, "supercore_fundamental_signals.parquet", cache_dir=cache_dir, hub_root=hub_root
            )
        latest_fund_out = max_existing_d

    # Optional zero-disruption incremental refresh for Dynamic Self-Clustered `dyn_v2` when installed.
    # Strictly isolated in its own try/except so any dyn_v2 issue NEVER blocks fund_v1 (#23) or build_us_hub.
    dyn_meta_p = models_dir / "dyn_v2" / "dyn_v2_meta.json"
    dyn_sig_p = cache_dir / "supercore_dynamic_signals.parquet"
    dyn_anc_p = cache_dir / "supercore_dynamic_anchors.parquet"
    dyn_appended_rows = 0
    dyn_refresh_status = "skipped"
    dyn_refresh_error: str | None = None
    if dyn_meta_p.is_file() and (dyn_sig_p.is_file() or allow_insample):
        try:
            from us_supercore.dynamic_cluster_engine import (
                DYNAMIC_EXTRA_COLS,
                align_incremental_dynamic_anchors_and_signals,
                build_dynamic_clusters_and_resonance,
                publish_dynamic_artifacts,
            )

            dyn_oos_start = _resolve_model_oos_safe_start(
                models_dir, model_subdir="dyn_v2", file_prefix="dyn_v2"
            )
            dyn_old = pd.read_parquet(dyn_sig_p) if dyn_sig_p.is_file() else pd.DataFrame()
            max_dyn_d = str(dyn_old["date"].max()) if not dyn_old.empty else ""
            if recompute_dates:
                req_isos_d = sorted({_norm_iso(d) for d in recompute_dates})
                if not allow_insample:
                    bad_req_d = [d for d in req_isos_d if d < dyn_oos_start]
                    if bad_req_d:
                        raise SuperCoreRefreshError(
                            f"拒绝使用 dyn_v2 生产权重重算样本内历史日期 {bad_req_d[:5]} (< {dyn_oos_start}，fail-closed)"
                        )
                req_set_d = {pd.Timestamp(d).normalize() for d in req_isos_d}
                dyn_targets = [d for d in all_panel_dates if d in req_set_d]
            elif not max_dyn_d:
                dyn_targets = [d for d in all_panel_dates if d.strftime("%Y-%m-%d") >= dyn_oos_start]
            else:
                dyn_targets = [d for d in all_panel_dates if d.strftime("%Y-%m-%d") > max_dyn_d]

            if dyn_targets:
                if not allow_insample:
                    bad_d = [d.strftime("%Y-%m-%d") for d in dyn_targets if d.strftime("%Y-%m-%d") < dyn_oos_start]
                    if bad_d:
                        raise SuperCoreRefreshError(
                            f"拒绝使用 dyn_v2 生产权重写样本内日期 {bad_d[:5]} (< {dyn_oos_start}，fail-closed)"
                        )
                max_dt_d = max(dyn_targets)
                min_target_iso = min(d.strftime("%Y-%m-%d") for d in dyn_targets)
                full_hist = apex_panel[
                    (apex_panel["date"] >= pd.Timestamp("2015-06-01")) & (apex_panel["date"] <= max_dt_d)
                ].copy()

                # Assemble full 2015-06-01..max_dt_d PIT SEC raw demand columns (pre-2018 pack + >=2018 fund_src + missing fallback)
                pit_parts: list[pd.DataFrame] = []
                for pre_pack_p in (
                    internal_dir / "dyn_colab_pack" / "dyn_train_panel.parquet",
                    internal_dir / "fund_colab_pack" / "fund_train_panel.parquet",
                ):
                    if pre_pack_p.is_file():
                        pre_df = pd.read_parquet(pre_pack_p, columns=["date", "symbol", *PIT_DEMAND_RAW_COLS])
                        pre_df["date"] = pd.to_datetime(pre_df["date"]).dt.normalize()
                        pre_df["symbol"] = pre_df["symbol"].astype(str).str.strip().str.upper()
                        pre_df = pre_df[pre_df["date"] < pd.Timestamp(OVERNIGHT_START_DATE)]
                        if not pre_df.empty:
                            pit_parts.append(pre_df)
                            break

                fund_src = fund_merged if target_dates else fund_old
                if not fund_src.empty:
                    pit_cached = fund_src[["date", "symbol", *PIT_DEMAND_RAW_COLS]].copy()
                    pit_cached["date"] = pd.to_datetime(pit_cached["date"]).dt.normalize()
                    pit_cached["symbol"] = pit_cached["symbol"].astype(str).str.strip().str.upper()
                    pit_parts.append(pit_cached)

                pit_known = (
                    pd.concat(pit_parts, ignore_index=True).drop_duplicates(["date", "symbol"], keep="last")
                    if pit_parts
                    else pd.DataFrame(columns=["date", "symbol", *PIT_DEMAND_RAW_COLS])
                )
                covered_dates = set(pit_known["date"].unique()) if not pit_known.empty else set()
                missing_pit_slice = full_hist[~full_hist["date"].isin(covered_dates)][["date", "symbol"]]
                if not missing_pit_slice.empty:
                    pit_miss_df, audit_miss, _ = build_pit_demand_panel(
                        missing_pit_slice,
                        end_date=max_dt_d,
                        stage3_facts_dir=stage3_facts_dir,
                        stage3_cik_map_path=stage3_cik_map_path,
                        ciks_parquet_path=cache_dir / "alphapilot_raw" / "ciks_us.parquet",
                        allow_network=False,
                        allow_cache_write=False,
                    )
                    has_fm = audit_miss["last_filed_ord"] > 0
                    if int((audit_miss.loc[has_fm, "date_ord"] <= audit_miss.loc[has_fm, "last_filed_ord"]).sum()) > 0:
                        raise SuperCoreRefreshError("PIT zero-lookahead violation in dyn_v2 refresh (fail-closed)")
                    pit_known = (
                        pd.concat([pit_known, pit_miss_df], ignore_index=True)
                        .drop_duplicates(["date", "symbol"], keep="last")
                    )

                if not pit_known.empty:
                    full_hist = full_hist.merge(pit_known, on=["date", "symbol"], how="left")

                if ov_path.is_file():
                    ov_all = pd.read_parquet(ov_path, columns=["date", "symbol", "z_rule_35", "is_quality_vetoed"])
                    ov_all["date"] = pd.to_datetime(ov_all["date"]).dt.normalize()
                    ov_all["symbol"] = ov_all["symbol"].astype(str).str.strip().str.upper()
                    full_hist = full_hist.merge(
                        ov_all.drop_duplicates(["date", "symbol"], keep="last"),
                        on=["date", "symbol"],
                        how="left",
                    )

                full_dyn, dyn_anchors_raw, _ = build_dynamic_clusters_and_resonance(
                    full_hist,
                    end_date=max_dt_d,
                    wide_close_path=apex_cache_dir / "wide_close.parquet",
                    finbert_path=apex_cache_dir / "finbert_scored.parquet",
                    profile_path=cache_dir / "alphapilot_raw" / "profile_us.parquet",
                    stage3_facts_dir=stage3_facts_dir,
                    stage3_cik_map_path=stage3_cik_map_path,
                    ciks_parquet_path=cache_dir / "alphapilot_raw" / "ciks_us.parquet",
                )
                dt_set = set(dyn_targets)
                dyn_sub = full_dyn[full_dyn["date"].isin(dt_set)].copy()
                anchors_old_df = pd.read_parquet(dyn_anc_p) if dyn_anc_p.is_file() else None
                dyn_sub, anchors_aligned, latest_dyn_map = align_incremental_dynamic_anchors_and_signals(
                    dyn_sub=dyn_sub,
                    dyn_anchors_new=dyn_anchors_raw,
                    anchors_old=anchors_old_df,
                    min_target_iso=min_target_iso,
                    min_publish_anchor_iso="2015-06-01",
                )

                oiv_d = pd.read_parquet(oiv_p)
                oiv_d["date"] = pd.to_datetime(oiv_d["date"]).dt.normalize()
                oiv_d["symbol"] = oiv_d["symbol"].astype(str).str.strip().str.upper()
                oiv_ds = oiv_d[oiv_d["date"].isin(dt_set)].drop_duplicates(["date", "symbol"], keep="last")
                dyn_sub = dyn_sub.merge(
                    oiv_ds[["date", "symbol", *[c for c in oiv_ds.columns if c not in dyn_sub.columns]]],
                    on=["date", "symbol"],
                    how="left",
                )
                orth_d = pd.read_parquet(orth_p)
                orth_d["date"] = pd.to_datetime(orth_d["date"]).dt.normalize()
                orth_d["symbol"] = orth_d["symbol"].astype(str).str.strip().str.upper()
                orth_ds = orth_d[orth_d["date"].isin(dt_set)].drop_duplicates(["date", "symbol"], keep="last")
                dyn_sub = dyn_sub.merge(
                    orth_ds[["date", "symbol", *[c for c in orth_ds.columns if c not in dyn_sub.columns]]],
                    on=["date", "symbol"],
                    how="left",
                )

                def _load_mkt_dyn(p: Path) -> pd.DataFrame:
                    m = pd.read_parquet(p)
                    if "date" in m.columns:
                        m["date"] = pd.to_datetime(m["date"]).dt.normalize()
                        m = m.set_index("date")
                    else:
                        m.index = pd.to_datetime(m.index).normalize()
                    return m[~m.index.duplicated(keep="last")].sort_index()

                ms_d = _load_mkt_dyn(ms_p)
                iv_d = _load_mkt_dyn(iv_p)
                tm_d = _load_mkt_dyn(tm_p)
                mkt_dyn = (
                    ms_d.join(iv_d[[c for c in iv_d.columns if c not in ms_d.columns]], how="left")
                    .join(tm_d[[c for c in tm_d.columns if c not in ms_d.columns and c not in iv_d.columns]], how="left")
                    .sort_index()
                )
                mkt_dyn = mkt_dyn[mkt_dyn.index <= max_dt_d].astype(np.float32)

                preds_dyn, ens_w_dyn = _infer_fundamental_models_on_dates(
                    dyn_sub,
                    mkt_dyn,
                    dyn_targets,
                    models_dir=models_dir,
                    model_subdir="dyn_v2",
                    file_prefix="dyn_v2",
                )
                dyn_new_slice = _compose_fundamental_signals_df(
                    dyn_sub,
                    preds_dyn,
                    ensemble_weights=ens_w_dyn,
                    file_prefix="dyn_v2",
                    extra_cols=DYNAMIC_EXTRA_COLS,
                )
                dyn_appended_rows = int(len(dyn_new_slice))
                dyn_iso_set = {d.strftime("%Y-%m-%d") for d in dyn_targets}
                if not dyn_old.empty:
                    dyn_keep = dyn_old[~dyn_old["date"].isin(dyn_iso_set)]
                    dyn_merged = pd.concat([dyn_keep, dyn_new_slice], ignore_index=True)
                else:
                    dyn_merged = dyn_new_slice
                dyn_merged = (
                    dyn_merged.sort_values(["date", "symbol"])
                    .drop_duplicates(["date", "symbol"], keep="last")
                    .reset_index(drop=True)
                )
                publish_dynamic_artifacts(
                    anchors_df=anchors_aligned,
                    dynamic_map=latest_dyn_map,
                    dynamic_signals_df=dyn_merged,
                    cache_dir=cache_dir,
                    hub_root=hub_root,
                )
            dyn_refresh_status = "ok"
        except Exception as exc:
            dyn_refresh_status = "error"
            dyn_refresh_error = str(exc)
            print(f"[WARN] Optional dyn_v2 incremental refresh failed (fund_v1 & hub unaffected): {exc}")

    if sync_hub and hub_root is not None:
        build_us_hub(hub_root, supercore_cache=cache_dir, use_lock=True)
        ver = verify_us_manifest(hub_root)
        if not ver.get("ok"):
            raise SuperCoreRefreshError(f"us_hub_v1 manifest verification failed after fundamental refresh: {ver}")

    return {
        "ok": True,
        "mode": "fundamental",
        "target_dates": [d.strftime("%Y-%m-%d") for d in target_dates],
        "appended_rows": appended_rows,
        "dynamic_appended_rows": dyn_appended_rows,
        "dynamic_refresh_status": dyn_refresh_status,
        "dynamic_refresh_error": dyn_refresh_error,
        "latest_fundamental_date": latest_fund_out,
        "ecosystems": len(sc_map.get("ecosystems", {})),
        "elapsed_sec": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 3. Daily Incremental Refresh: POST_CLOSE Mode (5m be_a50_f10)
# ---------------------------------------------------------------------------


def run_post_close_refresh(
    *,
    as_of: str | None = None,
    recompute_dates: Sequence[str] | None = None,
    cache_dir: Path = DEFAULT_SUPERCORE_CACHE_DIR,
    models_dir: Path = DEFAULT_SUPERCORE_MODELS_DIR,
    hub_root: Path | None = DEFAULT_US_HUB_ROOT,
    stage4_root: Path = DEFAULT_STAGE4_ROOT,
    stage3_orth_path: Path = DEFAULT_STAGE3_ORTH_PATH,
    sync_hub: bool = True,
) -> dict[str, Any]:
    """Incremental post-close 5m `be_a50_f10` simulation & idempotent update of V2 & V2.5 SHORT signal tables."""
    t0 = time.time()
    cache_dir = Path(cache_dir).expanduser()
    models_dir = Path(models_dir).expanduser()
    eff_hub = Path(hub_root).expanduser() if hub_root is not None else DEFAULT_US_HUB_ROOT

    v2_sig_p = cache_dir / "supercore_intraday_be_signals.parquet"
    v25_sig_p = cache_dir / "supercore_v25_short_signals.parquet"
    v2_hist_p = cache_dir / "internal" / "v2_short_wf_hist.parquet"
    v25_hist_p = cache_dir / "internal" / "v25_short_wf_hist.parquet"

    try:
        for req_p in (
            models_dir / "vanguard_v2_live_meta.json",
            models_dir / "vanguard_v25_live_meta.json",
            v2_hist_p,
            v25_hist_p,
        ):
            if not req_p.is_file():
                raise SuperCoreRefreshError(f"Missing required post_close prerequisite: {req_p}")

        v2_meta = json.loads((models_dir / "vanguard_v2_live_meta.json").read_text("utf-8"))
        v25_meta = json.loads((models_dir / "vanguard_v25_live_meta.json").read_text("utf-8"))
        short_exit = EXIT_SPEC_BY_NAME["be_a50_f10"]
        long_exit = EXIT_SPEC_BY_NAME["be_a30_f05"]

        # Inspect available 5m dates from silver/intraday/micro_5m.parquet
        m5_p = eff_hub / "silver" / "intraday" / "micro_5m.parquet"
        if not m5_p.is_file():
            m5_p = LEGACY_APEX_CACHE / "micro_5m.parquet"
        if not m5_p.is_file():
            raise SuperCoreRefreshError(f"Missing 5m bars parquet: {m5_p}")

        m5_dates_raw = pd.read_parquet(m5_p, columns=["date"])["date"]
        m5_days = sorted({str(d).replace("-", "")[:8] for d in pd.to_datetime(m5_dates_raw).dt.strftime("%Y%m%d").unique()})
        if not m5_days:
            raise SuperCoreRefreshError("Empty micro_5m.parquet")

        v2_hist = pd.read_parquet(v2_hist_p)
        v25_hist = pd.read_parquet(v25_hist_p)
        v2_hist["d"] = v2_hist["d"].astype(str).str.replace("-", "", regex=False).str.slice(0, 8)
        v25_hist["d"] = v25_hist["d"].astype(str).str.replace("-", "", regex=False).str.slice(0, 8)
        max_hist_d = min(str(v2_hist["d"].max()), str(v25_hist["d"].max()))

        if recompute_dates:
            target_days = sorted({_norm_ymd(d) for d in recompute_dates})
        elif as_of:
            t_ymd = _norm_ymd(as_of)
            target_days = [d for d in m5_days if max_hist_d < d <= t_ymd]
            if not target_days and t_ymd in m5_days:
                target_days = [t_ymd]
        else:
            target_days = [d for d in m5_days if d > max_hist_d]

        missing_m5 = [d for d in target_days if d not in set(m5_days)]
        if missing_m5:
            raise SuperCoreRefreshError(f"Requested post_close dates missing from micro_5m.parquet: {missing_m5}")

        v2_sig_df = pd.read_parquet(v2_sig_p) if v2_sig_p.is_file() else pd.DataFrame(columns=list(INTRADAY_SIGNAL_COLS))
        v25_sig_df = pd.read_parquet(v25_sig_p) if v25_sig_p.is_file() else pd.DataFrame(columns=list(INTRADAY_SIGNAL_COLS))
        if not v2_sig_df.empty:
            v2_sig_df["d"] = v2_sig_df["d"].astype(str).str.replace("-", "", regex=False).str.slice(0, 8)
        if not v25_sig_df.empty:
            v25_sig_df["d"] = v25_sig_df["d"].astype(str).str.replace("-", "", regex=False).str.slice(0, 8)

        internal_dir = cache_dir / "internal"
        internal_oiv_p = internal_dir / "opt_iv_stock_d1.parquet"
        internal_ap_stock_p = internal_dir / "alphapilot_stock_orth_d1.parquet"
        internal_ap_mkt_p = internal_dir / "market_treasury_macro_d1.parquet"

        opt_iv_p = (
            internal_oiv_p
            if internal_oiv_p.is_file()
            else (
                stage3_orth_path
                if stage3_orth_path.is_file()
                else (eff_hub / "silver/fundamentals/stage3_orthogonal_panel.parquet")
            )
        )
        mkt_iv_p = eff_hub / "silver/regime/market_opt_iv_d1.parquet"
        ap_stock_p = (
            internal_ap_stock_p
            if internal_ap_stock_p.is_file()
            else (stage4_root / "alphapilot/stage4_stock_orth_panel.parquet")
        )
        ap_mkt_p = (
            internal_ap_mkt_p
            if internal_ap_mkt_p.is_file()
            else (stage4_root / "alphapilot/market_treasury_macro_d1.parquet")
        )

        processed_days: list[dict[str, Any]] = []
        for td in target_days:
            day_df = build_post_close_day_events(
                td,
                hub_dir=eff_hub,
                short_exit=short_exit,
                long_exit=long_exit,
                opt_iv_path=opt_iv_p,
                market_opt_iv_path=mkt_iv_p,
                alphapilot_stock_path=ap_stock_p,
                alphapilot_mkt_path=ap_mkt_p,
            )
            if day_df.empty:
                raise SuperCoreRefreshError(f"No 5m intraday events constructed for {td} (fail-closed)")
            day_df = add_v25_0935_features(day_df).sort_values("sym").reset_index(drop=True)
            day_df["d"] = td

            # Score V2 (28f) & compute strictly < td causal expanding ml_z
            p_cat_2, p_lgb_2, p_gate_2 = _predict_intraday_short_single_day(
                day_df,
                feats_short=v2_meta["feats_short"],
                mkt_cols=v2_meta["mkt_cols"],
                mkt_scale_div=None,
                lgb_path=models_dir / "vanguard_v2_short_lgb.txt",
                cat_path=models_dir / "vanguard_v2_short_cat.cbm",
                gate_path=models_dir / "vanguard_v2_short_gate_5s.pt",
            )
            prior_v2 = v2_hist[v2_hist["d"] < td]
            ml_z_v2 = compute_causal_z_for_day(
                prior_v2,
                {"pred_cat_short": p_cat_2, "pred_lgb_short": p_lgb_2, "pred_gate_short": p_gate_2},
                ("pred_cat_short", "pred_lgb_short", "pred_gate_short"),
                min_days=10,
            )
            v2_day_sig = _format_intraday_short_signals(
                day_df, ml_z_series=ml_z_v2, ret_col="ret_sh_ib_be_a50_f10", ml_z_floor=INTRADAY_ML_Z_FLOOR
            )

            # Score V2.5 (55f) & compute strictly < td causal expanding ml_z
            p_cat_25, p_lgb_25, p_gate_25 = _predict_intraday_short_single_day(
                day_df,
                feats_short=v25_meta["feats_short"],
                mkt_cols=v25_meta["mkt_cols"],
                mkt_scale_div=v25_meta.get("mkt_scale_div"),
                lgb_path=models_dir / "vanguard_v25_short_lgb.txt",
                cat_path=models_dir / "vanguard_v25_short_cat.cbm",
                gate_path=models_dir / "vanguard_v25_short_gate_5s.pt",
            )
            prior_v25 = v25_hist[v25_hist["d"] < td]
            ml_z_v25 = compute_causal_z_for_day(
                prior_v25,
                {"pred_cat_short": p_cat_25, "pred_lgb_short": p_lgb_25, "pred_gate_short": p_gate_25},
                ("pred_cat_short", "pred_lgb_short", "pred_gate_short"),
                min_days=10,
            )
            v25_day_sig = _format_intraday_short_signals(
                day_df, ml_z_series=ml_z_v25, ret_col="ret_sh_ib_be_a50_f10", ml_z_floor=INTRADAY_ML_Z_FLOOR
            )

            # Idempotent update of internal histories (replace d == td only)
            v2_row = pd.DataFrame(
                {"d": td, "sym": day_df["sym"].astype(str), "pred_cat_short": p_cat_2, "pred_lgb_short": p_lgb_2, "pred_gate_short": p_gate_2}
            )
            v25_row = pd.DataFrame(
                {"d": td, "sym": day_df["sym"].astype(str), "pred_cat_short": p_cat_25, "pred_lgb_short": p_lgb_25, "pred_gate_short": p_gate_25}
            )
            v2_hist = pd.concat([v2_hist[v2_hist["d"] != td], v2_row], ignore_index=True).sort_values(["d", "sym"]).reset_index(drop=True)
            v25_hist = pd.concat([v25_hist[v25_hist["d"] != td], v25_row], ignore_index=True).sort_values(["d", "sym"]).reset_index(drop=True)

            # Idempotent update of contract signal tables (replace d == td only, avoid empty concat FutureWarning)
            v2_keep = v2_sig_df[v2_sig_df["d"] != td]
            v2_sig_df = v2_keep if v2_day_sig.empty else pd.concat([v2_keep, v2_day_sig], ignore_index=True)
            v2_sig_df = v2_sig_df.sort_values(["d", "prio", "symbol"], ascending=[True, False, True]).reset_index(drop=True)
            v25_keep = v25_sig_df[v25_sig_df["d"] != td]
            v25_sig_df = v25_keep if v25_day_sig.empty else pd.concat([v25_keep, v25_day_sig], ignore_index=True)
            v25_sig_df = v25_sig_df.sort_values(["d", "prio", "symbol"], ascending=[True, False, True]).reset_index(drop=True)

            processed_days.append(
                {
                    "d": td,
                    "events": int(len(day_df)),
                    "v2_short_candidates": int(len(v2_day_sig)),
                    "v25_short_candidates": int(len(v25_day_sig)),
                }
            )

        if target_days:
            _atomic_to_parquet(v2_hist, v2_hist_p)
            _atomic_to_parquet(v25_hist, v25_hist_p)
            _publish_to_cache_and_hub(
                v2_sig_df, "supercore_intraday_be_signals.parquet", cache_dir=cache_dir, hub_root=hub_root
            )
            _publish_to_cache_and_hub(
                v25_sig_df, "supercore_v25_short_signals.parquet", cache_dir=cache_dir, hub_root=hub_root
            )

        latest_intra_iso = _norm_iso(str(v25_hist["d"].max()))
        _sync_model_meta_dates(
            cache_dir=cache_dir,
            hub_root=hub_root,
            latest_intraday_date=latest_intra_iso,
            latest_v2_short_signal_date=str(v2_sig_df["d"].max()) if not v2_sig_df.empty else None,
            latest_v25_short_signal_date=str(v25_sig_df["d"].max()) if not v25_sig_df.empty else None,
        )
        _record_status(
            cache_dir=cache_dir,
            hub_root=hub_root,
            mode="post_close",
            status="ok",
            latest_intraday_date=latest_intra_iso,
            details={
                "processed_days": processed_days,
                "v2_short_total_rows": int(len(v2_sig_df)),
                "v25_short_total_rows": int(len(v25_sig_df)),
                "elapsed_sec": round(time.time() - t0, 2),
            },
            error=None,
        )

        if sync_hub and hub_root is not None:
            build_us_hub(hub_root, supercore_cache=cache_dir, use_lock=True)
            ver = verify_us_manifest(hub_root)
            if not ver.get("ok"):
                raise SuperCoreRefreshError(f"us_hub_v1 manifest verification failed: {ver}")

        return {
            "ok": True,
            "mode": "post_close",
            "processed_days": processed_days,
            "latest_intraday_date": latest_intra_iso,
            "v2_short_total_rows": int(len(v2_sig_df)),
            "v25_short_total_rows": int(len(v25_sig_df)),
            "elapsed_sec": round(time.time() - t0, 2),
        }
    except BaseException as exc:
        _record_status(
            cache_dir=cache_dir,
            hub_root=hub_root,
            mode="post_close",
            status="failed",
            error=f"{type(exc).__name__}: {exc}",
        )
        if isinstance(exc, SuperCoreRefreshError):
            raise
        raise SuperCoreRefreshError(f"Post-close refresh failed: {exc}") from exc


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="US SuperCore 100 (`us_supercore`) isolated installer & daily incremental refresh."
    )
    parser.add_argument(
        "--mode",
        choices=["all", "overnight", "fundamental", "post_close", "install"],
        default="all",
    )
    parser.add_argument("--as-of", type=str, default=None, help="Optional target date YYYY-MM-DD or YYYYMMDD")
    parser.add_argument("--recompute-date", action="append", default=None, help="Explicit date(s) to idempotently recompute")
    parser.add_argument("--allow-insample", action="store_true", help="Explicitly allow recomputing dates < last_fold.fold_start (debug only)")
    parser.add_argument("--skip-download", action="store_true", help="Skip AlphaPilot network download (use local cache)")
    parser.add_argument("--skip-hub-sync", action="store_true", help="Skip us_hub_v1 manifest rebuild")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_SUPERCORE_CACHE_DIR)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_SUPERCORE_MODELS_DIR)
    parser.add_argument("--hub-root", type=Path, default=DEFAULT_US_HUB_ROOT)
    parser.add_argument("--json", action="store_true", help="Emit JSON summary to stdout")
    args = parser.parse_args(argv)

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    lock_path = args.cache_dir / ".supercore_refresh.lock"
    with lock_path.open("w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            sync_hub = not args.skip_hub_sync
            if args.mode == "install":
                res: dict[str, Any] = install_supercore_from_stage4(
                    cache_dir=args.cache_dir,
                    models_dir=args.models_dir,
                    hub_root=args.hub_root,
                    sync_hub=sync_hub,
                )
            elif args.mode == "overnight":
                res = run_overnight_refresh(
                    as_of=args.as_of,
                    skip_download=args.skip_download,
                    recompute_dates=args.recompute_date,
                    cache_dir=args.cache_dir,
                    models_dir=args.models_dir,
                    hub_root=args.hub_root,
                    sync_hub=sync_hub,
                )
            elif args.mode == "fundamental":
                res = run_fundamental_refresh(
                    as_of=args.as_of,
                    recompute_dates=args.recompute_date,
                    allow_insample=args.allow_insample,
                    cache_dir=args.cache_dir,
                    models_dir=args.models_dir,
                    hub_root=args.hub_root,
                    sync_hub=sync_hub,
                )
            elif args.mode == "post_close":
                res = run_post_close_refresh(
                    as_of=args.as_of,
                    recompute_dates=args.recompute_date,
                    cache_dir=args.cache_dir,
                    models_dir=args.models_dir,
                    hub_root=args.hub_root,
                    sync_hub=sync_hub,
                )
            else:
                res_ov = run_overnight_refresh(
                    as_of=args.as_of,
                    skip_download=args.skip_download,
                    recompute_dates=args.recompute_date,
                    cache_dir=args.cache_dir,
                    models_dir=args.models_dir,
                    hub_root=args.hub_root,
                    sync_hub=False,
                )
                res_pc = run_post_close_refresh(
                    as_of=args.as_of,
                    recompute_dates=args.recompute_date,
                    cache_dir=args.cache_dir,
                    models_dir=args.models_dir,
                    hub_root=args.hub_root,
                    sync_hub=sync_hub,
                )
                res = {"ok": True, "mode": "all", "overnight": res_ov, "post_close": res_pc}
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        print(f"[us_supercore] {args.mode} OK: {json.dumps(res, ensure_ascii=False)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
