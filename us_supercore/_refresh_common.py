"""Shared constants, model definition, atomic I/O, and status helpers for US SuperCore daily refresh."""
from __future__ import annotations

import datetime as dt
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Sequence
from zoneinfo import ZoneInfo

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

_QLIB_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_QLIB_REPO_ROOT) not in sys.path:
    sys.path.append(str(_QLIB_REPO_ROOT))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from us_data_hub.v1.hub import (
    LEGACY_SUPERCORE_CACHE,
    SUPERCORE_FILE_MAP,
)

_ET_TZ = ZoneInfo("America/New_York")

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
        except (OSError, ValueError) as exc:
            print(f"[us_supercore][WARN] failed reading {prev_p.name}: {exc}", file=sys.stderr)
            prev = {}

    eff_status = status
    eff_error = error
    eff_details: dict[str, Any] = dict(details) if isinstance(details, dict) else dict(prev.get("details") or {})
    prev_status = str(prev.get("status") or "").strip().lower()
    prev_mode = str(prev.get("mode") or "").strip().lower()
    prev_preserved = bool((prev.get("details") or {}).get("preserved_overnight_degraded"))
    if mode == "post_close" and str(status).strip().lower() == "ok" and prev_status == "degraded" and (prev_mode in ("overnight", "all") or prev_preserved):
        eff_status = "degraded"
        eff_error = str(prev.get("error") or "overnight_degraded")
        eff_details["preserved_overnight_degraded"] = True

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_STATUS_VERSION,
        "updated_at_utc": _utc_now(),
        "mode": mode,
        "status": eff_status,
        "latest_signal_date": latest_signal_date or prev.get("latest_signal_date"),
        "latest_macro_date": latest_macro_date or prev.get("latest_macro_date"),
        "latest_intraday_date": latest_intraday_date or prev.get("latest_intraday_date"),
        "sources_freshness": sources_freshness if sources_freshness is not None else prev.get("sources_freshness", {}),
        "details": eff_details,
        "error": eff_error,
    }
    _publish_to_cache_and_hub(payload, "supercore_refresh_status.json", cache_dir=cache_dir, hub_root=hub_root)
    return payload


def _next_us_trading_day(d: dt.date) -> dt.date:
    """Return the next US stock market trading day strictly after `d` (zero-dependency NYSE calendar)."""
    from us_data_hub.calendar import next_us_trading_day

    return next_us_trading_day(d)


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
    except Exception as exc:
        print(f"[us_supercore][WARN] failed to read meta file {meta_p}: {exc}", file=sys.stderr)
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
