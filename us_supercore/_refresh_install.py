"""AlphaPilot incremental downloader and Stage-4 isolated installation pipeline for US SuperCore."""
from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

_QLIB_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_QLIB_REPO_ROOT) not in sys.path:
    sys.path.append(str(_QLIB_REPO_ROOT))

from us_apex.daily_refresh import _build_opt_iv_features_for_refresh
from us_centurion.experiments.stage4_vanguard_v25 import compute_causal_expanding_ml_z
from us_data_hub.v1.alphapilot_us import ALPHAPILOT_BASE_URL, build_one_sided_quality_veto
from us_data_hub.v1.hub import (
    DEFAULT_US_HUB_ROOT,
    LEGACY_APEX_CACHE,
    LEGACY_CENTURION_CACHE,
    build_us_hub,
    verify_us_manifest,
)
from us_supercore._refresh_common import (
    BE_ARM_PCT,
    BE_LOCK_PCT,
    DEFAULT_BACKUP_DIR,
    DEFAULT_CENTURION_MODELS_DIR,
    DEFAULT_STAGE3_ORTH_PATH,
    DEFAULT_STAGE4_ROOT,
    DEFAULT_SUPERCORE_CACHE_DIR,
    DEFAULT_SUPERCORE_MODELS_DIR,
    INTRADAY_ML_Z_FLOOR,
    OVERNIGHT_MODEL_GROUPS,
    OVERNIGHT_START_DATE,
    SCHEMA_LIVE_META_VERSION,
    SCHEMA_META_VERSION,
    V2_DEFAULT_ML_THR,
    V25_DEFAULT_ML_THR,
    ZERO_ML_RULE_COLS,
    SuperCoreRefreshError,
    _ET_TZ,
    _atomic_copy_file,
    _atomic_to_parquet,
    _atomic_write_json,
    _norm_iso,
    _publish_to_cache_and_hub,
    _record_status,
    _utc_now,
    verify_pt_checkpoint_finite,
)
from us_supercore._refresh_inference import (
    _build_macro_gate_df,
    _compose_overnight_signals_df,
    _format_intraday_short_signals,
    _predict_intraday_short_single_day,
)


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
                timeout=max(30, int(timeout) + 30),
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
