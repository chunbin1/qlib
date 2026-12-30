"""US SuperCore 100 (`us_supercore`) isolated data installation & daily incremental inference pipeline.

Strict Architecture & Safety Guarantees:
1. Physical Isolation:
   - NEVER mutates `~/.qlib/us_apex_cache/`, `~/.qlib/us_apex_models/`,
     `~/.qlib/us_centurion_cache/`, `~/.qlib/us_centurion_models/`, `~/code/`,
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
import fcntl
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

_QLIB_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_QLIB_REPO_ROOT) not in sys.path:
    sys.path.append(str(_QLIB_REPO_ROOT))

from us_data_hub.v1.hub import (
    DEFAULT_US_HUB_ROOT,
    LEGACY_APEX_CACHE,
    LEGACY_CENTURION_CACHE,
    LEGACY_SUPERCORE_CACHE,
    SUPERCORE_FILE_MAP,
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
    INTRADAY_SIGNAL_COLS,
    MACRO_GATE_COLS,
    MASTERFactorGateNet,
    OPT_IV_STOCK_COLS,
    OVERNIGHT_MODEL_GROUPS,
    OVERNIGHT_SIGNAL_COLS,
    OVERNIGHT_START_DATE,
    SCHEMA_LIVE_META_VERSION,
    SCHEMA_META_VERSION,
    SCHEMA_STATUS_VERSION,
    V2_DEFAULT_ML_THR,
    V25_DEFAULT_ML_THR,
    ZERO_ML_RULE_COLS,
    SuperCoreRefreshError,
    _ET_TZ,
    _atomic_copy_file,
    _atomic_to_parquet,
    _atomic_write_json,
    _compute_mkt_z_matrix,
    _compute_zero_ml_rule,
    _cs_z_series_by_date,
    _next_us_trading_day,
    _norm_iso,
    _norm_ymd,
    _publish_to_cache_and_hub,
    _record_status,
    _sync_model_meta_dates,
    _utc_now,
    verify_pt_checkpoint_finite,
)
from us_supercore._refresh_inference import (
    _build_macro_gate_df,
    _compose_fundamental_signals_df,
    _compose_overnight_signals_df,
    _format_intraday_short_signals,
    _infer_fundamental_models_on_dates,
    _infer_overnight_models_on_dates,
    _predict_intraday_short_single_day,
)
from us_supercore._refresh_install import (
    _AlphaPilotYearNotFoundError,
    download_alphapilot_incremental,
    install_supercore_from_stage4,
)
from us_supercore._refresh_overnight import (
    _build_incremental_alphapilot_features,
    run_overnight_refresh,
)
from us_supercore._refresh_pipelines import (
    _resolve_fund_v1_oos_safe_start,
    _resolve_model_oos_safe_start,
    run_fundamental_refresh,
    run_post_close_refresh,
)

__all__ = [
    "BE_ARM_PCT",
    "BE_LOCK_PCT",
    "DEFAULT_BACKUP_DIR",
    "DEFAULT_CENTURION_MODELS_DIR",
    "DEFAULT_STAGE3_ORTH_PATH",
    "DEFAULT_STAGE4_ROOT",
    "DEFAULT_SUPERCORE_CACHE_DIR",
    "DEFAULT_SUPERCORE_MODELS_DIR",
    "DEFAULT_US_HUB_ROOT",
    "INTRADAY_ML_Z_FLOOR",
    "INTRADAY_SIGNAL_COLS",
    "LEGACY_APEX_CACHE",
    "LEGACY_CENTURION_CACHE",
    "LEGACY_SUPERCORE_CACHE",
    "MACRO_GATE_COLS",
    "MASTERFactorGateNet",
    "OPT_IV_STOCK_COLS",
    "OVERNIGHT_MODEL_GROUPS",
    "OVERNIGHT_SIGNAL_COLS",
    "OVERNIGHT_START_DATE",
    "SCHEMA_LIVE_META_VERSION",
    "SCHEMA_META_VERSION",
    "SCHEMA_STATUS_VERSION",
    "SUPERCORE_FILE_MAP",
    "SuperCoreRefreshError",
    "V25_DEFAULT_ML_THR",
    "V2_DEFAULT_ML_THR",
    "ZERO_ML_RULE_COLS",
    "_AlphaPilotYearNotFoundError",
    "_ET_TZ",
    "_atomic_copy_file",
    "_atomic_to_parquet",
    "_atomic_write_json",
    "_build_incremental_alphapilot_features",
    "_build_macro_gate_df",
    "_compose_fundamental_signals_df",
    "_compose_overnight_signals_df",
    "_compute_mkt_z_matrix",
    "_compute_zero_ml_rule",
    "_cs_z_series_by_date",
    "_format_intraday_short_signals",
    "_infer_fundamental_models_on_dates",
    "_infer_overnight_models_on_dates",
    "_next_us_trading_day",
    "_norm_iso",
    "_norm_ymd",
    "_predict_intraday_short_single_day",
    "_publish_to_cache_and_hub",
    "_record_status",
    "_resolve_fund_v1_oos_safe_start",
    "_resolve_model_oos_safe_start",
    "_sync_model_meta_dates",
    "_utc_now",
    "download_alphapilot_incremental",
    "install_supercore_from_stage4",
    "main",
    "run_fundamental_refresh",
    "run_overnight_refresh",
    "run_post_close_refresh",
    "verify_pt_checkpoint_finite",
]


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
                    sync_hub=False,
                )
                ov_ok = bool(res_ov.get("ok", True)) and str(res_ov.get("status") or "ok").strip().lower() == "ok"
                pc_ok = bool(res_pc.get("ok", True)) and str(res_pc.get("status") or "ok").strip().lower() == "ok"
                all_ok = ov_ok and pc_ok
                if not all_ok:
                    comb_err_parts = [
                        str(e)
                        for e in (res_ov.get("error"), res_pc.get("error"))
                        if e
                    ]
                    _record_status(
                        cache_dir=args.cache_dir,
                        hub_root=args.hub_root,
                        mode="all",
                        status="degraded",
                        latest_signal_date=res_ov.get("latest_signal_date"),
                        latest_macro_date=res_ov.get("latest_macro_date"),
                        latest_intraday_date=res_pc.get("latest_intraday_date"),
                        details={"degraded": True, "overnight": res_ov, "post_close": res_pc},
                        error="; ".join(comb_err_parts) if comb_err_parts else "all_mode_degraded",
                    )
                if sync_hub and args.hub_root is not None:
                    build_us_hub(args.hub_root, supercore_cache=args.cache_dir, use_lock=True)
                    ver = verify_us_manifest(args.hub_root)
                    if not ver.get("ok"):
                        raise SuperCoreRefreshError(f"us_hub_v1 manifest verification failed: {ver}")
                res = {
                    "ok": all_ok,
                    "status": "ok" if all_ok else "degraded",
                    "mode": "all",
                    "overnight": res_ov,
                    "post_close": res_pc,
                }
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        print(f"[us_supercore] {args.mode} OK: {json.dumps(res, ensure_ascii=False)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
