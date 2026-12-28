"""US Apex 每日盘后增量更新与前向推理流水线（必要时每半年自动或手动全量重训）。"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import sys
import time
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

import pandas as pd

_QLIB_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_QLIB_REPO_ROOT) not in sys.path:
    sys.path.append(str(_QLIB_REPO_ROOT))

from us_apex import _refresh_opt_iv as _opt_iv_mod
from us_apex import _refresh_sync as _sync_mod
from us_apex._refresh_common import (
    CACHE_DIR,
    CBOE_IV_URLS,
    CBQ_PYTHON,
    CBQ_ROOT,
    CORE_MACRO_ETFS,
    DAILY_SYNC_CLIENT_ID_DEFAULT,
    DAILY_SYNC_PAUSE_SEC_DEFAULT,
    ET,
    IB_CONNECTIVITY_AND_COLLISION_CODES,
    LEVERAGED_ETFS,
    LOCK_FILE,
    LOCK_WAIT_TIMEOUT_SEC,
    MACRO_ETFS,
    MAX_SIGNAL_COVERAGE_DROP_RATIO,
    MAX_STALE_ACTIVE_RATIO_DEFAULT,
    MAX_STALE_ACTIVE_SYMS_DEFAULT,
    MODELS_DIR,
    OPT_IV_EXCLUDED_ETFS,
    OPT_IV_MIN_LATEST_COVERAGE,
    OPT_IV_MKT_COLS,
    OPT_IV_MODEL_FILES,
    OPT_IV_PRED_COLS,
    OPT_IV_STATUS_FILENAME,
    OPT_IV_STOCK_COLS,
    PEER_TRANSIENT_FAILURE_COOLDOWN_SEC,
    QLIB_REPO_ROOT,
    RETRAIN_MAX_DAYS,
    US_APEX_DIR,
    StaleSignalError,
    _atomic_to_parquet,
    _atomic_write_bytes,
    _env,
    _has_opt_iv_models,
    _load_module,
    _merge_predictions,
    _run_py,
    _write_opt_iv_status,
)
from us_apex._refresh_opt_iv import (
    _build_opt_iv_features_for_refresh,
    _load_cboe_series,
)
from us_apex._refresh_sync import (
    _best_etf_daily_df,
    _cache_ready_for,
    _candidate_etf_csv_paths,
    _classify_ib_abort_error,
    _collect_active_daily_symbols,
    _expected_closed_trading_day,
    _fast_last_ymd,
    _incremental_ib_duration,
    _is_us_trading_day,
    _latest_cache_signal_date,
    _load_clean_etf_daily_df,
    _refresh_etf_daily_csv,
    _sync_daily_bars_cbq_impl,
    _sync_recent_daily_bars,
    _sync_recent_news,
    _validate_daily_bars_sync_summary,
    _verify_signal_freshness,
)

__all__ = [
    "CACHE_DIR",
    "CBOE_IV_URLS",
    "CBQ_PYTHON",
    "CBQ_ROOT",
    "CORE_MACRO_ETFS",
    "DAILY_SYNC_CLIENT_ID_DEFAULT",
    "DAILY_SYNC_PAUSE_SEC_DEFAULT",
    "ET",
    "IB_CONNECTIVITY_AND_COLLISION_CODES",
    "LEVERAGED_ETFS",
    "LOCK_FILE",
    "LOCK_WAIT_TIMEOUT_SEC",
    "MACRO_ETFS",
    "MAX_SIGNAL_COVERAGE_DROP_RATIO",
    "MAX_STALE_ACTIVE_RATIO_DEFAULT",
    "MAX_STALE_ACTIVE_SYMS_DEFAULT",
    "MODELS_DIR",
    "OPT_IV_EXCLUDED_ETFS",
    "OPT_IV_MIN_LATEST_COVERAGE",
    "OPT_IV_MKT_COLS",
    "OPT_IV_MODEL_FILES",
    "OPT_IV_PRED_COLS",
    "OPT_IV_STATUS_FILENAME",
    "OPT_IV_STOCK_COLS",
    "PEER_TRANSIENT_FAILURE_COOLDOWN_SEC",
    "QLIB_REPO_ROOT",
    "RETRAIN_MAX_DAYS",
    "Request",
    "StaleSignalError",
    "US_APEX_DIR",
    "_acquire_lock_with_wait",
    "_atomic_to_parquet",
    "_atomic_write_bytes",
    "_best_etf_daily_df",
    "_build_opt_iv_features_for_refresh",
    "_cache_ready_for",
    "_candidate_etf_csv_paths",
    "_classify_ib_abort_error",
    "_collect_active_daily_symbols",
    "_env",
    "_expected_closed_trading_day",
    "_fast_last_ymd",
    "_has_opt_iv_models",
    "_incremental_ib_duration",
    "_incremental_infer",
    "_incremental_infer_opt_iv",
    "_is_us_trading_day",
    "_latest_cache_signal_date",
    "_load_cboe_series",
    "_load_clean_etf_daily_df",
    "_load_module",
    "_merge_predictions",
    "_models_need_retrain",
    "_read_lock_meta",
    "_refresh_cboe_csvs",
    "_refresh_etf_daily_csv",
    "_run_opt_iv_infer_safe",
    "_run_py",
    "_should_defer_after_peer_failure",
    "_sync_daily_bars_cbq_impl",
    "_sync_recent_daily_bars",
    "_sync_recent_news",
    "_validate_daily_bars_sync_summary",
    "_verify_signal_freshness",
    "_write_lock_meta",
    "_write_opt_iv_status",
    "backfill_wide_etf_columns",
    "main",
    "urlopen",
]


def backfill_wide_etf_columns(
    cache_dir: Path,
    cbq_data_dir: Path,
    symbols: Sequence[str] = LEVERAGED_ETFS,
) -> dict[str, str]:
    """Facade forwarding `backfill_wide_etf_columns` so `monkeypatch.setattr(dr, '_refresh_etf_daily_csv', ...)` intercepts."""
    return _sync_mod.backfill_wide_etf_columns(
        cache_dir,
        cbq_data_dir,
        symbols=symbols,
        refresh_etf_fn=_refresh_etf_daily_csv,
    )


def _refresh_cboe_csvs(
    raw_dir: Path,
    *,
    timeout_sec: float = 15.0,
    fetch_remote: bool = True,
    seed_dir: Path | None = None,
) -> dict[str, str]:
    """Facade forwarding `_refresh_cboe_csvs` so `monkeypatch.setattr(dr, 'urlopen', ...)` always intercepts."""
    return _opt_iv_mod._refresh_cboe_csvs(
        raw_dir,
        timeout_sec=timeout_sec,
        fetch_remote=fetch_remote,
        seed_dir=seed_dir,
        urlopen_fn=urlopen,
    )


def _incremental_infer_opt_iv(
    *,
    cache_dir: Path | None = None,
    models_dir: Path | None = None,
    panel: pd.DataFrame | None = None,
    mkt_raw: pd.DataFrame | None = None,
    fetch_remote_cboe: bool = True,
    cboe_timeout_sec: float = 15.0,
    min_latest_coverage: float = OPT_IV_MIN_LATEST_COVERAGE,
) -> dict[str, Any] | None:
    """Facade forwarding `_incremental_infer_opt_iv` with facade `urlopen` binding."""
    return _opt_iv_mod._incremental_infer_opt_iv(
        cache_dir=cache_dir,
        models_dir=models_dir,
        panel=panel,
        mkt_raw=mkt_raw,
        fetch_remote_cboe=fetch_remote_cboe,
        cboe_timeout_sec=cboe_timeout_sec,
        min_latest_coverage=min_latest_coverage,
        urlopen_fn=urlopen,
    )


def _run_opt_iv_infer_safe(
    *,
    panel: pd.DataFrame | None = None,
    mkt_raw: pd.DataFrame | None = None,
    cache_dir: Path | None = None,
    models_dir: Path | None = None,
) -> dict[str, Any] | None:
    """Facade forwarding `_run_opt_iv_infer_safe` with facade `urlopen` binding."""
    return _opt_iv_mod._run_opt_iv_infer_safe(
        panel=panel,
        mkt_raw=mkt_raw,
        cache_dir=cache_dir,
        models_dir=models_dir,
        urlopen_fn=urlopen,
    )


def _missing_model_artifacts() -> list[str]:
    req = (
        MODELS_DIR / "lgb_mono.txt",
        MODELS_DIR / "cat_mono.cbm",
        MODELS_DIR / "lgb_nofb.txt",
        MODELS_DIR / "lgb_no5m.txt",
        MODELS_DIR / "trees_meta.json",
        MODELS_DIR / "master_gate.pt",
        CACHE_DIR / "pred_monotone_trees.parquet",
        CACHE_DIR / "pred_master_gate.parquet",
    )
    return [str(p) for p in req if not p.is_file()]


def _models_need_retrain(force: bool) -> bool:
    if force:
        return True
    if _missing_model_artifacts():
        return True
    try:
        meta = json.loads((MODELS_DIR / "trees_meta.json").read_text(encoding="utf-8"))
        raw_ts = str(meta["trained_at"]).strip()
        if raw_ts.endswith("Z"):
            raw_ts = raw_ts[:-1] + "+00:00"
        trained_at = datetime.fromisoformat(raw_ts)
        if trained_at.tzinfo is not None:
            now_dt = datetime.now(timezone.utc)
            trained_at = trained_at.astimezone(timezone.utc)
        else:
            now_dt = datetime.now(timezone.utc).astimezone().replace(tzinfo=None)
        return (now_dt - trained_at) > timedelta(days=RETRAIN_MAX_DAYS)
    except Exception as exc:
        print(f"[us_apex][WARN] failed to parse trained_at timestamp; treating model as stale: {exc}", file=sys.stderr)
        return True


def _incremental_infer(*, allow_overwrite: bool = False) -> None:
    import torch

    t0 = time.time()
    m04 = _load_module("apex_04", US_APEX_DIR / "04_train_monotone_qlib.py")
    m05 = _load_module("apex_05", US_APEX_DIR / "05_train_master_gate_gpu.py")

    meta = json.loads((MODELS_DIR / "trees_meta.json").read_text(encoding="utf-8"))
    fold_start = str(meta["fold_start"])
    train_end_raw = meta.get("train_end_date") or meta.get("train_end")
    train_end_ts = pd.Timestamp(str(train_end_raw)).normalize() if train_end_raw else None

    panel = pd.read_parquet(CACHE_DIR / "us_apex_panel.parquet")
    panel["date"] = pd.to_datetime(panel["date"])
    old_trees = pd.read_parquet(CACHE_DIR / "pred_monotone_trees.parquet")
    old_trees_max_dt = pd.to_datetime(old_trees["date"]).max() if not old_trees.empty else None

    if allow_overwrite or old_trees_max_dt is None:
        sub_panel = panel[panel["date"] >= pd.Timestamp(fold_start)].copy()
    else:
        # Append-Only: score ONLY truly new dates > max_existing_date (and >= fold_start)
        sub_panel = panel[(panel["date"] > old_trees_max_dt) & (panel["date"] >= pd.Timestamp(fold_start))].copy()
    if not allow_overwrite and train_end_ts is not None and not sub_panel.empty:
        insample_dates = sorted(
            pd.to_datetime(sub_panel.loc[sub_panel["date"].dt.normalize() <= train_end_ts, "date"])
            .dt.strftime("%Y-%m-%d")
            .unique()
            .tolist()
        )
        if insample_dates:
            raise RuntimeError(
                f"Anti-backfill guard: refusing to score in-sample dates <= train_end ({train_end_ts.strftime('%Y-%m-%d')}): "
                f"{insample_dates[:5]} (pass allow_overwrite=True only for offline rebuild)"
            )

    if not sub_panel.empty:
        if "raw_vol_20d" not in sub_panel.columns or "raw_log_dv_20d" not in sub_panel.columns:
            missing_raw = [c for c in ("raw_vol_20d", "raw_log_dv_20d") if c not in sub_panel.columns]
            for raw_c, base_c in (("raw_vol_20d", "vol_20d"), ("raw_log_dv_20d", "log_dv_20d")):
                if raw_c in missing_raw:
                    if base_c not in sub_panel.columns:
                        raise RuntimeError(f"us_apex_panel 缺少风控原始列 {raw_c}（且无 {base_c}），拒绝静默退化")
                    vals = pd.to_numeric(sub_panel[base_c], errors="coerce").dropna()
                    if vals.empty or float(vals.min()) < 0.0:
                        raise RuntimeError(
                            f"us_apex_panel 缺少 {raw_c} 且 {base_c} 含负值（疑似已截面标准化），拒绝冒充原始风控列"
                        )
                    sub_panel[raw_c] = sub_panel[base_c]

        new_trees = m04.predict_trees_from_models(sub_panel, models_dir=MODELS_DIR)
        merged_trees = _merge_predictions(
            old_trees,
            new_trees,
            keep_cols=[
                "date", "symbol", "fwd_open_40", "fwd_open_1",
                "raw_vol_20d", "raw_log_dv_20d",
                "pred_lgb_mono", "pred_cat_mono", "pred_nofb_mono", "pred_no5m_mono",
            ],
            preserve_nonnull_cols=("pred_nofb_mono", "pred_no5m_mono"),
            allow_overwrite=allow_overwrite,
        )
        _atomic_to_parquet(merged_trees, CACHE_DIR / "pred_monotone_trees.parquet")
    else:
        merged_trees = old_trees

    mg_ckpt = torch.load(MODELS_DIR / "master_gate.pt", map_location="cpu", weights_only=False)
    mg_fold_start = str(mg_ckpt.get("fold_start") or fold_start)
    mkt_raw = pd.read_parquet(CACHE_DIR / "market_state.parquet")
    old_mg = pd.read_parquet(CACHE_DIR / "pred_master_gate.parquet")
    old_mg_max_dt = pd.to_datetime(old_mg["date"]).max() if not old_mg.empty else None
    if allow_overwrite or old_mg_max_dt is None:
        mg_min_str = mg_fold_start
    else:
        next_mg_dt = max(pd.Timestamp(mg_fold_start), old_mg_max_dt + pd.Timedelta(days=1))
        mg_min_str = next_mg_dt.strftime("%Y-%m-%d")
    has_new_mg_dates = bool((panel["date"] >= pd.Timestamp(mg_min_str)).any())
    if has_new_mg_dates:
        new_mg = m05.predict_master_from_model(panel, mkt_raw, models_dir=MODELS_DIR, min_date=mg_min_str)
        merged_mg = _merge_predictions(
            old_mg,
            new_mg,
            keep_cols=["date", "symbol", "fwd_open_40", "pred_master_gate"],
            allow_overwrite=allow_overwrite,
        )
        _atomic_to_parquet(merged_mg, CACHE_DIR / "pred_master_gate.parquet")
    mx = pd.to_datetime(merged_trees["date"]).max().strftime("%Y-%m-%d")
    print(f"[Refresh] Incremental inference updated cache through {mx} in {time.time() - t0:.1f}s", flush=True)

    _run_opt_iv_infer_safe(panel=panel, mkt_raw=mkt_raw)


def _acquire_lock_with_wait(lock_fh, *, timeout_sec: int = LOCK_WAIT_TIMEOUT_SEC) -> bool:
    """尝试获取排他文件锁；遇锁竞争时轮询等待最多 timeout_sec 秒。返回是否经历过等待。"""
    waited = False
    deadline = time.monotonic() + max(0, int(timeout_sec))
    while True:
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return waited
        except BlockingIOError:
            if time.monotonic() >= deadline:
                raise SystemExit(
                    f"[Refresh] Another daily_refresh process holds lock >{timeout_sec}s: {LOCK_FILE}"
                ) from None
            if not waited:
                print(
                    f"[Refresh] Lock busy ({LOCK_FILE}), waiting up to {timeout_sec}s for peer refresh...",
                    flush=True,
                )
            waited = True
            time.sleep(1.0)


def _read_lock_meta(lock_fh) -> dict[str, Any] | None:
    try:
        lock_fh.seek(0)
        raw = lock_fh.read().strip()
        if not raw or not raw.startswith("{"):
            return None
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else None
    except Exception as exc:
        print(f"[us_apex][WARN] failed to parse JSON payload: {exc}", file=sys.stderr)
        return None


def _write_lock_meta(lock_fh, payload: dict[str, Any]) -> None:
    try:
        lock_fh.seek(0)
        lock_fh.truncate()
        lock_fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
        lock_fh.flush()
    except OSError:
        pass


def _should_defer_after_peer_failure(
    prev_meta: dict[str, Any] | None,
    *,
    expected_date: str,
    now_ts: float | None = None,
    cooldown_sec: int = PEER_TRANSIENT_FAILURE_COOLDOWN_SEC,
) -> tuple[bool, str]:
    """若刚释放锁的上游同目标刷新因 IB 瞬态故障（326/断连/SPY未定稿）在极短时间内失败，下游不立即抢跑重刷，交给定时退避机制重试。"""
    if not prev_meta or cooldown_sec <= 0:
        return False, ""
    if prev_meta.get("state") != "error" or not prev_meta.get("transient_ib_error"):
        return False, ""
    if str(prev_meta.get("expected_date") or "") != expected_date:
        return False, ""
    try:
        fail_ts = float(prev_meta.get("ts") or 0.0)
    except (TypeError, ValueError):
        return False, ""
    cur_ts = time.time() if now_ts is None else float(now_ts)
    age = cur_ts - fail_ts
    if 0.0 <= age <= float(cooldown_sec):
        reason = str(prev_meta.get("reason") or "transient IB error")
        return True, f"peer pid={prev_meta.get('pid')} failed {age:.1f}s ago ({reason})"
    return False, ""


def main() -> None:
    parser = argparse.ArgumentParser(description="US Apex Daily Incremental Refresh & Inference")
    parser.add_argument("--retrain", action="store_true", help="Force full 18-fold walk-forward retrain")
    parser.add_argument("--skip-news-fetch", action="store_true", help="Skip Alpaca Benzinga news fetch")
    parser.add_argument("--skip-daily-fetch", action="store_true", help="Skip IB daily bar stitching and 14D sync")
    parser.add_argument("--news-months", type=int, default=2, help="How many recent months to sync news")
    parser.add_argument("--expected-date", default=None, help="期望达到的最新信号日 YYYY-MM-DD（默认美东最近已收盘交易日）")
    parser.add_argument("--allow-stale", action="store_true", help="允许信号日滞后于目标交易日仍返回退出码 0（仅离线调试用）")
    args = parser.parse_args()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    lock_fd = os.open(str(LOCK_FILE), os.O_CREAT | os.O_RDWR, 0o644)
    lock_fh = os.fdopen(lock_fd, "r+", encoding="utf-8")
    try:
        waited_for_lock = _acquire_lock_with_wait(lock_fh)
        prev_meta = _read_lock_meta(lock_fh) if waited_for_lock else None

        t_all = time.time()
        exp_target = _expected_closed_trading_day(args.expected_date)
        peer_errored = isinstance(prev_meta, dict) and prev_meta.get("state") == "error"
        if waited_for_lock and not args.retrain and not peer_errored and _cache_ready_for(exp_target):
            reusable = True
            if not args.allow_stale:
                try:
                    _verify_signal_freshness(expected_date=exp_target)
                except StaleSignalError:
                    reusable = False
            if reusable:
                cur_latest = _latest_cache_signal_date()
                print(
                    f"[DONE] US Apex daily_refresh reused fresh cache after waiting for lock "
                    f"(latest_signal_date={cur_latest}, expected={exp_target})",
                    flush=True,
                )
                return

        if waited_for_lock and not args.retrain and not args.allow_stale:
            should_defer, defer_why = _should_defer_after_peer_failure(
                prev_meta, expected_date=exp_target
            )
            if should_defer:
                print(
                    f"[ERROR] US Apex daily_refresh 检测到上游锁持有者刚发生 IB 瞬态失败（{defer_why}），"
                    "拒绝下游立即接盘盲刷，交由调度器退避重试",
                    file=sys.stderr,
                    flush=True,
                )
                raise SystemExit(2)

        _write_lock_meta(
            lock_fh,
            {
                "pid": os.getpid(),
                "state": "running",
                "expected_date": exp_target,
                "ts": time.time(),
            },
        )

        py = Path(sys.executable)

        try:
            if not args.skip_news_fetch:
                _sync_recent_news(args.news_months)

            if not args.skip_daily_fetch:
                _sync_recent_daily_bars(exp_target, allow_stale=bool(args.allow_stale))

            retrain_recommended = _models_need_retrain(False)
            missing_artifacts = _missing_model_artifacts()
            run_full_retrain = bool(args.retrain)
            if not run_full_retrain and missing_artifacts:
                raise FileNotFoundError(
                    "US Apex 实盘权重或历史 OOF 预测缺失，拒绝在日常刷新中自动触发本地 18 折重训并覆写全历史："
                    f"{missing_artifacts}。请先在 Colab 运行 us_apex/retrain_us_apex_live.py（或显式传 --retrain）。"
                )
            if not run_full_retrain and retrain_recommended:
                print(
                    f"[WARN] retrain_recommended=True: US Apex 权重已超过 {RETRAIN_MAX_DAYS} 天，"
                    "为避免本地 Mac 跑 18 折训练及全表覆写历史实盘分，本次继续增量推理；"
                    "请择机通过 Colab 运行 us_apex/retrain_us_apex_live.py 刷新单折实盘权重。",
                    file=sys.stderr,
                    flush=True,
                )

            _run_py(py, US_APEX_DIR / "01_build_universe_and_news_input.py")
            _run_py(py, US_APEX_DIR / "02_run_finbert_gpu.py", ["--incremental"])
            step03_args = [] if run_full_retrain else ["--skip-audit"]
            _run_py(py, US_APEX_DIR / "03_build_features_and_dump_qlib.py", step03_args)

            if run_full_retrain:
                print("[Refresh] Running explicit --retrain full model training and saving weights...", flush=True)
                _run_py(py, US_APEX_DIR / "04_train_monotone_qlib.py")
                _run_py(py, US_APEX_DIR / "05_train_master_gate_gpu.py")
                _run_opt_iv_infer_safe()
            else:
                print("[Refresh] Using saved model weights for fast incremental inference...", flush=True)
                _incremental_infer()

            _run_py(
                py,
                US_APEX_DIR / "us_apex_recommend.py",
                ["--json-out", str(CACHE_DIR / "latest_recommendation.json")],
            )
            if not args.allow_stale:
                latest_d, exp_d = _verify_signal_freshness(expected_date=args.expected_date)
                _write_lock_meta(
                    lock_fh,
                    {
                        "pid": os.getpid(),
                        "state": "ok",
                        "expected_date": exp_target,
                        "latest_signal_date": latest_d,
                        "ts": time.time(),
                    },
                )
                print(
                    f"[DONE] US Apex daily_refresh finished in {time.time() - t_all:.1f}s "
                    f"(latest_signal_date={latest_d}, expected={exp_d})",
                    flush=True,
                )
            else:
                _write_lock_meta(
                    lock_fh,
                    {
                        "pid": os.getpid(),
                        "state": "ok",
                        "expected_date": exp_target,
                        "allow_stale": True,
                        "ts": time.time(),
                    },
                )
                print(f"[DONE] US Apex daily_refresh finished in {time.time() - t_all:.1f}s", flush=True)
            health_refresh_ok = True
        except StaleSignalError as exc:
            health_refresh_ok = False
            _write_lock_meta(
                lock_fh,
                {
                    "pid": os.getpid(),
                    "state": "error",
                    "transient_ib_error": bool(getattr(exc, "transient_ib", False)),
                    "expected_date": exp_target,
                    "reason": str(exc)[:300],
                    "ts": time.time(),
                },
            )
            raise SystemExit(2) from exc
    finally:
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        finally:
            lock_fh.close()
    if locals().get("health_refresh_ok") and os.environ.get("QLIB_SKIP_SIGNAL_HEALTH") != "1":
        try:
            from signal_health.runner import build_signal_health_report

            build_signal_health_report()
        except Exception as exc:
            print(f"[WARN] Signal health report refresh failed (non-blocking): {exc}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
