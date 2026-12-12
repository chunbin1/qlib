"""US Apex 每日盘后增量更新与前向推理流水线（必要时每半年自动或手动全量重训）。"""
from __future__ import annotations

import argparse
import fcntl
import importlib.util
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import torch

US_APEX_DIR = Path(__file__).resolve().parent
CACHE_DIR = Path("~/.qlib/us_apex_cache").expanduser()
MODELS_DIR = Path("~/.qlib/us_apex_models").expanduser()
CBQ_ROOT = Path(os.environ.get("CBQ_ROOT", "/Users/lee/code/cb-quant")).expanduser()
CBQ_PYTHON = CBQ_ROOT / ".venv" / "bin" / "python"
RETRAIN_MAX_DAYS = 180
LOCK_FILE = CACHE_DIR / ".daily_refresh.lock"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    env["OMP_NUM_THREADS"] = "1"
    return env


def _run_py(py: Path, script: Path, args: list[str] = (), *, cwd: Path | None = None) -> None:
    cmd = [str(py), str(script), *args]
    print(f"[Refresh] Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=_env(), check=True)


def _sync_recent_news(months_back: int = 2) -> None:
    if not CBQ_PYTHON.is_file():
        print(f"[Refresh] Skip news sync: {CBQ_PYTHON} not found", flush=True)
        return
    now = datetime.utcnow()
    y, m = now.year, now.month
    for _ in range(max(0, months_back - 1)):
        m -= 1
        if m == 0:
            y -= 1
            m = 12
    first_ym = f"{y}{m:02d}"
    code = (
        "from datetime import timedelta; "
        "from cb_quant import news_data; "
        f"print('news_data.ensure:', news_data.ensure(first='{first_ym}', stale=timedelta(0)))"
    )
    print(f"[Refresh] Syncing Benzinga news since {first_ym}...", flush=True)
    subprocess.run([str(CBQ_PYTHON), "-c", code], cwd=str(CBQ_ROOT), env=_env(), check=True)


def _models_need_retrain(force: bool) -> bool:
    if force:
        return True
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
    if not all(p.is_file() for p in req):
        return True
    try:
        meta = json.loads((MODELS_DIR / "trees_meta.json").read_text(encoding="utf-8"))
        trained_at = datetime.fromisoformat(str(meta["trained_at"]))
        return (datetime.now() - trained_at) > timedelta(days=RETRAIN_MAX_DAYS)
    except Exception:
        return True


def _merge_predictions(
    old_df: pd.DataFrame,
    new_df: pd.DataFrame,
    *,
    keep_cols: list[str],
    preserve_nonnull_cols: tuple[str, ...] = (),
) -> pd.DataFrame:
    old = old_df.copy()
    new = new_df.copy()
    old["date"] = pd.to_datetime(old["date"])
    new["date"] = pd.to_datetime(new["date"])
    if preserve_nonnull_cols:
        old_idx = old.drop_duplicates(subset=["date", "symbol"], keep="last").set_index(["date", "symbol"])
        new_idx = new.set_index(["date", "symbol"])
        for col in preserve_nonnull_cols:
            if col in new_idx.columns and col in old_idx.columns:
                missing = new_idx[col].isna()
                if missing.any():
                    new_idx.loc[missing, col] = old_idx[col].reindex(new_idx.index[missing])
        new = new_idx.reset_index()
    min_new_date = new["date"].min()
    head = old[old["date"] < min_new_date]
    merged = pd.concat([head, new], ignore_index=True)
    merged = merged.sort_values(["date", "symbol"]).drop_duplicates(subset=["date", "symbol"], keep="last")
    for c in keep_cols:
        if c not in merged.columns:
            merged[c] = float("nan")
    return merged[keep_cols].reset_index(drop=True)


def _atomic_to_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def _incremental_infer() -> None:
    t0 = time.time()
    m04 = _load_module("apex_04", US_APEX_DIR / "04_train_monotone_qlib.py")
    m05 = _load_module("apex_05", US_APEX_DIR / "05_train_master_gate_gpu.py")

    meta = json.loads((MODELS_DIR / "trees_meta.json").read_text(encoding="utf-8"))
    fold_start = str(meta["fold_start"])

    panel = pd.read_parquet(CACHE_DIR / "us_apex_panel.parquet")
    panel["date"] = pd.to_datetime(panel["date"])
    sub_panel = panel[panel["date"] >= pd.Timestamp(fold_start)].copy()
    if "raw_vol_20d" not in sub_panel.columns:
        sub_panel["raw_vol_20d"] = sub_panel["vol_20d"]
    if "raw_log_dv_20d" not in sub_panel.columns:
        sub_panel["raw_log_dv_20d"] = sub_panel["log_dv_20d"]

    new_trees = m04.predict_trees_from_models(sub_panel, models_dir=MODELS_DIR)
    old_trees = pd.read_parquet(CACHE_DIR / "pred_monotone_trees.parquet")
    merged_trees = _merge_predictions(
        old_trees,
        new_trees,
        keep_cols=[
            "date", "symbol", "fwd_open_40", "fwd_open_1",
            "raw_vol_20d", "raw_log_dv_20d",
            "pred_lgb_mono", "pred_cat_mono", "pred_nofb_mono", "pred_no5m_mono",
        ],
        preserve_nonnull_cols=("pred_nofb_mono", "pred_no5m_mono"),
    )
    _atomic_to_parquet(merged_trees, CACHE_DIR / "pred_monotone_trees.parquet")

    mg_ckpt = torch.load(MODELS_DIR / "master_gate.pt", map_location="cpu", weights_only=False)
    mg_fold_start = str(mg_ckpt.get("fold_start") or fold_start)
    mkt_raw = pd.read_parquet(CACHE_DIR / "market_state.parquet")
    new_mg = m05.predict_master_from_model(panel, mkt_raw, models_dir=MODELS_DIR, min_date=mg_fold_start)
    old_mg = pd.read_parquet(CACHE_DIR / "pred_master_gate.parquet")
    merged_mg = _merge_predictions(
        old_mg,
        new_mg,
        keep_cols=["date", "symbol", "fwd_open_40", "pred_master_gate"],
    )
    _atomic_to_parquet(merged_mg, CACHE_DIR / "pred_master_gate.parquet")
    mx = pd.to_datetime(merged_trees["date"]).max().strftime("%Y-%m-%d")
    print(f"[Refresh] Incremental inference updated cache through {mx} in {time.time() - t0:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="US Apex Daily Incremental Refresh & Inference")
    parser.add_argument("--retrain", action="store_true", help="Force full 18-fold walk-forward retrain")
    parser.add_argument("--skip-news-fetch", action="store_true", help="Skip Alpaca Benzinga news fetch")
    parser.add_argument("--news-months", type=int, default=2, help="How many recent months to sync news")
    args = parser.parse_args()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    lock_fh = LOCK_FILE.open("a+", encoding="utf-8")
    try:
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"[Refresh] Another daily_refresh process holds lock: {LOCK_FILE}")
        lock_fh.seek(0)
        lock_fh.truncate()
        lock_fh.write(f"{os.getpid()}\n")
        lock_fh.flush()

        t_all = time.time()
        py = Path(sys.executable)

        if not args.skip_news_fetch:
            _sync_recent_news(args.news_months)

        _run_py(py, US_APEX_DIR / "01_build_universe_and_news_input.py")
        _run_py(py, US_APEX_DIR / "02_run_finbert_gpu.py", ["--incremental"])
        _run_py(py, US_APEX_DIR / "03_build_features_and_dump_qlib.py")

        if _models_need_retrain(args.retrain):
            print("[Refresh] Running full model training and saving weights...", flush=True)
            _run_py(py, US_APEX_DIR / "04_train_monotone_qlib.py")
            _run_py(py, US_APEX_DIR / "05_train_master_gate_gpu.py")
        else:
            print("[Refresh] Using saved model weights for fast incremental inference...", flush=True)
            _incremental_infer()

        _run_py(
            py,
            US_APEX_DIR / "us_apex_recommend.py",
            ["--json-out", str(CACHE_DIR / "latest_recommendation.json")],
        )
        print(f"[DONE] US Apex daily_refresh finished in {time.time() - t_all:.1f}s", flush=True)
    finally:
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        finally:
            lock_fh.close()


if __name__ == "__main__":
    main()
