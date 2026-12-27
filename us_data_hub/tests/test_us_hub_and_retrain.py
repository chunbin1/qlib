"""Offline pytest suite for `us_data_hub/v1` and US Apex / Centurion dual-channel retrain pipeline."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

try:
    import qlib as _compiled_qlib  # noqa: F401
except Exception:
    pass

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from cn_data_hub.tests.test_v2_cloud import FakeGDriveRunner
from cn_data_hub.v2.cloud import GDriveClient
from us_apex.retrain_us_apex_live import (
    build_cs_excess_target,
    compute_dynamic_apex_cutoff,
    resolve_apex_inputs,
)
from us_centurion.run_centurion_live_on_colab import resolve_centurion_data_dir
from us_data_hub.v1 import cli as us_cli
from us_data_hub.v1.hub import (
    build_us_hub,
    push_us_hub_to_gdrive,
    sync_daily_us_hub,
    verify_us_manifest,
)


def _load_centurion_trainer_mod() -> Any:
    spec = importlib.util.spec_from_file_location(
        "centurion_trainer_mod", REPO_ROOT / "us_centurion" / "02_train_centurion_colab.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_apex_daily_refresh_mod() -> Any:
    spec = importlib.util.spec_from_file_location(
        "apex_daily_refresh_mod", REPO_ROOT / "us_apex" / "daily_refresh.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_pq(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), path, compression="zstd")


def _make_sample_us_caches(tmp_path: Path) -> tuple[Path, Path]:
    apex = tmp_path / "us_apex_cache"
    cent = tmp_path / "us_centurion_cache"
    apex.mkdir(parents=True)
    cent.mkdir(parents=True)

    _write_pq(
        apex / "wide_close.parquet",
        pd.DataFrame({"date": ["2026-12-12", "2026-12-15"], "AAPL": [220.0, 224.0], "MSFT": [430.0, 435.0]}),
    )
    _write_pq(
        apex / "market_state.parquet",
        pd.DataFrame({"date": ["2026-12-12", "2026-12-15"], "spy_above_sma200": [0.05, 0.06]}),
    )
    _write_pq(
        apex / "us_apex_panel.parquet",
        pd.DataFrame({"date": ["2026-12-12", "2026-12-15"], "symbol": ["AAPL", "AAPL"], "close": [220.0, 224.0]}),
    )
    (apex / "latest_recommendation.json").write_text(json.dumps({"as_of": "2026-12-15"}), encoding="utf-8")

    _write_pq(
        cent / "intraday_event_panel.parquet",
        pd.DataFrame({"d": ["20261212", "20261215"], "sym": ["AAPL", "MSFT"], "gap_z": [1.5, -1.2]}),
    )
    _write_pq(
        cent / "centurion_ultra_daily.parquet",
        pd.DataFrame({"date": ["2026-12-12", "2026-12-15"], "nav": [1.0, 1.01]}),
    )
    (cent / "pit_audit_report.json").write_text(json.dumps({"ok": True}), encoding="utf-8")
    return apex, cent


def test_build_verify_views_and_zero_disruption(tmp_path: Path) -> None:
    apex, cent = _make_sample_us_caches(tmp_path)
    hub = tmp_path / "us_hub_v1"

    res = build_us_hub(hub, apex_cache=apex, centurion_cache=cent, use_lock=False)
    assert res["ok"] is True
    assert res["total_shards"] == 7
    assert res["latest_trade_date"] == "2026-12-15"
    assert res["n_symbols"] == 2
    assert res["copied_count"] == 7

    # Legacy caches untouched & compatibility views resolve cleanly
    assert (apex / "wide_close.parquet").is_file()
    assert (cent / "intraday_event_panel.parquet").is_file()
    assert (hub / "views" / "us_apex_cache" / "wide_close.parquet").is_symlink()
    assert (hub / "views" / "us_centurion_cache" / "intraday_event_panel.parquet").is_symlink()
    assert pd.read_parquet(hub / "views" / "us_apex_cache" / "wide_close.parquet").shape == (2, 3)

    # Verify passes clean
    v = verify_us_manifest(hub)
    assert v["ok"] is True
    assert v["verified_count"] == 7

    # Detect byte corruption
    fp = hub / "gold" / "us_apex" / "latest_recommendation.json"
    fp.write_text(json.dumps({"as_of": "2026-12-99"}), encoding="utf-8")
    v_bad = verify_us_manifest(hub)
    assert v_bad["ok"] is False
    assert "gold/us_apex/latest_recommendation.json" in v_bad["sha256_mismatch"]


def test_us_hub_gdrive_push_incremental_and_zero_call_skip(tmp_path: Path) -> None:
    apex, cent = _make_sample_us_caches(tmp_path)
    hub = tmp_path / "us_hub_v1"
    build_us_hub(hub, apex_cache=apex, centurion_cache=cent, use_lock=False)

    runner = FakeGDriveRunner(fail_first_n_rate_limit=1)
    client = GDriveClient(min_interval_sec=0.0, jitter_max_sec=0.0, runner=runner, sleep_fn=lambda _: None)

    r1 = push_us_hub_to_gdrive(hub, client=client, use_lock=False)
    assert r1["ok"] is True
    assert r1["synced_shards"] == r1["total_shards"] == 7
    assert len(r1["uploaded"]) == 7
    assert r1["gdrive_retries"] == 1

    # Second push: 0 gdrive calls!
    calls_before = len(runner.calls)
    r2 = push_us_hub_to_gdrive(hub, client=client, use_lock=False)
    assert r2["uploaded"] == []
    assert r2["updated"] == []
    assert r2["synced_shards"] == 7
    assert len(runner.calls) == calls_before

    # Update 1 file in legacy cache -> sync_daily updates only that 1 file + manifest
    (apex / "latest_recommendation.json").write_text(json.dumps({"as_of": "2026-12-16"}), encoding="utf-8")
    calls_before_upd = len(runner.calls)
    sres = sync_daily_us_hub(hub, apex_cache=apex, centurion_cache=cent, push_cloud=True, client=client)
    assert sres["ok"] is True
    assert sres["steps"]["cloud"]["updated"] == ["gold/us_apex/latest_recommendation.json"]
    assert len(runner.calls) - calls_before_upd == 2  # update file + update manifest.json


def test_us_hub_cli_subcommands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    apex, cent = _make_sample_us_caches(tmp_path)
    hub = tmp_path / "us_hub_v1"

    assert us_cli.main(["--hub-root", str(hub), "build", "--apex-cache", str(apex), "--centurion-cache", str(cent), "--json"]) == 0
    b_out = json.loads(capsys.readouterr().out)
    assert b_out["total_shards"] == 7

    assert us_cli.main(["--hub-root", str(hub), "status", "--json"]) == 0
    st = json.loads(capsys.readouterr().out)
    assert st["hub_exists"] is True
    assert st["latest_trade_date"] == "2026-12-15"

    assert us_cli.main(["--hub-root", str(hub), "verify", "--json"]) == 0
    v = json.loads(capsys.readouterr().out)
    assert v["ok"] is True


def test_dynamic_us_embargo_and_purge_cutoffs() -> None:
    # US Apex: strict >= 42 td embargo for H=40
    cal = pd.bdate_range("2020-01-02", "2027-03-15")
    c_apex = compute_dynamic_apex_cutoff(cal, embargo_td=42)
    assert c_apex["latest_date"] == "2027-03-15"
    assert c_apex["embargo_td"] == 42
    assert c_apex["train_end"] < c_apex["latest_date"]

    # US Centurion: strict >= 5 td intraday, >= 15 td daily purge
    cent_mod = _load_centurion_trainer_mod()
    dates_str = [d.strftime("%Y%m%d") for d in cal]
    c_cent = cent_mod.compute_dynamic_centurion_cutoffs(dates_str, dates_str, intraday_purge_td=5, daily_purge_td=15)
    assert c_cent["latest_intraday_date"] == "20270315"
    assert c_cent["intraday_purge_td"] == 5
    assert c_cent["daily_purge_td"] == 15
    assert c_cent["train_end_daily_purge"] < c_cent["train_end_intraday"] < c_cent["latest_intraday_date"]


@pytest.mark.parametrize(
    "rel_script",
    [
        "us_apex/retrain_us_apex.sh",
        "us_centurion/retrain_us_centurion.sh",
    ],
)
def test_us_retrain_scripts_executable_syntax_and_help(rel_script: str) -> None:
    fp = REPO_ROOT / rel_script
    assert fp.is_file()
    assert os.access(fp, os.X_OK)
    assert subprocess.run(["bash", "-n", str(fp)], capture_output=True, text=True, timeout=10).returncode == 0
    hlp = subprocess.run([str(fp), "--help"], capture_output=True, text=True, timeout=10)
    assert hlp.returncode == 0
    assert "--colab" in hlp.stdout
    assert "--dry-run" in hlp.stdout


def test_apex_models_need_retrain_handles_utc_and_naive_timestamps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dr = _load_apex_daily_refresh_mod()
    models_dir = tmp_path / "us_apex_models"
    cache_dir = tmp_path / "us_apex_cache"
    models_dir.mkdir(parents=True)
    cache_dir.mkdir(parents=True)
    monkeypatch.setattr(dr, "MODELS_DIR", models_dir)
    monkeypatch.setattr(dr, "CACHE_DIR", cache_dir)

    for fn in ("lgb_mono.txt", "cat_mono.cbm", "lgb_nofb.txt", "lgb_no5m.txt", "master_gate.pt"):
        (models_dir / fn).write_bytes(b"ok")
    for fn in ("pred_monotone_trees.parquet", "pred_master_gate.parquet"):
        (cache_dir / fn).write_bytes(b"ok")

    now_utc = datetime.now(timezone.utc)
    # 1) tz-aware UTC ISO (+00:00) written by retrain_us_apex_live.py -> must NOT trigger retrain
    (models_dir / "trees_meta.json").write_text(json.dumps({"trained_at": now_utc.isoformat()}), encoding="utf-8")
    assert dr._models_need_retrain(False) is False

    # 2) Z-suffixed UTC ISO -> must NOT trigger retrain
    (models_dir / "trees_meta.json").write_text(
        json.dumps({"trained_at": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")}), encoding="utf-8"
    )
    assert dr._models_need_retrain(False) is False

    # 3) naive local ISO (legacy 04_train_monotone_qlib.py) -> must NOT trigger retrain
    naive_local_iso = now_utc.astimezone().replace(tzinfo=None).isoformat(timespec="seconds")
    (models_dir / "trees_meta.json").write_text(
        json.dumps({"trained_at": naive_local_iso}), encoding="utf-8"
    )
    assert dr._models_need_retrain(False) is False

    # 4) stale tz-aware UTC ISO (> RETRAIN_MAX_DAYS) -> MUST trigger retrain
    stale_utc = now_utc - timedelta(days=dr.RETRAIN_MAX_DAYS + 5)
    (models_dir / "trees_meta.json").write_text(json.dumps({"trained_at": stale_utc.isoformat()}), encoding="utf-8")
    assert dr._models_need_retrain(False) is True


def test_apex_cs_excess_target_demeans_before_clip() -> None:
    # Demean first then clip[-0.40, 0.40] differs from clip-first on big beta days
    df = pd.DataFrame(
        {
            "date": ["2026-01-02", "2026-01-02", "2026-01-02", "2026-01-05", "2026-01-05"],
            "fwd_open_40": [0.80, 0.90, 1.00, 0.00, 2.00],
        }
    )
    y = build_cs_excess_target(df, col="fwd_open_40", clip_bound=0.40)
    # Day 1 mean = 0.90 -> excess = [-0.10, 0.00, +0.10] (within [-0.40, 0.40])
    assert pytest.approx(float(y.iloc[0]), abs=1e-6) == -0.10
    assert pytest.approx(float(y.iloc[1]), abs=1e-6) == 0.00
    assert pytest.approx(float(y.iloc[2]), abs=1e-6) == 0.10
    # Day 2 mean = 1.00 -> excess = [-1.00, +1.00] -> clipped to [-0.40, +0.40]
    assert pytest.approx(float(y.iloc[3]), abs=1e-6) == -0.40
    assert pytest.approx(float(y.iloc[4]), abs=1e-6) == 0.40


def test_freshness_resolution_prefers_newer_cache_and_ties_to_hub(tmp_path: Path) -> None:
    apex_cache = tmp_path / "us_apex_cache"
    cent_cache = tmp_path / "us_centurion_cache"
    hub_root = tmp_path / "us_hub_v1"
    (hub_root / "gold" / "us_apex").mkdir(parents=True)
    (hub_root / "silver" / "regime").mkdir(parents=True)
    (hub_root / "gold" / "us_centurion").mkdir(parents=True)
    apex_cache.mkdir()
    cent_cache.mkdir()

    # Apex files: equal mtime -> prefer hub
    for p in (
        apex_cache / "us_apex_panel.parquet",
        apex_cache / "market_state.parquet",
        hub_root / "gold" / "us_apex" / "us_apex_panel.parquet",
        hub_root / "silver" / "regime" / "market_state.parquet",
    ):
        p.write_bytes(b"x")
        os.utime(p, (1000.0, 1000.0))

    panel_p, mkt_p = resolve_apex_inputs(apex_cache, hub_root)
    assert panel_p == hub_root / "gold" / "us_apex" / "us_apex_panel.parquet"
    assert mkt_p == hub_root / "silver" / "regime" / "market_state.parquet"

    # Cache updated more recently -> prefer cache for the updated file
    os.utime(apex_cache / "us_apex_panel.parquet", (2000.0, 2000.0))
    panel_p2, mkt_p2 = resolve_apex_inputs(apex_cache, hub_root)
    assert panel_p2 == apex_cache / "us_apex_panel.parquet"
    assert mkt_p2 == hub_root / "silver" / "regime" / "market_state.parquet"

    # Centurion files: cross-file mtime skew preserved identically in hub & cache -> still prefer hub
    for fn, ts in (("intraday_event_panel.parquet", 1000.0), ("daily_short_horizon_panel.parquet", 2000.0)):
        for d in (cent_cache, hub_root / "gold" / "us_centurion"):
            fp = d / fn
            fp.write_bytes(b"x")
            os.utime(fp, (ts, ts))
    assert resolve_centurion_data_dir(cent_cache, hub_root) == hub_root / "gold" / "us_centurion"

    # Cache intraday updated -> must switch to cache_dir
    os.utime(cent_cache / "intraday_event_panel.parquet", (3000.0, 3000.0))
    assert resolve_centurion_data_dir(cent_cache, hub_root) == cent_cache


def test_centurion_verify_live_weights_rejects_incomplete_or_empty(tmp_path: Path) -> None:
    cent_mod = _load_centurion_trainer_mod()
    models_dir = tmp_path / "cent_models"
    models_dir.mkdir()
    for fn in cent_mod.REQUIRED_LIVE_WEIGHT_FILES:
        (models_dir / fn).write_bytes(b"weights")

    # Happy path
    cent_mod.verify_centurion_live_weights(models_dir, intraday_saved=True, daily_saved=True)

    # Skipped live fold -> must raise
    with pytest.raises(RuntimeError, match="incomplete"):
        cent_mod.verify_centurion_live_weights(models_dir, intraday_saved=True, daily_saved=False)

    # Empty weight file -> must raise
    (models_dir / "cat_h5.cbm").write_bytes(b"")
    with pytest.raises(RuntimeError, match="cat_h5.cbm"):
        cent_mod.verify_centurion_live_weights(models_dir, intraday_saved=True, daily_saved=True)


def test_retrain_shell_scripts_no_silent_swallow_and_atomic_verify() -> None:
    apex_sh = (REPO_ROOT / "us_apex" / "retrain_us_apex.sh").read_text(encoding="utf-8")
    assert "_incremental_infer()" in apex_sh
    assert "us_apex_recommend.py\" --json-out \"$CACHE_DIR/latest_recommendation.json\" || true" not in apex_sh
    assert "lgb_nofb.txt" in apex_sh and "lgb_no5m.txt" in apex_sh and "master_gate.pt" in apex_sh
    assert "cp -a " not in apex_sh

    cent_sh = (REPO_ROOT / "us_centurion" / "retrain_us_centurion.sh").read_text(encoding="utf-8")
    assert "03_export_and_audit.py\" || true" not in cent_sh
    assert "cat_0940.cbm" in cent_sh and "gate_0940_5s.pt" in cent_sh and "lgb_h5.txt" in cent_sh
    assert "cp -a " not in cent_sh


def test_us_hub_sync_daily_preserves_local_manifest_and_views_on_gdrive_auth_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    apex, cent = _make_sample_us_caches(tmp_path)
    _write_pq(
        apex / "pred_monotone_trees.parquet",
        pd.DataFrame({"date": ["2026-12-15", "2026-12-16"], "symbol": ["AAPL", "AAPL"], "score": [0.1, 0.2]}),
    )
    _write_pq(
        apex / "wide_close.parquet",
        pd.DataFrame({"date": ["2026-12-15", "2026-12-16"], "AAPL": [224.0, 226.5], "MSFT": [435.0, 438.0]}),
    )
    hub = tmp_path / "us_hub_v1"

    gdrive_attempts = 0

    def _unauth_runner(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        nonlocal gdrive_attempts
        gdrive_attempts += 1
        return subprocess.CompletedProcess(
            cmd,
            1,
            stdout="",
            stderr="no credentials found: run 'gdrive auth login' to log in, or set GCLI_ACCESS_TOKEN",
        )

    client = GDriveClient(min_interval_sec=0.0, jitter_max_sec=0.0, runner=_unauth_runner, sleep_fn=lambda _: None)
    res = sync_daily_us_hub(hub, apex_cache=apex, centurion_cache=cent, push_cloud=True, client=client)

    # Local build + manifest verify + compatibility views MUST succeed & preserve latest_trade_date, with 0 retries
    assert gdrive_attempts == 1
    assert client.retry_count == 0
    assert res["ok"] is False
    assert res["local_ok"] is True
    assert res["cloud_ok"] is False
    assert res["status"] == "cloud_auth_required"
    assert res["latest_trade_date"] == "2026-12-16"
    assert res["views_ready"] == {"us_apex_cache": True, "us_centurion_cache": True}
    assert res["steps"]["verify"]["ok"] is True
    assert "no credentials found" in (res["cloud_error"] or "")
    assert "gdrive auth login" in (res["remediation"] or "")

    # CLI cloud-push --json also emits structured JSON instead of an uncaught traceback
    rc = us_cli.main(["--hub-root", str(hub), "cloud-push", "--dry-run", "--json"])
    dry_out = json.loads(capsys.readouterr().out)
    assert rc == 0 and dry_out["ok"] is True


def test_build_us_hub_promotes_regular_view_file_over_stale_legacy(tmp_path: Path) -> None:
    """P1-1 回归：views/us_centurion_cache 下尚未建软链的新普通文件在 build_us_hub 时应晋升入 gold/ 并转软链，不被旧 legacy 覆盖删除。"""
    import os

    apex = tmp_path / "us_apex_cache"
    cent = tmp_path / "us_centurion_cache"
    hub = tmp_path / "us_hub_v1"
    apex.mkdir()
    cent.mkdir()

    # 1. 先建基础 hub
    _write_pq(
        cent / "centurion_ultra_daily.parquet",
        pd.DataFrame({"date": ["2026-12-16"], "symbol": ["AAPL"], "score": [0.5]}),
    )
    _write_pq(
        apex / "wide_close.parquet",
        pd.DataFrame({"date": ["2026-12-16"], "AAPL": [226.5]}),
    )
    build_us_hub(hub, apex_cache=apex, centurion_cache=cent, use_lock=False)

    # 2. 模拟 legacy 有旧文件，而早盘 09:35 向 views/ 直接写了较新的普通文件 live_vanguard_morning_signals.json
    legacy_sig = cent / "live_vanguard_morning_signals.json"
    legacy_sig.write_text(json.dumps({"d": "20261215", "candidates": []}), encoding="utf-8")
    os.utime(legacy_sig, (1_700_000_000, 1_700_000_000))

    view_sig = hub / "views" / "us_centurion_cache" / "live_vanguard_morning_signals.json"
    assert not view_sig.exists()
    view_sig.write_text(json.dumps({"d": "20261216", "candidates": [{"symbol": "JBL"}]}), encoding="utf-8")
    os.utime(view_sig, (1_800_000_000, 1_800_000_000))

    # 3. 16:50 build_us_hub 运行后：gold 拿到 20261216 新内容，views 转成指向 gold 的软链
    build_us_hub(hub, apex_cache=apex, centurion_cache=cent, use_lock=False)
    gold_sig = hub / "gold" / "us_centurion" / "live_vanguard_morning_signals.json"
    assert gold_sig.is_file()
    assert json.loads(gold_sig.read_text(encoding="utf-8"))["d"] == "20261216"
    assert view_sig.is_symlink()
    assert view_sig.resolve() == gold_sig.resolve()
    assert json.loads(view_sig.read_text(encoding="utf-8"))["d"] == "20261216"

