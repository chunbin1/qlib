"""回归测试：us_centurion 缓存目录解析、软链安全原子写、03 导出与 US Hub 防旧覆新。"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from us_data_hub.v1.hub import build_us_hub

US_CENTURION_DIR = Path(__file__).resolve().parents[1]


def _load_mod(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _build_minimal_hub(tmp_path: Path) -> tuple[Path, Path, Path]:
    hub_root = tmp_path / "us_hub_v1"
    gold_dir = hub_root / "gold" / "us_centurion"
    view_dir = hub_root / "views" / "us_centurion_cache"
    gold_dir.mkdir(parents=True, exist_ok=True)
    view_dir.mkdir(parents=True, exist_ok=True)

    for fn in ("centurion_intraday_signals.parquet", "centurion_ultra_daily.parquet"):
        p = gold_dir / fn
        pd.DataFrame({"d": ["20261215"]}).to_parquet(p, index=False)
        os.symlink(os.path.relpath(p, view_dir), view_dir / fn)

    return hub_root, gold_dir, view_dir


def test_resolve_centurion_cache_dir_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hub_root, _, view_dir = _build_minimal_hub(tmp_path)
    cbq_dir = tmp_path / "cbq_override"
    cent_dir = tmp_path / "cent_override"
    cbq_dir.mkdir()
    cent_dir.mkdir()

    dr = _load_mod("test_dr_resolve", US_CENTURION_DIR / "daily_refresh.py")
    ex = _load_mod("test_ex_resolve", US_CENTURION_DIR / "03_export_and_audit.py")

    for mod in (dr, ex):
        monkeypatch.delenv("CBQ_US_CENTURION_CACHE_DIR", raising=False)
        monkeypatch.delenv("CENTURION_CACHE_DIR", raising=False)
        monkeypatch.setenv("CBQ_US_HUB_ROOT", str(hub_root))
        assert mod.resolve_centurion_cache_dir() == view_dir

        monkeypatch.setenv("CENTURION_CACHE_DIR", str(cent_dir))
        assert mod.resolve_centurion_cache_dir() == cent_dir

        monkeypatch.setenv("CBQ_US_CENTURION_CACHE_DIR", str(cbq_dir))
        assert mod.resolve_centurion_cache_dir() == cbq_dir


def test_atomic_writes_preserve_symlinks_in_daily_refresh_and_export(tmp_path: Path) -> None:
    _, gold_dir, view_dir = _build_minimal_hub(tmp_path)
    dr = _load_mod("test_dr_atomic", US_CENTURION_DIR / "daily_refresh.py")
    ex = _load_mod("test_ex_atomic", US_CENTURION_DIR / "03_export_and_audit.py")

    # JSON symlink in views -> gold
    gold_json = gold_dir / "live_morning_signals.json"
    gold_json.write_text(json.dumps({"d": "20261215"}), encoding="utf-8")
    view_json = view_dir / "live_morning_signals.json"
    rel_json = os.path.relpath(gold_json, view_dir)
    os.symlink(rel_json, view_json)

    dr._atomic_write_text(view_json, json.dumps({"d": "20261216", "source": "live_bars_json"}))
    assert view_json.is_symlink()
    assert os.readlink(view_json) == rel_json
    assert json.loads(gold_json.read_text(encoding="utf-8"))["d"] == "20261216"

    # Parquet symlink in views -> gold
    view_pq = view_dir / "centurion_intraday_signals.parquet"
    rel_pq = os.readlink(view_pq)
    new_df = pd.DataFrame({"d": ["20261216"], "sym": ["JBL"]})
    ex._atomic_to_parquet(new_df, view_pq)
    assert view_pq.is_symlink()
    assert os.readlink(view_pq) == rel_pq
    got = pd.read_parquet(gold_dir / "centurion_intraday_signals.parquet")
    assert got["d"].tolist() == ["20261216"]
    assert got["sym"].tolist() == ["JBL"]

    # Regular file (no hub / no symlink) still works cleanly
    plain_json = tmp_path / "plain" / "live_morning_signals.json"
    dr._atomic_write_text(plain_json, json.dumps({"d": "20261216"}))
    assert plain_json.is_file() and not plain_json.is_symlink()
    assert json.loads(plain_json.read_text(encoding="utf-8"))["d"] == "20261216"


def test_export_03_writes_through_hub_symlinks_without_touching_legacy(tmp_path: Path) -> None:
    hub_root, gold_dir, view_dir = _build_minimal_hub(tmp_path)
    apex_dir = tmp_path / "us_apex_cache"
    apex_dir.mkdir(parents=True)

    # Minimal synthetic inputs for 03_export_and_audit.main
    dates = pd.bdate_range("2026-11-01", periods=25)
    d_strs = [d.strftime("%Y%m%d") for d in dates]
    syms = ["AAPL", "MSFT", "JBL"]

    ev_rows = []
    pi_rows = []
    ps_rows = []
    for d_dt, d8 in zip(dates, d_strs):
        for s_i, sym in enumerate(syms):
            ev_rows.append({"d": d8, "sym": sym, "mom_5d": 0.05 + 0.01 * s_i, "open_1d": 100.0 + s_i, "prev_c": 99.0 + s_i})
            pi_rows.append({
                "d": d8, "sym": sym, "open_1d": 100.0 + s_i, "open_0940": 100.5 + s_i, "prev_c": 99.0 + s_i,
                "gap": 0.04, "gap_z": 3.2, "vol20": 0.02, "dv20": 5e7, "beta60": 1.0,
                "rvol5": 2.0, "cloc5": 0.3, "b1_ret": -0.005, "pre_cnt": 1, "pre_qm": -0.4,
                "pre_qmin": -0.5, "pre_qmax": 0.1,
                "pred_cat_sh940": 0.5 + 0.1 * s_i, "pred_lgb_sh940": 0.4 + 0.1 * s_i, "pred_gate_sh940": 0.3 + 0.1 * s_i,
                "raw_0940": 0.01, "sh_0940_15": 0.01, "sh_0940_20": 0.01,
            })
            ps_rows.append({
                "date": d_dt, "symbol": sym, "zero_ml_rule": 0.5 + 0.1 * s_i,
                "pred_master_h40_5s": 0.2 + 0.1 * s_i, "pred_master_h10_5s": 0.1 + 0.1 * s_i,
                "pred_lgb_mono": 0.3 + 0.1 * s_i, "pred_cat_mono": 0.3 + 0.1 * s_i,
                "pred_lgb_h5": 0.2 + 0.1 * s_i, "pred_cat_h5": 0.2 + 0.1 * s_i,
                "fwd_open_1": 0.01, "vol_20d": 0.02, "log_dv_20d": 18.0, "beta_spy_60": 1.0,
            })

    for fname, df in (
        ("intraday_event_panel.parquet", pd.DataFrame(ev_rows)),
        ("preds_intraday_wf.parquet", pd.DataFrame(pi_rows)),
        ("preds_short_wf.parquet", pd.DataFrame(ps_rows)),
    ):
        gp = gold_dir / fname
        df.to_parquet(gp, index=False)
        os.symlink(os.path.relpath(gp, view_dir), view_dir / fname)

    pit_gold = gold_dir / "pit_audit_report.json"
    pit_gold.write_text(json.dumps({"passed": False}), encoding="utf-8")
    os.symlink(os.path.relpath(pit_gold, view_dir), view_dir / "pit_audit_report.json")

    wide_open = pd.DataFrame({sym: np.full(len(dates), 100.0) for sym in syms}, index=dates)
    wide_open.to_parquet(apex_dir / "wide_open.parquet")
    panel_df = pd.DataFrame([
        {"date": d_dt, "symbol": sym, "mom_5d": 0.99}
        for d_dt in dates
        for sym in syms
    ])
    panel_df.to_parquet(apex_dir / "us_apex_panel.parquet", index=False)

    ex = _load_mod("test_ex_e2e", US_CENTURION_DIR / "03_export_and_audit.py")
    ex.main(cache_dir=view_dir, apex_cache=apex_dir)

    for fname in ("centurion_intraday_signals.parquet", "centurion_ultra_daily.parquet", "pit_audit_report.json"):
        assert (view_dir / fname).is_symlink(), f"{fname} symlink was overwritten!"
        assert (view_dir / fname).resolve() == (gold_dir / fname).resolve()

    intra = pd.read_parquet(gold_dir / "centurion_intraday_signals.parquet")
    ultra = pd.read_parquet(gold_dir / "centurion_ultra_daily.parquet")
    assert intra["d"].max() == d_strs[-1]
    assert ultra["d"].max() == d_strs[-1]
    pit = json.loads((gold_dir / "pit_audit_report.json").read_text(encoding="utf-8"))
    assert pit["passed"] is True


def test_build_us_hub_includes_vanguard_preds_and_never_clobbers_newer_hub_files(tmp_path: Path) -> None:
    apex = tmp_path / "us_apex_cache"
    cent = tmp_path / "us_centurion_cache"
    apex.mkdir()
    cent.mkdir()
    hub = tmp_path / "us_hub_v1"

    pd.DataFrame({"d": ["20261215"], "sym": ["JBL"]}).to_parquet(cent / "vanguard_preds_wf.parquet", index=False)
    (cent / "live_morning_signals.json").write_text(json.dumps({"d": "20261215"}), encoding="utf-8")
    (cent / "live_vanguard_morning_signals.json").write_text(json.dumps({"d": "20261215"}), encoding="utf-8")

    r1 = build_us_hub(hub, apex_cache=apex, centurion_cache=cent, use_lock=False)
    assert r1["ok"] is True
    assert (hub / "gold" / "us_centurion" / "vanguard_preds_wf.parquet").is_file()
    assert (hub / "views" / "us_centurion_cache" / "vanguard_preds_wf.parquet").is_symlink()
    assert (hub / "views" / "us_centurion_cache" / "live_vanguard_morning_signals.json").is_symlink()

    # 模拟 daily_refresh 直接更新了 gold/us_centurion/live_morning_signals.json（mtime 更新）
    gold_sig = hub / "gold" / "us_centurion" / "live_morning_signals.json"
    gold_sig.write_text(json.dumps({"d": "20261216", "source": "live_bars_json"}), encoding="utf-8")
    # 确保 legacy 文件 mtime 明确更旧
    old_ts = gold_sig.stat().st_mtime - 3600.0
    os.utime(cent / "live_morning_signals.json", (old_ts, old_ts))

    r2 = build_us_hub(hub, apex_cache=apex, centurion_cache=cent, use_lock=False)
    assert r2["ok"] is True
    assert json.loads(gold_sig.read_text(encoding="utf-8"))["d"] == "20261216"
