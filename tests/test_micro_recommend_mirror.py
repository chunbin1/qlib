"""Regression tests for --mirror-main handling in micro_recommend.py and export_backtests.py."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import pytest

from small_cap import export_backtests, micro_recommend
from small_cap.engine import load_panels
from small_cap.train_rolling_lgb import build_feature_dict
from tests.test_micro_data_updater import _make_synthetic_cache, _train_tiny_models


def _build_micro_recommend_fixture(tmp_path: Path) -> tuple[Path, Path, str]:
    """Create isolated synthetic panels & tiny LightGBM models under tmp_path."""
    dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-11-16", periods=10)]
    _, cache_dir = _make_synthetic_cache(tmp_path, dates=dates)
    panels = load_panels(cache_dir=cache_dir)
    feat_names = sorted(build_feature_dict(panels).keys())
    models_dir = tmp_path / "models_prod"
    _train_tiny_models(models_dir, feat_names)
    return cache_dir, models_dir, dates[-1]


def _expected_pick_names(date_str: str) -> list[str]:
    return [
        f"picks_{date_str}.csv",
        f"picks_{date_str}.meta.json",
        f"picks_{date_str}.md",
    ]


def _setup_export_backtests_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    out_dir: Path,
    main_out_dir: Path,
) -> None:
    """Configure export_backtests module globals with tiny isolated synthetic data."""
    dates = (
        [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2020-01-02", periods=6)]
        + [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2023-01-03", periods=6)]
        + [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2025-12-22", periods=6)]
        + [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-11-19", periods=6)]
    )
    codes = ["SH600000", "SZ000001", "SZ300001", "SH688001"]
    _, cache_dir = _make_synthetic_cache(tmp_path / "export_cache", dates=dates, codes=codes)
    panels = load_panels(cache_dir=cache_dir)

    model_dir = tmp_path / "rolling_models"
    model_dir.mkdir(parents=True, exist_ok=True)
    pred = pd.DataFrame(
        np.linspace(0.1, 0.4, len(panels.cal) * len(codes), dtype="float32").reshape(len(panels.cal), len(codes)),
        index=panels.cal,
        columns=codes,
    )
    pred.to_parquet(model_dir / "pred_lgb_5d.parquet")
    pred.to_parquet(model_dir / "pred_lgb_10d.parquet")

    cal_4y = panels.cal[panels.cal >= pd.Timestamp("2023-01-03")]
    csi_4y = pd.Series(np.linspace(1.0, 1.2, len(cal_4y)), index=cal_4y, name="CSI300")
    star_4y = pd.Series(np.linspace(1.0, 1.3, len(cal_4y)), index=cal_4y, name="STAR")

    csi_summary_path = tmp_path / "csi300_backtest_summary.json"
    csi_summary_path.write_text(
        json.dumps(
            {
                "windows": {
                    "2020-2026": {
                        "series": {
                            "dates": [d.strftime("%Y-%m-%d") for d in panels.cal],
                            "strategies": {
                                "rank50_top20": {
                                    "nav": np.linspace(1.0, 1.5, len(panels.cal)).tolist(),
                                }
                            },
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(export_backtests, "OUT_DIR", out_dir)
    monkeypatch.setattr(export_backtests, "MAIN_OUT_DIR", main_out_dir)
    monkeypatch.setattr(export_backtests, "MODEL_DIR", model_dir)
    monkeypatch.setattr(export_backtests, "CSI300_SUMMARY", csi_summary_path)
    monkeypatch.setattr(export_backtests, "load_panels", lambda: panels)
    monkeypatch.setattr(export_backtests, "load_stock_names", lambda: {c: c for c in codes})
    monkeypatch.setattr(export_backtests, "load_other_strategies_2023_2026", lambda: (csi_4y, star_4y))
    monkeypatch.setattr(sys, "argv", ["export_backtests.py", "--mirror-main"])


EXPECTED_EXPORT_FILES = [
    "trades_micro_ml25_k50_slowrot.json",
    "trades_micro_ml25_k30_slowrot.json",
    "trades_micro_lowturn20_k50_slowrot.json",
    "trades_micro_ml25_k50_full.json",
    "trades_micro_safe_k20_mc.json",
    "backtest_summary.json",
    "rotation_summary.json",
]


# --- micro_recommend.py mirror tests ---


def test_micro_recommend_mirror_same_dir(tmp_path: Path) -> None:
    cache_dir, models_dir, date_str = _build_micro_recommend_fixture(tmp_path)
    out_dir = tmp_path / "outputs" / "micro_picks"

    csv_path = micro_recommend.generate_micro_picks(
        out_dir=out_dir,
        target_date=date_str,
        skip_fetch=True,
        mirror_main=True,
        cache_dir=cache_dir,
        models_dir=models_dir,
        main_out_dir=out_dir,
    )

    assert csv_path == out_dir / f"picks_{date_str}.csv"
    for fname in _expected_pick_names(date_str):
        fpath = out_dir / fname
        assert fpath.is_file()
        assert fpath.stat().st_size > 0
    meta = json.loads((out_dir / f"picks_{date_str}.meta.json").read_text(encoding="utf-8"))
    assert meta["date"] == date_str


def test_micro_recommend_mirror_symlink_same_dir(tmp_path: Path) -> None:
    cache_dir, models_dir, date_str = _build_micro_recommend_fixture(tmp_path)
    real_out = tmp_path / "real_outputs" / "micro_picks"
    real_out.mkdir(parents=True, exist_ok=True)
    link_out = tmp_path / "symlink_micro_picks"
    link_out.symlink_to(real_out, target_is_directory=True)

    csv_path = micro_recommend.generate_micro_picks(
        out_dir=real_out,
        target_date=date_str,
        skip_fetch=True,
        mirror_main=True,
        cache_dir=cache_dir,
        models_dir=models_dir,
        main_out_dir=link_out,
    )

    assert csv_path.is_file()
    for fname in _expected_pick_names(date_str):
        assert (real_out / fname).is_file()
        assert (link_out / fname).resolve() == (real_out / fname).resolve()


def test_micro_recommend_mirror_relative_same_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_dir, models_dir, date_str = _build_micro_recommend_fixture(tmp_path)
    monkeypatch.chdir(tmp_path)
    rel_out = Path("outputs/micro_picks")
    abs_out = tmp_path / "outputs" / "micro_picks"

    csv_path = micro_recommend.generate_micro_picks(
        out_dir=rel_out,
        target_date=date_str,
        skip_fetch=True,
        mirror_main=True,
        cache_dir=cache_dir,
        models_dir=models_dir,
        main_out_dir=abs_out,
    )

    assert csv_path.resolve() == (abs_out / f"picks_{date_str}.csv").resolve()
    for fname in _expected_pick_names(date_str):
        assert (abs_out / fname).is_file()


def test_micro_recommend_mirror_distinct_dir_creates_and_copies(tmp_path: Path) -> None:
    cache_dir, models_dir, date_str = _build_micro_recommend_fixture(tmp_path)
    out_dir = tmp_path / "worktree" / "outputs" / "micro_picks"
    mirror_parent = tmp_path / "main_repo" / "outputs"
    mirror_parent.mkdir(parents=True, exist_ok=True)
    main_out_dir = mirror_parent / "micro_picks"  # does not exist yet, parent exists

    micro_recommend.generate_micro_picks(
        out_dir=out_dir,
        target_date=date_str,
        skip_fetch=True,
        mirror_main=True,
        cache_dir=cache_dir,
        models_dir=models_dir,
        main_out_dir=main_out_dir,
    )

    assert main_out_dir.is_dir()
    for fname in _expected_pick_names(date_str):
        src = out_dir / fname
        dst = main_out_dir / fname
        assert dst.is_file()
        assert dst.read_bytes() == src.read_bytes()


def test_micro_recommend_mirror_distinct_existing_dir(tmp_path: Path) -> None:
    cache_dir, models_dir, date_str = _build_micro_recommend_fixture(tmp_path)
    out_dir = tmp_path / "worktree" / "outputs" / "micro_picks"
    main_out_dir = tmp_path / "main_repo" / "outputs" / "micro_picks"
    main_out_dir.mkdir(parents=True, exist_ok=True)

    micro_recommend.generate_micro_picks(
        out_dir=out_dir,
        target_date=date_str,
        skip_fetch=True,
        mirror_main=True,
        cache_dir=cache_dir,
        models_dir=models_dir,
        main_out_dir=main_out_dir,
    )

    for fname in _expected_pick_names(date_str):
        assert (main_out_dir / fname).read_bytes() == (out_dir / fname).read_bytes()


def test_micro_recommend_mirror_nonexistent_parent_skips_cleanly(tmp_path: Path) -> None:
    cache_dir, models_dir, date_str = _build_micro_recommend_fixture(tmp_path)
    out_dir = tmp_path / "worktree" / "outputs" / "micro_picks"
    main_out_dir = tmp_path / "missing_repo" / "outputs" / "micro_picks"

    micro_recommend.generate_micro_picks(
        out_dir=out_dir,
        target_date=date_str,
        skip_fetch=True,
        mirror_main=True,
        cache_dir=cache_dir,
        models_dir=models_dir,
        main_out_dir=main_out_dir,
    )

    assert not main_out_dir.exists()
    assert not main_out_dir.parent.exists()
    for fname in _expected_pick_names(date_str):
        assert (out_dir / fname).is_file()


# --- export_backtests.py mirror tests ---


def test_export_backtests_mirror_same_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = tmp_path / "outputs" / "micro_picks"
    _setup_export_backtests_env(tmp_path, monkeypatch, out_dir=out_dir, main_out_dir=out_dir)

    export_backtests.main()

    for fname in EXPECTED_EXPORT_FILES:
        fpath = out_dir / fname
        assert fpath.is_file()
        json.loads(fpath.read_text(encoding="utf-8"))


def test_export_backtests_mirror_symlink_same_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_out = tmp_path / "real_outputs" / "micro_picks"
    real_out.mkdir(parents=True, exist_ok=True)
    link_out = tmp_path / "symlink_micro_picks"
    link_out.symlink_to(real_out, target_is_directory=True)
    _setup_export_backtests_env(tmp_path, monkeypatch, out_dir=real_out, main_out_dir=link_out)

    export_backtests.main()

    for fname in EXPECTED_EXPORT_FILES:
        assert (real_out / fname).is_file()
        assert (link_out / fname).resolve() == (real_out / fname).resolve()


def test_export_backtests_mirror_relative_same_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    rel_out = Path("outputs/micro_picks")
    abs_out = tmp_path / "outputs" / "micro_picks"
    _setup_export_backtests_env(tmp_path, monkeypatch, out_dir=rel_out, main_out_dir=abs_out)

    export_backtests.main()

    for fname in EXPECTED_EXPORT_FILES:
        assert (abs_out / fname).is_file()


def test_export_backtests_mirror_distinct_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = tmp_path / "worktree" / "outputs" / "micro_picks"
    mirror_parent = tmp_path / "main_repo" / "outputs"
    mirror_parent.mkdir(parents=True, exist_ok=True)
    main_out_dir = mirror_parent / "micro_picks"
    _setup_export_backtests_env(tmp_path, monkeypatch, out_dir=out_dir, main_out_dir=main_out_dir)

    export_backtests.main()

    assert main_out_dir.is_dir()
    for fname in EXPECTED_EXPORT_FILES:
        assert (main_out_dir / fname).is_file()
        assert (main_out_dir / fname).read_bytes() == (out_dir / fname).read_bytes()


def test_export_backtests_mirror_distinct_existing_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = tmp_path / "worktree" / "outputs" / "micro_picks"
    main_out_dir = tmp_path / "main_repo" / "outputs" / "micro_picks"
    main_out_dir.mkdir(parents=True, exist_ok=True)
    _setup_export_backtests_env(tmp_path, monkeypatch, out_dir=out_dir, main_out_dir=main_out_dir)

    export_backtests.main()

    for fname in EXPECTED_EXPORT_FILES:
        assert (main_out_dir / fname).read_bytes() == (out_dir / fname).read_bytes()


def test_export_backtests_mirror_nonexistent_parent_skips_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = tmp_path / "worktree" / "outputs" / "micro_picks"
    main_out_dir = tmp_path / "missing_repo" / "outputs" / "micro_picks"
    _setup_export_backtests_env(tmp_path, monkeypatch, out_dir=out_dir, main_out_dir=main_out_dir)

    export_backtests.main()

    assert not main_out_dir.exists()
    assert not main_out_dir.parent.exists()
    for fname in EXPECTED_EXPORT_FILES:
        assert (out_dir / fname).is_file()


def test_mirror_output_files_skips_reverse_symlink_and_hardlink(tmp_path: Path) -> None:
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    link_dir = tmp_path / "link_dir"
    link_dir.symlink_to(real_dir, target_is_directory=True)

    f1 = link_dir / "picks.csv"
    f1.write_text("code\nSH600000\n", encoding="utf-8")
    assert micro_recommend.mirror_output_files([f1], real_dir) == []

    other_dir = tmp_path / "other_dir"
    other_dir.mkdir()
    os.link(real_dir / "picks.csv", other_dir / "picks.csv")
    assert micro_recommend.mirror_output_files([real_dir / "picks.csv"], other_dir) == []
    assert (other_dir / "picks.csv").read_text(encoding="utf-8") == "code\nSH600000\n"


def test_mirror_output_files_atomically_replaces_dangling_symlink(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    dst_dir = tmp_path / "dst"
    src_dir.mkdir()
    dst_dir.mkdir()

    src_file = src_dir / "picks.csv"
    src_file.write_text("code\nSZ000001\n", encoding="utf-8")
    dangling = dst_dir / "picks.csv"
    dangling.symlink_to(tmp_path / "nonexistent_parent" / "target.csv")

    copied = micro_recommend.mirror_output_files([src_file], dst_dir)
    assert copied == [dangling]
    assert not dangling.is_symlink()
    assert dangling.read_text(encoding="utf-8") == "code\nSZ000001\n"


def test_micro_recommend_use_data_hub_forwards_patch_flag_and_extends_v1_preds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1-2 regression: --use-data-hub forwards allow_snapshot_patch and calls extend_rolling_oos_preds."""
    cache_dir, models_dir, date_str = _build_micro_recommend_fixture(tmp_path)
    out_dir = tmp_path / "out"
    rolling_dir = tmp_path / "rolling"
    rolling_dir.mkdir(parents=True, exist_ok=True)
    v2_cache_dir = tmp_path / "v2_cache"
    v2_models_dir = tmp_path / "v2_models"

    captured_hub: dict[str, object] = {}
    captured_ext: dict[str, object] = {}

    def _fake_update_micro_panels(**kwargs: object) -> dict[str, object]:
        captured_hub.update(kwargs)
        return {"final_end_date": date_str, "appended_dates": [date_str]}

    def _fake_extend_rolling_oos_preds(cdir: Path, **kwargs: object) -> list[str]:
        captured_ext["cdir"] = cdir
        captured_ext.update(kwargs)
        return [date_str]

    import cn_data_hub.pipelines.micro_panels as mp_mod

    monkeypatch.setattr(mp_mod, "update_micro_panels", _fake_update_micro_panels)
    monkeypatch.setattr(micro_recommend, "extend_rolling_oos_preds", _fake_extend_rolling_oos_preds)

    csv_path = micro_recommend.generate_micro_picks(
        out_dir=out_dir,
        target_date=date_str,
        cache_dir=cache_dir,
        models_dir=models_dir,
        rolling_dir=rolling_dir,
        v2_cache_dir=v2_cache_dir,
        v2_models_dir=v2_models_dir,
        skip_fetch=False,
        no_tencent_patch=True,
        use_data_hub=True,
        skip_v2=True,
    )

    assert csv_path.is_file()
    assert captured_hub["allow_snapshot_patch"] is False
    assert captured_ext["cdir"] == cache_dir
    assert captured_ext["models_dir"] == models_dir
    assert captured_ext["rolling_dir"] == rolling_dir
    assert captured_ext["recompute_dates"] == {date_str}

