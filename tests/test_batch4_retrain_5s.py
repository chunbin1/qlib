"""Batch 4 Regression Tests: US Apex 5-seed H40/H10 Retrain & STAR C3 20d Retrain."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))


def _make_synthetic_apex_panel(tmp_path: Path, *, n_days: int = 330, n_syms: int = 55) -> tuple[Path, Path]:
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2025-01-02", periods=n_days)
    syms = [f"SYM{i:03d}" for i in range(n_syms)]

    from us_apex.retrain_us_apex_live import DEFAULT_MKT_COLS, FEATS_16

    rows = []
    for d_i, dt in enumerate(dates):
        for s_i, sym in enumerate(syms):
            rec = {
                "date": dt,
                "symbol": sym,
                "fwd_open_40": float(rng.normal(0.0, 0.08)) if d_i < n_days - 40 else np.nan,
                "fwd_open_10": float(rng.normal(0.0, 0.04)) if d_i < n_days - 10 else np.nan,
                "fwd_open_1": float(rng.normal(0.0, 0.015)),
                "vol_20d": float(rng.uniform(0.15, 0.45)),
            }
            for f in FEATS_16:
                rec[f] = float(rng.normal(0.0, 1.0))
            rows.append(rec)

    panel_df = pd.DataFrame(rows)
    panel_p = tmp_path / "us_apex_panel.parquet"
    panel_df.to_parquet(panel_p, index=False)

    mkt_df = pd.DataFrame(
        rng.normal(0.0, 1.0, size=(n_days, len(DEFAULT_MKT_COLS))),
        index=dates,
        columns=DEFAULT_MKT_COLS,
    )
    mkt_p = tmp_path / "market_state.parquet"
    mkt_df.to_parquet(mkt_p)
    return panel_p, mkt_p


def test_us_apex_retrain_exports_5seed_h40_h10_and_centurion_infers_cleanly(tmp_path: Path) -> None:
    """Synthetic smoke test: train_us_apex_live_fold_local exports master_h40_5s.pt & master_h10_5s.pt
    that integrate seamlessly with us_centurion._post_close_helpers.attach_authentic_h40_h10_5s."""
    from us_apex.retrain_us_apex_live import MASTER_SPEC_12, train_us_apex_live_fold_local
    from us_centurion._post_close_helpers import attach_authentic_h40_h10_5s

    cache_dir = tmp_path / "us_apex_cache"
    cache_dir.mkdir()
    models_dir = tmp_path / "us_apex_models"
    panel_p, mkt_p = _make_synthetic_apex_panel(cache_dir, n_days=330, n_syms=55)

    live_meta = train_us_apex_live_fold_local(
        panel_p,
        mkt_p,
        models_dir,
        backend_label="unit-test",
        embargo_td=42,
        embargo_td_h10=12,
        n_jobs=1,
        epochs=2,
        seeds_5s=(42, 1042),
    )

    for fn in (
        "lgb_mono.txt",
        "cat_mono.cbm",
        "lgb_nofb.txt",
        "lgb_no5m.txt",
        "master_gate.pt",
        "master_h40_5s.pt",
        "master_h10_5s.pt",
        "trees_meta.json",
        "us_apex_live_meta.json",
    ):
        assert (models_dir / fn).is_file(), f"Missing expected artifact {fn}"

    assert "master_h40_5s.pt" in live_meta["artifacts"]
    assert "master_h10_5s.pt" in live_meta["artifacts"]
    assert live_meta["embargo_td"] == 42
    assert live_meta["embargo_td_h10"] == 12
    assert pd.Timestamp(live_meta["train_end_h10"]) > pd.Timestamp(live_meta["train_end"])

    ckpt_h40 = torch.load(models_dir / "master_h40_5s.pt", map_location="cpu", weights_only=False)
    ckpt_h10 = torch.load(models_dir / "master_h10_5s.pt", map_location="cpu", weights_only=False)
    for ckpt, expected_h, expected_emb in ((ckpt_h40, 40, 42), (ckpt_h10, 10, 12)):
        assert len(ckpt["state_dicts"]) == 2
        assert ckpt["seeds"] == [42, 1042]
        assert ckpt["mono_spec"] == MASTER_SPEC_12
        assert ckpt["horizon_td"] == expected_h
        assert ckpt["embargo_td"] == expected_emb
        assert "train_end_date" in ckpt and "trained_at" in ckpt

    # Round-trip inference via Centurion fail-closed helper on the latest panel date
    panel_full = pd.read_parquet(panel_p)
    last_dt = pd.to_datetime(panel_full["date"]).max()
    dp_latest = panel_full[pd.to_datetime(panel_full["date"]) == last_dt][["date", "symbol"]].copy()
    dp_latest["date_dt"] = pd.to_datetime(dp_latest["date"]).dt.normalize()

    attached = attach_authentic_h40_h10_5s(
        dp_latest,
        panel_full=panel_full,
        apex_cache=cache_dir,
        models_dir=tmp_path / "empty_centurion_models",
        mg_df=None,
    )
    assert "pred_master_h40_5s" in attached.columns
    assert "pred_master_h10_5s" in attached.columns
    assert np.isfinite(attached["pred_master_h40_5s"].to_numpy(dtype=np.float64)).all()
    assert np.isfinite(attached["pred_master_h10_5s"].to_numpy(dtype=np.float64)).all()
    assert float(attached["pred_master_h40_5s"].std()) > 0.0
    assert float(attached["pred_master_h10_5s"].std()) > 0.0
    assert not np.allclose(attached["pred_master_h40_5s"], attached["pred_master_h10_5s"])

    # Saved meta json matches returned dict
    saved_meta = json.loads((models_dir / "us_apex_live_meta.json").read_text(encoding="utf-8"))
    assert saved_meta["train_end_h10"] == live_meta["train_end_h10"]


def test_star_retrain_no_sys_path_insert0_and_ships_20d_booster() -> None:
    """star_picker/retrain.py uses sys.path.append (no insert(0)) and exports lgb_dual20_plus_20d."""
    src = (REPO_ROOT / "star_picker/retrain.py").read_text(encoding="utf-8")
    assert "sys.path.insert(0" not in src
    assert "lgb_dual20_plus_20d.txt" in src
    assert "lgb_dual20_plus_20d_features.json" in src
    assert "Y_20D_RANK" in src
