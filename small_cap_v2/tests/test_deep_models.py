"""Comprehensive pytest suite for SmallCap V2 Deep Sequence Trainer & Colab Runner.

Covers:
  (a) Forward & backward pass of SmallCapMasterNet & SmallCapGRUNet at N=2000 (and dynamic N=2950)
      stocks: shapes, finite non-zero gradients, padded-stock invariance, O(N*M) speed.
  (b) Strict causality of 20-day CompactDailySequencePanel ([t-19..t] exact window, future corruption
      invariance) + strict train-only fold feature/regime normalization invariance.
  (c) 14-fold purge gap assertions (>= 15 trading days AND >= 22 calendar days) + negative guard +
      date-for-date parity with train_gbdt.py.
  (d) TopTail_ListNet & composite_top_tail_loss gradients, NaN-safety, and top-5% monotonicity behavior.
  (e) Synthetic end-to-end 1-fold 1-epoch CPU smoke test verifying pred_deep_oof.parquet schema,
      deep_metrics.json, NON_FEATURE exclusion, and per-fold resumable checkpoint loading.
  (f) Standalone import check (zero qlib imports) & run_on_colab.py env-var security / mode plans.
"""
from __future__ import annotations

import ast
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

PKG_DIR = Path(__file__).resolve().parents[1]
if str(PKG_DIR) not in sys.path:
    sys.path.insert(0, str(PKG_DIR))

import run_on_colab  # noqa: E402
import train_deep_colab as tdc  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_synthetic_smallcap_data(
    tmp_dir: Path,
    start_date: str = "2019-01-02",
    end_date: str = "2020-06-30",
    n_stocks_total: int = 80,
    n_active_range: tuple[int, int] = (50, 65),
    n_features: int = 16,
    n_regime: int = 24,
    seed: int = 123,
) -> tuple[Path, list[str], list[str]]:
    """Build compact synthetic small_cap_v2_{dataset,regime,meta} for fast CPU smoke tests."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start_date, end_date)
    all_codes = [f"SZ{300000 + i:06d}" for i in range(n_stocks_total)]
    feat_cols = [f"feat_{i:02d}" for i in range(n_features)]
    w_true = rng.normal(0.0, 0.3, size=(n_features,)).astype(np.float32)

    rows_date, rows_code = [], []
    x_chunks = []
    y1o_l, y3o_l, y5o_l, y3sz_l = [], [], [], []
    bot400_l, bot800_l, bot1500_l, tr2k_l = [], [], [], []
    circ_mv_l, raw_close_l, is_st_l, limup_l = [], [], [], []

    lo_n, hi_n = n_active_range
    for ti, dt in enumerate(dates):
        n_act = int(lo_n + (ti % max(1, hi_n - lo_n + 1)))
        shift = (ti // 25) % max(1, n_stocks_total - n_act + 1)
        codes = all_codes[shift : shift + n_act]
        x = rng.normal(0.0, 1.0, size=(n_act, n_features)).astype(np.float32)
        if ti % 11 == 0:
            x[:3, -2:] = np.nan

        sig = np.nan_to_num(x, nan=0.0) @ w_true
        y1o = (0.01 * sig + rng.normal(0.0, 0.02, size=n_act)).astype(np.float32)
        y3o = (0.02 * sig + rng.normal(0.0, 0.03, size=n_act)).astype(np.float32)
        y5o = (0.025 * sig + rng.normal(0.0, 0.04, size=n_act)).astype(np.float32)
        y3sz = y3o - float(y3o.mean())

        rows_date.extend([dt] * n_act)
        rows_code.extend(codes)
        x_chunks.append(x)
        y1o_l.append(y1o)
        y3o_l.append(y3o)
        y5o_l.append(y5o)
        y3sz_l.append(y3sz.astype(np.float32))

        ranks = np.arange(1, n_act + 1)
        bot400_l.append(ranks <= max(10, n_act // 3))
        bot800_l.append(ranks <= max(20, (2 * n_act) // 3))
        bot1500_l.append(np.ones(n_act, dtype=bool))
        tr2k_l.append(np.ones(n_act, dtype=bool))
        circ_mv_l.append(rng.uniform(1e9, 1e10, size=n_act).astype(np.float32))
        raw_close_l.append(rng.uniform(5.0, 50.0, size=n_act).astype(np.float32))
        is_st_l.append(np.zeros(n_act, dtype=bool))
        limup_l.append(np.zeros(n_act, dtype=bool))

    df = pd.DataFrame(np.vstack(x_chunks), columns=feat_cols)
    df.insert(0, "code", rows_code)
    df.insert(0, "date", rows_date)
    # Metadata & masks that MUST be excluded from features
    df["board"] = np.int8(1)
    df["industry_id"] = np.int16(5)
    df["circ_mv"] = np.concatenate(circ_mv_l)
    df["raw_close"] = np.concatenate(raw_close_l)
    df["is_st"] = np.concatenate(is_st_l)
    df["is_limit_up_t1_open"] = np.concatenate(limup_l)
    df["in_bot400"] = np.concatenate(bot400_l)
    df["in_bot800"] = np.concatenate(bot800_l)
    df["in_bot1500"] = np.concatenate(bot1500_l)
    df["in_train2000"] = np.concatenate(tr2k_l)
    # Targets
    df["y_1d_open"] = np.concatenate(y1o_l)
    df["y_3d_open"] = np.concatenate(y3o_l)
    df["y_5d_open"] = np.concatenate(y5o_l)
    df["y_3d_open_szneut"] = np.concatenate(y3sz_l)
    df["y_3d_open_soft"] = 0.5 * df["y_3d_open"] + 0.5 * df["y_3d_open_szneut"]

    df = df.sort_values(["date", "code"]).reset_index(drop=True)
    df.to_parquet(tmp_dir / "small_cap_v2_dataset.parquet", index=False)

    reg_cols = [f"reg_{i:02d}" for i in range(n_regime)]
    reg = pd.DataFrame(rng.normal(0.0, 1.0, size=(len(dates), n_regime)).astype(np.float32), columns=reg_cols)
    reg.index = dates
    reg.index.name = "date"
    reg.to_parquet(tmp_dir / "small_cap_v2_regime.parquet")

    meta = {
        "feature_groups": {
            "price_vol": feat_cols[:6],
            "microstructure": feat_cols[6:10],
            "liquidity_size": feat_cols[10:13],
            "pit_fundamental": feat_cols[13:],
        },
        "regime_cols": reg_cols,
    }
    (tmp_dir / "small_cap_v2_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return tmp_dir, feat_cols, reg_cols


# ---------------------------------------------------------------------------
# (a) Forward & Backward Pass at N=2000 Stocks (and Dynamic N=2950)
# ---------------------------------------------------------------------------

def test_smallcap_masternet_n2000_forward_backward_and_speed() -> None:
    torch.manual_seed(42)
    B, N, T, F_in, D_mkt = 1, 2000, 20, 106, 24
    net = tdc.SmallCapMasterNet(
        d_feat=F_in,
        d_mkt=D_mkt,
        d_model=64,
        nhead=4,
        num_inducing=32,
        num_cross_layers=2,
        dropout=0.1,
    )
    assert net.num_inducing == 32
    assert len(net.cross_blocks) == 2
    for blk in net.cross_blocks:
        assert blk.inducing_points.shape == (1, 32, 64)

    x = torch.randn(B, N, T, F_in)
    mkt = torch.randn(B, D_mkt)
    valid = torch.ones(B, N, dtype=torch.bool)
    valid[0, 1950:] = False  # 50 padded slots
    y = torch.randn(B, N)

    t0 = time.perf_counter()
    p1o, p3o, p5o, p3n = net(x, mkt, valid)
    loss = (
        0.25 * tdc.composite_top_tail_loss(p1o, y, valid)
        + 0.35 * tdc.composite_top_tail_loss(p3o, y, valid)
        + 0.20 * tdc.composite_top_tail_loss(p5o, y, valid)
        + 0.20 * tdc.composite_top_tail_loss(p3n, y, valid)
    )
    loss.backward()
    elapsed = time.perf_counter() - t0

    for out in (p1o, p3o, p5o, p3n):
        assert out.shape == (B, N)
        assert torch.isfinite(out).all()
    assert torch.isfinite(loss)

    n_grad_params = 0
    for name, param in net.named_parameters():
        assert param.grad is not None, f"Missing gradient on {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient on {name}"
        if param.grad.abs().max().item() > 0:
            n_grad_params += 1
    assert n_grad_params == sum(1 for _ in net.parameters())
    # O(N*M) inducing-point attention at N=2000 must stay fast even on single-threaded CPU
    assert elapsed < 15.0, f"SmallCapMasterNet N=2000 forward+backward too slow: {elapsed:.2f}s"

    # Padded-stock invariance: mutating invalid slots must NOT affect valid stocks' outputs
    net.eval()
    with torch.no_grad():
        o_ref = net(x, mkt, valid)[1][:, :1950]
        x_mut = x.clone()
        x_mut[0, 1950:] = 1e4
        o_mut = net(x_mut, mkt, valid)[1][:, :1950]
    assert torch.allclose(o_ref, o_mut, atol=1e-5, rtol=1e-5), "Padded slots leaked into valid stocks!"


def test_smallcap_grunet_n2000_forward_backward() -> None:
    torch.manual_seed(102)
    B, N, T, F_in = 1, 2000, 20, 106
    net = tdc.SmallCapGRUNet(d_feat=F_in, d_hidden=64, dropout=0.1)

    x = torch.randn(B, N, T, F_in)
    valid = torch.ones(B, N, dtype=torch.bool)
    valid[0, 1960:] = False
    y = torch.randn(B, N)

    t0 = time.perf_counter()
    p1o, p3o, p5o, p3n = net(x, valid)
    loss = (
        0.25 * tdc.composite_top_tail_loss(p1o, y, valid)
        + 0.35 * tdc.composite_top_tail_loss(p3o, y, valid)
        + 0.20 * tdc.composite_top_tail_loss(p5o, y, valid)
        + 0.20 * tdc.composite_top_tail_loss(p3n, y, valid)
    )
    loss.backward()
    elapsed = time.perf_counter() - t0

    for out in (p1o, p3o, p5o, p3n):
        assert out.shape == (B, N)
        assert torch.isfinite(out).all()
    assert torch.isfinite(loss)

    for name, param in net.named_parameters():
        assert param.grad is not None, f"Missing gradient on {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient on {name}"
    assert elapsed < 20.0, f"SmallCapGRUNet N=2000 forward+backward too slow: {elapsed:.2f}s"

    # Padded-stock invariance
    net.eval()
    with torch.no_grad():
        o_ref = net(x, valid)[1][:, :1960]
        x_mut = x.clone()
        x_mut[0, 1960:] = -1e4
        o_mut = net(x_mut, valid)[1][:, :1960]
    assert torch.allclose(o_ref, o_mut, atol=1e-5, rtol=1e-5), "Padded slots leaked into SmallCapGRUNet valid stocks!"


def test_dynamic_n_max_above_2000_no_hardcoded_cap() -> None:
    """Verify both models and sequence panel handle N_max ~ 2950 stocks/day dynamically."""
    torch.manual_seed(7)
    B, N, T, F_in, D_mkt = 1, 2950, 20, 32, 24
    net_m = tdc.SmallCapMasterNet(d_feat=F_in, d_mkt=D_mkt, d_model=32, nhead=4, num_inducing=32, num_cross_layers=1)
    net_g = tdc.SmallCapGRUNet(d_feat=F_in, d_hidden=32)
    net_m.eval()
    net_g.eval()
    x = torch.randn(B, N, T, F_in)
    mkt = torch.randn(B, D_mkt)
    valid = torch.ones(B, N, dtype=torch.bool)
    with torch.no_grad():
        pm = net_m(x, mkt, valid)
        pg = net_g(x, valid)
    assert all(t.shape == (1, 2950) and torch.isfinite(t).all() for t in pm)
    assert all(t.shape == (1, 2950) and torch.isfinite(t).all() for t in pg)


def test_batched_days_with_varying_stock_counts_match_single_day() -> None:
    """Verify batch_days=2 with N_0 != N_1 yields identical predictions to batch_days=1 for each day."""
    torch.manual_seed(17)
    N0, N1, L, F_in, D_mkt = 35, 50, 20, 16, 12
    net_m = tdc.SmallCapMasterNet(d_feat=F_in, d_mkt=D_mkt, d_model=32, nhead=4, num_inducing=8, num_cross_layers=1)
    net_g = tdc.SmallCapGRUNet(d_feat=F_in, d_hidden=32)
    net_m.eval()
    net_g.eval()

    x0 = torch.randn(1, N0, L, F_in)
    x1 = torch.randn(1, N1, L, F_in)
    m0 = torch.randn(1, D_mkt)
    m1 = torch.randn(1, D_mkt)
    v0 = torch.ones(1, N0, dtype=torch.bool)
    v1 = torch.ones(1, N1, dtype=torch.bool)

    x_batch = torch.zeros(2, N1, L, F_in)
    x_batch[0, :N0] = x0[0]
    x_batch[1, :N1] = x1[0]
    m_batch = torch.cat([m0, m1], dim=0)
    v_batch = torch.zeros(2, N1, dtype=torch.bool)
    v_batch[0, :N0] = True
    v_batch[1, :N1] = True

    with torch.no_grad():
        pm_0 = net_m(x0, m0, v0)
        pm_1 = net_m(x1, m1, v1)
        pm_b = net_m(x_batch, m_batch, v_batch)
        pg_0 = net_g(x0, v0)
        pg_1 = net_g(x1, v1)
        pg_b = net_g(x_batch, v_batch)

    for k in range(4):
        assert torch.allclose(pm_b[k][0, :N0], pm_0[k][0], atol=1e-5, rtol=1e-5)
        assert torch.allclose(pm_b[k][1, :N1], pm_1[k][0], atol=1e-5, rtol=1e-5)
        assert torch.allclose(pg_b[k][0, :N0], pg_0[k][0], atol=1e-5, rtol=1e-5)
        assert torch.allclose(pg_b[k][1, :N1], pg_1[k][0], atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# (b) Strict Causality of 20-Day Sequence Builder & Fold-Only Normalization
# ---------------------------------------------------------------------------

def test_sequence_builder_strict_causality_and_exact_window() -> None:
    n_days, n_stocks, n_feat, d_mkt = 40, 15, 4, 6
    # Encode exact (day, stock) coordinates directly into features so we can inspect exact window!
    row_t_list, row_s_list, x_list, y_list = [], [], [], []
    active_per_day: list[np.ndarray] = []

    for d in range(n_days):
        # Stock 0 is absent on day 20 to verify zero-padding for missing historical bar
        stks = np.array([s for s in range(n_stocks) if not (d == 20 and s == 0)], dtype=np.int32)
        active_per_day.append(stks)
        for s in stks:
            row_t_list.append(d)
            row_s_list.append(s)
            x_list.append([float(d), float(s), float(d * 100 + s), 1.0])
            y_list.append(float(d) * 0.01 + float(s) * 0.001)

    row_t = np.asarray(row_t_list, dtype=np.int32)
    row_s = np.asarray(row_s_list, dtype=np.int32)
    x_rows = np.asarray(x_list, dtype=np.float32)
    y_rows = np.asarray(y_list, dtype=np.float32)
    mkt = np.arange(n_days * d_mkt, dtype=np.float32).reshape(n_days, d_mkt)

    panel = tdc.CompactDailySequencePanel(
        x_norm_rows=x_rows,
        row_t=row_t,
        row_s=row_s,
        n_days=n_days,
        n_stocks_total=n_stocks,
        mkt_grid=mkt,
        target_rows={"y_3d_open": y_rows},
        active_stocks_per_day=active_per_day,
        device=torch.device("cpu"),
        step_len=20,
    )

    # Check day t=25: window MUST be exact calendar days [6, 7, ..., 25]
    t_query = 25
    x_b, m_b, y_d, v_b, counts = panel.get_batch([t_query], ("y_3d_open",))
    assert x_b.shape == (1, n_stocks, 20, n_feat)
    assert counts == [n_stocks]
    assert v_b.all()
    assert torch.equal(m_b[0], torch.from_numpy(mkt[t_query]))

    # For stock s=1 (present all days), channel 0 MUST equal [6, 7, ..., 25] strictly!
    expected_days = torch.arange(t_query - 19, t_query + 1, dtype=torch.float32)
    assert torch.equal(x_b[0, 1, :, 0], expected_days)
    assert torch.all(x_b[0, 1, :, 1] == 1.0)
    assert torch.all(x_b[0, 1, :, 0] <= float(t_query))

    # For stock s=0 (missing on day 20 -> offset 14 in [6..25]), step 14 MUST be zero-imputed
    assert torch.equal(x_b[0, 0, 14, :], torch.zeros(n_feat))
    assert x_b[0, 0, 19, 0].item() == float(t_query)

    # Early day t=5: first 14 steps (t-19..t-6 < 0) MUST be zeros, last 6 steps MUST be [0..5]
    x_early, _, _, _, _ = panel.get_batch([5], ())
    assert torch.equal(x_early[0, 1, :14, :], torch.zeros(14, n_feat))
    assert torch.equal(x_early[0, 1, 14:, 0], torch.arange(0, 6, dtype=torch.float32))

    # Future-perturbation invariance: corrupt ALL rows on day > t_query and verify bit-for-bit equality!
    x_corrupt = x_rows.copy()
    x_corrupt[row_t > t_query] = 9.99e6
    mkt_corrupt = mkt.copy()
    mkt_corrupt[t_query + 1 :] = -9.99e6
    y_corrupt = y_rows.copy()
    y_corrupt[row_t > t_query] = np.nan

    panel_corrupt = tdc.CompactDailySequencePanel(
        x_norm_rows=x_corrupt,
        row_t=row_t,
        row_s=row_s,
        n_days=n_days,
        n_stocks_total=n_stocks,
        mkt_grid=mkt_corrupt,
        target_rows={"y_3d_open": y_corrupt},
        active_stocks_per_day=active_per_day,
        device=torch.device("cpu"),
        step_len=20,
    )
    x_b2, m_b2, y_d2, v_b2, _ = panel_corrupt.get_batch([t_query], ("y_3d_open",))
    assert torch.equal(x_b, x_b2), "Future feature rows leaked into day t sequence window!"
    assert torch.equal(m_b, m_b2), "Future regime rows leaked into day t!"
    assert torch.equal(y_d["y_3d_open"], y_d2["y_3d_open"])
    assert torch.equal(v_b, v_b2)


def test_fold_only_normalization_zero_leakage() -> None:
    rng = np.random.default_rng(99)
    x_raw = rng.normal(0.0, 2.0, size=(1200, 15)).astype(np.float32)
    x_raw[rng.random(x_raw.shape) < 0.05] = np.nan
    tr_mask = np.arange(1200) < 700

    out_clean, _ = tdc.fit_transform_fold_features(x_raw, tr_mask)
    x_corrupt = x_raw.copy()
    x_corrupt[~tr_mask] = 1e7
    out_corrupt, _ = tdc.fit_transform_fold_features(x_corrupt, tr_mask)
    assert np.array_equal(out_clean[tr_mask], out_corrupt[tr_mask]), "Feature norm leaked valid/test rows!"
    assert np.isfinite(out_clean).all()

    # Same invariance check for regime normalization
    m_raw = rng.normal(0.0, 1.0, size=(300, 24)).astype(np.float32)
    m_tr = np.arange(300) < 180
    m_clean = tdc.fit_transform_fold_regime(m_raw, m_tr)
    m_corrupt = m_raw.copy()
    m_corrupt[~m_tr] = -1e7
    m_out2 = tdc.fit_transform_fold_regime(m_corrupt, m_tr)
    assert np.array_equal(m_clean[m_tr], m_out2[m_tr]), "Regime norm leaked valid/test days!"


# ---------------------------------------------------------------------------
# (c) Purge Gap Assertions & 14-Fold Split Integrity
# ---------------------------------------------------------------------------

def test_14_fold_purge_gaps_and_negative_assertion() -> None:
    cal = pd.bdate_range("2019-01-02", "2026-12-14")
    folds = tdc.build_purged_folds(cal)
    assert len(folds) == 14
    assert [f.name for f in folds] == [
        "2020H1", "2020H2", "2021H1", "2021H2", "2022H1", "2022H2",
        "2023H1", "2023H2", "2024H1", "2024H2", "2025H1", "2025H2",
        "2026H1", "2026H2",
    ]

    cal_2020_plus = cal[cal >= pd.Timestamp("2020-01-01")]
    covered_test_days: list[pd.Timestamp] = []
    for i, f in enumerate(folds):
        assert f.train_to_valid_strict_td_gap >= 15
        assert f.valid_to_test_strict_td_gap >= 15
        assert f.train_to_valid_cal_days >= 22
        assert f.valid_to_test_cal_days >= 22
        assert f.train_days >= 120
        assert f.valid_days >= 35
        assert f.test_days > 0
        tdc.validate_fold_purge_gaps(f, cal)
        if i > 0:
            assert pd.Timestamp(folds[i - 1].test_end) < pd.Timestamp(f.test_start)
        d_te = cal[(cal >= pd.Timestamp(f.test_start)) & (cal <= pd.Timestamp(f.test_end))]
        covered_test_days.extend(d_te.tolist())

    assert pd.DatetimeIndex(covered_test_days).equals(cal_2020_plus), "Test folds must cover 2020..2026 contiguously!"

    # Negative check: bad fold violating < 15 trading-day purge gap MUST raise AssertionError
    f0 = folds[0]
    bad_va_start = str(cal[cal.get_loc(pd.Timestamp(f0.train_end)) + 10].date())
    bad_fold = tdc.FoldSpec(
        **{
            **tdc.asdict(f0),
            "valid_start": bad_va_start,
        }
    )
    with pytest.raises(AssertionError):
        tdc.validate_fold_purge_gaps(bad_fold, cal)

    # Exact date-for-date parity with train_gbdt.py if present
    gbdt_path = PKG_DIR / "train_gbdt.py"
    if gbdt_path.is_file():
        import train_gbdt

        gbdt_folds = train_gbdt.build_strict_14_folds(cal)
        assert len(gbdt_folds) == len(folds)
        for df_f, gb_f in zip(folds, gbdt_folds):
            assert df_f.name == gb_f.name
            assert df_f.train_start == gb_f.train_start
            assert df_f.train_end == gb_f.train_end
            assert df_f.valid_start == gb_f.valid_start
            assert df_f.valid_end == gb_f.valid_end
            assert df_f.test_start == gb_f.test_start
            assert df_f.test_end == gb_f.test_end


# ---------------------------------------------------------------------------
# (d) TopTail_ListNet & Composite Loss Gradients + Monotonicity
# ---------------------------------------------------------------------------

def test_toptail_listnet_and_composite_loss_gradients() -> None:
    torch.manual_seed(42)
    B, N = 2, 2000
    y = torch.randn(B, N)
    # Inject NaNs in targets and masked stocks to verify NaN-safe backward pass
    y[0, -30:] = float("nan")
    valid = torch.ones(B, N, dtype=torch.bool)
    valid[1, -50:] = False

    # 1. Finite, non-zero gradients at N=2000
    s = torch.randn(B, N, requires_grad=True)
    loss = tdc.composite_top_tail_loss(s, y, valid)
    loss.backward()
    assert torch.isfinite(loss)
    assert s.grad is not None and torch.isfinite(s.grad).all()
    assert s.grad[0, :-30].abs().mean().item() > 0.0
    # Invalid / NaN targets must receive exact zero gradient
    assert torch.equal(s.grad[0, -30:], torch.zeros(30))
    assert torch.equal(s.grad[1, -50:], torch.zeros(50))

    # 2. Top-5% tail monotonicity sensitivity:
    #    Perfect ranking < D8-peak/D10-drop (top-5% swapped with D8) < reversed ranking
    y_clean = torch.linspace(-2.0, 2.0, N).unsqueeze(0)  # sorted ascending: last 100 are top-5%
    m_all = torch.ones(1, N, dtype=torch.bool)
    s_perfect = y_clean.clone()
    s_d10_drop = y_clean.clone()
    # Swap top-5% winners (indices 1900..1999) with bottom-5% losers (indices 0..99)
    s_d10_drop[0, 1900:] = y_clean[0, :100]
    s_d10_drop[0, :100] = y_clean[0, 1900:]
    s_reversed = -y_clean.clone()

    l_perf = tdc.composite_top_tail_loss(s_perfect, y_clean, m_all).item()
    l_drop = tdc.composite_top_tail_loss(s_d10_drop, y_clean, m_all).item()
    l_rev = tdc.composite_top_tail_loss(s_reversed, y_clean, m_all).item()
    assert l_perf < l_drop < l_rev, f"Expected l_perf ({l_perf}) < l_drop ({l_drop}) < l_rev ({l_rev})"

    # 3. Direct top_tail_listnet_loss directional gradient check:
    #    For a flat-ish score, true top-5% winners (indices 1900..1999) get negative gradient (pushed UP),
    #    while bottom-5% losers (indices 0..99) get positive gradient (pushed DOWN).
    s_flat = torch.zeros(1, N, requires_grad=True)
    y_pct = tdc._exact_cs_rank_pct(y_clean, m_all)
    y_z = (y_clean - y_clean.mean()) / (y_clean.std() + 1e-6)
    l_tt = tdc.top_tail_listnet_loss(s_flat, y_z, y_pct, m_all)
    l_tt.backward()
    assert s_flat.grad is not None and torch.isfinite(s_flat.grad).all()
    assert s_flat.grad[0, 1900:].mean().item() < 0.0, "Top-5% winners should receive negative grad (push UP)!"
    assert s_flat.grad[0, :100].mean().item() > 0.0, "Bottom-5% losers should receive positive grad (push DOWN)!"


# ---------------------------------------------------------------------------
# (e) Synthetic End-to-End 1-Fold 1-Epoch CPU Smoke Test + Checkpoint Resume
# ---------------------------------------------------------------------------

def test_end_to_end_cpu_smoke_and_checkpoint_resume(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "out"
    ckpt_dir = tmp_path / "ckpt"
    data_dir.mkdir()

    _, expected_feats, expected_regs = _make_synthetic_smallcap_data(data_dir)

    # Verify strict NON_FEATURE exclusion in loader
    df, reg, feats, regs, _ = tdc.load_small_cap_dataset_and_regime(data_dir)
    assert feats == expected_feats
    assert regs == expected_regs
    for forbidden in ("circ_mv", "raw_close", "is_st", "is_limit_up_t1_open", "in_bot400", "in_train2000", "y_3d_open", "board"):
        assert forbidden not in feats

    # Run via CLI entrypoint (--smoke -> 1 fold, 1 seed, 1 epoch on CPU)
    tdc.main(
        [
            "--data-dir", str(data_dir),
            "--out-dir", str(out_dir),
            "--checkpoint-dir", str(ckpt_dir),
            "--models", "master,gru",
            "--seeds", "42,102",
            "--epochs", "5",
            "--batch-days", "4",
            "--grad-accum", "2",
            "--device", "cpu",
            "--smoke",
        ]
    )

    pred_path = out_dir / "pred_deep_oof.parquet"
    metrics_path = out_dir / "deep_metrics.json"
    assert pred_path.is_file()
    assert metrics_path.is_file()

    pred_df = pd.read_parquet(pred_path)
    expected_cols = [
        "date",
        "code",
        "master_open",
        "master_szneut",
        "gru_open",
        "gru_szneut",
        "deep_open_blend",
        "deep_szneut_blend",
    ]
    assert list(pred_df.columns) == expected_cols
    assert len(pred_df) > 0
    assert not pred_df.duplicated(subset=["date", "code"]).any()
    for col in expected_cols[2:]:
        assert np.isfinite(pred_df[col].to_numpy()).all(), f"Non-finite values in {col}"

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert len(metrics["folds"]) == 1
    assert metrics["folds"][0]["name"] == "2020H1"
    assert metrics["config"]["smoke"] is True
    assert metrics["config"]["epochs"] == 1
    assert metrics["config"]["seeds"] == [42]
    assert "total_mb" in metrics["memory_profile"]

    # Verify per-fold per-model checkpoints exist and resume produces bit-for-bit identical predictions
    assert (ckpt_dir / "fold_2020H1_master.parquet").is_file()
    assert (ckpt_dir / "fold_2020H1_gru.parquet").is_file()

    out_dir_resume = tmp_path / "out_resume"
    tdc.main(
        [
            "--data-dir", str(data_dir),
            "--out-dir", str(out_dir_resume),
            "--checkpoint-dir", str(ckpt_dir),
            "--models", "master,gru",
            "--seeds", "42,102",
            "--epochs", "5",
            "--batch-days", "4",
            "--grad-accum", "2",
            "--device", "cpu",
            "--smoke",
        ]
    )
    pred_resumed = pd.read_parquet(out_dir_resume / "pred_deep_oof.parquet")
    pd.testing.assert_frame_equal(pred_df, pred_resumed)

    # Single-model mode (--models master) must succeed cleanly with master_* & deep_*_blend finite
    out_single = tmp_path / "out_master_only"
    tdc.main(
        [
            "--data-dir", str(data_dir),
            "--out-dir", str(out_single),
            "--checkpoint-dir", str(ckpt_dir),
            "--models", "master",
            "--seeds", "42,102",
            "--epochs", "5",
            "--device", "cpu",
            "--smoke",
        ]
    )
    pred_single = pd.read_parquet(out_single / "pred_deep_oof.parquet")
    assert list(pred_single.columns) == expected_cols
    assert np.isfinite(pred_single["master_open"].to_numpy()).all()
    assert np.isfinite(pred_single["deep_open_blend"].to_numpy()).all()
    assert np.isnan(pred_single["gru_open"].to_numpy()).all()


# ---------------------------------------------------------------------------
# (f) Standalone Import Audit & run_on_colab.py Security / CLI Contracts
# ---------------------------------------------------------------------------

def test_train_deep_colab_is_100_percent_standalone_no_qlib() -> None:
    src = (PKG_DIR / "train_deep_colab.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    allowed_third_party = {"numpy", "pandas", "pyarrow", "scipy", "torch"}
    stdlib_names = set(sys.stdlib_module_names)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                assert root != "qlib", "train_deep_colab.py MUST NOT import qlib!"
                assert root in stdlib_names or root in allowed_third_party, f"Disallowed import: {root}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            assert root != "qlib", "train_deep_colab.py MUST NOT import qlib!"
            assert root in stdlib_names or root in allowed_third_party, f"Disallowed import: {root}"


def test_run_on_colab_credentials_and_mode_plans(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # Verify NO hardcoded proxy URLs or tokens in run_on_colab.py
    src = (PKG_DIR / "run_on_colab.py").read_text(encoding="utf-8")
    assert "colab.googleusercontent.com" not in src
    assert "COLAB_URL" in src and "COLAB_TOKEN" in src

    # Missing env vars must exit cleanly with SystemExit
    monkeypatch.delenv("COLAB_URL", raising=False)
    monkeypatch.delenv("COLAB_TOKEN", raising=False)
    with pytest.raises(SystemExit):
        run_on_colab.main(["--mode", "deep", "--data-dir", str(tmp_path)])

    # Check plans across all 3 modes: gbdt, deep, both
    for mode, exp_dl, exp_pkgs in (
        ("gbdt", ["pred_gbdt_oof.parquet", "gbdt_metrics.json"], {"lightgbm", "catboost", "pyarrow"}),
        ("deep", ["pred_deep_oof.parquet", "deep_metrics.json"], {"pyarrow", "scipy"}),
        (
            "both",
            ["pred_gbdt_oof.parquet", "gbdt_metrics.json", "pred_deep_oof.parquet", "deep_metrics.json"],
            {"lightgbm", "catboost", "pyarrow"},
        ),
    ):
        args = run_on_colab.parse_args(
            [
                "--mode", mode,
                "--data-dir", str(tmp_path),
                "--local-out-dir", "/Users/lee/.qlib/small_cap_v2_cache",
                "--epochs", "35",
                "--batch-days", "1",
            ]
        )
        plan = run_on_colab.build_execution_plan(args)
        assert plan["download_files"] == exp_dl
        assert exp_pkgs.issubset(set(plan["required_pkgs"]))
        remote_code = run_on_colab.build_remote_python_code(plan)
        ast.parse(remote_code)  # generated Colab Python snippet must be syntactically valid!
        if mode in ("gbdt", "both"):
            assert "train_gbdt.py" in remote_code
        if mode in ("deep", "both"):
            assert "train_deep_colab.py" in remote_code

    # Verify --mode both --gbdt-use-gpu uses sequential GPU execution to avoid VRAM collision
    args_seq = run_on_colab.parse_args(["--mode", "both", "--gbdt-use-gpu", "--data-dir", str(tmp_path)])
    plan_seq = run_on_colab.build_execution_plan(args_seq)
    assert plan_seq["run_parallel"] is False
    assert "--use-gpu" in plan_seq["gbdt_cmd"]
    code_seq = run_on_colab.build_remote_python_code(plan_seq)
    ast.parse(code_seq)
    assert "STEP 1/2" in code_seq and "STEP 2/2" in code_seq

    # Verify parallel --mode both caps GBDT CPU threads, streams remaining GBDT log, and writes status sentinel
    args_par = run_on_colab.parse_args(["--mode", "both", "--gbdt-n-jobs", "8", "--data-dir", str(tmp_path)])
    plan_par = run_on_colab.build_execution_plan(args_par)
    assert plan_par["run_parallel"] is True
    code_par = run_on_colab.build_remote_python_code(plan_par, status_filename=".status_test.json")
    ast.parse(code_par)
    assert "eff_gbdt_jobs = min(" in code_par
    assert "STREAMING REMAINING GBDT LOG" in code_par
    assert ".status_test.json" in code_par


# ---------------------------------------------------------------------------
# (g) Verifier Audit Regression Tests (Findings 1-5)
# ---------------------------------------------------------------------------

def test_unobserved_and_constant_in_train_features_stay_zero_across_fold() -> None:
    """Finding 1: Features all-NaN or constant in train must remain strictly 0.0 in valid/test."""
    rng = np.random.default_rng(7)
    n_tr, n_te = 200, 100
    x_raw = np.zeros((n_tr + n_te, 4), dtype=np.float32)
    tr_mask = np.arange(n_tr + n_te) < n_tr

    # Col 0: completely unobserved (NaN) in train, large raw values in test (like Fold 1 pit_days_since_notice)
    x_raw[:n_tr, 0] = np.nan
    x_raw[n_tr:, 0] = 3.434
    # Col 1: constant 0.0 in train, active non-zero in test (like Fold 1 pit_pead_active)
    x_raw[:n_tr, 1] = 0.0
    x_raw[n_tr:, 1] = 1.0
    # Col 2: constant 5.0 in train, shifts to 9.0 in test
    x_raw[:n_tr, 2] = 5.0
    x_raw[n_tr:, 2] = 9.0
    # Col 3: normal varying feature in train & test
    x_raw[:, 3] = rng.normal(10.0, 2.0, size=n_tr + n_te).astype(np.float32)

    x_out, stats = tdc.fit_transform_fold_features(x_raw, tr_mask)
    assert stats["n_all_nan_in_train"] == 1
    assert stats["n_const_in_train"] == 2
    assert stats["n_inactive_in_train"] == 3
    assert np.all(x_out[:, 0] == 0.0), "All-NaN-in-train feature leaked non-zero values into test!"
    assert np.all(x_out[:, 1] == 0.0), "Constant-0-in-train feature leaked non-zero values into test!"
    assert np.all(x_out[:, 2] == 0.0), "Constant-in-train feature leaked non-zero values into test!"
    assert float(np.std(x_out[tr_mask, 3])) > 0.5

    # Regime guard: unobserved / constant regime columns in train stay 0.0 across all days
    m_raw = np.zeros((100, 3), dtype=np.float32)
    m_tr = np.arange(100) < 60
    m_raw[:60, 0] = np.nan
    m_raw[60:, 0] = 4.2
    m_raw[:60, 1] = 1.0
    m_raw[60:, 1] = 3.5
    m_raw[:, 2] = rng.normal(0.0, 1.0, size=100).astype(np.float32)
    m_out = tdc.fit_transform_fold_regime(m_raw, m_tr)
    assert np.all(m_out[:, 0] == 0.0)
    assert np.all(m_out[:, 1] == 0.0)
    assert float(np.std(m_out[m_tr, 2])) > 0.5


def test_bf16_non_finite_grad_skipped_without_poisoning_weights_and_nan_loss_safe() -> None:
    """Finding 2: _step_optimizer skips NaN/Inf grads when use_scaler=False; all-NaN loss returns finite 0."""
    torch.manual_seed(0)
    net = torch.nn.Linear(8, 2)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-2)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    w_before = net.weight.detach().clone()
    b_before = net.bias.detach().clone()

    # Inject NaN gradient (simulating bf16 overflow without GradScaler)
    net.weight.grad = torch.full_like(net.weight, float("nan"))
    net.bias.grad = torch.ones_like(net.bias)
    stepped_nan = tdc._step_optimizer(opt, net, scaler, use_scaler=False)
    assert stepped_nan is False
    assert torch.equal(net.weight.detach(), w_before), "NaN gradient poisoned model weights!"
    assert torch.equal(net.bias.detach(), b_before)

    # Inject Inf gradient
    net.weight.grad = torch.full_like(net.weight, float("inf"))
    net.bias.grad = torch.ones_like(net.bias)
    stepped_inf = tdc._step_optimizer(opt, net, scaler, use_scaler=False)
    assert stepped_inf is False
    assert torch.equal(net.weight.detach(), w_before), "Inf gradient poisoned model weights!"

    # Valid finite gradient MUST step and update weights
    net.weight.grad = torch.ones_like(net.weight) * 0.1
    net.bias.grad = torch.ones_like(net.bias) * 0.1
    stepped_ok = tdc._step_optimizer(opt, net, scaler, use_scaler=False)
    assert stepped_ok is True
    assert not torch.equal(net.weight.detach(), w_before)

    # composite_top_tail_loss with all-NaN scores must return finite 0.0 (not IEEE NaN * 0.0 = NaN!)
    s_nan = torch.full((1, 50), float("nan"), requires_grad=True)
    y_ok = torch.randn(1, 50)
    v_ok = torch.ones(1, 50, dtype=torch.bool)
    loss_empty = tdc.composite_top_tail_loss(s_nan, y_ok, v_ok)
    assert torch.isfinite(loss_empty) and loss_empty.item() == 0.0


def test_checkpoint_validation_rejects_corrupt_schema_or_nan_and_releases_df(tmp_path: Path) -> None:
    """Finding 3: Corrupt/mismatched checkpoints are rejected and retrained; release_df_features drops features."""
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "out"
    ckpt_dir = tmp_path / "ckpt"
    data_dir.mkdir()
    _make_synthetic_smallcap_data(data_dir)

    df, reg, feats, regs, _ = tdc.load_small_cap_dataset_and_regime(data_dir)
    pred1, _ = tdc.run_training_pipeline(
        df=df,
        reg=reg,
        feature_cols=feats,
        regime_cols=regs,
        out_dir=out_dir,
        device=torch.device("cpu"),
        models=("master",),
        seeds=(42,),
        epochs=1,
        batch_days=4,
        grad_accum=2,
        checkpoint_dir=ckpt_dir,
        smoke=True,
        release_df_features=True,
    )
    # Verify feature columns were released from df to save host RAM
    for f_col in feats:
        assert f_col not in df.columns

    # Case A: Inject NaN into saved checkpoint parquet -> must reject & retrain cleanly
    pq_path = ckpt_dir / "fold_2020H1_master.parquet"
    c_df = pd.read_parquet(pq_path)
    c_df.loc[0, "master_open"] = np.nan
    c_df.to_parquet(pq_path, index=False)

    df2, reg2, feats2, regs2, _ = tdc.load_small_cap_dataset_and_regime(data_dir)
    pred2, _ = tdc.run_training_pipeline(
        df=df2,
        reg=reg2,
        feature_cols=feats2,
        regime_cols=regs2,
        out_dir=tmp_path / "out2",
        device=torch.device("cpu"),
        models=("master",),
        seeds=(42,),
        epochs=1,
        batch_days=4,
        grad_accum=2,
        checkpoint_dir=ckpt_dir,
        smoke=True,
    )
    assert np.isfinite(pred2["master_open"].to_numpy()).all()
    pd.testing.assert_frame_equal(pred1, pred2)

    # Case B: Mismatched schema_hash in checkpoint metadata -> must reject & retrain cleanly
    js_path = ckpt_dir / "fold_2020H1_master.json"
    meta_c = json.loads(js_path.read_text(encoding="utf-8"))
    meta_c["schema_hash"] = "0000deadbeef0000"
    js_path.write_text(json.dumps(meta_c), encoding="utf-8")

    tdc.run_training_pipeline(
        df=df2,
        reg=reg2,
        feature_cols=feats2,
        regime_cols=regs2,
        out_dir=tmp_path / "out3",
        device=torch.device("cpu"),
        models=("master",),
        seeds=(42,),
        epochs=1,
        batch_days=4,
        grad_accum=2,
        checkpoint_dir=ckpt_dir,
        smoke=True,
    )
    meta_repaired = json.loads(js_path.read_text(encoding="utf-8"))
    assert meta_repaired["schema_hash"] != "0000deadbeef0000"


def test_chunked_upload_retry_prevents_double_append_and_restarts_on_mismatch(tmp_path: Path) -> None:
    """Finding 4: Timeout after server-side chunk append must NOT double-append; bad remote size restarts."""
    import base64

    local_file = tmp_path / "big.bin"
    payload_bytes = bytes(range(256)) * 100  # 25,600 bytes -> 3 chunks of 10,000 bytes
    local_file.write_bytes(payload_bytes)

    class _FakeResp:
        def __init__(self, status_code: int, body: dict | None = None):
            self.status_code = status_code
            self._body = body or {}

        def json(self) -> dict:
            return self._body

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

    class _MockJupyterSession:
        def __init__(self, mode: str):
            self.mode = mode
            self.remote = bytearray()
            self.put_calls = 0
            self.failed_once = False

        def get(self, url: str, timeout: int = 30) -> _FakeResp:
            if len(self.remote) == 0:
                return _FakeResp(404)
            return _FakeResp(200, {"size": len(self.remote)})

        def put(self, url: str, json: dict, timeout: int = 300) -> _FakeResp:
            self.put_calls += 1
            raw = base64.b64decode(json["content"])
            chunk_num = json.get("chunk")
            if chunk_num in (None, 1):
                self.remote = bytearray(raw)
            else:
                self.remote.extend(raw)

            # Simulate timeout AFTER server appended chunk 2
            if self.mode == "timeout_after_append" and chunk_num == 2 and not self.failed_once:
                self.failed_once = True
                raise ConnectionError("Simulated read timeout after server append")

            # Simulate corrupt partial append on chunk 2 -> should trigger clean restart from chunk 1
            if self.mode == "corrupt_partial" and chunk_num == 2 and not self.failed_once:
                self.failed_once = True
                self.remote.extend(b"CORRUPT")
                raise ConnectionError("Simulated partial corruption")

            return _FakeResp(200, {"size": len(self.remote)})

    # Scenario 1: server appended chunk 2 then response timed out -> MUST skip resend & match exact bytes!
    sess1 = _MockJupyterSession("timeout_after_append")
    run_on_colab.upload_file_chunked(
        "https://mock.colab",
        sess1,  # type: ignore[arg-type]
        local_file,
        "data/big.bin",
        chunk_bytes=10_000,
        retry_sleep_sec=0.0,
    )
    assert bytes(sess1.remote) == payload_bytes
    assert sess1.put_calls == 3  # chunk 1, chunk 2 (timed out after append), chunk 3 (-1) — NO double append!

    # Scenario 2: remote file size becomes inconsistent -> MUST restart cleanly from chunk 1 & match exact bytes!
    sess2 = _MockJupyterSession("corrupt_partial")
    run_on_colab.upload_file_chunked(
        "https://mock.colab",
        sess2,  # type: ignore[arg-type]
        local_file,
        "data/big.bin",
        chunk_bytes=10_000,
        retry_sleep_sec=0.0,
    )
    assert bytes(sess2.remote) == payload_bytes


def test_execute_via_kernel_avoids_busy_kernel_and_survives_ws_disconnect(monkeypatch: pytest.MonkeyPatch) -> None:
    """Finding 5: Busy kernel is bypassed for fresh kernel; WS drop polls remote status sentinel cleanly."""

    class _FakeResp:
        def __init__(self, status_code: int, body: dict | list | None = None):
            self.status_code = status_code
            self._body = body

        def json(self):
            return self._body

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

    class _MockKernelSess:
        def __init__(self, existing_kernels: list[dict], final_status: dict):
            self.existing_kernels = existing_kernels
            self.final_status = final_status
            self.created_new = False
            self.poll_step = 0

        def get(self, url: str, timeout: int = 30) -> _FakeResp:
            if url.endswith("/api/kernels"):
                return _FakeResp(200, self.existing_kernels)
            if "/api/contents/" in url:
                self.poll_step += 1
                if self.poll_step < 2:
                    return _FakeResp(404)
                return _FakeResp(200, {"format": "text", "content": json.dumps(self.final_status)})
            if "/api/kernels/" in url:
                return _FakeResp(200, {"execution_state": "busy" if self.poll_step < 2 else "idle"})
            return _FakeResp(404)

        def post(self, url: str, json: dict, timeout: int = 60) -> _FakeResp:
            self.created_new = True
            return _FakeResp(201, {"id": "fresh-kernel-99"})

    class _DroppingWS:
        def __init__(self):
            self.calls = 0

        def send(self, _msg: str) -> None:
            pass

        def settimeout(self, _t: float) -> None:
            pass

        def recv(self) -> str:
            self.calls += 1
            return ""  # Empty frame triggers WebSocketConnectionClosedException

        def close(self) -> None:
            pass

    monkeypatch.setattr(run_on_colab.websocket, "create_connection", lambda *a, **kw: _DroppingWS())

    # Busy existing kernel -> must create a fresh kernel; WS drop -> HTTP sentinel returns rc=0
    sess_ok = _MockKernelSess(
        existing_kernels=[{"id": "busy-1", "execution_state": "busy"}],
        final_status={"status": "ok", "rc": 0, "error": None},
    )
    rc_ok = run_on_colab.execute_via_kernel(
        "https://mock.colab",
        "tok",
        sess_ok,  # type: ignore[arg-type]
        "print('hi')",
        timeout_sec=30,
        status_rel_path="out/.run_status.json",
        poll_interval_sec=0.0,
    )
    assert sess_ok.created_new is True
    assert rc_ok == 0

    # Idle existing kernel -> must reuse idle kernel; WS drop + error sentinel -> returns rc=1
    sess_err = _MockKernelSess(
        existing_kernels=[
            {"id": "busy-1", "execution_state": "busy"},
            {"id": "idle-2", "execution_state": "idle"},
        ],
        final_status={"status": "error", "rc": 1, "error": "RuntimeError: boom"},
    )
    rc_err = run_on_colab.execute_via_kernel(
        "https://mock.colab",
        "tok",
        sess_err,  # type: ignore[arg-type]
        "raise RuntimeError('boom')",
        timeout_sec=30,
        status_rel_path="out/.run_status.json",
        poll_interval_sec=0.0,
    )
    assert sess_err.created_new is False
    assert rc_err == 1
