"""Comprehensive pytest suite for SmallCap V2 GBDT trainer: splits, anti-leakage, normalization,
LambdaRank group boundaries & Top-Tail relevance, CatBoost/LGB 2-fold smoke, checkpointing & schema.
"""
from __future__ import annotations

import ast
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import pytest

TRAIN_GBDT_PATH = Path(__file__).resolve().parents[1] / "train_gbdt.py"
REAL_PANEL_PATH = Path("~/.qlib/qlib_data/cn_data_full/small_cap_cache/panels/adj_close.parquet").expanduser()


def _load_train_gbdt_module():
    """Load train_gbdt.py directly by file path (proving standalone importability without package __init__)."""
    spec = importlib.util.spec_from_file_location("train_gbdt_standalone", TRAIN_GBDT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["train_gbdt_standalone"] = mod
    spec.loader.exec_module(mod)
    return mod


tg = _load_train_gbdt_module()


def _make_full_cn_like_calendar(start: str = "2019-01-02", end: str = "2026-12-14") -> pd.DatetimeIndex:
    """Create a realistic weekday trading calendar excluding Chinese New Year & National Day holidays."""
    bdays = pd.bdate_range(start, end)
    # Remove ~1 week in early Feb and Oct 1-7 each year to mimic A-share holiday calendar gaps
    keep = ~(((bdays.month == 10) & (bdays.day <= 7)) | ((bdays.month == 2) & (bdays.day >= 1) & (bdays.day <= 7)))
    return pd.DatetimeIndex(bdays[keep])


def _make_synthetic_dataset(
    cal: pd.DatetimeIndex,
    n_stocks: int = 30,
    seed: int = 123,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Generate a compact synthetic dataset conforming strictly to Spec Section 2 schema."""
    rng = np.random.default_rng(seed)
    n_days = len(cal)
    n_rows = n_days * n_stocks

    codes = [f"SZ{300000 + i:06d}" if i % 3 == 0 else f"SH{600000 + i:06d}" for i in range(n_stocks)]
    dates_rep = np.repeat(cal.to_numpy(), n_stocks)
    codes_rep = np.tile(np.array(codes, dtype=object), n_days)

    # Feature names spanning all 5 groups (including Base42 overlap + all 16 PIT features + microstructure + industry)
    feat_groups: dict[str, list[str]] = {
        "price_vol": [
            "roc_1", "roc_3", "roc_5", "roc_10", "roc_20", "roc_40", "roc_60",
            "mom_20_5", "vol_5", "vol_10", "vol_20", "vol_60",
            "ma_bias_5", "ma_bias_10", "ma_bias_20", "ma_bias_60",
            "max_dd_20", "max_dd_60", "pos_in_hl_5", "pos_in_hl_20", "pos_in_hl_60",
            "skew_20", "pos_days_10", "pos_days_20",
        ],
        "microstructure": [
            "overnight_ret_1d", "intraday_ret_1d", "close_vs_vwap_1d", "vwap_vs_open_1d",
            "hl_range_1d", "upper_shadow_1d", "lower_shadow_1d", "smart_money_daily_5d",
        ],
        "liquidity_size": [
            "log_mv", "log_price", "log_amt_20", "turn_5", "turn_20", "turn_60",
            "turn_ratio_5_20", "turn_ratio_20_60", "amt_ratio_5_20", "illiq_5", "illiq_20", "vol_ret_corr_20",
        ],
        "pit_fundamental": [
            "pit_ep", "pit_bp", "pit_sp", "pit_roe_val", "pit_gross_margin",
            "pit_ocf_to_np", "pit_ocf_yield", "pit_rev_yoy", "pit_rev_qoq",
            "pit_np_yoy", "pit_np_qoq", "pit_roe_chg", "pit_np_accel",
            "pit_days_since_notice", "pit_pead_ret_5d", "pit_pead_active",
        ],
        "industry_rel": [
            "ind_rel_ret_5d", "ind_mom_20d", "beta_bot1000_20d", "idio_vol_20d",
        ],
    }
    all_feats = [f for grp in feat_groups.values() for f in grp]

    data: dict[str, Any] = {
        "date": pd.to_datetime(dates_rep),
        "code": codes_rep,
        "board": np.tile(np.array([i % 3 for i in range(n_stocks)], dtype=np.int8), n_days),
        "industry_id": np.tile(np.array([i % 5 for i in range(n_stocks)], dtype=np.int16), n_days),
        "circ_mv": rng.uniform(1e9, 5e9, size=n_rows).astype(np.float32),
        "raw_open": rng.uniform(5.0, 30.0, size=n_rows).astype(np.float32),
        "raw_close": rng.uniform(5.0, 30.0, size=n_rows).astype(np.float32),
        "adj_open": rng.uniform(5.0, 30.0, size=n_rows).astype(np.float32),
        "adj_close": rng.uniform(5.0, 30.0, size=n_rows).astype(np.float32),
        "amount_yuan": rng.uniform(3e7, 2e8, size=n_rows).astype(np.float32),
        "listed_days": np.full(n_rows, 1500, dtype=np.int32),
        "is_st": np.zeros(n_rows, dtype=bool),
        "pit_fin_risk": np.zeros(n_rows, dtype=bool),
        "elig_safe": np.ones(n_rows, dtype=bool),
        "mv_rank_base": np.tile(np.arange(1, n_stocks + 1, dtype=np.int32), n_days),
        "mv_rank_safe": np.tile(np.arange(1, n_stocks + 1, dtype=np.int32), n_days),
        "in_bot400": np.tile(np.arange(n_stocks) < 22, n_days),
        "in_bot800": np.tile(np.arange(n_stocks) < 26, n_days),
        "in_bot1500": np.ones(n_rows, dtype=bool),
        "in_train2000": np.ones(n_rows, dtype=bool),
        "is_limit_up_t1_open": np.zeros(n_rows, dtype=bool),
        "is_limit_down_t1_open": np.zeros(n_rows, dtype=bool),
        "is_suspended_t1": np.zeros(n_rows, dtype=bool),
    }

    for f in all_feats:
        vals = rng.standard_normal(n_rows).astype(np.float32)
        # Inject realistic 3% NaNs to verify native NaN handling in LGB/CatBoost & rank norm
        vals[rng.random(n_rows) < 0.03] = np.nan
        data[f] = vals

    # Construct targets with mild predictable signal from a couple of features + noise
    sig = (
        0.015 * np.nan_to_num(data["roc_5"], nan=0.0)
        - 0.012 * np.nan_to_num(data["log_mv"], nan=0.0)
        + 0.010 * np.nan_to_num(data["pit_ep"], nan=0.0)
        + 0.010 * np.nan_to_num(data["close_vs_vwap_1d"], nan=0.0)
    )
    y1 = (0.4 * sig + rng.normal(0.0, 0.02, n_rows)).astype(np.float32)
    y3 = (sig + rng.normal(0.0, 0.035, n_rows)).astype(np.float32)
    y5 = (1.3 * sig + rng.normal(0.0, 0.045, n_rows)).astype(np.float32)
    y3_sz = (
        0.015 * np.nan_to_num(data["roc_5"], nan=0.0)
        + 0.010 * np.nan_to_num(data["pit_ep"], nan=0.0)
        + rng.normal(0.0, 0.03, n_rows)
    ).astype(np.float32)

    # Trailing NaNs on final 3 days (just like real open-to-open targets at end of calendar)
    y3[-3 * n_stocks :] = np.nan
    y5[-5 * n_stocks :] = np.nan
    y3_sz[-3 * n_stocks :] = np.nan

    dates_ns = pd.DatetimeIndex(data["date"]).asi8
    y3_soft = (
        0.5 * tg.cs_zscore_array(dates_ns, y3, preserve_nan=True)
        + 0.5 * tg.cs_zscore_array(dates_ns, y3_sz, preserve_nan=True)
    ).astype(np.float32)
    y3_soft[~(np.isfinite(y3) & np.isfinite(y3_sz))] = np.nan

    data["y_1d_open"] = y1
    data["y_3d_open"] = y3
    data["y_5d_open"] = y5
    data["y_10d_open"] = y5
    data["y_5d_close"] = y5
    data["y_3d_open_szneut"] = y3_sz
    data["y_3d_open_soft"] = y3_soft

    df = pd.DataFrame(data)
    meta = {"feature_groups": feat_groups, "total_features": len(all_feats)}
    return df, meta


def test_train_gbdt_standalone_imports() -> None:
    """Verify train_gbdt.py ONLY imports stdlib + numpy/pandas/pyarrow/scipy/lightgbm/catboost."""
    allowed_third_party = {"numpy", "pandas", "pyarrow", "scipy", "lightgbm", "catboost"}
    allowed_all = set(sys.stdlib_module_names) | allowed_third_party

    tree = ast.parse(TRAIN_GBDT_PATH.read_text(encoding="utf-8"))
    found_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "Relative imports are forbidden in standalone train_gbdt.py!"
            if node.module:
                found_roots.add(node.module.split(".")[0])

    forbidden = found_roots - allowed_all
    assert not forbidden, f"Forbidden non-standalone imports found in train_gbdt.py: {sorted(forbidden)}"
    assert "qlib" not in found_roots
    assert "torch" not in found_roots
    assert "small_cap_v2" not in found_roots
    assert "small_cap" not in found_roots


def test_14_folds_strict_purge_gaps_all_folds() -> None:
    """Verify all 14 expanding folds strictly honor >=15 trading days and >=22 calendar days purge gaps."""
    cal = _make_full_cn_like_calendar("2019-01-02", "2026-12-14")
    cal_map = {ts: i for i, ts in enumerate(cal)}
    folds = tg.build_strict_14_folds(cal)

    assert len(folds) == 14
    expected_names = [f"{yr}{h}" for yr in range(2020, 2027) for h in ("H1", "H2")]
    assert [f.name for f in folds] == expected_names

    covered_oos: list[pd.Timestamp] = []
    for i, f in enumerate(folds):
        tr_s, tr_e = pd.Timestamp(f.train_start), pd.Timestamp(f.train_end)
        va_s, va_e = pd.Timestamp(f.valid_start), pd.Timestamp(f.valid_end)
        te_s, te_e = pd.Timestamp(f.test_start), pd.Timestamp(f.test_end)

        # Expanding train from calendar start
        assert tr_s == cal[0]
        assert tr_s < tr_e < va_s <= va_e < te_s <= te_e

        # Independently verify strictly between counts on actual calendar
        strict_between_tv = cal[(cal > tr_e) & (cal < va_s)]
        strict_between_vt = cal[(cal > va_e) & (cal < te_s)]
        assert len(strict_between_tv) >= 15, f"{f.name}: tv strict td={len(strict_between_tv)}"
        assert len(strict_between_vt) >= 15, f"{f.name}: vt strict td={len(strict_between_vt)}"
        assert (va_s - tr_e).days >= 22, f"{f.name}: tv cal={(va_s - tr_e).days}"
        assert (te_s - va_e).days >= 22, f"{f.name}: vt cal={(te_s - va_e).days}"

        assert f.train_valid_strict_td_gap == len(strict_between_tv)
        assert f.valid_test_strict_td_gap == len(strict_between_vt)

        # Expanding train_end strictly grows across folds
        if i > 0:
            assert pd.Timestamp(folds[i - 1].train_end) < tr_e
            assert pd.Timestamp(folds[i - 1].test_end) < te_s

        # Verify assert_actual_split_gaps passes on exact fold slices
        tr_dts = cal[(cal >= tr_s) & (cal <= tr_e)]
        va_dts = cal[(cal >= va_s) & (cal <= va_e)]
        te_dts = cal[(cal >= te_s) & (cal <= te_e)]
        audit = tg.assert_actual_split_gaps(tr_dts, va_dts, te_dts, f, cal_map)
        assert audit["actual_train_valid_strict_td"] >= 15
        assert audit["actual_valid_test_strict_td"] >= 15
        assert audit["actual_train_valid_cal_days"] >= 22
        assert audit["actual_valid_test_cal_days"] >= 22
        covered_oos.extend(te_dts.tolist())

    expected_oos = cal[cal >= pd.Timestamp("2020-01-01")]
    assert pd.DatetimeIndex(covered_oos).equals(expected_oos)


@pytest.mark.skipif(not REAL_PANEL_PATH.exists(), reason="Local small_cap_cache panels not present")
def test_14_folds_on_real_cn_trading_calendar() -> None:
    """Verify build_strict_14_folds passes cleanly on the actual 2019-2026 A-share trading calendar."""
    p = pd.read_parquet(REAL_PANEL_PATH, columns=[])
    cal = pd.DatetimeIndex(p.index).sort_values()
    folds = tg.build_strict_14_folds(cal)
    assert len(folds) == 14
    for f in folds:
        assert f.train_valid_strict_td_gap >= 15
        assert f.valid_test_strict_td_gap >= 15
        assert f.train_valid_cal_gap >= 22
        assert f.valid_test_cal_gap >= 22
    assert folds[0].name == "2020H1" and folds[-1].name == "2026H2"
    assert folds[0].train_trading_days >= 150
    assert folds[0].valid_trading_days == 40
    assert folds[1].valid_trading_days == 50


def test_assert_actual_split_gaps_rejects_leakage() -> None:
    """Verify assert_actual_split_gaps raises AssertionError on any purge gap or bound violation."""
    cal = _make_full_cn_like_calendar("2019-01-02", "2020-12-31")
    cal_map = {ts: i for i, ts in enumerate(cal)}
    fold = tg.build_strict_14_folds(cal, allow_partial_years=True)[0]

    tr_dts = cal[(cal >= pd.Timestamp(fold.train_start)) & (cal <= pd.Timestamp(fold.train_end))]
    va_dts = cal[(cal >= pd.Timestamp(fold.valid_start)) & (cal <= pd.Timestamp(fold.valid_end))]
    te_dts = cal[(cal >= pd.Timestamp(fold.test_start)) & (cal <= pd.Timestamp(fold.test_end))]

    # Baseline valid
    tg.assert_actual_split_gaps(tr_dts, va_dts, te_dts, fold, cal_map)

    # Leak train max beyond fold.train_end
    leaked_tr = cal[cal <= cal[cal_map[pd.Timestamp(fold.valid_start)] - 5]]
    with pytest.raises(AssertionError):
        tg.assert_actual_split_gaps(leaked_tr, va_dts, te_dts, fold, cal_map)

    # Violate valid->test gap by fabricating a fold with only 14 trading days gap
    bad_va_end_idx = cal_map[pd.Timestamp(fold.test_start)] - 15  # strictly 14 trading days between!
    bad_fold = tg.FoldSpec(
        fold_id=fold.fold_id,
        name=fold.name,
        train_start=fold.train_start,
        train_end=fold.train_end,
        valid_start=fold.valid_start,
        valid_end=str(cal[bad_va_end_idx].date()),
        test_start=fold.test_start,
        test_end=fold.test_end,
        train_valid_strict_td_gap=fold.train_valid_strict_td_gap,
        valid_test_strict_td_gap=14,
        train_valid_cal_gap=fold.train_valid_cal_gap,
        valid_test_cal_gap=20,
        train_trading_days=fold.train_trading_days,
        valid_trading_days=fold.valid_trading_days,
        test_trading_days=fold.test_trading_days,
    )
    bad_va_dts = cal[(cal >= pd.Timestamp(fold.valid_start)) & (cal <= cal[bad_va_end_idx])]
    with pytest.raises(AssertionError):
        tg.assert_actual_split_gaps(tr_dts, bad_va_dts, te_dts, bad_fold, cal_map)


def test_non_feature_guard_excludes_metadata_targets_and_preserves_pit_features() -> None:
    """Verify NON_FEATURE guard blocks all metadata/masks/targets while preserving all 16 PIT features."""
    cal = pd.bdate_range("2020-01-02", periods=5)
    df, meta = _make_synthetic_dataset(cal, n_stocks=10)
    # Add extra forbidden columns and attempt to smuggle them through meta JSON
    df["pit_notice_date"] = pd.Timestamp("2019-10-30")
    df["pit_report_date"] = pd.Timestamp("2019-09-30")
    df["raw_vwap"] = np.float32(10.0)
    df["bench_csi300"] = np.float32(0.01)

    hostile_meta = {
        "feature_cols": (
            [f for grp in meta["feature_groups"].values() for f in grp]
            + [
                "date", "code", "board", "industry_id", "circ_mv", "raw_open", "raw_close",
                "adj_open", "adj_close", "amount_yuan", "listed_days", "is_st", "pit_fin_risk",
                "elig_safe", "mv_rank_base", "mv_rank_safe", "in_bot400", "in_bot800",
                "in_bot1500", "in_train2000", "is_limit_up_t1_open", "is_limit_down_t1_open",
                "is_suspended_t1", "y_1d_open", "y_3d_open", "y_5d_open", "y_3d_open_szneut",
                "y_3d_open_soft", "pit_notice_date", "pit_report_date", "raw_vwap", "bench_csi300",
            ]
        )
    }

    base_feats, full_feats = tg.extract_feature_sets(df, hostile_meta)

    forbidden_expected = {
        "date", "code", "board", "industry_id", "circ_mv", "raw_open", "raw_close",
        "adj_open", "adj_close", "amount_yuan", "listed_days", "is_st", "pit_fin_risk",
        "elig_safe", "mv_rank_base", "mv_rank_safe", "in_bot400", "in_bot800",
        "in_bot1500", "in_train2000", "is_limit_up_t1_open", "is_limit_down_t1_open",
        "is_suspended_t1", "y_1d_open", "y_3d_open", "y_5d_open", "y_10d_open",
        "y_5d_close", "y_3d_open_szneut", "y_3d_open_soft", "pit_notice_date",
        "pit_report_date", "raw_vwap", "bench_csi300",
    }
    assert forbidden_expected.isdisjoint(full_feats), f"Leaked forbidden cols: {forbidden_expected & set(full_feats)}"
    assert forbidden_expected.isdisjoint(base_feats)

    # All 16 PIT fundamental features AND log_mv MUST be preserved!
    expected_pit = set(meta["feature_groups"]["pit_fundamental"])
    assert expected_pit.issubset(full_feats), f"Missing valid pit_* features: {expected_pit - set(full_feats)}"
    assert "log_mv" in full_feats
    assert "log_mv" in base_feats
    assert len(base_feats) < len(full_feats)


def test_rank_normalization_strict_causality_and_universe_isolation() -> None:
    """Verify per-date percentile rank norm has ZERO cross-date leakage, handles NaN/inf, and isolates in_train2000."""
    rng = np.random.default_rng(7)
    dates = pd.to_datetime(["2020-01-02"] * 8 + ["2020-01-03"] * 8 + ["2020-01-06"] * 8)
    X = rng.standard_normal((24, 4)).astype(np.float32)
    X[0, 0] = np.nan
    X[1, 1] = np.inf
    X[2, 2] = -np.inf
    X[3, 3] = X[4, 3]  # exact tie

    df = pd.DataFrame(X, columns=["f0", "f1", "f2", "f3"])
    df["date"] = dates
    df["in_train2000"] = np.array([True] * 6 + [False, False] + [True] * 8 + [True] * 8)

    norm_ref = tg.rank_normalize_per_date_df(df, ["f0", "f1", "f2", "f3"])

    # 1. Perturb future AND past dates heavily + append new future dates -> target date must be bit-for-bit identical!
    df_pert = df.copy()
    future_mask = df_pert["date"] > pd.Timestamp("2020-01-03")
    past_mask = df_pert["date"] < pd.Timestamp("2020-01-03")
    df_pert.loc[future_mask, ["f0", "f1", "f2", "f3"]] = 999999.0
    df_pert.loc[past_mask, ["f0", "f1", "f2", "f3"]] = -999999.0
    extra = df_pert.iloc[:8].copy()
    extra["date"] = pd.Timestamp("2020-01-07")
    extra[["f0", "f1", "f2", "f3"]] = 12345.0
    df_pert = pd.concat([df_pert, extra], ignore_index=True)

    norm_pert = tg.rank_normalize_per_date_df(df_pert, ["f0", "f1", "f2", "f3"])
    mid_ref = norm_ref.loc[df["date"] == pd.Timestamp("2020-01-03")].to_numpy()
    mid_pert = norm_pert.loc[df_pert["date"] == pd.Timestamp("2020-01-03")].to_numpy()
    np.testing.assert_array_equal(mid_ref, mid_pert)

    # 2. Universe mask isolation on 2020-01-02: rows with in_train2000=False must get NaN and not affect True rows
    day0_ref = norm_ref.loc[df["date"] == pd.Timestamp("2020-01-02")]
    assert day0_ref.iloc[6:].isna().all().all()
    df_out_pert = df.copy()
    df_out_pert.loc[(df_out_pert["date"] == pd.Timestamp("2020-01-02")) & (~df_out_pert["in_train2000"]), "f0"] = 1e9
    norm_out_pert = tg.rank_normalize_per_date_df(df_out_pert, ["f0", "f1", "f2", "f3"])
    np.testing.assert_array_equal(
        day0_ref.iloc[:6].to_numpy(),
        norm_out_pert.loc[df_out_pert["date"] == pd.Timestamp("2020-01-02")].iloc[:6].to_numpy(),
    )

    # 3. Unsorted input produces identical values to sorted input
    shuf_idx = rng.permutation(len(df))
    norm_shuf = tg.rank_normalize_per_date_df(df.iloc[shuf_idx].reset_index(drop=True), ["f0", "f1", "f2", "f3"])
    np.testing.assert_array_equal(norm_ref.iloc[shuf_idx].to_numpy(), norm_shuf.to_numpy())

    # 4. Exact range (0, 1] for finite values & NaN preserved for NaN/inf inputs
    vals = norm_ref.to_numpy()
    fin = np.isfinite(vals)
    assert (vals[fin] > 0.0).all() and (vals[fin] <= 1.0).all()
    assert np.isnan(vals[0, 0]) and np.isnan(vals[1, 1]) and np.isnan(vals[2, 2])
    # Exact tie gets identical rank
    assert vals[3, 3] == vals[4, 3]


def test_lambdarank_group_boundaries_and_top_tail_relevance() -> None:
    """Verify LambdaRank group ordering has zero cross-date mixing and exact Top-Tail 0..5 grade proportions."""
    rng = np.random.default_rng(99)
    d1 = np.repeat(pd.Timestamp("2020-01-02").to_datetime64(), 100)
    d2 = np.repeat(pd.Timestamp("2020-01-03").to_datetime64(), 100)
    d3 = np.repeat(pd.Timestamp("2020-01-06").to_datetime64(), 40)
    dates = np.concatenate([d1, d2, d3])

    # Shuffle row order to verify build_lambdarank_groups restores contiguous per-date blocks
    perm = rng.permutation(len(dates))
    dates_shuf = dates[perm]
    order, groups = tg.build_lambdarank_groups(dates_shuf)

    assert groups.tolist() == [100, 100, 40]
    assert int(groups.sum()) == len(dates_shuf)

    sorted_dates = dates_shuf[order]
    pos = 0
    prev_d = None
    for g in groups:
        grp_slice = sorted_dates[pos : pos + g]
        assert len(np.unique(grp_slice)) == 1, "Cross-date mixing inside LambdaRank group!"
        if prev_d is not None:
            assert grp_slice[0] > prev_d, "Groups are not strictly chronologically ordered!"
        prev_d = grp_slice[0]
        pos += g

    # Verify exact Top-Tail relevance grade counts on a 100-stock day with distinct returns
    y_d1 = np.arange(1, 101, dtype=np.float64)
    y_d2 = np.arange(1, 101, dtype=np.float64) * 500.0 + 1000.0  # rescaled + shifted
    y_d3 = np.linspace(-1.0, 1.0, 40)
    y_all = np.concatenate([y_d1, y_d2, y_d3])

    rel = tg.discretize_top_tail_relevance(dates, y_all)
    rel_d1 = rel[:100]
    rel_d2 = rel[100:200]

    # Exact buckets: top 5%=5, 5-10%=4, 10-20%=3, 20-40%=2, 25-60%=1, bot 25%=0
    counts = {g: int((rel_d1 == g).sum()) for g in range(6)}
    assert counts == {0: 25, 1: 35, 2: 20, 3: 10, 4: 5, 5: 5}, f"Unexpected grade counts: {counts}"
    # Scale/shift invariance & zero cross-date leakage between day 1 and day 2
    np.testing.assert_array_equal(rel_d1, rel_d2)
    assert rel_d1[-1] == 5 and rel_d1[0] == 0


def test_decile_monotonicity_diagnostics() -> None:
    """Verify D1..D10 + Top5% monotonicity metrics for perfect and inverted signals."""
    n_days, n_stocks = 5, 100
    dates_ns = np.repeat(pd.bdate_range("2023-01-03", periods=n_days).asi8, n_stocks)
    targets = np.tile(np.linspace(-0.05, 0.05, n_stocks), n_days)

    perf = tg.compute_decile_monotonicity(dates_ns, targets, targets)
    assert perf["days"] == n_days
    assert perf["monotonicity_spearman"] == pytest.approx(1.0)
    assert perf["rank_ic"] == pytest.approx(1.0)
    assert perf["D10"] > perf["D8"] > perf["D1"]
    assert perf["Top5pct"] > perf["D10"]
    assert perf["D10_minus_D8"] > 0.0

    inv = tg.compute_decile_monotonicity(dates_ns, -targets, targets)
    assert inv["monotonicity_spearman"] == pytest.approx(-1.0)
    assert inv["rank_ic"] == pytest.approx(-1.0)
    assert inv["D10_minus_D1"] < 0.0


def test_end_to_end_2fold_smoke_checkpoint_resume_and_output_schema(tmp_path: Path) -> None:
    """Run full 2-fold synthetic smoke (IS ablation + all 7 LGB/CatBoost models + blends + diagnostics + resume)."""
    cal = _make_full_cn_like_calendar("2019-01-02", "2020-12-31")
    df, meta = _make_synthetic_dataset(cal, n_stocks=30, seed=42)

    data_dir = tmp_path / "data"
    out_dir = tmp_path / "out"
    data_dir.mkdir(parents=True)
    df.to_parquet(data_dir / "small_cap_v2_dataset.parquet", index=False)
    (data_dir / "small_cap_v2_meta.json").write_text(json.dumps(meta), encoding="utf-8")

    # Run 1: 2 folds (2020H1 & 2020H2) with IS ablation enabled + all 7 models (LGB Huber, LambdaRank, CatBoost)
    tg.main(
        [
            "--data-dir", str(data_dir),
            "--out-dir", str(out_dir),
            "--n-jobs", "2",
            "--folds", "1,2",
            "--smoke",
        ]
    )

    pred_path = out_dir / "pred_gbdt_oof.parquet"
    metrics_path = out_dir / "gbdt_metrics.json"
    assert pred_path.exists()
    assert metrics_path.exists()

    # Check output parquet schema & integrity
    pred = pd.read_parquet(pred_path)
    expected_cols = [
        "date",
        "code",
        "fold",
        "lgb_open_1d",
        "lgb_open_3d",
        "lgb_open_5d",
        "lgb_szneut_3d",
        "lgb_rank_3d",
        "cat_open_3d",
        "cat_szneut_3d",
        "gbdt_open_blend",
        "gbdt_szneut_blend",
    ]
    assert list(pred.columns) == expected_cols
    assert sorted(pred["fold"].unique().tolist()) == ["2020H1", "2020H2"]
    assert not pred.duplicated(subset=["date", "code"]).any()

    # Verify sorted strictly by ["date", "code"]
    pred_sorted = pred.sort_values(["date", "code"], kind="mergesort").reset_index(drop=True)
    pd.testing.assert_frame_equal(pred, pred_sorted)

    # Verify all prediction columns are finite float32/float64
    for col in expected_cols[3:]:
        arr = pred[col].to_numpy()
        assert np.isfinite(arr).all(), f"Non-finite prediction in {col}"

    # Verify exact fixed per-date z-score blend math
    dates_ns = pd.DatetimeIndex(pred["date"]).asi8
    re_open, re_sz = tg.compute_fixed_blends(
        dates_ns, {c: pred[c].to_numpy(dtype=np.float64) for c in tg.BASE_MODEL_COLS}
    )
    np.testing.assert_allclose(pred["gbdt_open_blend"].to_numpy(), re_open, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(pred["gbdt_szneut_blend"].to_numpy(), re_sz, rtol=1e-4, atol=1e-5)

    # Check metrics JSON schema & strict purge audit across all 7 models in both folds
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["ablation"]["winner"] in ("base42", "full105")
    assert set(metrics["ablation"]["sets"].keys()) == {"base42", "full105"}
    assert len(metrics["folds"]) == 2
    for f_rec in metrics["folds"]:
        assert f_rec["train_valid_strict_td_gap"] >= 15
        assert f_rec["valid_test_strict_td_gap"] >= 15
        assert f_rec["train_valid_cal_gap"] >= 22
        assert f_rec["valid_test_cal_gap"] >= 22
        for m_name, sp in f_rec["actual_splits"].items():
            assert sp["actual_train_valid_strict_td"] >= 15, f"{f_rec['name']}:{m_name}"
            assert sp["actual_valid_test_strict_td"] >= 15, f"{f_rec['name']}:{m_name}"
            assert sp["actual_train_valid_cal_days"] >= 22, f"{f_rec['name']}:{m_name}"
            assert sp["actual_valid_test_cal_days"] >= 22, f"{f_rec['name']}:{m_name}"

    # Verify decile monotonicity diagnostics exist for in_bot400 / in_bot800 / in_bot1500
    dec = metrics["decile_monotonicity"]
    for m in tg.ALL_PRED_COLS:
        for pool in ("in_bot400", "in_bot800", "in_bot1500"):
            d_entry = dec[m][pool]["2020-2022_IS"]["y_3d_open"]
            assert d_entry["days"] > 0
            for k in range(1, 11):
                assert f"D{k}" in d_entry
            assert "Top5pct" in d_entry
            assert "monotonicity_spearman" in d_entry

    # Verify per-fold checkpoints exist, smoke NEVER wrote ablation_result.json, and resume is bit-for-bit identical
    ck_dir = out_dir / "gbdt_checkpoints"
    assert (ck_dir / "fold_01_2020H1_pred.parquet").exists()
    assert (ck_dir / "fold_02_2020H2_pred.parquet").exists()
    assert not (ck_dir / "ablation_result.json").exists(), "Smoke run must NOT persist ablation_result.json!"

    tg.main(
        [
            "--data-dir", str(data_dir),
            "--out-dir", str(out_dir),
            "--n-jobs", "2",
            "--folds", "2020H1,2020H2",
            "--skip-ablation",
            "--force-feature-set", metrics["feature_selection"]["selected_set"],
            "--smoke",
        ]
    )
    pred_resumed = pd.read_parquet(pred_path)
    pd.testing.assert_frame_equal(pred, pred_resumed)


def test_cs_demean_and_zscore_causality_and_nan_preservation() -> None:
    """Verify per-date target transforms preserve NaN, handle constant days, and have zero cross-date leakage."""
    dates = pd.to_datetime(["2020-01-02"] * 5 + ["2020-01-03"] * 5)
    dates_ns = pd.DatetimeIndex(dates).asi8
    vals = np.array([1.0, 2.0, 3.0, 4.0, np.nan, 5.0, 5.0, 5.0, 5.0, np.nan], dtype=np.float64)

    dm = tg.cs_demean_array(dates_ns, vals)
    assert np.isnan(dm[4]) and np.isnan(dm[9])
    np.testing.assert_allclose(dm[:4], [-1.5, -0.5, 0.5, 1.5])
    np.testing.assert_allclose(dm[5:9], [0.0, 0.0, 0.0, 0.0])

    zs = tg.cs_zscore_array(dates_ns, vals, clip=3.0, preserve_nan=True)
    assert np.isnan(zs[4]) and np.isnan(zs[9])
    np.testing.assert_allclose(np.mean(zs[:4]), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.std(zs[:4], ddof=1), 1.0, atol=1e-12)
    # Constant day maps finite entries to 0.0 while keeping NaN as NaN
    np.testing.assert_allclose(zs[5:9], [0.0, 0.0, 0.0, 0.0])

    # Cross-date isolation: wildly altering day 2 must not change day 1 by 1 ULP
    vals_pert = vals.copy()
    vals_pert[5:9] = [1e6, -1e6, 5e5, 0.0]
    np.testing.assert_array_equal(dm[:5], tg.cs_demean_array(dates_ns, vals_pert)[:5])
    np.testing.assert_array_equal(zs[:5], tg.cs_zscore_array(dates_ns, vals_pert, preserve_nan=True)[:5])


def test_parse_folds_arg_variants() -> None:
    """Verify --folds parser handles IDs, ranges, names, and rejects invalid folds."""
    cal = _make_full_cn_like_calendar("2019-01-02", "2026-12-14")
    folds = tg.build_strict_14_folds(cal)

    assert [f.fold_id for f in tg.parse_folds_arg("1,3,14", folds)] == [1, 3, 14]
    assert [f.fold_id for f in tg.parse_folds_arg("1-4", folds)] == [1, 2, 3, 4]
    assert [f.name for f in tg.parse_folds_arg("2020H2,2023H1", folds)] == ["2020H2", "2023H1"]
    assert len(tg.parse_folds_arg(None, folds)) == 14

    with pytest.raises(ValueError):
        tg.parse_folds_arg("99", folds)
    with pytest.raises(ValueError):
        tg.parse_folds_arg("2029H1", folds)


def test_ablation_cache_rejects_smoke_and_hash_mismatch(tmp_path: Path) -> None:
    """Regression test: smoke or hash-mismatched ablation_result.json must never be reused."""
    cache_p = tmp_path / "ablation_result.json"

    # 1. Valid production cache -> accepted
    valid_payload = {"winner": "full105", "smoke": False, "full_hash": "aaa", "base_hash": "bbb"}
    cache_p.write_text(json.dumps(valid_payload), encoding="utf-8")
    loaded = tg._try_load_ablation_cache(cache_p, full_hash="aaa", base_hash="bbb")
    assert loaded is not None and loaded["winner"] == "full105"

    # 2. Smoke cache -> rejected
    smoke_payload = {"winner": "base42", "smoke": True, "full_hash": "aaa", "base_hash": "bbb"}
    cache_p.write_text(json.dumps(smoke_payload), encoding="utf-8")
    assert tg._try_load_ablation_cache(cache_p, full_hash="aaa", base_hash="bbb") is None

    # 3. Hash mismatch -> rejected
    cache_p.write_text(json.dumps(valid_payload), encoding="utf-8")
    assert tg._try_load_ablation_cache(cache_p, full_hash="xxx", base_hash="bbb") is None
    assert tg._try_load_ablation_cache(cache_p, full_hash="aaa", base_hash="yyy") is None


def test_meta_schema_legacy_base42_and_defensive_dtypes(tmp_path: Path) -> None:
    """Regression test: reads meta['schema']['legacy_base42_features'], strips date tz, and handles nullable bool."""
    cal = pd.bdate_range("2020-01-02", periods=3, tz="UTC")
    df, _ = _make_synthetic_dataset(cal.tz_localize(None), n_stocks=6)
    df["date"] = np.repeat(cal, 6)
    # Introduce nullable boolean NA in in_train2000
    df["in_train2000"] = pd.Series([True] * 16 + [pd.NA, False], dtype="boolean")

    custom_base = ["roc_1", "roc_3", "log_mv", "pit_roe_val", "pit_bp", "pit_sp"]
    meta_nested = {
        "schema": {
            "feature_cols": [c for c in df.columns if tg.is_valid_feature_col(df, c)],
            "legacy_base42_features": custom_base,
        }
    }

    data_dir = tmp_path / "tz_data"
    data_dir.mkdir()
    df.to_parquet(data_dir / "small_cap_v2_dataset.parquet", index=False)
    (data_dir / "small_cap_v2_meta.json").write_text(json.dumps(meta_nested), encoding="utf-8")

    loaded_df, loaded_meta, _ = tg.load_dataset_and_meta(data_dir)
    assert loaded_df["date"].dt.tz is None
    assert len(loaded_df) == 16  # dropped both pd.NA and False rows cleanly!

    base_feats, full_feats = tg.extract_feature_sets(loaded_df, loaded_meta)
    assert base_feats == custom_base
    assert len(full_feats) >= len(custom_base)

    # If real materialized small_cap_v2_meta.json is present, verify exact 42 base & 106 full feature alignment
    real_meta_p = Path("~/.qlib/small_cap_v2_cache/small_cap_v2_meta.json").expanduser()
    if real_meta_p.exists():
        real_meta = json.loads(real_meta_p.read_text(encoding="utf-8"))
        real_cols = real_meta["schema"]["feature_cols"] + real_meta["schema"]["meta_mask_cols"] + real_meta["schema"]["target_cols"]
        dummy_df = pd.DataFrame({c: np.array([1.0], dtype=np.float32) for c in real_cols})
        for bcol in ("is_st", "pit_fin_risk", "elig_safe", "in_bot400", "in_bot800", "in_bot1500", "in_train2000", "is_limit_up_t1_open", "is_limit_down_t1_open", "is_suspended_t1"):
            dummy_df[bcol] = np.array([True], dtype=bool)
        dummy_df["date"] = pd.to_datetime(["2020-01-02"])
        dummy_df["code"] = ["SH600000"]
        r_base, r_full = tg.extract_feature_sets(dummy_df, real_meta)
        assert len(r_base) == 42 and r_base == real_meta["schema"]["legacy_base42_features"]
        assert len(r_full) == 106 and r_full == real_meta["schema"]["feature_cols"]


