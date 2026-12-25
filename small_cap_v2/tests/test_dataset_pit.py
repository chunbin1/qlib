"""Comprehensive PIT, zero-look-ahead, alignment, microstructure & schema tests for SmallCap V2."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from small_cap_v2.build_dataset import (
    ALL_FEATURES,
    DEFAULT_CACHE_DIR,
    DEFAULT_OUT_DIR,
    FEATURE_GROUPS,
    LEGACY_BASE42_FEATURES,
    META_MASK_COLS,
    REGIME_COLS,
    TARGET_COLS,
    build_all,
    build_industry_rel_features,
    build_liquidity_size_features,
    build_microstructure_features,
    build_pit_fundamental_and_industry_panels,
    build_price_vol_features,
    build_regime_table,
    build_targets,
    code_to_board,
    compute_adj_open,
    compute_board_limit_pct,
    compute_clean_raw_vwap,
    compute_open_limit_masks,
    recover_pit_notice_dates,
)


# ---------------------------------------------------------------------------
# Synthetic Fixture Helpers
# ---------------------------------------------------------------------------
def _make_yjbb_row(
    code6: str,
    notice_date: str,
    industry: str | None = "半导体",
    eps: float = 0.5,
    rev: float = 5e8,
    rev_yoy: float = 15.0,
    rev_qoq: float = 5.0,
    np_val: float = 5e7,
    np_yoy: float = 20.0,
    np_qoq: float = 10.0,
    bps: float = 5.0,
    roe: float = 10.0,
    ocf_ps: float = 0.6,
    gm: float = 35.0,
) -> dict:
    return {
        "股票代码": code6,
        "最新公告日期": notice_date,
        "所处行业": industry,
        "每股收益": eps,
        "营业总收入-营业总收入": rev,
        "营业总收入-同比增长": rev_yoy,
        "营业总收入-季度环比增长": rev_qoq,
        "净利润-净利润": np_val,
        "净利润-同比增长": np_yoy,
        "净利润-季度环比增长": np_qoq,
        "每股净资产": bps,
        "净资产收益率": roe,
        "每股经营现金流量": ocf_ps,
        "销售毛利率": gm,
    }


def _make_synthetic_market(n_days: int = 160, n_stocks: int = 36, seed: int = 123) -> dict:
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2022-01-03", periods=n_days)
    codes = (
        [f"SH60{i:04d}" for i in range(12)]
        + [f"SZ00{i:04d}" for i in range(12)]
        + [f"SZ30{i:04d}" for i in range(6)]
        + [f"SH68{i:04d}" for i in range(6)]
    )[:n_stocks]
    codes = sorted(codes)

    rets = rng.normal(0.0005, 0.025, size=(n_days, n_stocks)).astype(np.float64)
    adj_close = pd.DataFrame(10.0 * np.exp(np.cumsum(rets, axis=0)), index=cal, columns=codes, dtype="float32")
    raw_close = adj_close.copy()
    gap = rng.normal(0.0, 0.008, size=(n_days, n_stocks))
    raw_open = pd.DataFrame(
        np.maximum(1.0, raw_close.shift(1).fillna(10.0).values * (1.0 + gap)),
        index=cal,
        columns=codes,
        dtype="float32",
    )
    high_pad = rng.uniform(0.002, 0.03, size=(n_days, n_stocks))
    low_pad = rng.uniform(0.002, 0.03, size=(n_days, n_stocks))
    raw_high = pd.DataFrame(
        np.maximum(raw_open.values, raw_close.values) * (1.0 + high_pad),
        index=cal,
        columns=codes,
        dtype="float32",
    )
    raw_low = pd.DataFrame(
        np.minimum(raw_open.values, raw_close.values) * (1.0 - low_pad),
        index=cal,
        columns=codes,
        dtype="float32",
    )
    vol_shares = pd.DataFrame(rng.uniform(5e5, 5e6, size=(n_days, n_stocks)), index=cal, columns=codes, dtype="float32")
    vwap_noise = rng.uniform(0.98, 1.02, size=(n_days, n_stocks))
    amount_yuan = pd.DataFrame(vol_shares.values * raw_close.values * vwap_noise, index=cal, columns=codes, dtype="float32")
    turn_pct = pd.DataFrame(rng.uniform(0.5, 8.0, size=(n_days, n_stocks)), index=cal, columns=codes, dtype="float32")
    base_mv = np.linspace(1.5e9, 1.0e10, n_stocks)[None, :]
    circ_mv = pd.DataFrame(base_mv * (raw_close.values / 10.0), index=cal, columns=codes, dtype="float32")
    is_st = pd.DataFrame(False, index=cal, columns=codes, dtype=bool)
    listed_days = pd.DataFrame(1500, index=cal, columns=codes, dtype="int32")
    limit_up = pd.DataFrame(False, index=cal, columns=codes, dtype=bool)
    limit_down = pd.DataFrame(False, index=cal, columns=codes, dtype=bool)

    # Synthetic benchmarks
    bm_rows = []
    for bcode in ["SH000300", "SH000852", "SZ399303"]:
        br = rng.normal(0.0003, 0.012, size=n_days)
        bc = 4000.0 * np.exp(np.cumsum(br))
        for d, val in zip(cal, bc):
            bm_rows.append({"date": d, "code": bcode, "close": float(val)})
    benchmarks_df = pd.DataFrame(bm_rows)

    return {
        "cal": cal,
        "codes": codes,
        "raw_open": raw_open,
        "raw_close": raw_close,
        "raw_high": raw_high,
        "raw_low": raw_low,
        "adj_close": adj_close,
        "vol_shares": vol_shares,
        "amount_yuan": amount_yuan,
        "turn_pct": turn_pct,
        "circ_mv": circ_mv,
        "is_st": is_st,
        "listed_days": listed_days,
        "limit_up": limit_up,
        "limit_down": limit_down,
        "benchmarks_df": benchmarks_df,
    }


# ---------------------------------------------------------------------------
# 1. Exact PIT Gating, Comparative Overwrite Recovery, PEAD & Causal Industry
# ---------------------------------------------------------------------------
def test_pit_gating_zero_same_day_leakage_and_pead_causality(tmp_path: Path) -> None:
    """Strictly enforce NOTICE_DATE < trade_date (0.0% same-day leakage) & causal PEAD."""
    cal = pd.bdate_range("2025-04-01", periods=60)
    codes = ["SH600001", "SZ000001"]
    notice_day = cal[10]  # 2025-04-15 (trading day)
    next_trading_day = cal[11]

    yjbb_dir = tmp_path / "yjbb"
    yjbb_dir.mkdir()
    qdf = pd.DataFrame([
        _make_yjbb_row("600001", str(notice_day.date()), industry="半导体", bps=4.0, np_val=-1e7, rev=1e8, roe=-5.0),
        _make_yjbb_row("000001", str(notice_day.date()), industry="软件开发", bps=6.0, np_val=2e8, rev=1e9, roe=12.0),
    ])
    qdf.to_parquet(yjbb_dir / "20241231.parquet", index=False)

    prices = np.linspace(10.0, 16.0, len(cal), dtype=np.float32)
    raw_close = pd.DataFrame({"SH600001": prices, "SZ000001": prices * 2.0}, index=cal)
    adj_close = raw_close.copy()
    circ_mv = pd.DataFrame(2e9, index=cal, columns=codes, dtype="float32")
    listed_days = pd.DataFrame(1500, index=cal, columns=codes, dtype="int32")

    pit_feats, fin_risk, ind_map, _id2nm, notice_df, _rep_df, audit = build_pit_fundamental_and_industry_panels(
        cal, codes, yjbb_dir, raw_close, adj_close, circ_mv, listed_days, seed_static_industry=False
    )

    assert audit["same_day_or_future_notice_leaks"] == 0
    assert audit["report_after_notice_violations"] == 0

    # Strictly BEFORE AND ON notice_day: MUST NOT be visible!
    assert pd.isna(pit_feats["pit_bp"].loc[cal[9], "SH600001"])
    assert pd.isna(pit_feats["pit_bp"].loc[notice_day, "SH600001"])
    assert pd.isna(notice_df.loc[notice_day, "SH600001"])
    assert bool(fin_risk.loc[notice_day, "SH600001"]) is False
    assert float(pit_feats["pit_pead_active"].loc[notice_day, "SH600001"]) == 0.0
    assert float(pit_feats["pit_pead_ret_5d"].loc[notice_day, "SH600001"]) == 0.0
    assert int(ind_map.loc[notice_day, "SH600001"]) == -1

    # On first trading day STRICTLY AFTER notice_day: visible!
    assert np.isclose(pit_feats["pit_bp"].loc[next_trading_day, "SH600001"], 4.0 / float(raw_close.loc[next_trading_day, "SH600001"]), atol=1e-5)
    assert bool(fin_risk.loc[next_trading_day, "SH600001"]) is True   # np < 0 & rev < 3e8
    assert bool(fin_risk.loc[next_trading_day, "SZ000001"]) is False  # profitable
    assert float(pit_feats["pit_pead_active"].loc[next_trading_day, "SH600001"]) == 1.0
    assert int(ind_map.loc[next_trading_day, "SH600001"]) >= 0

    # Verify PEAD causality on next_trading_day: uses ONLY adj_close[next_trading_day] / adj_close[notice_day] - 1
    expected_pead_d1 = float(adj_close.loc[next_trading_day, "SH600001"] / adj_close.loc[notice_day, "SH600001"] - 1.0)
    assert np.isclose(pit_feats["pit_pead_ret_5d"].loc[next_trading_day, "SH600001"], expected_pead_d1, atol=1e-5)

    # Perturb prices strictly AFTER next_trading_day -> pit_pead_ret_5d on next_trading_day MUST be invariant!
    adj_close_shocked = adj_close.copy()
    adj_close_shocked.iloc[12:] *= 5.0
    pit_feats_shocked, *_ = build_pit_fundamental_and_industry_panels(
        cal, codes, yjbb_dir, raw_close, adj_close_shocked, circ_mv, listed_days, seed_static_industry=False
    )
    assert float(pit_feats_shocked["pit_pead_ret_5d"].loc[next_trading_day, "SH600001"]) == float(
        pit_feats["pit_pead_ret_5d"].loc[next_trading_day, "SH600001"]
    )

    # After > 40 calendar days from notice_day: PEAD return resets to 0.0 and active is 0.0
    late_day = cal[-1]  # ~80+ calendar days after notice_day
    assert (late_day - notice_day).days > 40
    assert float(pit_feats["pit_pead_active"].loc[late_day, "SH600001"]) == 0.0
    assert float(pit_feats["pit_pead_ret_5d"].loc[late_day, "SH600001"]) == 0.0


def test_pit_comparative_overwrite_recovery() -> None:
    """Verify EastMoney +1yr comparative UPDATE_DATE recovery & statutory fallback."""
    code_map = {"600001": "SH600001"}
    # Simulate: 20221231 overwritten to 2024-04-20 (which is 20231231's true notice date!),
    # 20231231 overwritten to 2025-04-22 (20241231's true notice date),
    # 20241231 not yet overwritten (2025-04-22).
    yjbb_by_q = {
        "20221231": pd.DataFrame([_make_yjbb_row("600001", "2024-04-20")]),
        "20231231": pd.DataFrame([_make_yjbb_row("600001", "2025-04-22")]),
        "20241231": pd.DataFrame([_make_yjbb_row("600001", "2025-04-22")]),
    }
    filings, stats = recover_pit_notice_dates(yjbb_by_q, code_map)
    by_q = filings.set_index("quarter")["notice_date"]

    assert by_q["20221231"] == pd.Timestamp("2023-05-01")  # statutory fallback (no 20211231 available)
    assert by_q["20231231"] == pd.Timestamp("2024-04-20")  # recovered from 20221231 comparative UPDATE_DATE
    assert by_q["20241231"] == pd.Timestamp("2025-04-22")  # exact curr_yjbb
    assert stats["source_counts"]["statutory_fallback"] == 1
    assert stats["source_counts"]["prev_q_comparative"] == 1
    assert stats["source_counts"]["curr_yjbb"] == 1


def test_pit_same_day_annual_q1_and_causal_industry_update(tmp_path: Path) -> None:
    """Same-day Annual + Q1 chooses Q1; delayed older quarter never overwrites newer; industry updates causally."""
    cal = pd.bdate_range("2025-04-15", periods=40)
    codes = ["SH600001"]
    yjbb_dir = tmp_path / "yjbb"
    yjbb_dir.mkdir()

    # Both 20241231 and 20250331 announced on 2025-04-25; 20250331 has bps=9.0 vs 20241231 bps=5.0
    pd.DataFrame([_make_yjbb_row("600001", "2025-04-25", industry="汽车零部件", bps=5.0)]).to_parquet(
        yjbb_dir / "20241231.parquet", index=False
    )
    pd.DataFrame([_make_yjbb_row("600001", "2025-04-25", industry="汽车零部件", bps=9.0)]).to_parquet(
        yjbb_dir / "20250331.parquet", index=False
    )
    # Suppose 20250630 is announced on 2025-05-15 with an industry reclassification to "半导体"
    # (within valid window? Wait: rpt_dt=2025-06-30 so use 2025-07-10 on a longer calendar!)
    cal_long = pd.bdate_range("2025-04-15", periods=90)
    pd.DataFrame([_make_yjbb_row("600001", "2025-07-10", industry="半导体", bps=11.0)]).to_parquet(
        yjbb_dir / "20250630.parquet", index=False
    )

    ones = pd.DataFrame(10.0, index=cal_long, columns=codes, dtype="float32")
    mv = pd.DataFrame(2e9, index=cal_long, columns=codes, dtype="float32")
    ld = pd.DataFrame(1500, index=cal_long, columns=codes, dtype="int32")

    pit_feats, _fr, ind_map, id2nm, _nd, rep_df, _aud = build_pit_fundamental_and_industry_panels(
        cal_long, codes, yjbb_dir, ones, ones, mv, ld, seed_static_industry=True
    )
    nm2id = {v: k for k, v in id2nm.items()}

    # On 2025-04-28 (first trading day strictly > 2025-04-25): Q1 (2025-03-31, bps=9.0) wins over Annual (bps=5.0)
    d_after_q1 = cal_long[cal_long > pd.Timestamp("2025-04-25")][0]
    assert rep_df.loc[d_after_q1, "SH600001"] == pd.Timestamp("2025-03-31")
    assert np.isclose(pit_feats["pit_bp"].loc[d_after_q1, "SH600001"], 9.0 / 10.0, atol=1e-5)

    # [P1-N3] Strict truncation invariance: before first in-window disclosure (2025-04-25), industry is -1;
    # becomes "汽车零部件" strictly after 2025-04-25, holds through 2025-07-10, and switches strictly AFTER 2025-07-10!
    assert int(ind_map.loc[pd.Timestamp("2025-04-15"), "SH600001"]) == -1
    assert int(ind_map.loc[d_after_q1, "SH600001"]) == nm2id["汽车零部件"]
    assert int(ind_map.loc[pd.Timestamp("2025-07-10"), "SH600001"]) == nm2id["汽车零部件"]
    d_after_q2 = cal_long[cal_long > pd.Timestamp("2025-07-10")][0]
    assert int(ind_map.loc[d_after_q2, "SH600001"]) == nm2id["半导体"]


# ---------------------------------------------------------------------------
# 2. Zero Look-Ahead Perturbation Test Across ALL 106 Features & 32 Regime Cols
# ---------------------------------------------------------------------------
def test_zero_lookahead_all_features_and_regime(tmp_path: Path) -> None:
    """Perturbing all data strictly after T_cut MUST NOT change any feature or regime value at t <= T_cut."""
    syn = _make_synthetic_market(n_days=160, n_stocks=36, seed=7)
    cal, codes = syn["cal"], syn["codes"]
    t_cut = 110
    cut_date = cal[t_cut]

    # Create synthetic yjbb with 2 filings: one before t_cut, one after t_cut
    yjbb_dir = tmp_path / "yjbb"
    yjbb_dir.mkdir()
    inds = ["半导体", "汽车零部件", "软件开发", "化学制品"]
    rows_q1 = [
        _make_yjbb_row(c[2:], str(cal[30].date()), industry=inds[i % 4], bps=4.0 + i * 0.1, roe=8.0 + i * 0.5)
        for i, c in enumerate(codes)
    ]
    rows_q2 = [
        _make_yjbb_row(c[2:], str(cal[130].date()), industry=inds[i % 4], bps=9.0 + i * 0.2, roe=25.0 + i * 0.5)
        for i, c in enumerate(codes)
    ]
    pd.DataFrame(rows_q1).to_parquet(yjbb_dir / "20211231.parquet", index=False)
    pd.DataFrame(rows_q2).to_parquet(yjbb_dir / "20220630.parquet", index=False)

    def _run_pipeline(mkt: dict) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, dict[str, pd.DataFrame]]:
        adj_open = compute_adj_open(mkt["raw_open"], mkt["raw_close"], mkt["adj_close"])
        raw_vwap, _ = compute_clean_raw_vwap(mkt["amount_yuan"], mkt["vol_shares"], mkt["raw_close"])
        pit_feats, fin_risk, ind_map, id2nm, *_ = build_pit_fundamental_and_industry_panels(
            cal, codes, yjbb_dir, mkt["raw_close"], mkt["adj_close"], mkt["circ_mv"], mkt["listed_days"]
        )
        trad = (mkt["amount_yuan"] > 0) & mkt["circ_mv"].notna() & mkt["adj_close"].notna()
        base_elig = trad & (~mkt["is_st"]) & (mkt["listed_days"] >= 60)
        elig_safe = trad & (~mkt["is_st"]) & (mkt["listed_days"] >= 1095) & (mkt["raw_close"] >= 2.0) & (~fin_risk)
        mv_rk_s = mkt["circ_mv"].where(elig_safe).rank(axis=1, ascending=True, method="first").fillna(999999)
        pool400 = elig_safe & (mv_rk_s <= 20)
        pool1000 = elig_safe & (mv_rk_s <= 30)
        in_train = base_elig

        regime_df, bot1000_ret = build_regime_table(
            cal, mkt["adj_close"], mkt["amount_yuan"], mkt["turn_pct"],
            mkt["limit_up"], mkt["limit_down"], pool400, pool1000, trad, mkt["benchmarks_df"]
        )
        pv = build_price_vol_features(mkt["adj_close"])
        ms = build_microstructure_features(
            mkt["raw_open"], mkt["raw_high"], mkt["raw_low"], mkt["raw_close"],
            adj_open, mkt["adj_close"], raw_vwap, mkt["turn_pct"]
        )
        lq = build_liquidity_size_features(
            mkt["circ_mv"], mkt["raw_close"], mkt["amount_yuan"], mkt["vol_shares"], mkt["turn_pct"], mkt["adj_close"]
        )
        ir = build_industry_rel_features(
            pv, lq, pit_feats, mkt["adj_close"], ind_map, len(id2nm), base_elig, in_train, mkt["circ_mv"], bot1000_ret
        )
        feats = {**pv, **ms, **lq, **pit_feats, **ir}
        targets = build_targets(adj_open, mkt["adj_close"], lq["log_mv"], ind_map, in_train)
        return feats, regime_df, targets

    feats_a, reg_a, tgt_a = _run_pipeline(syn)

    # Heavily shock ALL series strictly AFTER t_cut (t >= t_cut + 1)
    syn_b = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in syn.items()}
    for k in ["raw_open", "raw_close", "raw_high", "raw_low", "adj_close", "vol_shares", "amount_yuan", "turn_pct", "circ_mv"]:
        syn_b[k].iloc[t_cut + 1:] = syn_b[k].iloc[t_cut + 1:] * 4.5 + 17.0
    bm_b = syn["benchmarks_df"].copy()
    bm_b.loc[bm_b["date"] > cut_date, "close"] *= 3.0
    syn_b["benchmarks_df"] = bm_b

    feats_b, reg_b, tgt_b = _run_pipeline(syn_b)

    assert len(feats_a) == len(ALL_FEATURES) == 106
    for fn in ALL_FEATURES:
        va = feats_a[fn].iloc[: t_cut + 1].values
        vb = feats_b[fn].iloc[: t_cut + 1].values
        np.testing.assert_allclose(va, vb, rtol=0.0, atol=0.0, equal_nan=True, err_msg=f"Look-ahead leak in feature {fn}!")

    assert list(reg_a.columns) == REGIME_COLS
    for rc_col in REGIME_COLS:
        va = reg_a[rc_col].iloc[: t_cut + 1].values
        vb = reg_b[rc_col].iloc[: t_cut + 1].values
        np.testing.assert_allclose(va, vb, rtol=0.0, atol=0.0, equal_nan=True, err_msg=f"Look-ahead leak in regime {rc_col}!")

    # Per-date target neutralization independence: dates <= t_cut - 15 (whose 10d future ends <= t_cut) MUST be identical!
    safe_t = t_cut - 15
    for tn in TARGET_COLS:
        va = tgt_a[tn].iloc[: safe_t + 1].values
        vb = tgt_b[tn].iloc[: safe_t + 1].values
        np.testing.assert_allclose(va, vb, rtol=0.0, atol=0.0, equal_nan=True, err_msg=f"Cross-date leak in target {tn}!")


# ---------------------------------------------------------------------------
# 3. Target Exact Horizon Alignment & Neutralization Math
# ---------------------------------------------------------------------------
def test_target_exact_alignment_and_neutralization() -> None:
    syn = _make_synthetic_market(n_days=50, n_stocks=30, seed=99)
    cal, codes = syn["cal"], syn["codes"]
    adj_open = compute_adj_open(syn["raw_open"], syn["raw_close"], syn["adj_close"])
    log_mv = np.log(syn["circ_mv"].clip(lower=1e7)).astype("float32")
    ind_map = pd.DataFrame(
        np.tile(np.arange(30, dtype=np.int16) % 3, (len(cal), 1)),
        index=cal,
        columns=codes,
    )
    in_train = pd.DataFrame(True, index=cal, columns=codes, dtype=bool)
    targets = build_targets(adj_open, syn["adj_close"], log_mv, ind_map, in_train)

    t = 10
    np.testing.assert_allclose(
        targets["y_1d_open"].iloc[t].values,
        (adj_open.iloc[t + 2] / adj_open.iloc[t + 1] - 1.0).values,
        rtol=1e-5, atol=1e-6,
    )
    np.testing.assert_allclose(
        targets["y_3d_open"].iloc[t].values,
        (adj_open.iloc[t + 4] / adj_open.iloc[t + 1] - 1.0).values,
        rtol=1e-5, atol=1e-6,
    )
    np.testing.assert_allclose(
        targets["y_5d_open"].iloc[t].values,
        (adj_open.iloc[t + 6] / adj_open.iloc[t + 1] - 1.0).values,
        rtol=1e-5, atol=1e-6,
    )
    np.testing.assert_allclose(
        targets["y_10d_open"].iloc[t].values,
        (adj_open.iloc[t + 11] / adj_open.iloc[t + 1] - 1.0).values,
        rtol=1e-5, atol=1e-6,
    )
    np.testing.assert_allclose(
        targets["y_5d_close"].iloc[t].values,
        (syn["adj_close"].iloc[t + 6] / syn["adj_close"].iloc[t + 1] - 1.0).values,
        rtol=1e-5, atol=1e-6,
    )
    # Last days have NaN targets (no future prices)
    assert targets["y_1d_open"].iloc[-1].isna().all()
    assert targets["y_1d_open"].iloc[-2].isna().all()
    assert targets["y_10d_open"].iloc[-11:].isna().all().all()

    # Industry medians of szneut on date t MUST be ~0 (every industry has 10 >= 3 stocks)
    neut_t = targets["y_3d_open_szneut"].iloc[t].values
    for ind_id in [0, 1, 2]:
        m = ind_map.iloc[t].values == ind_id
        assert abs(float(np.median(neut_t[m]))) < 1e-5

    # Soft target is exact 0.5*cs_z(y_3d_open_w) + 0.5*cs_z(y_3d_open_szneut) -> zero mean
    soft_t = targets["y_3d_open_soft"].iloc[t].values
    assert abs(float(np.mean(soft_t))) < 1e-5


# ---------------------------------------------------------------------------
# 4. Clean raw_vwap Ratio Guard Sanity
# ---------------------------------------------------------------------------
def test_raw_vwap_ratio_guard() -> None:
    cal = pd.bdate_range("2024-01-02", periods=5)
    codes = ["SH600001", "SZ000001"]
    raw_close = pd.DataFrame([[10.0, 20.0]] * 5, index=cal, columns=codes, dtype="float32")
    vol_shares = pd.DataFrame(
        [
            [1000.0, 1000.0],  # normal
            [0.0, 1000.0],     # zero vol -> NaN
            [1000.0, 1000.0],  # ratio 0.70 (too low -> masked)
            [1000.0, 1000.0],  # ratio 1.30 (too high -> masked)
            [1000.0, 1000.0],  # boundary 0.75 & 1.25 -> valid
        ],
        index=cal,
        columns=codes,
        dtype="float32",
    )
    amount_yuan = pd.DataFrame(
        [
            [10100.0, 19800.0],
            [10000.0, 20000.0],
            [7000.0, 20000.0],
            [13000.0, 20000.0],
            [7500.0, 25000.0],
        ],
        index=cal,
        columns=codes,
        dtype="float32",
    )
    vwap, stats = compute_clean_raw_vwap(amount_yuan, vol_shares, raw_close)
    assert np.isclose(vwap.iloc[0, 0], 10.1, atol=1e-5)
    assert pd.isna(vwap.iloc[1, 0])
    assert pd.isna(vwap.iloc[2, 0])  # ratio 0.70 masked
    assert pd.isna(vwap.iloc[3, 0])  # ratio 1.30 masked
    assert np.isclose(vwap.iloc[4, 0], 7.5, atol=1e-5)
    assert np.isclose(vwap.iloc[4, 1], 25.0, atol=1e-5)
    assert stats["outliers_masked"] == 2
    assert stats["clean_ratio_min"] >= 0.75
    assert stats["clean_ratio_max"] <= 1.25


# ---------------------------------------------------------------------------
# 5. Board-Aware Open-Limit Masks & Ex-Dividend Corporate Action Guard
# ---------------------------------------------------------------------------
def test_board_aware_open_limit_masks_and_exdiv_guard() -> None:
    cal = pd.DatetimeIndex(["2020-08-20", "2020-08-21", "2020-08-24", "2020-08-25"])
    codes = ["SH600001", "SZ000001", "SZ300001", "SH688001"]
    assert [code_to_board(c) for c in codes] == [0, 0, 1, 2]

    is_st = pd.DataFrame(False, index=cal, columns=codes, dtype=bool)
    is_st["SZ000001"] = True  # Main Board ST -> 5%

    lim_pct = compute_board_limit_pct(cal, codes, is_st)
    assert np.isclose(lim_pct.loc["2020-08-21", "SH600001"], 0.10)
    assert np.isclose(lim_pct.loc["2020-08-21", "SZ000001"], 0.05)
    assert np.isclose(lim_pct.loc["2020-08-21", "SZ300001"], 0.10)  # pre-reform ChiNext
    assert np.isclose(lim_pct.loc["2020-08-24", "SZ300001"], 0.20)  # reform day ChiNext!
    assert np.isclose(lim_pct.loc["2020-08-21", "SH688001"], 0.20)  # STAR always 20%

    raw_close = pd.DataFrame(
        [
            [10.0, 10.0, 10.0, 10.0],
            [10.0, 10.0, 10.0, 10.0],
            [10.0, 10.0, 10.0, 10.0],
            [5.0,  10.0, 10.0, 10.0],  # 2-for-1 split on SH600001 on 2020-08-25!
        ],
        index=cal,
        columns=codes,
        dtype="float32",
    )
    adj_close = pd.DataFrame(10.0, index=cal, columns=codes, dtype="float32")  # unchanged on split day!
    raw_open = pd.DataFrame(
        [
            [10.0,  10.0,  10.0,  10.0],
            [11.0,  10.5,  11.0,  11.5],  # 2020-08-21: Main+10%(up), ST+5%(up), ChiNext+10%(up), STAR+15%(NOT up)
            [9.0,   9.5,   11.2,  12.0],  # 2020-08-24: Main-10%(dn), ST-5%(dn), ChiNext+12%(NOT up under 20%), STAR+20%(up)
            [5.0,   10.0,  8.0,   8.0],   # 2020-08-25: SH600001 split (-50% raw, 0% adj -> NOT dn!), ChiNext-20%(dn), STAR-20%(dn)
        ],
        index=cal,
        columns=codes,
        dtype="float32",
    )
    adj_open = compute_adj_open(raw_open, raw_close, adj_close)
    amt = pd.DataFrame(1e8, index=cal, columns=codes, dtype="float32")

    lu, ld = compute_open_limit_masks(raw_open, raw_close, adj_open, adj_close, amt, lim_pct)

    # 2020-08-21 (pre-reform)
    assert bool(lu.loc["2020-08-21", "SH600001"]) is True
    assert bool(lu.loc["2020-08-21", "SZ000001"]) is True
    assert bool(lu.loc["2020-08-21", "SZ300001"]) is True
    assert bool(lu.loc["2020-08-21", "SH688001"]) is False

    # 2020-08-24 (ChiNext 20% reform)
    assert bool(ld.loc["2020-08-24", "SH600001"]) is True
    assert bool(ld.loc["2020-08-24", "SZ000001"]) is True
    assert bool(lu.loc["2020-08-24", "SZ300001"]) is False
    assert bool(lu.loc["2020-08-24", "SH688001"]) is True

    # 2020-08-25 (2-for-1 split ex-div guard on SH600001!)
    assert bool(ld.loc["2020-08-25", "SH600001"]) is False
    assert bool(ld.loc["2020-08-25", "SZ300001"]) is True
    assert bool(ld.loc["2020-08-25", "SH688001"]) is True


def test_pit_fin_risk_redline_and_build_all_synthetic(tmp_path: Path) -> None:
    """Verify exact New Nine Articles PIT fin-risk redline AND full end-to-end build_all() on synthetic cache."""
    syn = _make_synthetic_market(n_days=90, n_stocks=24, seed=42)
    cal, codes = syn["cal"], syn["codes"]
    cache_dir = tmp_path / "cache"
    pdir = cache_dir / "panels"
    yjbb_dir = cache_dir / "yjbb"
    out_dir = tmp_path / "out"
    pdir.mkdir(parents=True)
    yjbb_dir.mkdir(parents=True)

    for k in [
        "raw_open", "raw_close", "raw_high", "raw_low", "adj_close",
        "vol_shares", "turn_pct", "amount_yuan", "circ_mv",
        "is_st", "limit_up", "limit_down", "listed_days",
    ]:
        syn[k].to_parquet(pdir / f"{k}.parquet")
    syn["benchmarks_df"].to_parquet(cache_dir / "benchmarks.parquet", index=False)

    # Stock 0: negative BPS -> fin_risk True
    # Stock 1: np < 0 & rev < 3e8 -> fin_risk True
    # Stock 2: np < 0 & rev >= 3e8 -> fin_risk False
    # Stock 3+: profitable -> fin_risk False
    notice_d = str(cal[15].date())
    rows = []
    for i, c in enumerate(codes):
        if i == 0:
            rows.append(_make_yjbb_row(c[2:], notice_d, industry="半导体", bps=-0.5, np_val=1e7, rev=5e8))
        elif i == 1:
            rows.append(_make_yjbb_row(c[2:], notice_d, industry="半导体", bps=3.0, np_val=-2e7, rev=2e8))
        elif i == 2:
            rows.append(_make_yjbb_row(c[2:], notice_d, industry="软件开发", bps=3.0, np_val=-2e7, rev=5e8))
        else:
            rows.append(_make_yjbb_row(c[2:], notice_d, industry="软件开发" if i % 2 == 0 else "汽车零部件", bps=5.0, np_val=5e7, rev=8e8))
    pd.DataFrame(rows).to_parquet(yjbb_dir / "20211231.parquet", index=False)

    meta = build_all(cache_dir=cache_dir, out_dir=out_dir)
    assert meta["schema"]["feature_count"] == 106
    assert meta["causality_and_pit_audit"]["pit_audit"]["same_day_or_future_notice_leaks"] == 0

    pfr = pd.read_parquet(out_dir / "exec_aux_panels" / "exact_pit_fin_risk.parquet")
    # Same day as notice_d -> still False for all!
    assert not pfr.iloc[15].any()
    # Strictly after notice_d -> exact redline triggers for stocks 0 and 1 ONLY!
    assert bool(pfr.iloc[16][codes[0]]) is True
    assert bool(pfr.iloc[16][codes[1]]) is True
    assert bool(pfr.iloc[16][codes[2]]) is False
    assert bool(pfr.iloc[16][codes[3]]) is False

    ds = pd.read_parquet(out_dir / "small_cap_v2_dataset.parquet")
    assert list(ds.columns) == META_MASK_COLS + ALL_FEATURES + TARGET_COLS
    assert ds["date"].is_monotonic_increasing
    # Stocks 0 and 1 on day 16 must have pit_fin_risk == True and elig_safe == False
    d16 = ds[ds["date"] == cal[16]].set_index("code")
    assert bool(d16.loc[codes[0], "pit_fin_risk"]) is True
    assert bool(d16.loc[codes[0], "elig_safe"]) is False
    assert bool(d16.loc[codes[1], "pit_fin_risk"]) is True
    assert bool(d16.loc[codes[1], "elig_safe"]) is False
    assert bool(d16.loc[codes[2], "pit_fin_risk"]) is False


# ---------------------------------------------------------------------------
# 6. Materialized Production Artifacts Integrity & Schema Verification
# ---------------------------------------------------------------------------
@pytest.mark.skipif(
    not (DEFAULT_OUT_DIR / "small_cap_v2_dataset.parquet").exists(),
    reason="Materialized small_cap_v2_cache artifacts not built yet",
)
def test_materialized_schema_and_audit() -> None:
    meta_path = DEFAULT_OUT_DIR / "small_cap_v2_meta.json"
    dataset_path = DEFAULT_OUT_DIR / "small_cap_v2_dataset.parquet"
    regime_path = DEFAULT_OUT_DIR / "small_cap_v2_regime.parquet"
    aux_dir = DEFAULT_OUT_DIR / "exec_aux_panels"

    assert meta_path.exists()
    assert dataset_path.exists()
    assert regime_path.exists()
    for aux_name in ["adj_open", "limit_up_open", "limit_down_open", "exact_pit_fin_risk", "industry_map"]:
        assert (aux_dir / f"{aux_name}.parquet").exists()

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["schema"]["feature_count"] == 106
    assert len(LEGACY_BASE42_FEATURES) == 42
    assert meta["causality_and_pit_audit"]["pit_audit"]["same_day_or_future_notice_leaks"] == 0
    assert meta["causality_and_pit_audit"]["pit_audit"]["report_after_notice_violations"] == 0
    assert meta["causality_and_pit_audit"]["vwap_audit"]["clean_ratio_min"] >= 0.75
    assert meta["causality_and_pit_audit"]["vwap_audit"]["clean_ratio_max"] <= 1.25

    import pyarrow.parquet as pq

    schema = pq.read_schema(dataset_path)
    assert schema.names == META_MASK_COLS + ALL_FEATURES + TARGET_COLS

    # Load subset of columns for fast strict checks across all rows
    check_cols = META_MASK_COLS + TARGET_COLS
    df_meta = pd.read_parquet(dataset_path, columns=check_cols)
    assert len(df_meta) == meta["dataset_shape"][0]
    assert df_meta["date"].is_monotonic_increasing
    assert not df_meta.duplicated(subset=["date", "code"]).any()

    # Every row in dataset MUST satisfy in_train2000 == True, non-ST, listed >= 60
    assert df_meta["in_train2000"].all()
    assert (~df_meta["is_st"]).all()
    assert (df_meta["listed_days"] >= 60).all()
    assert set(df_meta["board"].unique()).issubset({0, 1, 2})

    # Subset inclusions: in_bot400 <= in_bot800 <= in_bot1500 <= elig_safe
    assert (df_meta["in_bot400"] <= df_meta["in_bot800"]).all()
    assert (df_meta["in_bot800"] <= df_meta["in_bot1500"]).all()
    assert (df_meta["in_bot1500"] <= df_meta["elig_safe"]).all()

    # Check feature dtypes & finiteness on a stratified slice (first/mid/last 200k rows)
    feat_sample = pd.read_parquet(dataset_path, columns=ALL_FEATURES)
    for fn in ALL_FEATURES:
        assert feat_sample[fn].dtype == np.float32, f"Feature {fn} dtype is {feat_sample[fn].dtype}, expected float32"
        assert not np.isinf(feat_sample[fn].values).any(), f"Inf found in materialized feature {fn}"


@pytest.mark.skipif(
    not (DEFAULT_OUT_DIR / "small_cap_v2_dataset.parquet").exists(),
    reason="Materialized small_cap_v2_cache artifacts not built yet",
)
def test_materialized_exec_aux_panels_and_target_spotcheck() -> None:
    raw_close = pd.read_parquet(DEFAULT_CACHE_DIR / "panels" / "raw_close.parquet")
    adj_close = pd.read_parquet(DEFAULT_CACHE_DIR / "panels" / "adj_close.parquet")
    aux_dir = DEFAULT_OUT_DIR / "exec_aux_panels"

    expected_idx = pd.DatetimeIndex(pd.to_datetime(raw_close.index)).sort_values()
    expected_cols = sorted(raw_close.columns.tolist())

    adj_open = pd.read_parquet(aux_dir / "adj_open.parquet")
    lu_open = pd.read_parquet(aux_dir / "limit_up_open.parquet")
    ld_open = pd.read_parquet(aux_dir / "limit_down_open.parquet")
    pfr = pd.read_parquet(aux_dir / "exact_pit_fin_risk.parquet")
    ind_map = pd.read_parquet(aux_dir / "industry_map.parquet")

    aux_idx = pd.DatetimeIndex(pd.to_datetime(adj_open.index)).sort_values()
    aux_cols = list(adj_open.columns)
    assert len(aux_idx) > 0 and len(aux_idx) <= len(expected_idx)
    assert aux_idx.equals(expected_idx[: len(aux_idx)])
    # Live host panels and materialized exec_aux_panels may drift slightly between rebuilds;
    # enforce bounded universe drift while keeping strict cross-panel alignment across all 5 aux panels.
    col_sym_diff = set(aux_cols).symmetric_difference(expected_cols)
    assert len(col_sym_diff) <= max(50, int(0.02 * len(expected_cols))), f"Excessive aux column drift: {sorted(col_sym_diff)[:10]}"

    for name, df in [
        ("adj_open", adj_open),
        ("limit_up_open", lu_open),
        ("limit_down_open", ld_open),
        ("exact_pit_fin_risk", pfr),
        ("industry_map", ind_map),
    ]:
        assert df.index.equals(aux_idx), f"{name} index mismatch!"
        assert list(df.columns) == aux_cols, f"{name} columns mismatch!"

    assert lu_open.dtypes.unique().tolist() == [np.dtype("bool")]
    assert ld_open.dtypes.unique().tolist() == [np.dtype("bool")]
    assert pfr.dtypes.unique().tolist() == [np.dtype("bool")]
    assert ind_map.dtypes.unique().tolist() == [np.dtype("int16")]
    assert int(ind_map.values.min()) >= -1

    # Verify regime table schema & 2020-2026 completeness (regime is built during dataset build, so it is a prefix of live panels)
    regime = pd.read_parquet(DEFAULT_OUT_DIR / "small_cap_v2_regime.parquet")
    assert len(regime) > 0 and len(regime) <= len(expected_idx)
    assert regime.index.equals(expected_idx[:len(regime)])
    assert list(regime.columns) == REGIME_COLS
    assert not np.isinf(regime.values).any()
    reg_2020_26 = regime.loc["2020-01-01":]
    assert reg_2020_26.notna().all().all(), f"NaNs found in 2020-2026 regime: {reg_2020_26.isna().sum().to_dict()}"

    # Spot-check materialized targets & T+1 open-limit masks against full panels
    spot_cols = [
        "date", "code", "y_1d_open", "y_3d_open", "y_5d_open", "y_10d_open", "y_5d_close",
        "is_limit_up_t1_open", "is_limit_down_t1_open",
    ]
    ds = pd.read_parquet(DEFAULT_OUT_DIR / "small_cap_v2_dataset.parquet", columns=spot_cols)
    sample = ds[(ds["date"] >= "2023-03-01") & (ds["date"] <= "2023-03-10")].head(50)
    assert len(sample) == 50

    adj_close = adj_close.reindex(index=aux_idx, columns=aux_cols)
    for row in sample.itertuples(index=False):
        t = aux_idx.get_loc(pd.Timestamp(row.date))
        c = row.code
        ao_t1 = float(adj_open.iloc[t + 1][c])
        ac_t1 = float(adj_close.iloc[t + 1][c])
        if np.isfinite(row.y_1d_open):
            assert np.isclose(row.y_1d_open, float(adj_open.iloc[t + 2][c]) / ao_t1 - 1.0, atol=1e-5)
        if np.isfinite(row.y_3d_open):
            assert np.isclose(row.y_3d_open, float(adj_open.iloc[t + 4][c]) / ao_t1 - 1.0, atol=1e-5)
        if np.isfinite(row.y_5d_open):
            assert np.isclose(row.y_5d_open, float(adj_open.iloc[t + 6][c]) / ao_t1 - 1.0, atol=1e-5)
        if np.isfinite(row.y_10d_open):
            assert np.isclose(row.y_10d_open, float(adj_open.iloc[t + 11][c]) / ao_t1 - 1.0, atol=1e-5)
        if np.isfinite(row.y_5d_close):
            assert np.isclose(row.y_5d_close, float(adj_close.iloc[t + 6][c]) / ac_t1 - 1.0, atol=1e-5)
        assert bool(row.is_limit_up_t1_open) == bool(lu_open.iloc[t + 1][c])
        assert bool(row.is_limit_down_t1_open) == bool(ld_open.iloc[t + 1][c])


def test_build_pit_filters_first_notice_dates_parquet_and_prefers_ledger(tmp_path: Path) -> None:
    """P0-Q2 regression: yjbb/first_notice_dates.parquet must not crash glob and must override overwritten notice dates."""
    yjbb_dir = tmp_path / "yjbb"
    yjbb_dir.mkdir(parents=True)

    # Quarter 20250930 has EastMoney +1yr overwritten 最新公告日期 (2026-10-28, outside valid window -> would fall back to 2025-11-01)
    pd.DataFrame(
        [
            {
                "股票代码": "600001",
                "最新公告日期": "2026-10-28",
                "每股收益": 0.5,
                "营业总收入-营业总收入": 6e8,
                "营业总收入-同比增长": 10.0,
                "营业总收入-季度环比增长": 5.0,
                "净利润-净利润": 5e7,
                "净利润-同比增长": 12.0,
                "净利润-季度环比增长": 3.0,
                "每股净资产": 4.0,
                "净资产收益率": 11.0,
                "每股经营现金流量": 0.6,
                "销售毛利率": 30.0,
                "所处行业": "银行",
            }
        ]
    ).to_parquet(yjbb_dir / "20250930.parquet", index=False)

    # Non-YYYYMMDD ledger file in the SAME directory (previously crashed with KeyError: '股票代码')
    pd.DataFrame(
        [{"code": "SH600001", "quarter": "20250930", "first_notice_date": "2025-10-20"}]
    ).to_parquet(yjbb_dir / "first_notice_dates.parquet", index=False)

    cal = pd.bdate_range("2025-10-15", "2025-11-05")
    codes = ["SH600001"]
    px = pd.DataFrame(10.0, index=cal, columns=codes, dtype="float32")
    mv = pd.DataFrame(2e9, index=cal, columns=codes, dtype="float32")
    ld = pd.DataFrame(1500, index=cal, columns=codes, dtype="int32")

    feats, _, _, _, notice_panel, _, stats = build_pit_fundamental_and_industry_panels(
        cal=cal,
        codes=codes,
        yjbb_dir=yjbb_dir,
        raw_close=px,
        adj_close=px,
        circ_mv=mv,
        listed_days=ld,
    )
    assert stats["source_counts"]["first_notice_ledger"] == 1
    # Strict NOTICE_DATE < trade_date: 2025-10-20 still NaN, 2025-10-21 effective (before statutory 2025-11-01!)
    assert pd.isna(notice_panel.loc[pd.Timestamp("2025-10-20"), "SH600001"])
    assert pd.Timestamp(notice_panel.loc[pd.Timestamp("2025-10-21"), "SH600001"]) == pd.Timestamp("2025-10-20")
    assert np.isfinite(feats["pit_bp"].loc[pd.Timestamp("2025-10-21"), "SH600001"])


def test_seed_static_industry_uses_earliest_only_and_never_pulls_post_window_future(tmp_path: Path) -> None:
    """[M-3] small_cap_v2 seed_static_industry fills pre-first-filing gap ONLY with earliest disclosure,
    never overwrites historical disclosures, and never pulls post-window future filings backward."""
    yjbb_dir = tmp_path / "yjbb_ind"
    yjbb_dir.mkdir(parents=True)

    # SH600001: earliest disclosure 2025-04-20 ("煤炭"), later switches to "半导体" on 2025-10-20 (effective 2025-10-21)
    # SH600002: only disclosure is 2025-12-20 (strictly after cal[-1]=2025-11-05!) -> must remain -1!
    pd.DataFrame(
        [
            {
                "股票代码": "600001",
                "最新公告日期": "2025-04-20",
                "每股收益": 0.4,
                "营业总收入-营业总收入": 4e8,
                "营业总收入-同比增长": 5.0,
                "营业总收入-季度环比增长": 2.0,
                "净利润-净利润": 4e7,
                "净利润-同比增长": 8.0,
                "净利润-季度环比增长": 1.0,
                "每股净资产": 3.5,
                "净资产收益率": 9.0,
                "每股经营现金流量": 0.5,
                "销售毛利率": 28.0,
                "所处行业": "煤炭",
            }
        ]
    ).to_parquet(yjbb_dir / "20241231.parquet", index=False)

    pd.DataFrame(
        [
            {
                "股票代码": "600001",
                "最新公告日期": "2025-10-20",
                "每股收益": 0.6,
                "营业总收入-营业总收入": 6e8,
                "营业总收入-同比增长": 15.0,
                "营业总收入-季度环比增长": 4.0,
                "净利润-净利润": 6e7,
                "净利润-同比增长": 18.0,
                "净利润-季度环比增长": 3.0,
                "每股净资产": 4.2,
                "净资产收益率": 12.0,
                "每股经营现金流量": 0.7,
                "销售毛利率": 35.0,
                "所处行业": "半导体",
            },
            {
                "股票代码": "600002",
                "最新公告日期": "2025-12-20",
                "每股收益": 0.3,
                "营业总收入-营业总收入": 3e8,
                "营业总收入-同比增长": 4.0,
                "营业总收入-季度环比增长": 1.0,
                "净利润-净利润": 3e7,
                "净利润-同比增长": 5.0,
                "净利润-季度环比增长": 1.0,
                "每股净资产": 3.0,
                "净资产收益率": 7.0,
                "每股经营现金流量": 0.4,
                "销售毛利率": 25.0,
                "所处行业": "未来行业",
            },
        ]
    ).to_parquet(yjbb_dir / "20250930.parquet", index=False)

    cal = pd.bdate_range("2025-04-10", "2025-11-05")
    codes = ["SH600001", "SH600002"]
    px = pd.DataFrame(10.0, index=cal, columns=codes, dtype="float32")
    mv = pd.DataFrame(2e9, index=cal, columns=codes, dtype="float32")
    ld = pd.DataFrame(1500, index=cal, columns=codes, dtype="int32")

    _, _, ind_panel, id_to_name, _, _, _ = build_pit_fundamental_and_industry_panels(
        cal=cal,
        codes=codes,
        yjbb_dir=yjbb_dir,
        raw_close=px,
        adj_close=px,
        circ_mv=mv,
        listed_days=ld,
        seed_static_industry=True,
    )
    name_to_id = {v: k for k, v in id_to_name.items()}
    # [P1-N3] Strict truncation invariance: SH600001's first filing is in-window on 2025-04-20 (Sunday),
    # so 2025-04-10..2025-04-18 MUST remain -1 (never backward-filled from in-window future 2025-04-20!).
    assert int(ind_panel.loc[pd.Timestamp("2025-04-10"), "SH600001"]) == -1
    assert int(ind_panel.loc[pd.Timestamp("2025-04-18"), "SH600001"]) == -1
    assert int(ind_panel.loc[pd.Timestamp("2025-04-21"), "SH600001"]) == name_to_id["煤炭"]
    assert int(ind_panel.loc[pd.Timestamp("2025-10-20"), "SH600001"]) == name_to_id["煤炭"]
    # Strictly on 2025-10-21 (notice_date=2025-10-20 < trade_date): switches to "半导体"
    assert int(ind_panel.loc[pd.Timestamp("2025-10-21"), "SH600001"]) == name_to_id["半导体"]
    # SH600002 has only post-window 2025-12-20 filing -> must remain -1 (zero backward future leak!)
    assert (ind_panel["SH600002"] == -1).all()

    # Truncating calendar to 2025-04-18 yields bit-for-bit identical industry panel on 2025-04-10..2025-04-18!
    cal_trunc = cal[cal <= pd.Timestamp("2025-04-18")]
    _, _, ind_trunc, _, _, _, _ = build_pit_fundamental_and_industry_panels(
        cal=cal_trunc,
        codes=codes,
        yjbb_dir=yjbb_dir,
        raw_close=px.loc[cal_trunc],
        adj_close=px.loc[cal_trunc],
        circ_mv=mv.loc[cal_trunc],
        listed_days=ld.loc[cal_trunc],
        seed_static_industry=True,
    )
    pd.testing.assert_frame_equal(ind_panel.loc[cal_trunc], ind_trunc)
