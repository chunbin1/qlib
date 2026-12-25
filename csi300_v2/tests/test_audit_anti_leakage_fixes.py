"""Offline anti-leakage regression tests for CSI 300 V2/V3 PIT industry, ST 5% limit threshold,
and STAR Market ~is_st hard filtering ([H-4], [M-3])."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (REPO_ROOT, REPO_ROOT / "csi300_v2", REPO_ROOT / "star_picker"):
    if str(p) not in sys.path:
        sys.path.append(str(p))


def _ensure_compiled_qlib() -> None:
    """Import pre-compiled qlib from site-packages/editable finder without shadowing by uncompiled worktree ./qlib."""
    if "qlib" in sys.modules:
        try:
            import qlib.data._libs.rolling  # noqa: F401
            return
        except ModuleNotFoundError:
            for mod_k in [k for k in list(sys.modules) if k == "qlib" or k.startswith("qlib.")]:
                sys.modules.pop(mod_k, None)
    repo_str = str(REPO_ROOT)
    removed = [i for i, p in enumerate(sys.path) if p in ("", ".", repo_str)]
    saved = [(i, sys.path[i]) for i in removed]
    for i in reversed(removed):
        sys.path.pop(i)
    try:
        import qlib  # noqa: F401
        import qlib.data._libs.rolling  # noqa: F401
    finally:
        for i, val in saved:
            sys.path.insert(i, val)


def test_csi300_v2_pit_industry_no_2026_backward_broadcast() -> None:
    """[M-3] build_pit_financial_panels must advance industry strictly at notice_date < trade_date,
    using earliest disclosure ONLY for pre-first-filing gap and NEVER broadcasting 2026 inds.iloc[-1]."""
    _ensure_compiled_qlib()
    from csi300_v2.build_dataset import build_strict_pit_fundamental_panels

    cal = pd.bdate_range("2020-01-02", "2026-06-30")
    codes = ["SH600001", "SH600002", "SH600003"]
    rc = pd.DataFrame(10.0, index=cal, columns=codes, dtype="float32")
    ac = pd.DataFrame(20.0, index=cal, columns=codes, dtype="float32")

    # SH600001: disclosed as "煤炭" on 2020-04-20, switched to "半导体" on 2025-04-25 (effective 2025-04-28),
    # and switched again to "人工智能" on 2026-04-28 (effective 2026-04-29).
    # SH600002: no EM filings -> falls back to BaoStock CSRC industry.
    # SH600003: only has a post-window filing on 2026-08-20 -> must NOT leak backward into 2020..2026-06!
    em_df = pd.DataFrame(
        [
            {
                "code": "SH600001",
                "report_date": pd.Timestamp("2019-12-31"),
                "notice_date": pd.Timestamp("2020-04-20"),
                "PUBLISHNAME": "煤炭",
                "BASIC_EPS": 1.0,
                "PARENT_NETPROFIT": 1e9,
                "BPS": 10.0,
                "WEIGHTAVG_ROE": 10.0,
                "XSMLL": 30.0,
                "MGJYXJJE": 1.2,
                "YSTZ": 10.0,
                "SJLTZ": 12.0,
                "SJLHZ": 3.0,
            },
            {
                "code": "SH600001",
                "report_date": pd.Timestamp("2024-12-31"),
                "notice_date": pd.Timestamp("2025-04-25"),
                "PUBLISHNAME": "半导体",
                "BASIC_EPS": 1.5,
                "PARENT_NETPROFIT": 1.5e9,
                "BPS": 12.0,
                "WEIGHTAVG_ROE": 12.5,
                "XSMLL": 40.0,
                "MGJYXJJE": 1.6,
                "YSTZ": 20.0,
                "SJLTZ": 25.0,
                "SJLHZ": 5.0,
            },
            {
                "code": "SH600001",
                "report_date": pd.Timestamp("2025-12-31"),
                "notice_date": pd.Timestamp("2026-04-28"),
                "PUBLISHNAME": "人工智能",
                "BASIC_EPS": 2.0,
                "PARENT_NETPROFIT": 2.0e9,
                "BPS": 14.0,
                "WEIGHTAVG_ROE": 15.0,
                "XSMLL": 50.0,
                "MGJYXJJE": 2.1,
                "YSTZ": 30.0,
                "SJLTZ": 35.0,
                "SJLHZ": 8.0,
            },
            {
                "code": "SH600003",
                "report_date": pd.Timestamp("2026-06-30"),
                "notice_date": pd.Timestamp("2026-08-20"),
                "PUBLISHNAME": "未来行业",
                "BASIC_EPS": 0.5,
                "PARENT_NETPROFIT": 5e8,
                "BPS": 8.0,
                "WEIGHTAVG_ROE": 6.0,
                "XSMLL": 20.0,
                "MGJYXJJE": 0.6,
                "YSTZ": 5.0,
                "SJLTZ": 5.0,
                "SJLHZ": 1.0,
            },
        ]
    )

    _panels, ind_df, _notice_df, _report_df, _stats = build_strict_pit_fundamental_panels(
        em_df,
        codes,
        cal,
        rc,
        ac,
        bs_ind_map={"SH600002": "银行"},
    )

    # [P1-N3] Strict truncation invariance: SH600001's first filing is in-window on 2020-04-20,
    # so 2020-01-02..2020-04-20 MUST remain "UNKNOWN" (never backward-filled from in-window future 2020-04-20!).
    assert ind_df.loc[pd.Timestamp("2020-01-02"), "SH600001"] == "UNKNOWN"
    assert ind_df.loc[pd.Timestamp("2020-04-20"), "SH600001"] == "UNKNOWN"
    assert ind_df.loc[pd.Timestamp("2020-04-21"), "SH600001"] == "煤炭"
    # Truncation invariance check: building [2020-01..2020-03] vs [2020-01..2020-12] sliced to 2020-03 is bit-for-bit identical!
    cal_q1 = cal[cal <= pd.Timestamp("2020-03-31")]
    cal_y1 = cal[cal <= pd.Timestamp("2020-12-31")]
    _, ind_q1, _, _, _ = build_strict_pit_fundamental_panels(
        em_df[em_df["notice_date"] <= pd.Timestamp("2020-03-31")],
        codes,
        cal_q1,
        rc.loc[cal_q1],
        ac.loc[cal_q1],
        bs_ind_map={"SH600002": "银行"},
    )
    _, ind_y1, _, _, _ = build_strict_pit_fundamental_panels(
        em_df[em_df["notice_date"] <= pd.Timestamp("2020-12-31")],
        codes,
        cal_y1,
        rc.loc[cal_y1],
        ac.loc[cal_y1],
        bs_ind_map={"SH600002": "银行"},
    )
    pd.testing.assert_frame_equal(ind_q1, ind_y1.loc[cal_q1])
    # On notice_date=2025-04-25 itself: still strictly "煤炭" (notice_date < trade_date!)
    assert ind_df.loc[pd.Timestamp("2025-04-25"), "SH600001"] == "煤炭"
    # First trading day after 2025-04-25 (Monday 2025-04-28): switches to "半导体"!
    assert ind_df.loc[pd.Timestamp("2025-04-28"), "SH600001"] == "半导体"
    # On notice_date=2026-04-28 itself: still "半导体"; next day 2026-04-29 switches to "人工智能"!
    assert ind_df.loc[pd.Timestamp("2026-04-28"), "SH600001"] == "半导体"
    assert ind_df.loc[pd.Timestamp("2026-04-29"), "SH600001"] == "人工智能"

    # SH600002 falls back cleanly to BaoStock CSRC industry
    assert (ind_df["SH600002"] == "CSRC_银行").all()
    # SH600003 has only post-window 2026-08-20 filing -> stays "UNKNOWN" (zero backward leak!)
    assert (ind_df["SH600003"] == "UNKNOWN").all()


def test_csi300_v3_pit_sector_features_respect_time_varying_industry() -> None:
    """[M-3] compute_pit_sector_features uses day-T PIT industry labels without cross-date contamination."""
    _ensure_compiled_qlib()
    from csi300_v2.build_v3_intraday_features import compute_pit_sector_features

    dts = [pd.Timestamp("2025-04-25"), pd.Timestamp("2025-04-28")]
    insts = ["SH600001", "SH600002", "SH600003"]
    idx = pd.MultiIndex.from_product([dts, insts], names=["datetime", "instrument"])
    ret_1d = pd.Series([0.02, 0.04, 0.10, 0.02, 0.04, 0.10], index=idx, dtype="float32")
    # SH600001 is in "煤炭" with SH600002 on Day 1 (mean=0.03), then switches to "半导体" with SH600003 on Day 2 (mean=0.06)
    ind_s = pd.Series(["煤炭", "煤炭", "半导体", "半导体", "煤炭", "半导体"], index=idx)

    sec = compute_pit_sector_features(ret_1d, ret_1d, ret_1d, ret_1d, ind_s)
    assert float(sec.loc[(dts[0], "SH600001"), "ind_rel_ret_1d"]) == pytest.approx(0.02 - 0.03, abs=1e-6)
    assert float(sec.loc[(dts[1], "SH600001"), "ind_rel_ret_1d"]) == pytest.approx(0.02 - 0.06, abs=1e-6)


def test_csi300_dual_track_st_5pct_limit_threshold_before_2026_07_06() -> None:
    """[H-4] Main Board ST stocks use 5% limit threshold (0.045) before 2026-07-06 and 10% (0.095) from 2026-07-06."""
    from csi300_v2.backtest_dual_track import _board_limit_threshold, build_limit_thresh_matrix

    cal = pd.DatetimeIndex(["2024-05-10", "2026-07-03", "2026-07-06", "2026-07-07"])
    insts = ["SH600001", "SZ000001", "SH688001", "SZ300001"]
    is_st = np.ones((len(cal), len(insts)), dtype=bool)

    mat = build_limit_thresh_matrix(cal, insts, is_st_mat=is_st)
    # Main Board SH600001 & SZ000001 ST: 5% (0.045) strictly before 2026-07-06; 10% (0.095) on/after 2026-07-06
    assert mat[0, 0] == pytest.approx(0.045)
    assert mat[1, 0] == pytest.approx(0.045)
    assert mat[2, 0] == pytest.approx(0.095)
    assert mat[3, 0] == pytest.approx(0.095)
    assert mat[0, 1] == pytest.approx(0.045)
    assert mat[2, 1] == pytest.approx(0.095)
    # STAR SH688001 & ChiNext SZ300001 remain 20% (0.195) even when *ST
    assert np.allclose(mat[:, 2], 0.195)
    assert np.allclose(mat[:, 3], 0.195)
    # Pointwise helper parity
    assert _board_limit_threshold("SH600001", pd.Timestamp("2026-07-03"), is_st=True) == pytest.approx(0.045)
    assert _board_limit_threshold("SH600001", pd.Timestamp("2026-07-06"), is_st=True) == pytest.approx(0.095)
    assert _board_limit_threshold("SH600001", pd.Timestamp("2026-07-03"), is_st=False) == pytest.approx(0.095)


def test_star_picker_recommend_and_export_backtests_hard_filter_is_st() -> None:
    """[H-4] Both star_recommend.py and export_backtests.py enforce hard ~is_st filtering on SH68* *ST stocks."""
    _ensure_compiled_qlib()
    from star_picker.export_backtests import simulate_with_trades
    from star_picker.star_recommend import apply_star_hard_filters, resolve_star_is_st

    # 1) star_recommend.py: resolve_star_is_st (from Tushare namechange) + live vs historical guard + apply_star_hard_filters
    nc_df = pd.DataFrame(
        [
            {"ts_code": "688001.SH", "name": "*ST高分", "start_date": "20240430", "end_date": "20241231"},
            {"ts_code": "688002.SH", "name": "正常科创", "start_date": "20200101", "end_date": None},
        ]
    )
    # Live date (target_ts == now_ts): uncovered SH688003 falls back to live *ST name,
    # AND stale-covered SH688002 (end_date=None normal in namechange) OR-activates from live *ST name!
    st_live = resolve_star_is_st(
        ["SH688001", "SH688002", "SH688003"],
        pd.Timestamp("2024-05-15"),
        names={"SH688001": "已摘帽名", "SH688002": "*ST新戴帽", "SH688003": "*ST实时名"},
        namechange_sources=nc_df,
        now_ts=pd.Timestamp("2024-05-15"),
    )
    assert bool(st_live["SH688001"]) is True   # PIT namechange preserved
    assert bool(st_live["SH688002"]) is True   # [P1-N2] Stale-covered code OR-activates on live day!
    assert bool(st_live["SH688003"]) is True   # Uncovered code falls back to live *ST name on live date

    # Historical replay date (target_ts < now_ts): neither covered SH688002 nor uncovered SH688003
    # may back-project future live *ST names onto 2024-05-15!
    st_hist = resolve_star_is_st(
        ["SH688001", "SH688002", "SH688003"],
        pd.Timestamp("2024-05-15"),
        names={"SH688001": "已摘帽名", "SH688002": "*ST新戴帽", "SH688003": "*ST实时名"},
        namechange_sources=nc_df,
        now_ts=pd.Timestamp("2026-12-25"),
    )
    assert bool(st_hist["SH688001"]) is True   # PIT namechange still accurately flags SH688001
    assert bool(st_hist["SH688002"]) is False  # Zero backward leak from 2026 live name onto stale-covered code!
    assert bool(st_hist["SH688003"]) is False  # Zero backward leak from 2026 live name onto uncovered code!

    raw_df = pd.DataFrame(
        {
            "code": ["SH688001", "SH688002", "SH688003"],
            "is_st": [True, False, True],
            "in_liq30": [True, True, True],
            "in_liq50": [True, True, True],
            "is_mine_safe": [True, True, True],
            "mom60_sharpe": [9.9, 1.5, 8.8],
            "star_plus_score": [9.9, 1.5, 8.8],
        }
    )
    filtered_df, safe30, safe50 = apply_star_hard_filters(raw_df)
    assert list(safe30["code"]) == ["SH688002"]
    assert list(safe50["code"]) == ["SH688002"]
    by_code = filtered_df.set_index("code")
    assert pd.isna(by_code.loc["SH688001", "rank_liq30"])
    assert pd.isna(by_code.loc["SH688001", "rank_star_plus"])
    assert float(by_code.loc["SH688002", "rank_liq30"]) == 1.0
    assert float(by_code.loc["SH688002", "rank_star_plus"]) == 1.0

    # 2) export_backtests.py: simulate_with_trades MUST NEVER buy a *ST STAR stock and MUST force-exit if held stock gets capped
    dates = pd.bdate_range("2023-01-03", periods=15)
    codes = ["SH688001", "SH688002", "SH688003"]
    idx = pd.MultiIndex.from_product([dates, codes], names=["datetime", "instrument"])
    # SH688001 always has the highest signal score, but is *ST from Day 0;
    # SH688002 is normal until Day 5 when it becomes *ST (signal seen on Day 6 rebalance -> sold!).
    sig_vals = []
    for _d in dates:
        sig_vals.extend([10.0, 5.0, 1.0])
    signal = pd.Series(sig_vals, index=idx, dtype="float64")

    ret_mat = pd.DataFrame(0.0, index=dates, columns=codes)
    vol_mat = pd.DataFrame(1e6, index=dates, columns=codes)
    amt_mat = pd.DataFrame(1e8, index=dates, columns=codes)
    px_mat = pd.DataFrame(20.0, index=dates, columns=codes)
    is_st_mat = pd.DataFrame(False, index=dates, columns=codes)
    is_st_mat["SH688001"] = True
    is_st_mat.iloc[5:, 1] = True  # SH688002 becomes *ST on Day 5

    ew_nav = pd.Series(np.linspace(1.0, 1.1, len(dates)), index=dates)
    mkt = {
        "ret": ret_mat,
        "volume": vol_mat,
        "amt": amt_mat,
        "raw_price": px_mat,
        "is_st": is_st_mat,
        "ew_nav": ew_nav,
        "ew_ma20": ew_nav * 0.95,
        "ew_ma60": ew_nav * 0.90,
    }
    spec = {
        "key": "test_star",
        "mode": "buffer",
        "topk": 1,
        "buffer_rank": 2,
        "hold_thresh": 10,
        "rebalance_freq": 1,
        "liq_quantile": 0.0,
        "mine_drop_pct": 0.0,
        "use_regime": False,
    }
    _rep, trades = simulate_with_trades(spec, signal, None, mkt, {c: c for c in codes}, record_trades=True)
    bought_codes = [t["code"] for t in trades if t["action"] == "BUY"]
    sold_st = [t for t in trades if t["action"] == "SELL" and t["code"] == "SH688002"]
    assert "SH688001" not in bought_codes  # *ST stock NEVER bought despite highest score!
    assert "SH688002" in bought_codes      # Bought while healthy on Day 1
    assert len(sold_st) >= 1 and "ST" in sold_st[0]["reason"]  # Force-exited once capped *ST!


def test_p2_1_csi300_resolve_pit_is_st_fuses_panels_and_price_fallback_when_sh_missing(tmp_path: Path) -> None:
    """[P2-1] When disk st_snapshots only has sz_change_name.parquet (missing SSE namechange),
    uncovered SH60* stocks must fuse panels/is_st.parquet AND Main Board one-word ±5% fallback."""
    from csi300_v2.backtest_dual_track import build_limit_thresh_matrix, resolve_pit_is_st_matrix

    cal = pd.bdate_range("2024-05-06", periods=5)
    insts = ["SH600001", "SH600002", "SZ000001"]
    st_dir = tmp_path / "st_snapshots"
    st_dir.mkdir(parents=True)
    # Only SZ namechange exists on disk (no sh_change_name / namechange)!
    pd.DataFrame(
        [{"证券代码": "000001", "变更日期": "2024-05-07", "变更后简称": "*ST深主"}]
    ).to_parquet(st_dir / "sz_change_name.parquet", index=False)

    # Legacy panels/is_st.parquet knows SH600001 is ST on Day 2+, while SH600002 is False there
    panel_st = pd.DataFrame(False, index=cal, columns=insts, dtype=bool)
    panel_st.loc[cal[2]:, "SH600001"] = True
    panel_path = tmp_path / "is_st.parquet"
    panel_st.to_parquet(panel_path)

    # SH600002 prints an exact one-word -5% bar on Day 3 (10.0 -> 9.50)
    ro = pd.DataFrame(10.0, index=cal, columns=insts)
    rh = pd.DataFrame(10.2, index=cal, columns=insts)
    rl = pd.DataFrame(9.8, index=cal, columns=insts)
    rc = pd.DataFrame(10.0, index=cal, columns=insts)
    for px_df in (ro, rh, rl, rc):
        px_df.loc[cal[3], "SH600002"] = 9.50

    st_mat = resolve_pit_is_st_matrix(
        cal,
        insts,
        is_st_panel_path=panel_path,
        raw_open=ro,
        raw_high=rh,
        raw_low=rl,
        raw_close=rc,
        default_st_dir=st_dir,
    )
    lim_mat = build_limit_thresh_matrix(cal, insts, is_st_mat=st_mat)

    # SZ000001 from sz_change_name
    assert bool(st_mat[0, 2]) is False and bool(st_mat[1, 2]) is True
    # SH600001 fused from panels/is_st.parquet (NOT silently all False!)
    assert bool(st_mat[1, 0]) is False and bool(st_mat[2, 0]) is True
    assert lim_mat[2, 0] == pytest.approx(0.045)
    # SH600002 activated via one-word -5% price fallback on Day 3!
    assert bool(st_mat[2, 1]) is False and bool(st_mat[3, 1]) is True
    assert lim_mat[3, 1] == pytest.approx(0.045)
