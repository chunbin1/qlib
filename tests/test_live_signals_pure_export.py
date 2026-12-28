from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cn_limit_lab import live_signals as ls


def test_infer_cn_board_label_covers_all_segments() -> None:
    assert ls.infer_cn_board_label("SH600519", "stock") == "主板"
    assert ls.infer_cn_board_label("SZ000001", "stock") == "主板"
    assert ls.infer_cn_board_label("SZ301192", "stock") == "创业板"
    assert ls.infer_cn_board_label("SH688573", "stock") == "科创板"
    assert ls.infer_cn_board_label("BJ830799", "stock") == "北交所"
    assert ls.infer_cn_board_label("SH511260", "etf") == "ETF"


def test_pure_micro_export_outputs_full_pool_without_demo_holdings(tmp_path: Path) -> None:
    cal = pd.to_datetime(["2026-12-18", "2026-12-21"])
    codes = [f"SZ30{1000 + i:04d}" if i % 2 == 0 else f"SH60{1000 + i:04d}" for i in range(30)]
    sc_np = np.full((2, 30), np.nan, dtype=np.float32)
    el_np = np.zeros((2, 30), dtype=bool)
    hm_np = np.ones((2, 30), dtype=bool)
    pool_mask = np.ones((2, 30), dtype=bool)
    rc_np = np.full((2, 30), 10.0, dtype=np.float32)

    # First 20 are buy_eligible; last 10 are in bot400 but rejected by mine-sweep (buy_eligible=False)
    for d in range(2):
        for i in range(20):
            el_np[d, i] = True
            sc_np[d, i] = float(-20.0 - i * 0.01)
        for i in range(20, 30):
            el_np[d, i] = False
            sc_np[d, i] = np.nan
    # Make one rejected stock also fail hold_safe on 2026-12-21
    hm_np[1, 29] = False

    exp_s = pd.Series([1.0, 0.5], index=cal)
    etf_codes = ["SH518880", "SH511260"]
    etf_w_np = np.array([[0.0, 1.0], [0.6, 0.4]], dtype=np.float32)
    etf_close_np = np.array([[7.5, 136.9], [7.6, 136.8]], dtype=np.float32)

    pure_rows_by_date, def_etfs_by_date = ls.build_pure_ranked_daily_signals_micro(
        cal=cal,
        codes=codes,
        sc_np=sc_np,
        el_np=el_np,
        hm_np=hm_np,
        pool_mask=pool_mask,
        rc_np=rc_np,
        exp_s=exp_s,
        etf_codes=etf_codes,
        etf_w_np=etf_w_np,
        etf_close_np=etf_close_np,
        export_dates=["2026-12-21"],
        names_map={c: f"股票{i}" for i, c in enumerate(codes)},
    )

    assert "2026-12-21" in pure_rows_by_date
    rows = pure_rows_by_date["2026-12-21"]
    stock_rows = [r for r in rows if r["asset_type"] == "stock"]
    etf_rows = [r for r in rows if r["asset_type"] == "etf"]

    # Full 30-stock pool exported (not truncated to 25)
    assert len(stock_rows) == 30
    assert all(float(r["target_weight"]) == 0.0 for r in stock_rows)
    assert all(int(r["rank"]) != 999 for r in stock_rows)

    elig_rows = [r for r in stock_rows if r["buy_eligible"]]
    rej_rows = [r for r in stock_rows if not r["buy_eligible"]]
    assert [int(r["rank"]) for r in elig_rows] == list(range(1, 21))
    assert all(int(r["rank"]) == 0 for r in rej_rows)
    assert all(r["score"] is None for r in rej_rows)
    assert [r for r in rej_rows if r["code"] == codes[29]][0]["hold_safe"] is False

    # Half-stock + half-defensive ETF exposure preserved
    assert len(etf_rows) == 2
    assert round(sum(float(r["target_weight"]) for r in etf_rows), 6) == 0.5

    # Write via _write_strategy_outputs and verify CSV & meta.json
    out_dir = tmp_path / "micro_m2_microsoft_k6_etf"
    names = {**{c: f"股票{i}" for i, c in enumerate(codes)}, **ls.ETF_CN_NAMES}
    ls._write_strategy_outputs(
        "micro_m2_microsoft_k6_etf",
        ls.STRATEGY_SPECS["micro_m2_microsoft_k6_etf"],
        ["2026-12-21"],
        pure_rows_by_date,
        {"2026-12-21": 0.5},
        {"2026-12-21": 0.5},
        names,
        out_dir,
        pool_count_by_date={"2026-12-21": 30},
        eligible_count_by_date={"2026-12-21": 20},
        is_macro_etf=False,
        signal_mode="pure_ranked_signal",
        defensive_etfs_by_date=def_etfs_by_date,
    )

    csv_path = out_dir / "picks_2026-12-21.csv"
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames or ()) == ls.PICKS_CSV_COLUMNS
        csv_rows = list(reader)
    assert len(csv_rows) == 32
    # Stock exposure must stay 0.5000 even though stock target_weight is 0.000000
    assert csv_rows[0]["stock_exposure"] == "0.5000"
    assert csv_rows[0]["def_exposure"] == "0.5000"
    assert csv_rows[0]["board"] == "创业板"
    assert csv_rows[0]["buy_eligible"] == "1"
    assert csv_rows[0]["hold_safe"] == "1"
    assert csv_rows[0]["target_weight"] == "0.000000"
    rej_csv = [r for r in csv_rows if r["code"] == codes[29]][0]
    assert rej_csv["score"] == ""
    assert rej_csv["buy_eligible"] == "0"
    assert rej_csv["hold_safe"] == "0"

    meta = json.loads((out_dir / "picks_2026-12-21.meta.json").read_text(encoding="utf-8"))
    assert meta["signal_schema_version"] == 2
    assert meta["signal_mode"] == "pure_ranked_signal"
    assert meta["target_holdings"] == []
    assert meta["regime"]["stock_exposure"] == 0.5
    assert meta["regime"]["def_exposure"] == 0.5
    assert len(meta["defensive_etfs"]) == 2


def test_pure_star_export_ranks_against_hold_safe_and_includes_industry_id() -> None:
    cal = pd.to_datetime(["2026-12-21"])
    star_cols = ["SH688001", "SH688002", "SH688003", "SH688004"]
    v4_cat_sig = pd.DataFrame([[0.9, 1.5, 0.4, 0.2]], index=cal, columns=star_cols)
    # SH688002 has highest score & hold_ok=True, but buy_elig=False (e.g. ADV < 30M)
    buy_elig = pd.DataFrame([[True, False, True, False]], index=cal, columns=star_cols)
    hold_ok = pd.DataFrame([[True, True, True, False]], index=cal, columns=star_cols)
    rc_df = pd.DataFrame([[20.0, 30.0, 40.0, 10.0]], index=cal, columns=star_cols)
    ind_df = pd.DataFrame([[11, 12, 11, 13]], index=cal, columns=star_cols)
    exp_therm = pd.Series([1.0], index=cal)
    etf_choice = pd.Series(["SH511010"], index=cal)
    etfs = {"SH511010": pd.DataFrame({"raw_close": [105.2]}, index=cal)}

    pure_rows_by_date, def_etfs_by_date = ls.build_pure_ranked_daily_signals_star(
        cal=cal,
        star_cols=star_cols,
        v4_cat_sig=v4_cat_sig,
        buy_elig=buy_elig,
        hold_ok=hold_ok,
        rc_df=rc_df,
        ind_df=ind_df,
        exp_therm=exp_therm,
        etf_choice=etf_choice,
        etfs=etfs,
        export_dates=["2026-12-21"],
        names_map={c: f"科创{c[-3:]}" for c in star_cols},
    )

    rows = pure_rows_by_date["2026-12-21"]
    stock_rows = {r["code"]: r for r in rows if r["asset_type"] == "stock"}
    # SH688004 is neither buy_elig nor hold_ok -> excluded
    assert set(stock_rows.keys()) == {"SH688001", "SH688002", "SH688003"}
    # Ranked against hold_ok: SH688002 (1.5) -> #1, SH688001 (0.9) -> #2, SH688003 (0.4) -> #3
    assert stock_rows["SH688002"]["rank"] == 1
    assert stock_rows["SH688002"]["buy_eligible"] is False
    assert stock_rows["SH688002"]["hold_safe"] is True
    assert stock_rows["SH688002"]["industry_id"] == 12
    assert stock_rows["SH688001"]["rank"] == 2
    assert stock_rows["SH688001"]["buy_eligible"] is True
    assert stock_rows["SH688001"]["industry_id"] == 11
    assert stock_rows["SH688003"]["rank"] == 3
    assert all(r["board"] == "科创板" for r in stock_rows.values())
    assert len(def_etfs_by_date["2026-12-21"]) == 1


def test_cr_r1_spec_and_c3_etf_ffill_and_micro_industry_id() -> None:
    from cn_limit_lab.live_signals import (
        STRATEGY_SPECS,
        build_pure_ranked_daily_signals_micro,
        build_pure_ranked_daily_signals_star,
    )

    assert STRATEGY_SPECS["micro_r1_rule_k6_etf"]["rebalance_period"] == 1
    assert STRATEGY_SPECS["micro_m1_focal_k6_etf"]["rebalance_period"] == 5
    assert STRATEGY_SPECS["micro_m2_microsoft_k6_etf"]["rebalance_period"] == 5

    # C3 ETF price NaN on target_date falls back to prior positive close (not NaN)
    cal = pd.DatetimeIndex(["2026-12-18", "2026-12-21"])
    star_cols = ["688001.SH"]
    v4_cat_sig = pd.DataFrame([[0.8], [0.9]], index=cal, columns=star_cols, dtype="float32")
    buy_elig = pd.DataFrame([[True], [True]], index=cal, columns=star_cols)
    hold_ok = pd.DataFrame([[True], [True]], index=cal, columns=star_cols)
    rc_df = pd.DataFrame([[20.0], [21.0]], index=cal, columns=star_cols)
    ind_df = pd.DataFrame([[11], [11]], index=cal, columns=star_cols)
    exp_therm = pd.Series([0.5, 0.5], index=cal)
    etf_choice = pd.Series(["518880.SH", "518880.SH"], index=cal)
    etfs = {"518880.SH": pd.DataFrame({"raw_close": [6.123, np.nan]}, index=cal)}
    pure_rows, def_etfs = build_pure_ranked_daily_signals_star(
        cal=cal,
        star_cols=star_cols,
        v4_cat_sig=v4_cat_sig,
        buy_elig=buy_elig,
        hold_ok=hold_ok,
        rc_df=rc_df,
        ind_df=ind_df,
        exp_therm=exp_therm,
        etf_choice=etf_choice,
        etfs=etfs,
        export_dates=["2026-12-21"],
    )
    assert def_etfs["2026-12-21"][0]["close"] == 6.123
    etf_row = [r for r in pure_rows["2026-12-21"] if r["asset_type"] == "etf"][0]
    assert etf_row["close"] == 6.123

    # Micro pure export forwards industry_id_np
    cal_m = pd.DatetimeIndex(["2026-12-21"])
    codes_m = ["301001.SZ"]
    out_m, _ = build_pure_ranked_daily_signals_micro(
        cal=cal_m,
        codes=codes_m,
        sc_np=np.array([[-19.5]], dtype=np.float64),
        el_np=np.array([[True]], dtype=bool),
        hm_np=np.array([[True]], dtype=bool),
        pool_mask=np.array([[True]], dtype=bool),
        rc_np=np.array([[12.34]], dtype=np.float64),
        exp_s=pd.Series([1.0], index=cal_m),
        etf_codes=["511260.SH"],
        etf_w_np=np.array([[1.0]], dtype=np.float64),
        etf_close_np=np.array([[130.0]], dtype=np.float64),
        export_dates=["2026-12-21"],
        industry_id_np=np.array([[37]], dtype=np.int16),
    )
    st_row = [r for r in out_m["2026-12-21"] if r["asset_type"] == "stock"][0]
    assert st_row["industry_id"] == 37


def test_pure_micro_export_writes_display_metrics_to_csv(tmp_path: Path) -> None:
    cal = pd.to_datetime([
        "2026-12-14", "2026-12-15", "2026-12-16", "2026-12-17", "2026-12-18", "2026-12-21",
    ])
    codes = ["SH688573", "SZ301037"]
    n_t = len(cal)
    sc_np = np.tile(np.array([[-20.323343, -20.324024]], dtype=np.float32), (n_t, 1))
    el_np = np.ones((n_t, 2), dtype=bool)
    hm_np = np.ones((n_t, 2), dtype=bool)
    pool_mask = np.ones((n_t, 2), dtype=bool)
    rc_np = np.tile(np.array([[12.59, 9.86]], dtype=np.float32), (n_t, 1))
    circ_mv_np = np.tile(np.array([[6.70371776e8, 6.70828800e8]], dtype=np.float64), (n_t, 1))
    ret1_np = np.tile(np.array([[-0.0263, -0.0209]], dtype=np.float32), (n_t, 1))
    roc5_np = np.tile(np.array([[0.0542, -0.0315]], dtype=np.float32), (n_t, 1))
    amt_med20_np = np.tile(np.array([[2.459e7, 1.825e7]], dtype=np.float32), (n_t, 1))
    turn20_np = np.tile(np.array([[3.45, 2.18]], dtype=np.float32), (n_t, 1))
    mine_rank_pct_np = np.tile(np.array([[0.8234, 0.5612]], dtype=np.float32), (n_t, 1))

    exp_s = pd.Series([0.5] * n_t, index=cal)
    etf_codes = ["SH518880", "SH513100"]
    etf_w_np = np.tile(np.array([[0.6, 0.4]], dtype=np.float32), (n_t, 1))
    # SH518880 has real bar on final day; SH513100 is missing final day bar (NaN in raw adj_close)
    etf_close_np = np.array(
        [[7.0, 2.00], [7.05, 2.02], [7.10, 2.04], [7.15, 2.06], [7.20, 2.10], [7.35, 2.10]],
        dtype=np.float64,
    )
    raw_etf_adj_np = np.array(
        [[7.0, 2.00], [7.05, 2.02], [7.10, 2.04], [7.15, 2.06], [7.20, 2.10], [7.35, np.nan]],
        dtype=np.float64,
    )
    etf_amt_med20_np = np.tile(np.array([[3.996e9, 2.51e8]], dtype=np.float64), (n_t, 1))

    pure_rows_by_date, def_etfs_by_date = ls.build_pure_ranked_daily_signals_micro(
        cal=cal,
        codes=codes,
        sc_np=sc_np,
        el_np=el_np,
        hm_np=hm_np,
        pool_mask=pool_mask,
        rc_np=rc_np,
        exp_s=exp_s,
        etf_codes=etf_codes,
        etf_w_np=etf_w_np,
        etf_close_np=etf_close_np,
        export_dates=["2026-12-21"],
        names_map={"SH688573": "信宇人", "SZ301037": "保立佳"},
        circ_mv_np=circ_mv_np,
        ret1_np=ret1_np,
        roc5_np=roc5_np,
        amt_med20_np=amt_med20_np,
        turn20_np=turn20_np,
        mine_rank_pct_np=mine_rank_pct_np,
        etf_adj_close_np=raw_etf_adj_np,
        etf_amt_med20_np=etf_amt_med20_np,
    )

    out_dir = tmp_path / "micro_m1_focal_k6_etf"
    ls._write_strategy_outputs(
        "micro_m1_focal_k6_etf",
        ls.STRATEGY_SPECS["micro_m1_focal_k6_etf"],
        ["2026-12-21"],
        pure_rows_by_date,
        {"2026-12-21": 0.5},
        {"2026-12-21": 0.5},
        {"SH688573": "信宇人", "SZ301037": "保立佳", **ls.ETF_CN_NAMES},
        out_dir,
        pool_count_by_date={"2026-12-21": 2},
        eligible_count_by_date={"2026-12-21": 2},
        is_macro_etf=False,
        signal_mode="pure_ranked_signal",
        defensive_etfs_by_date=def_etfs_by_date,
    )

    with (out_dir / "picks_2026-12-21.csv").open("r", encoding="utf-8") as f:
        csv_rows = list(csv.DictReader(f))
    by_code = {r["code"]: r for r in csv_rows}
    assert by_code["SH688573"]["circ_mv_yi"] == "6.70"
    assert by_code["SH688573"]["ret_1d"] == "-2.63"
    assert by_code["SH688573"]["ret_5d"] == "5.42"
    assert by_code["SH688573"]["amt_med20_wan"] == "2459.0"
    assert by_code["SH688573"]["turn_20d"] == "3.45"
    assert by_code["SH688573"]["mine_rank_pct"] == "0.8234"
    # SH518880 ETF: real bar -> (7.35/7.20 - 1)*100 = +2.08%, (7.35/7.00 - 1)*100 = +5.00%, amt_med20_wan populated
    assert by_code["SH518880"]["circ_mv_yi"] == ""
    assert by_code["SH518880"]["ret_1d"] == "2.08"
    assert by_code["SH518880"]["ret_5d"] == "5.00"
    assert by_code["SH518880"]["amt_med20_wan"] == "399600.0"
    # SH513100 ETF: missing final bar -> ret_1d/ret_5d stay empty (NOT fake "0.00"), amt_med20_wan still populated
    assert by_code["SH513100"]["ret_1d"] == ""
    assert by_code["SH513100"]["ret_5d"] == ""
    assert by_code["SH513100"]["amt_med20_wan"] == "25100.0"


def test_pure_micro_export_and_stateful_sim_contiguous_ranks_with_smaller_cap_ineligible_stocks(
    tmp_path: Path,
) -> None:
    """Regression for 2026-12-25 sparse-rank bug:
    Even when dozens of smaller-cap `buy_eligible=False, hold_safe=True` stocks have HIGHER `-log(circ_mv)` scores
    than `buy_eligible=True` stocks:
      1) `build_pure_ranked_daily_signals_micro` assigns strict `1..N` contiguous ranks to `buy_eligible=True`
         stocks and `rank=0` (preserving `score` & `hold_safe`) to `buy_eligible=False` stocks;
      2) `_write_strategy_outputs` stably keeps all `buy_eligible=1` rows (`1..N`) at the top, followed by
         `buy_eligible=0` rows sorted by `-score, code`, then defensive ETFs;
      3) `simulate_stateful_daily_targets_micro` checks `hold_buffer=18` strictly against the `1..N`
         `buy_eligible` ranks (not sparse global `hold_safe` ranks), keeping top-18 `buy_eligible` holdings.
    """
    cal = pd.DatetimeIndex(pd.bdate_range("2026-12-18", periods=6))
    n_days = len(cal)
    # 40 smaller-cap ineligible/mine-swept stocks (idx 0..39) + 10 buy_eligible clean stocks (idx 40..49)
    inelig_codes = [f"SZ300{100 + i:03d}" for i in range(40)]
    elig_codes = [f"SZ301{100 + i:03d}" for i in range(10)]
    codes = inelig_codes + elig_codes
    n_st = len(codes)

    # Smaller circ_mv -> higher `-log(circ_mv)` score: ineligible 0..39 have scores -19.00..-19.39,
    # while buy_eligible 40..49 have lower scores -20.20..-20.29 (would be global ranks 41..50 if merged!)
    base_scores = np.array(
        [-19.00 - 0.01 * i for i in range(40)] + [-20.20 - 0.01 * i for i in range(10)],
        dtype=np.float32,
    )
    sc_np = np.tile(base_scores, (n_days, 1))
    el_np = np.zeros((n_days, n_st), dtype=bool)
    el_np[:, 40:] = True
    hm_np = np.ones((n_days, n_st), dtype=bool)
    hm_np[-1, 39] = False  # one ineligible stock also fails hold_safe on last day
    sc_np[-1, 38] = np.nan  # one ineligible stock has NaN score on last day
    pool_mask = np.zeros((n_days, n_st), dtype=bool)
    pool_mask[:, 20:] = True  # idx 0..19 are outside Bot400 (`pmask=False`) but `hold_safe=True`
    rc_np = np.full((n_days, n_st), 12.50, dtype=np.float32)

    # Day 0..4: 100% stock exposure (tests rebalance on day 5 if stock_exp=1.0);
    # Also test 0% stock / 100% ETF defensive day on export
    exp_def = pd.Series([1.0] * (n_days - 1) + [0.0], index=cal)
    etf_codes = ["SH511260", "SH518880"]
    etf_w_np = np.tile(np.array([[1.0, 0.0]], dtype=np.float64), (n_days, 1))
    etf_close_np = np.tile(np.array([[136.850, 7.420]], dtype=np.float64), (n_days, 1))
    last_dt = cal[-1].strftime("%Y-%m-%d")

    pure_rows_by_date, def_etfs_by_date = ls.build_pure_ranked_daily_signals_micro(
        cal=cal,
        codes=codes,
        sc_np=sc_np,
        el_np=el_np,
        hm_np=hm_np,
        pool_mask=pool_mask,
        rc_np=rc_np,
        exp_s=exp_def,
        etf_codes=etf_codes,
        etf_w_np=etf_w_np,
        etf_close_np=etf_close_np,
        export_dates=[last_dt],
    )
    rows = pure_rows_by_date[last_dt]
    elig_rows = [r for r in rows if r["asset_type"] == "stock" and r["buy_eligible"]]
    rej_rows = [r for r in rows if r["asset_type"] == "stock" and not r["buy_eligible"]]

    assert [r["code"] for r in elig_rows] == elig_codes
    assert [int(r["rank"]) for r in elig_rows] == list(range(1, 11))
    assert len(rej_rows) == 40
    assert all(int(r["rank"]) == 0 for r in rej_rows)
    # Finite scores & hold_safe flags preserved on buy_eligible=False rows
    rej_by_code = {r["code"]: r for r in rej_rows}
    assert rej_by_code[inelig_codes[0]]["score"] == -19.0
    assert rej_by_code[inelig_codes[0]]["hold_safe"] is True
    assert rej_by_code[inelig_codes[39]]["hold_safe"] is False
    assert rej_by_code[inelig_codes[38]]["score"] is None

    # Verify _write_strategy_outputs CSV ordering: 1..10 buy_eligible -> 39 finite-score rej_rows desc -> 1 NaN rej_row -> ETFs
    out_dir = tmp_path / "micro_m2_microsoft_k6_etf"
    names = {**{c: f"测试{c}" for c in codes}, **ls.ETF_CN_NAMES}
    ls._write_strategy_outputs(
        "micro_m2_microsoft_k6_etf",
        ls.STRATEGY_SPECS["micro_m2_microsoft_k6_etf"],
        [last_dt],
        pure_rows_by_date,
        {last_dt: 0.0},
        {last_dt: 1.0},
        names,
        out_dir,
        pool_count_by_date={last_dt: 30},
        eligible_count_by_date={last_dt: 10},
        is_macro_etf=False,
        signal_mode="pure_ranked_signal",
        defensive_etfs_by_date=def_etfs_by_date,
    )
    with (out_dir / f"picks_{last_dt}.csv").open("r", encoding="utf-8") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert [r["code"] for r in csv_rows[:10]] == elig_codes
    assert [int(r["rank"]) for r in csv_rows[:10]] == list(range(1, 11))
    assert all(r["buy_eligible"] == "1" for r in csv_rows[:10])
    csv_rej = [r for r in csv_rows if r["asset_type"] == "stock" and r["buy_eligible"] == "0"]
    assert len(csv_rej) == 40
    assert all(r["rank"] == "0" for r in csv_rej)
    # Finite-score rejected rows preserve descending score order; empty-score row comes last among stocks
    assert csv_rej[0]["code"] == inelig_codes[0]
    assert csv_rej[0]["score"] == "-19.000000"
    assert csv_rej[-1]["code"] == inelig_codes[38]
    assert csv_rej[-1]["score"] == ""
    assert csv_rows[-1]["asset_type"] == "etf"

    # Verify stateful simulator (`trades.json` source): on Day 5 rebalance (step 5 % 5 == 0),
    # initial Top-6 holdings drift to buy_eligible ranks 3..8 (<= hold_buffer=18), NOT sparse global ranks 43..48 (> 18),
    # so zero holdings are falsely rotated out!
    sc_rebal = sc_np.copy()
    # On Day 5 (index 5), make elig_codes[6], elig_codes[7] jump to #1, #2 among buy_eligible, pushing
    # initial holdings elig_codes[0..5] to buy_eligible ranks #3..#8 (all <= hold_buffer=18)
    sc_rebal[5, 46] = -20.10
    sc_rebal[5, 47] = -20.11
    stateful = ls.simulate_stateful_daily_targets_micro(
        cal,
        codes,
        sc_rebal,
        el_np,
        hm_np,
        rc_np,
        pd.Series([1.0] * n_days, index=cal),
        etf_codes,
        etf_w_np,
        etf_close_np,
        mode="buffer",
        top_k=6,
        hold_buffer=18,
        rebal_freq=5,
        start_date=cal[0].strftime("%Y-%m-%d"),
    )
    day5_held = [
        r for r in stateful[last_dt] if r["asset_type"] == "stock" and float(r["target_weight"]) > 0
    ]
    assert {r["code"] for r in day5_held} == set(elig_codes[:6])
    assert [int(r["rank"]) for r in day5_held] == [3, 4, 5, 6, 7, 8]



