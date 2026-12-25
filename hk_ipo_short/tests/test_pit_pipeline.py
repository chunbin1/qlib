"""Regression tests for Point-in-Time invariants and survivorship-safe backtesting in hk_ipo_short."""

from __future__ import annotations

import importlib.util
import os
import sys
import numpy as np
import pandas as pd

HK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(HK_DIR)


def _ensure_compiled_qlib() -> None:
    if "qlib" in sys.modules:
        try:
            import qlib.data._libs.rolling  # noqa: F401
            return
        except ModuleNotFoundError:
            for mod_k in [k for k in list(sys.modules) if k == "qlib" or k.startswith("qlib.")]:
                sys.modules.pop(mod_k, None)
    removed = [i for i, p in enumerate(sys.path) if p in ("", ".", REPO_ROOT)]
    saved = [(i, sys.path[i]) for i in removed]
    for i in reversed(removed):
        sys.path.pop(i)
    try:
        import qlib  # noqa: F401
        import qlib.data._libs.rolling  # noqa: F401
    except Exception:
        pass
    finally:
        for i, val in saved:
            sys.path.insert(i, val)


_ensure_compiled_qlib()
if HK_DIR not in sys.path:
    sys.path.append(HK_DIR)


def _load_mod(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HK_DIR, filename))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m01 = _load_mod("hk_m01", "01_fetch_hkex_sfc.py")
m02 = _load_mod("hk_m02", "02_fetch_market_and_fin.py")
m04 = _load_mod("hk_m04", "04_train_and_backtest.py")


def test_non_dec31_annual_report_lag_is_95_days() -> None:
    # HK March-31 annual report (code 001 or unpadded '1'/1) MUST get +95 days, NOT +65 days!
    assert m02.compute_report_lag_days("001", "2026年年报") == 95
    assert m02.compute_report_lag_days("1", "") == 95
    assert m02.compute_report_lag_days(1, None) == 95
    assert m02.compute_report_lag_days(None, "2026年年报") == 95
    assert m02.compute_report_lag_days("002", "2026年中报") == 65
    assert m02.compute_report_lag_days("2", "") == 65
    assert m02.compute_report_lag_days("003", "2026年一季报") == 65
    assert m02.compute_report_lag_days("999", "") == 95


def test_pit_shortable_sfc_and_suspended_early_exit() -> None:
    # Build 60-day HKEX benchmark calendar
    dates = pd.bdate_range("2025-01-02", periods=60).strftime("%Y-%m-%d").tolist()
    bench = pd.DataFrame({
        "date": dates,
        "bench_ret_20d": 0.01,
        "bench_fwd_20d": [0.02 if i < 39 else np.nan for i in range(60)],
    })

    # Synthetic stock lists on day 0, trades for 30 days, then suspends/delists (no bars after idx 29!)
    px = pd.DataFrame({
        "date": dates[:30],
        "open": [10.0] * 30,
        "high": [10.5] * 29 + [8.0],
        "low": [9.5] * 29 + [7.5],
        "close": [10.0] * 20 + [10.0 - 0.2 * i for i in range(10)],  # drops to 8.2 on day 29
        "volume": [1_000_000.0] * 30,
        "raw_close": [10.0] * 20 + [10.0 - 0.2 * i for i in range(10)],
        "factor": [1.0] * 30,
    })

    # Annual report for 2024-03-31 -> effective 2024-07-04 (+95d); next annual 2025-03-31 -> effective 2025-07-04 (NOT visible in Feb!)
    fin = pd.DataFrame([
        {"eff_date": "2024-07-04", "rev_yoy": 10.0, "ni_yoy": 15.0, "gpm": 30.0, "roe": 12.0,
         "eps_ttm": 1.0, "bps": 5.0, "ni_yoy_accel": 2.0, "rev_yoy_accel": 1.0},
        {"eff_date": "2025-07-04", "rev_yoy": 99.0, "ni_yoy": 99.0, "gpm": 50.0, "roe": 40.0,
         "eps_ttm": 5.0, "bps": 10.0, "ni_yoy_accel": 84.0, "rev_yoy_accel": 89.0},
    ])

    # Becomes shortable on day 15
    short_trans = {"09999": [(dates[15], 1)]}

    # Valid SFC week W1 disclosed on day 10 (stock reported 500k shares),
    # Valid SFC week W2 disclosed on day 15 (stock dropped below threshold -> NO row in W2 CSV!),
    # After day 25 (stale > 14 calendar days) -> missing SFC week -> NaN!
    sfc_groups = {
        "09999": pd.DataFrame([{"avail_date": dates[10], "short_shares": 500_000.0, "short_hkd": 5_000_000.0}])
    }
    valid_sfc_avail = pd.DataFrame({
        "date_dt": pd.to_datetime([dates[10], dates[15]]),
        "sfc_avail_dt": pd.to_datetime([dates[10], dates[15]]),
    })

    meta = {"listing_date": dates[0], "industry": "食物饮品", "is_consumer": 1, "is_food18": 0}
    panel = m02.build_stock_panel("09999", meta, px, fin, bench, short_trans, sfc_groups, valid_sfc_avail)
    assert panel is not None
    assert len(panel) == 60

    # 1. Before day 15: is_shortable == 0 and days_since_shortable == -1 (no future leak)
    assert panel.loc[14, "is_shortable"] == 0.0
    assert panel.loc[14, "days_since_shortable"] == -1.0
    assert panel.loc[15, "is_shortable"] == 1.0
    assert panel.loc[15, "days_since_shortable"] == 0.0

    # 2. SFC valid-week zero-reset & missing-week NaN check:
    # - Before W1 disclosure (day 9): missing week -> NaN
    assert np.isnan(panel.loc[9, "sfc_short_shares"])
    # - On W1 (day 10..14): reported 500k shares
    assert panel.loc[10, "sfc_short_shares"] == 500_000.0
    assert panel.loc[14, "sfc_short_shares"] == 500_000.0
    # - On W2 (day 15): valid SFC week with NO row for this stock -> MUST reset to 0.0, NOT stale 500k!
    assert panel.loc[15, "sfc_short_shares"] == 0.0
    assert panel.loc[15, "sfc_short_hkd"] == 0.0
    # - Well after W2 (>14 calendar days later, day 35): stale/missing SFC week -> NaN!
    assert np.isnan(panel.loc[35, "sfc_short_shares"])

    # 3. Future annual report (eff 2025-07-04) must NOT appear in Q1 2025
    assert (panel["rev_yoy"] == 10.0).all()

    # 4. Survivorship-safe unresumed halt: on decision day 15, entry is day 16 (close=10.0),
    # stock suspends after day 29 (last close=8.2) and never resumes through day 59 -> settles at 8.2
    # AND records actual_hold_days = 59 - 16 = 43 trading days (> 20) so borrow fee accrues through sample end!
    assert abs(panel.loc[15, "fwd_ret_20d"] - (8.2 / 10.0 - 1.0)) < 1e-6
    assert panel.loc[15, "early_exit_20d"] == 1.0
    assert panel.loc[15, "actual_hold_days"] == 43.0

    # 5. Incomplete end-of-sample window (days 40..59 where bench_fwd_20d is NaN):
    # BOTH fwd_ret_20d and squeeze_label_15pct MUST be NaN (no partial 5-19 day squeeze labels!)
    assert panel.loc[45, "fwd_ret_20d"] != panel.loc[45, "fwd_ret_20d"]  # NaN
    assert panel.loc[45, "squeeze_label_15pct"] != panel.loc[45, "squeeze_label_15pct"]  # NaN


def test_rebalance_backtest_does_not_drop_suspended_stocks_before_selection() -> None:
    # Construct 1 rebalance date with 10 liquid stocks; the #1 highest-scoring stock is suspended on t+1 (fwd_ret_20d=NaN)
    # and the #1 lowest-scoring shortable stock has an early exit (-0.50).
    dt = pd.Timestamp("2024-03-01")
    rows = []
    for i in range(10):
        rows.append({
            "date": dt,
            "symbol": f"HK000{i:02d}",
            "liquid": True,
            "is_shortable": 1.0,
            "score": float(i),
            "bench_fwd_20d": 0.01,
            # Highest score stock (i=9) has NaN fwd_ret_20d (suspended on t+1) -> must NOT be dropped before picking!
            "fwd_ret_20d": np.nan if i == 9 else (-0.50 if i == 0 else 0.02),
            "early_exit_20d": 1.0 if i == 0 else 0.0,
            "fwd_max_squeeze_20d": 0.05,
            "prob_squeeze": 0.1,
        })
    df = pd.DataFrame(rows)
    bt = m04.run_rebalance_backtest(df, "score", top_k=3, use_squeeze_guard=False)
    assert len(bt) == 1
    # Top-3 longs are i=9 (unexecuted -> 0.0), i=8 (+0.02), i=7 (+0.02) -> gross mean = 0.04 / 3
    assert abs(bt.loc[0, "long_gross"] - (0.04 / 3.0)) < 1e-6
    # Bottom-3 shorts are i=0 (-0.50 -> +0.50 short gain), i=1 (-0.02), i=2 (-0.02) -> gross mean = 0.46 / 3
    assert abs(bt.loc[0, "short_gross"] - (0.46 / 3.0)) < 1e-6
    assert bt.loc[0, "n_early_exit"] == 1


def test_transformer_checkpoint_roundtrip_and_feature_guard() -> None:
    import tempfile
    import torch

    m05 = _load_mod("hk_m05", "05_train_transformer.py")
    device = torch.device("cpu")
    torch.manual_seed(7)
    model = m05.TemporalAlphaTransformer(n_feat=len(m05.FEATURES), seq_len=m05.SEQ_LEN).to(device)
    model.eval()
    x = np.random.randn(4, m05.SEQ_LEN, len(m05.FEATURES)).astype(np.float32)
    orig_pred = m05.predict_batched(model, x, device)

    with tempfile.TemporaryDirectory() as td:
        ckpt_path = os.path.join(td, "tf_live_models.pt")
        m05._save_live_models([model], [42], "2026-12-11", path=ckpt_path)
        loaded = m05._load_live_models(device, path=ckpt_path)
        assert loaded is not None
        models, trained_as_of = loaded
        assert trained_as_of == "2026-12-11"
        assert len(models) == 1
        reloaded_pred = m05.predict_batched(models[0], x, device)
        assert np.allclose(orig_pred, reloaded_pred, atol=1e-6)

        # Feature mismatch must cleanly return None
        bad_path = os.path.join(td, "bad.pt")
        torch.save({"target_version": m05.TARGET_VERSION, "features": ["wrong_feat"], "seq_len": m05.SEQ_LEN, "state_dicts": [{}]}, bad_path)
        assert m05._load_live_models(device, path=bad_path) is None

        # Legacy V1 checkpoint without target_version must cleanly return None
        v1_path = os.path.join(td, "v1.pt")
        torch.save({"features": list(m05.FEATURES), "seq_len": m05.SEQ_LEN, "state_dicts": [model.state_dict()]}, v1_path)
        assert m05._load_live_models(device, path=v1_path) is None

        # Temporal leakage guard: model trained on 2026-12-11 must be rejected when infer_date=2026-12-01
        assert m05._load_live_models(device, infer_date="2026-12-01", path=ckpt_path) is None
        assert m05._load_live_models(device, infer_date="2026-12-11", path=ckpt_path) is not None


def test_v2_index_hedged_backtest_with_buffer_and_real_turnover() -> None:
    dates = pd.bdate_range("2021-01-04", periods=45)
    rows = []
    for sym_idx in range(16):
        sym = f"HK{sym_idx + 1:05d}"
        for dt in dates:
            rows.append({
                "date": dt,
                "symbol": sym,
                "liquid": True,
                "is_shortable": 1 if sym_idx < 10 else 0,
                "days_since_ipo": 120 if sym_idx < 8 else 1200,
                "score": float(sym_idx),
                "fwd_ret_20d": 0.01 * (sym_idx - 4),
                "bench_fwd_20d": 0.02,
                "fwd_max_squeeze_20d": 0.05,
                "early_exit_20d": 0,
            })
    df = pd.DataFrame(rows)
    bt = m04.run_rebalance_backtest(
        df,
        "score",
        top_k=4,
        long_mode="bench",
        max_ipo_days=900,
        buffer_mult=1.5,
        real_turnover=True,
    )
    assert len(bt) == 3
    # Period 0 has 100% turnover; periods 1 & 2 keep identical holdings -> 0% turnover
    assert bt.iloc[0]["short_turnover"] == 1.0
    assert bt.iloc[1]["short_turnover"] == 0.0
    # Long leg uses bench_fwd_20d=0.02 (0.0005 entry fee on period 0 only)
    assert abs(bt.iloc[0]["long_net"] - 0.0195) < 1e-6
    assert abs(bt.iloc[1]["long_net"] - 0.02) < 1e-6

    # Verify return_trades=True matches period metrics and exports long/short rows accurately
    bt_p, trades_df = m04.run_rebalance_backtest(
        df,
        "score",
        top_k=4,
        long_mode="bench",
        max_ipo_days=900,
        buffer_mult=1.5,
        real_turnover=True,
        return_trades=True,
    )
    assert len(bt_p) == len(bt)
    assert np.allclose(bt_p["ls_net"].values, bt["ls_net"].values)
    assert {"long", "short"}.issubset(set(trades_df["side"]))
    short_rows = trades_df[trades_df["side"] == "short"]
    assert len(short_rows) == 12
    assert (short_rows["entry_date"] >= short_rows["rebal_date"]).all()
    with_exit = short_rows[short_rows["exit_date"] != ""]
    if len(with_exit) > 0:
        assert (with_exit["entry_date"] < with_exit["exit_date"]).all()
    assert np.allclose(short_rows["leg_gross_pct"].values, -short_rows["stock_ret_pct"].values, atol=0.02)
    assert set(short_rows["action"]).issubset({"新开空", "续持空"})

    # Additional trade-detail test with close prices, rotation (short_close), and unexecutable t+1 suspension
    dates2 = pd.bdate_range("2022-01-03", periods=70)
    rows2 = []
    for d_idx, d in enumerate(dates2):
        for s_idx in range(10):
            sym = f"HK{s_idx:05d}"
            # Rotate top short scores between periods 0 and 1 to trigger short_close
            sc = float(s_idx) if d_idx < 15 else float(9 - s_idx)
            # Mark HK00000 as unexecutable on period 0 (fwd_ret_20d = NaN)
            fr = np.nan if (d_idx == 0 and s_idx == 0) else -0.05
            rows2.append({
                "date": d,
                "symbol": sym,
                "code": sym[2:],
                "name": f"N{s_idx}",
                "industry": "软件服务",
                "close": 100.0 + d_idx,
                "liquid": True,
                "is_shortable": 1,
                "days_since_ipo": 100 + d_idx,
                "score": sc,
                "bench_fwd_20d": 0.01 if d_idx <= 45 else np.nan,
                "fwd_ret_20d": fr,
                "early_exit_20d": 0.0,
                "fwd_max_squeeze_20d": 0.02,
            })
    df2 = pd.DataFrame(rows2)
    _, tr2 = m04.run_rebalance_backtest(
        df2, "score", top_k=3, long_mode="bench", buffer_mult=1.0, real_turnover=True, return_trades=True
    )
    # Period 0 HK00000 is unexecutable -> entry_price & exit_price must be NaN
    p0_unexec = tr2[(tr2["side"] == "short") & (tr2["symbol"] == "HK00000") & (tr2["executable"] == False)]
    assert len(p0_unexec) == 1
    assert pd.isna(p0_unexec.iloc[0]["entry_price"]) and pd.isna(p0_unexec.iloc[0]["exit_price"])
    # Period 1 rotated shorts -> must emit short_close rows and valid entry/exit dates & prices
    assert "short_close" in set(tr2["side"])
    exec_shorts = tr2[(tr2["side"] == "short") & (tr2["executable"] == True)]
    assert (exec_shorts["entry_date"] > exec_shorts["rebal_date"]).all()
    assert (exec_shorts["exit_date"] > exec_shorts["entry_date"]).all()
    assert exec_shorts["entry_price"].notna().all() and exec_shorts["exit_price"].notna().all()

    # Verify select_live_short_candidates matches backtest young-pool vs fallback rule
    live_rows = []
    for i in range(20):
        live_rows.append({"symbol": f"Y{i:02d}", "is_shortable": 1, "days_since_ipo": 200, "score": float(i)})
    for i in range(5):
        live_rows.append({"symbol": f"O{i:02d}", "is_shortable": 1, "days_since_ipo": 1200, "score": float(i) - 10.0})
    live_df = pd.DataFrame(live_rows)
    # With 20 young (>=15), must NOT include old stocks even though old scores are lower
    sel_young = m04.select_live_short_candidates(live_df, "score", n=30, max_ipo_days=900, min_young_pool=15)
    assert len(sel_young) == 20
    assert all(s.startswith("Y") for s in sel_young["symbol"])
    # With only 10 young (<15), must fall back to full shortable pool sorted by score
    sel_fb = m04.select_live_short_candidates(live_df.iloc[10:], "score", n=30, max_ipo_days=900, min_young_pool=15)
    assert sel_fb.iloc[0]["symbol"].startswith("O")


def test_infer_only_end_to_end_flow() -> None:
    import sys
    import tempfile

    m05 = _load_mod("hk_m05_e2e", "05_train_transformer.py")
    # Build synthetic Qlib-like dataframe WITHOUT `liquid` or `target_rank` (matching load_from_qlib output)
    dates = pd.bdate_range("2024-01-02", periods=320)
    rng = np.random.default_rng(123)
    rows = []
    for sym_idx in range(30):
        sym = f"HK{sym_idx + 1:05d}"
        for d_idx, dt in enumerate(dates):
            r = {
                "date": dt,
                "symbol": sym,
                "code": sym[2:],
                "name": f"Stock{sym_idx}",
                "industry": "食物饮品" if sym_idx < 5 else "科技",
                "close": 10.0 + 0.01 * d_idx,
                "is_traded": 0.0 if sym_idx == 29 else 1.0,
                "is_stale_quote": 1 if sym_idx == 29 else 0,
                "is_food18": 1 if sym_idx < 5 else 0,
                "is_shortable": 1 if sym_idx % 2 == 0 else 0,
                "is_consumer": 1 if sym_idx < 10 else 0,
                "days_since_ipo": 50 + d_idx,
                "turnover_20d_hkd": 100.0 if sym_idx == 28 else 1e7,
                "fwd_excess_20d": float(rng.normal(0, 0.05)) if d_idx < len(dates) - 25 else np.nan,
                "squeeze_label_15pct": int(rng.random() < 0.25) if d_idx < len(dates) - 25 else np.nan,
                "pred_tab_v2": float(rng.normal()),
            }
            for f in m05.FEATURES:
                r.setdefault(f, float(rng.normal()))
            rows.append(r)
    synth_df = pd.DataFrame(rows)

    orig_load = m05.bt04.load_from_qlib
    orig_out = m05.OUT_DIR
    orig_ckpt = m05.MODEL_CKPT_PATH
    orig_argv = list(sys.argv)
    try:
        with tempfile.TemporaryDirectory() as td:
            m05.OUT_DIR = td
            m05.MODEL_CKPT_PATH = os.path.join(td, "tf_live_models.pt")
            m05.bt04.load_from_qlib = lambda as_of=None: synth_df.copy()

            # 1. First run without checkpoint -> bootstraps live fold & saves tf_live_models.pt
            sys.argv = ["05_train_transformer.py", "--infer-only"]
            m05.main()
            assert os.path.isfile(m05.MODEL_CKPT_PATH)
            assert os.path.isfile(os.path.join(td, "live_signals_food18_ensemble.csv"))
            assert os.path.isfile(os.path.join(td, "live_top15_long_ensemble.csv"))
            assert os.path.isfile(os.path.join(td, "live_top15_short_ensemble.csv"))
            all_ens_csv = os.path.join(td, "live_signals_all_ensemble.csv")
            all_lgb_csv = os.path.join(td, "live_signals_all.csv")
            assert os.path.isfile(all_ens_csv)
            assert os.path.isfile(all_lgb_csv)
            df_all_ens = pd.read_csv(all_ens_csv)
            df_all_lgb = pd.read_csv(all_lgb_csv)
            assert len(df_all_ens) == 30
            assert len(df_all_lgb) == 30
            assert (df_all_ens["is_food18"] == 0).any()
            assert list(df_all_ens.columns) == m05.bt04.LIVE_SIGNAL_EXPORT_COLS
            assert list(df_all_lgb.columns) == m05.bt04.LIVE_SIGNAL_EXPORT_COLS
            for forbidden in ("fwd_excess_20d", "squeeze_label_15pct", "pred_tab_v2"):
                assert forbidden not in df_all_ens.columns
                assert forbidden not in df_all_lgb.columns
            assert set(df_all_ens["date"].astype(str)) == {str(dates[-1].date())}
            assert set(df_all_ens["symbol"]) == {f"HK{i + 1:05d}" for i in range(30)}
            # Verify illiquid (HK00029) & stale/suspended (HK00030) are still included in full universe export
            assert {"HK00029", "HK00030"}.issubset(set(df_all_ens["symbol"]))
            # Verify ascending sort with NaNs last
            ens_vals = df_all_ens["live_ens_rank"].dropna().to_numpy()
            assert np.all(np.diff(ens_vals) >= -1e-12)
            lgb_vals = df_all_lgb["live_score_lgb"].dropna().to_numpy()
            assert np.all(np.diff(lgb_vals) >= -1e-12)

            # Verify 04 export_live_signals_all produces exact same fixed schema
            live_04_df = pd.DataFrame({
                "symbol": ["HK00001", "HK00002"],
                "code": ["00001", "00002"],
                "name": ["A", "B"],
                "date": [str(dates[-1].date())] * 2,
                "live_score_lgb": [0.2, -0.5],
                "fwd_excess_20d": [0.1, -0.1],
                "pred_tab_v2": [0.3, -0.3],
            })
            with tempfile.TemporaryDirectory() as td04:
                m05.bt04.export_live_signals_all(live_04_df, td04)
                df_04_out = pd.read_csv(os.path.join(td04, "live_signals_all.csv"))
                assert list(df_04_out.columns) == m05.bt04.LIVE_SIGNAL_EXPORT_COLS
                assert list(df_04_out["symbol"]) == ["HK00002", "HK00001"]

            # 2. Second run with checkpoint -> loads cached weights & succeeds cleanly
            m05.main()
    finally:
        m05.bt04.load_from_qlib = orig_load
        m05.OUT_DIR = orig_out
        m05.MODEL_CKPT_PATH = orig_ckpt
        sys.argv = orig_argv


def test_m6_reconcile_universe_recovers_delisted_hkex_ds_list_equities(tmp_path) -> None:
    """[M-6] Historical HKEX `ds_listYYYYMMDD.csv` shortable Main Board stocks that vanished from
    Eastmoney's active list (delisted/privatized) must be retained in the candidate universe."""
    ds_2021 = (
        "No.,Stock Code,Stock Short Name,Currency,Type,Remarks\n"
        "1,700,TENCENT,HKD,EQTY,\n"
        "2,2097,MIXUE GROUP,HKD,EQTY,\n"
        "3,1991,PRIVATIZED CO,HKD,EQTY,\n"
        "4,2800,TRACKER FUND,HKD,TRST,\n"
        "5,8123,GEM STOCK,HKD,EQTY,\n"
    )
    ds_2024 = (
        "No.,Stock Code,Stock Short Name,Currency,Type,Remarks\n"
        "1,700,TENCENT,HKD,EQTY,\n"
        "2,2097,MIXUE GROUP,HKD,EQTY,\n"
    )
    (tmp_path / "ds_list20210312.csv").write_text(ds_2021, encoding="utf-8")
    (tmp_path / "ds_list20241206.csv").write_text(ds_2024, encoding="utf-8")

    em_ipo_df = pd.DataFrame(
        [
            {
                "code": "02097",
                "name": "蜜雪集团",
                "industry": "食物饮品",
                "listing_date": "2021-01-15",
                "is_consumer": 1,
                "is_food18": 1,
            }
        ]
    )
    # 00700 is active pre-2018 on Eastmoney; 01991 vanished completely due to privatization delisting!
    merged_df, merged_map = m01.reconcile_universe_with_historical_ds_lists(
        em_ipo_df,
        {},
        ds_dir=str(tmp_path),
        as_of="2024-12-31",
        active_em_codes={"00700", "02097"},
    )
    codes = set(merged_df["code"].tolist())
    assert "02097" in codes
    assert "01991" in codes  # Delisted/privatized equity recovered!
    assert "00700" not in codes  # Active pre-2018 stock excluded
    assert "02800" not in codes  # TRST ETF excluded
    assert "08123" not in codes  # GEM excluded
    rec_row = merged_df[merged_df["code"] == "01991"].iloc[0]
    assert int(rec_row["is_delisted_recovered"]) == 1
    assert int(rec_row["ever_shortable"]) == 1
    assert rec_row["first_short_date"] == "2021-03-12"
    assert rec_row["last_short_date"] == "2021-03-12"
    assert set(merged_map.keys()) == {"20210312", "20241206"}


def test_m6_halted_short_resumption_buyout_squeeze_and_multi_month_borrow_fee() -> None:
    """[M-6] A short suspended on `t+21` MUST NOT cover at pre-halt `ffill_close` free of interest;
    it must defer to the first traded resumption day `t_exit >= t+21` (capturing buyout surges) and
    accrue `borrow_fee_annual * (actual_hold_days / 252.0)` across the entire halt."""
    dates = pd.bdate_range("2024-01-02", periods=95).strftime("%Y-%m-%d").tolist()
    bench = pd.DataFrame(
        {
            "date": dates,
            "bench_ret_20d": 0.0,
            "bench_fwd_20d": [0.0 if i < 74 else np.nan for i in range(95)],
        }
    )
    # Stock trades days 0..25 (entry on day 16 @ 10.0, drops to 8.0 on day 25),
    # suspends across days 26..78 (including scheduled day 36 = t+21 for decision day 15),
    # then resumes on day 79 at HK$15.0 (+50% privatization buyout jump vs entry, 63 trading days held!).
    traded_dates = dates[:26] + dates[79:85]
    closes = [10.0] * 25 + [8.0] + [15.0] * 6
    px = pd.DataFrame(
        {
            "date": traded_dates,
            "open": closes,
            "high": [c * 1.02 for c in closes],
            "low": [c * 0.98 for c in closes],
            "close": closes,
            "volume": [2_000_000.0] * len(traded_dates),
            "raw_close": closes,
            "factor": [1.0] * len(traded_dates),
        }
    )
    meta = {"listing_date": dates[0], "industry": "食物饮品", "is_consumer": 1, "is_food18": 0}
    panel = m02.build_stock_panel(
        "01991",
        meta,
        px,
        None,
        bench,
        {"01991": [(dates[5], 1)]},
        {},
        pd.DataFrame(columns=["date_dt", "sfc_avail_dt"]),
    )
    assert panel is not None

    # Decision day 15 -> entry day 16 (10.0), scheduled day 36 is halted -> defers to resumption day 79 (15.0)!
    assert abs(float(panel.loc[15, "fwd_ret_20d"]) - 0.50) < 1e-6  # +50% stock surge (NOT -20% pre-halt 8.0!)
    assert float(panel.loc[15, "actual_hold_days"]) == 63.0        # 79 - 16 = 63 trading days frozen!
    assert str(panel.loc[15, "exit_date_20d"]) == dates[79]
    assert float(panel.loc[15, "squeeze_label_15pct"]) == 1.0

    # Verify `04_train_and_backtest.run_rebalance_backtest` charges exact 63-day multi-month borrow interest!
    rebal_dt = pd.Timestamp("2024-02-01")
    bt_rows = []
    for i in range(6):
        is_halted_squeeze = i == 0
        bt_rows.append(
            {
                "date": rebal_dt,
                "symbol": f"HK0000{i}",
                "code": f"0000{i}",
                "name": f"S{i}",
                "industry": "消费",
                "close": 10.0,
                "liquid": True,
                "is_shortable": 1,
                "days_since_ipo": 120,
                "score": float(i),
                "bench_fwd_20d": 0.0,
                "fwd_ret_20d": 0.50 if is_halted_squeeze else 0.0,
                "actual_hold_days": 83.0 if is_halted_squeeze else 20.0,
                "exit_date_20d": "2024-06-03" if is_halted_squeeze else "2024-03-01",
                "early_exit_20d": 1.0 if is_halted_squeeze else 0.0,
                "fwd_max_squeeze_20d": 0.53 if is_halted_squeeze else 0.02,
            }
        )
    # Append t+1 row so _bt_entry_price is populated when return_trades=True
    for i in range(6):
        bt_rows.append(
            {
                "date": pd.Timestamp("2024-02-02"),
                "symbol": f"HK0000{i}",
                "code": f"0000{i}",
                "name": f"S{i}",
                "industry": "消费",
                "close": 10.0,
                "liquid": False,
                "is_shortable": 1,
                "days_since_ipo": 121,
                "score": float(i),
                "bench_fwd_20d": np.nan,
                "fwd_ret_20d": np.nan,
                "actual_hold_days": np.nan,
                "exit_date_20d": "",
                "early_exit_20d": 0.0,
                "fwd_max_squeeze_20d": np.nan,
            }
        )
    bt_df = pd.DataFrame(bt_rows)
    fee_ann = 0.12
    bt_res, tr_res = m04.run_rebalance_backtest(
        bt_df, "score", top_k=3, long_mode="bench", real_turnover=True, borrow_fee_annual=fee_ann, return_trades=True
    )
    assert len(bt_res) == 1
    expected_borrow = np.mean([fee_ann * (83.0 / 252.0), fee_ann * (20.0 / 252.0), fee_ann * (20.0 / 252.0)])
    naive_20d_borrow = fee_ann * (20.0 / 252.0)
    assert abs(float(bt_res.loc[0, "short_borrow_cost"]) - expected_borrow) < 1e-9
    assert float(bt_res.loc[0, "short_borrow_cost"]) > naive_20d_borrow * 2.0
    expected_short_net = (-0.50 / 3.0) - (2.0 * m04.ONE_WAY_TX_COST) - expected_borrow
    assert abs(float(bt_res.loc[0, "short_net"]) - expected_short_net) < 1e-9
    sq_trade = tr_res[(tr_res["side"] == "short") & (tr_res["symbol"] == "HK00000")].iloc[0]
    assert sq_trade["exit_date"] == "2024-06-03"
    assert sq_trade["actual_hold_days"] == 83.0

    # Also verify unresumed 18-month HKEX delisting cap (378 trading days after last traded session)
    dates_long = pd.bdate_range("2022-01-03", periods=460).strftime("%Y-%m-%d").tolist()
    bench_long = pd.DataFrame(
        {
            "date": dates_long,
            "bench_ret_20d": 0.0,
            "bench_fwd_20d": [0.0 if i < 438 else np.nan for i in range(460)],
        }
    )
    px_long = pd.DataFrame(
        {
            "date": dates_long[:25],
            "open": [10.0] * 25,
            "high": [10.2] * 25,
            "low": [9.8] * 25,
            "close": [10.0] * 24 + [4.0],
            "volume": [1_000_000.0] * 25,
            "raw_close": [10.0] * 24 + [4.0],
            "factor": [1.0] * 25,
        }
    )
    panel_long = m02.build_stock_panel(
        "01992",
        {"listing_date": dates_long[0], "industry": "科技", "is_consumer": 0, "is_food18": 0},
        px_long,
        None,
        bench_long,
        {"01992": [(dates_long[2], 1)]},
        {},
        pd.DataFrame(columns=["date_dt", "sfc_avail_dt"]),
    )
    assert panel_long is not None
    # Last trade index = 24; 18m delisting cap = 24 + 378 = 402 (< 459); entry on decision day 10 is index 11 -> hold = 402 - 11 = 391d
    assert float(panel_long.loc[10, "actual_hold_days"]) == float((24 + m02.HKEX_DELIST_HALT_DAYS) - 11)

    # Verify `m04.fit_predict_walk_forward` itself purges pre-embargo rows whose resumption `exit_date_20d >= test_start`
    rng_wf = np.random.default_rng(99)
    tr_dates = pd.bdate_range("2021-01-04", "2021-11-12")
    te_dates = pd.bdate_range("2022-01-03", "2022-01-10")
    wf_rows = []
    for d in list(tr_dates) + list(te_dates):
        is_tr = d < pd.Timestamp("2022-01-01")
        is_late_resump = is_tr and d >= pd.Timestamp("2021-11-01")
        for s_i in range(4):
            rec = {
                "date": d,
                "symbol": f"HK0001{s_i}",
                "turnover_20d_hkd": 2e7,
                "days_since_ipo": 120.0,
                "is_traded": 1.0,
                "is_shortable": 1.0,
                "is_consumer": 1.0,
                "vol_20d": 0.40,
                "fwd_excess_20d": float(rng_wf.normal(0.0, 0.05)),
                "squeeze_label_15pct": float(s_i % 2),
                "exit_date_20d": "2022-02-15" if is_late_resump else str((d + pd.Timedelta(days=28)).date()),
            }
            for f_col in m04.FEATURES:
                rec.setdefault(f_col, float(rng_wf.normal()))
            wf_rows.append(rec)
    wf_base = pd.DataFrame(wf_rows)
    wf_poison = wf_base.copy()
    # Poison labels on pre-2021-11-15 rows whose suspension did not resolve until 2022-02-15 (>= 2022-01-01 test_start)
    wf_poison.loc[wf_poison["exit_date_20d"] == "2022-02-15", "fwd_excess_20d"] = 100.0
    out_clean, _ = m04.fit_predict_walk_forward(wf_base.copy())
    out_poison, _ = m04.fit_predict_walk_forward(wf_poison.copy())
    te_clean = out_clean.loc[out_clean["date"] >= "2022-01-01", "pred_tab_v2"].to_numpy()
    te_poison = out_poison.loc[out_poison["date"] >= "2022-01-01", "pred_tab_v2"].to_numpy()
    assert np.isfinite(te_clean).all()
    assert np.array_equal(te_clean, te_poison)

    # Verify `05_train_transformer` fold & live bootstrap masks also purge cross-boundary resumptions
    m05_tf = _load_mod("hk_m05_purge", "05_train_transformer.py")
    tf_df = pd.DataFrame(
        [
            # 0: clean train row (exits before val_start 2021-06-15) -> kept in tr_mask
            {"date": pd.Timestamp("2021-04-15"), "exit_date_20d": "2021-05-20", "liquid": True, "is_shortable": 1, "target_clip": -0.05},
            # 1: suspended train row resuming inside val window (>= 2021-06-15) -> MUST be purged from tr_mask!
            {"date": pd.Timestamp("2021-04-28"), "exit_date_20d": "2021-08-10", "liquid": True, "is_shortable": 1, "target_clip": 0.35},
            # 2: clean val row (exits before test_start 2022-01-01) -> kept in va_mask
            {"date": pd.Timestamp("2021-10-15"), "exit_date_20d": "2021-11-18", "liquid": True, "is_shortable": 1, "target_clip": -0.02},
            # 3: suspended val row resuming inside test year (>= 2022-01-01) -> MUST be purged from va_mask!
            {"date": pd.Timestamp("2021-11-10"), "exit_date_20d": "2022-02-20", "liquid": True, "is_shortable": 1, "target_clip": 0.35},
            # 4: test row -> kept in te_mask
            {"date": pd.Timestamp("2022-01-10"), "exit_date_20d": "2022-02-10", "liquid": True, "is_shortable": 1, "target_clip": np.nan},
        ]
    )
    tr_m, va_m, te_m = m05_tf.build_transformer_fold_masks(
        tf_df,
        np.ones(len(tf_df), dtype=bool),
        train_end=pd.Timestamp("2021-05-01"),
        val_start=pd.Timestamp("2021-06-15"),
        val_end=pd.Timestamp("2021-11-15"),
        test_start=pd.Timestamp("2022-01-01"),
        test_end=pd.Timestamp("2022-12-31"),
    )
    assert list(tr_m) == [True, False, False, False, False]
    assert list(va_m) == [False, False, True, False, False]
    assert list(te_m) == [False, False, False, False, True]

    # Live bootstrap masks as of 2022-01-05 (`val_end=2021-11-21`, `val_start=2021-07-09`, `train_end=2021-05-25`)
    tr_live_m, va_live_m = m05_tf.build_transformer_live_masks(
        tf_df,
        np.ones(len(tf_df), dtype=bool),
        latest_dt=pd.Timestamp("2022-01-05"),
    )
    # Row 1 exits 2021-08-10 >= val_start (2021-07-09) -> purged from tr_live_m;
    # Row 3 exits 2022-02-20 > latest_dt (2022-01-05) -> purged from va_live_m!
    assert list(tr_live_m) == [True, False, False, False, False]
    assert list(va_live_m) == [False, False, True, False, False]


def test_p2_b_deferred_exit_matching_bench_return_and_frozen_short_slot_deduction() -> None:
    """[P2-B]
    1) When t+21 is suspended and settles on later resumption t_end_eff, fwd_excess_20d uses exact
       [t_entry, t_end_eff] benchmark return (not fixed 20d bench_fwd_20d).
    2) run_rebalance_backtest tracks in-flight frozen shorts (exit_date_20d > dt_ts) and deducts
       both occupied slot count and capital weight on subsequent rebalance dates.
    """
    # Part 1: Matching [t_entry, t_end_eff] benchmark return in 02:build_stock_panel
    dates = pd.bdate_range("2025-01-02", periods=60).strftime("%Y-%m-%d").tolist()
    # Benchmark rises linearly: close[t] = 100 + t (so 20d return != 30d return!)
    b_close = np.array([100.0 + float(i) for i in range(60)], dtype=np.float64)
    b_fwd20 = [b_close[i + 21] / b_close[i + 1] - 1.0 if i + 21 < 60 else np.nan for i in range(60)]
    bench = pd.DataFrame({
        "date": dates,
        "close": b_close,
        "bench_ret_20d": 0.01,
        "bench_fwd_20d": b_fwd20,
    })
    # Stock trades on days 0..20 and resumes on day 35 (suspended across day 21..34)
    traded_idx = list(range(21)) + list(range(35, 60))
    px = pd.DataFrame({
        "date": [dates[i] for i in traded_idx],
        "open": [10.0] * len(traded_idx),
        "high": [10.5] * len(traded_idx),
        "low": [9.5] * len(traded_idx),
        "close": [10.0 if i < 21 else 8.0 for i in traded_idx],
        "raw_close": [10.0 if i < 21 else 8.0 for i in traded_idx],
        "volume": [100_000.0] * len(traded_idx),
        "factor": [1.0] * len(traded_idx),
    })
    meta = {"listing_date": dates[0], "industry": "Tech", "is_consumer": 0, "is_food18": 0}
    panel = m02.build_stock_panel("09988", meta, px, None, bench, {}, {}, pd.DataFrame(columns=["date_dt", "sfc_avail_dt"]))
    assert panel is not None
    # Row i_t=0: t_entry=1 (close=10.0), t_sched=21 (suspended!), resumes at t_end_eff=35 (close=8.0)
    row0 = panel.iloc[0]
    expected_stock_ret = 8.0 / 10.0 - 1.0
    expected_bench_span_ret = b_close[35] / b_close[1] - 1.0
    assert abs(float(row0["fwd_ret_20d"]) - expected_stock_ret) < 1e-9
    assert abs(float(row0["fwd_excess_20d"]) - (expected_stock_ret - expected_bench_span_ret)) < 1e-9
    # Strictly differs from naive fixed 20d excess!
    assert abs(float(row0["fwd_excess_20d"]) - (expected_stock_ret - b_fwd20[0])) > 0.05

    # Part 2: Frozen short slot & capital deduction across rebalances in 04:run_rebalance_backtest
    rebal_d1 = dates[0]
    rebal_d2 = dates[20]
    rebal_d3 = dates[40]
    bt_rows = []
    # 12 shortable stocks -> k = min(top_k=3, max(3, 12//4=3)) = 3 slots!
    # On rebal_d1, HK00001 and HK00002 (worst 2 scores) get suspended and do NOT exit until dates[35] (> rebal_d2, < rebal_d3)!
    # Therefore on rebal_d2, 2 of 3 slots (66.7% weight) are STILL FROZEN -> rebal_d2 can ONLY open 1 new short (33.3% weight)!
    # On rebal_d3, both thawed (dates[35] <= dates[40]) -> full 3 slots (100% weight) available again!
    for d_str in dates[:45]:
        for s_i in range(1, 13):
            sym = f"HK{s_i:05d}"
            is_frozen_pair = (d_str == rebal_d1) and (s_i in (1, 2))
            bt_rows.append({
                "date": d_str,
                "symbol": sym,
                "code": f"{s_i:05d}",
                "name": sym,
                "industry": "Tech",
                "is_shortable": 1,
                "liquid": True,
                "score": float(s_i),  # ascending: HK00001..HK00003 are bottom-3 shorts
                "fwd_ret_20d": -0.10,
                "bench_fwd_20d": 0.01,
                "fwd_max_squeeze_20d": 0.02,
                "early_exit_20d": 1.0 if is_frozen_pair else 0.0,
                "actual_hold_days": 34.0 if is_frozen_pair else 20.0,
                "exit_date_20d": dates[35] if is_frozen_pair else dates[min(59, dates.index(d_str) + 21)],
                "close": 10.0,
                "raw_close": 10.0,
            })
    bt_df = pd.DataFrame(bt_rows)
    bt_df["date"] = pd.to_datetime(bt_df["date"])
    res_bt, trades = m04.run_rebalance_backtest(
        bt_df,
        score_col="score",
        top_k=3,
        long_mode="bench",
        real_turnover=True,
        return_trades=True,
    )
    trade_list = trades.to_dict("records") if isinstance(trades, pd.DataFrame) else list(trades)
    sh_d1 = [t for t in trade_list if t["side"] == "short" and t["rebal_date"] == rebal_d1]
    sh_d2 = [t for t in trade_list if t["side"] == "short" and t["rebal_date"] == rebal_d2]
    sh_d3 = [t for t in trade_list if t["side"] == "short" and t["rebal_date"] == rebal_d3]
    assert len(sh_d1) == 3
    # On rebal_d2: 2 slots frozen (HK00001, HK00002), ONLY 1 new short slot opened with ~33.33% weight!
    assert len(sh_d2) == 1
    assert sh_d2[0]["symbol"] not in {"HK00001", "HK00002"}
    assert abs(float(sh_d2[0]["weight_pct"]) - 33.33) < 0.2
    # On rebal_d3: all frozen slots thawed -> back to full 3 slots!
    assert len(sh_d3) == 3


if __name__ == "__main__":
    test_non_dec31_annual_report_lag_is_95_days()
    test_pit_shortable_sfc_and_suspended_early_exit()
    test_rebalance_backtest_does_not_drop_suspended_stocks_before_selection()
    test_transformer_checkpoint_roundtrip_and_feature_guard()
    test_v2_index_hedged_backtest_with_buffer_and_real_turnover()
    test_infer_only_end_to_end_flow()
    print("ALL 6 PIT & V2 TESTS PASSED!")
