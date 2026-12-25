"""Regression tests for US Apex PIT / anti-leakage audit fixes (H-2, M-4, H-6, L-2, H-9, M-2)."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

US_APEX_DIR = Path(__file__).resolve().parents[1]


def _load_module(name: str, rel_path: str):
    path = US_APEX_DIR / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. [H-2] Multi-horizon NN inner Train -> Early-Stopping Val embargo gap
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("horizon_td,embargo_td", [(10, 12), (20, 22), (40, 42)])
def test_h2_split_train_val_with_embargo_strict_gap(horizon_td: int, embargo_td: int) -> None:
    m05 = _load_module("m05_h2", "05_train_master_gate_gpu.py")
    retrain = _load_module("retrain_h2", "retrain_us_apex_live.py")
    s3 = _load_module("s3_h2", "experiments/stage3_train_ablation_colab.py")
    s4 = _load_module("s4_h2", "experiments/stage4_supercore_colab.py")

    all_tr_t = list(range(300))
    for mod in (m05, retrain, s3, s4):
        tr_t, va_t = mod.split_train_val_with_embargo(
            all_tr_t, embargo_td=embargo_td, horizon_td=horizon_td
        )
        assert len(tr_t) > 0 and len(va_t) >= 30
        assert int(va_t[0]) - int(tr_t[-1]) > horizon_td
        assert int(va_t[0]) - int(tr_t[-1]) >= embargo_td + 1
        # No overlap and exact embargo count dropped
        assert len(tr_t) + len(va_t) + max(embargo_td, horizon_td) == len(all_tr_t)

    # Insufficient days after embargo raises ValueError
    with pytest.raises(ValueError, match="Insufficient training days after embargo"):
        m05.split_train_val_with_embargo(list(range(60)), embargo_td=42, horizon_td=40)


def test_h2_all_five_nn_trainers_use_embargo_splitter() -> None:
    targets = [
        "05_train_master_gate_gpu.py",
        "retrain_us_apex_live.py",
        "experiments/exp_a_multi_horizon.py",
        "experiments/stage3_train_ablation_colab.py",
        "experiments/stage4_supercore_colab.py",
    ]
    for rel in targets:
        src = (US_APEX_DIR / rel).read_text(encoding="utf-8")
        assert "split_train_val_with_embargo(" in src, f"{rel} missing split_train_val_with_embargo"
        assert "all_tr_t[:-n_val]" not in src, f"{rel} still has unembargoed all_tr_t[:-n_val]"


# ---------------------------------------------------------------------------
# 2. [M-4] & [H-6] Right-tail active NaN, distress delisting haircut,
#    stage1b suspended mask & no-bfill combo vol, 06 index-removal returns
# ---------------------------------------------------------------------------

def test_m4_h6_forward_open_labels_active_tail_and_distress_haircut() -> None:
    m03 = _load_module("m03_pit", "03_build_features_and_dump_qlib.py")

    T = 80
    dates = pd.bdate_range("2022-01-03", periods=T)
    # ACTIVE: trades all the way to T-1 (100 -> 179)
    # MA_DELIST: orderly M&A buyout at t=35 at $50 (no crash, >= $2)
    # DISTRESS_PX: bankrupt stock delisting at t=35 with last close = $1.20 (< $2)
    # DISTRESS_DROP: bankrupt stock (SIVB/SBNY style) crashing from $100 -> $40 (-60% in 20d) at t=35
    open_df = pd.DataFrame(index=dates, columns=["ACTIVE", "MA_DELIST", "DISTRESS_PX", "DISTRESS_DROP"], dtype=float)
    close_df = open_df.copy()

    px_active = np.linspace(100.0, 179.0, T)
    open_df["ACTIVE"] = px_active
    close_df["ACTIVE"] = px_active + 0.5

    open_df.iloc[:36, 1] = 50.0
    close_df.iloc[:36, 1] = 50.0

    open_df.iloc[:36, 2] = 1.5
    close_df.iloc[:36, 2] = 1.5
    close_df.iloc[35, 2] = 1.2

    open_df.iloc[:36, 3] = 100.0
    close_df.iloc[:36, 3] = 100.0
    close_df.iloc[35, 3] = 40.0  # -60% 20-bar drop

    labels = m03.compute_forward_open_labels(open_df, close_df, horizons=(10, 40), active_tail_buffer=5)
    f40 = labels["fwd_open_40"]

    # Active stock: target = t + 1 + 40 > T - 1 => strictly NaN (t >= 39)
    assert f40["ACTIVE"].iloc[39:].isna().all()
    # Last mature active row t=38 -> entry open[39], exit open[79]
    assert np.isclose(f40["ACTIVE"].iloc[38], open_df["ACTIVE"].iloc[79] / open_df["ACTIVE"].iloc[39] - 1.0)

    # Orderly M&A delisting at lv=35: t=20 enters at open[21]=50, settles at close[35]=50 (no haircut)
    assert np.isclose(f40["MA_DELIST"].iloc[20], 0.0)

    # Distress price < $2.0: settles at 1.2 * 0.70 = 0.84 -> 0.84 / 1.5 - 1.0
    assert np.isclose(f40["DISTRESS_PX"].iloc[20], (1.2 * 0.70) / 1.5 - 1.0)

    # Distress 20d drop <= -50%: settles at 40.0 * 0.70 = 28.0 -> 28.0 / 100.0 - 1.0 = -0.72
    assert np.isclose(f40["DISTRESS_DROP"].iloc[20], (40.0 * 0.70) / 100.0 - 1.0)


def test_m4_filter_mature_horizon_rows_drops_incomplete_tail() -> None:
    m03 = _load_module("m03_audit", "03_build_features_and_dump_qlib.py")
    dates = pd.bdate_range("2024-01-02", periods=60)
    df = pd.DataFrame({"date": dates, "feat": np.arange(60, dtype=float), "fwd_open_20": 0.01})
    mature = m03.filter_mature_horizon_rows(df, horizon=20, calendar=dates)
    # Latest mature index is 60 - 20 - 2 = 38 (39 rows: 0..38)
    assert len(mature) == 39
    assert mature["date"].max() == dates[38]


def test_h6_stage1b_combo_metrics_no_bfill_lookahead_and_suspended_mask() -> None:
    s1b = _load_module("s1b_pit", "experiments/stage1b_short_rev_eval.py")

    dates = pd.bdate_range("2020-01-02", periods=60)
    rng = np.random.default_rng(7)
    r_a = pd.Series(rng.normal(0.0005, 0.01, size=60), index=dates)
    r_b = pd.Series(rng.normal(0.0004, 0.015, size=60), index=dates)

    # First 21 days (before 20d rolling std + shift(2) is ready) MUST use equal 50/50 weights,
    # matching fixed w_b=0.5 exactly (zero .bfill() lookahead from day 22+).
    m_rp_warm = s1b._combo_metrics(r_a.iloc[:21], r_b.iloc[:21], mode="rp60")
    m_eq_warm = s1b._combo_metrics(r_a.iloc[:21], r_b.iloc[:21], mode="fixed", w_b=0.5)
    assert np.isclose(m_rp_warm["cagr"], m_eq_warm["cagr"], atol=1e-12)
    assert np.isclose(m_rp_warm["sharpe"], m_eq_warm["sharpe"], atol=1e-12)

    # Ensure source has no .bfill() in executable code and passes real suspended_mat
    src = (US_APEX_DIR / "experiments/stage1b_short_rev_eval.py").read_text(encoding="utf-8")
    code_lines = [ln for ln in src.splitlines() if not ln.lstrip().startswith("#")]
    assert not any(".bfill(" in ln for ln in code_lines)
    assert "suspended=suspended_mat" in src
    assert "suspended=np.zeros(" not in src

    # Adversarial Case A: exec_open is forward-filled at $70.0 (just like UsApexBundle),
    # while exec_valid[:, 1] == False (SBNY halted) -> SBNY MUST have ZERO trades!
    T_a = 10
    d_strs_a = [d.strftime("%Y%m%d") for d in pd.bdate_range("2023-03-01", periods=T_a)]
    exec_open_a = np.column_stack([np.full(T_a, 100.0), np.full(T_a, 70.0)])
    exec_valid_a = np.column_stack([np.ones(T_a, dtype=bool), np.zeros(T_a, dtype=bool)])
    ret1_a = np.zeros((T_a, 2), dtype=np.float64)
    bundle_a = SimpleNamespace(
        dates=d_strs_a,
        symbols=["AAPL", "SBNY"],
        ret1_open=ret1_a,
        ret1_close=ret1_a,
        exec_open=exec_open_a,
        exec_close=exec_open_a,
        beta=np.ones((T_a, 2), dtype=np.float64),
        etf_open_r={"SPY": np.zeros(T_a), "BIL": np.zeros(T_a)},
        etf_close_r={"SPY": np.zeros(T_a), "BIL": np.zeros(T_a)},
        etf_exec_open={"SPY": np.full(T_a, 400.0), "BIL": np.full(T_a, 91.0)},
        etf_exec_close={"SPY": np.full(T_a, 400.0), "BIL": np.full(T_a, 91.0)},
    )
    scores_a = np.array([[0.1, 2.0]] * T_a, dtype=np.float64)
    vol20_a = np.full((T_a, 2), 0.25, dtype=np.float64)
    allow_a = np.ones((T_a, 2), dtype=bool)
    res_a = s1b.execute_short_rev_whole_share(
        bundle_a,
        scores_a,
        vol20_a,
        allow_a,
        allow_a,
        mode="long_etf_hedge",
        hedge_etf="SPY",
        k=2,
        rebal_freq=2,
        buffer=0,
        start_date=d_strs_a[0],
        end_date=d_strs_a[-1],
        exec_valid=exec_valid_a,
    )
    sbny_trades_a = [
        tr for tr in res_a["trades"] if (tr["symbol"] if isinstance(tr, dict) else tr.symbol) == "SBNY"
    ]
    assert len(sbny_trades_a) == 0, f"Expected 0 trades for halted SBNY, got {sbny_trades_a}"

    # Adversarial Case B: buy SBNY on day 0 at $70, then SBNY halts for >45 consecutive days
    # with ffilled $70 price -> max_consec_halted_days=45 MUST trigger causal write-off/liquidation
    T_b = 55
    d_strs_b = [d.strftime("%Y%m%d") for d in pd.bdate_range("2023-03-01", periods=T_b)]
    exec_open_b = np.column_stack([np.full(T_b, 100.0), np.full(T_b, 70.0)])
    exec_valid_b = np.ones((T_b, 2), dtype=bool)
    exec_valid_b[1:, 1] = False  # SBNY permanently halts after day 0 entry
    ret1_b = np.zeros((T_b, 2), dtype=np.float64)
    bundle_b = SimpleNamespace(
        dates=d_strs_b,
        symbols=["AAPL", "SBNY"],
        ret1_open=ret1_b,
        ret1_close=ret1_b,
        exec_open=exec_open_b,
        exec_close=exec_open_b,
        beta=np.ones((T_b, 2), dtype=np.float64),
        etf_open_r={"SPY": np.zeros(T_b), "BIL": np.zeros(T_b)},
        etf_close_r={"SPY": np.zeros(T_b), "BIL": np.zeros(T_b)},
        etf_exec_open={"SPY": np.full(T_b, 400.0), "BIL": np.full(T_b, 91.0)},
        etf_exec_close={"SPY": np.full(T_b, 400.0), "BIL": np.full(T_b, 91.0)},
    )
    scores_b = np.array([[0.1, 2.0]] * T_b, dtype=np.float64)
    vol20_b = np.full((T_b, 2), 0.25, dtype=np.float64)
    allow_b = np.ones((T_b, 2), dtype=bool)
    res_b = s1b.execute_short_rev_whole_share(
        bundle_b,
        scores_b,
        vol20_b,
        allow_b,
        allow_b,
        mode="long_etf_hedge",
        hedge_etf="SPY",
        k=2,
        rebal_freq=20,
        buffer=0,
        start_date=d_strs_b[0],
        end_date=d_strs_b[-1],
        exec_valid=exec_valid_b,
    )
    # Day 0 buys SBNY; after 45 consecutive halted days max_consec_halted_days=45 triggers
    # causal prolonged_halt_delist liquidation (whereas max_consec_halted_days=0 never liquidates).
    sbny_trades_b = [
        tr for tr in res_b["trades"] if (tr["symbol"] if isinstance(tr, dict) else tr.symbol) == "SBNY"
    ]
    assert len(sbny_trades_b) >= 2, f"Expected day-0 buy + prolonged-halt liquidation, got {sbny_trades_b}"
    assert any(
        (tr.get("reason") == "prolonged_halt_delist" or tr.get("side") == "SELL")
        for tr in sbny_trades_b[1:]
        if isinstance(tr, dict)
    ), f"Expected prolonged_halt_delist liquidation trade, got {sbny_trades_b}"
    res_b_no_cap = s1b.execute_short_rev_whole_share(
        bundle_b,
        scores_b,
        vol20_b,
        allow_b,
        allow_b,
        mode="long_etf_hedge",
        hedge_etf="SPY",
        k=2,
        rebal_freq=20,
        buffer=0,
        start_date=d_strs_b[0],
        end_date=d_strs_b[-1],
        exec_valid=exec_valid_b,
        max_consec_halted_days=0,
    )
    sbny_trades_no_cap = [
        tr for tr in res_b_no_cap["trades"] if (tr["symbol"] if isinstance(tr, dict) else tr.symbol) == "SBNY"
    ]
    assert len(sbny_trades_no_cap) == 1, f"Without max_consec_halted_days cap, SBNY stays stuck: {sbny_trades_no_cap}"


def test_h6_06_backtest_fills_index_removal_returns_from_wide_open() -> None:
    m06 = _load_module("m06_pit", "06_backtest_and_stress.py")
    dates = pd.bdate_range("2023-01-02", periods=6)
    wide_open = pd.DataFrame(
        {
            "AAA": [100.0, 102.0, 104.0, 106.0, 108.0, 110.0],
            "REMOVED": [50.0, 50.0, 40.0, 32.0, 32.0, 32.0],
            "DELISTED": [10.0, 10.0, np.nan, np.nan, np.nan, np.nan],
        },
        index=dates,
    )
    wide_close = wide_open.copy()

    # REMOVED leaves the index on day 1 (panel_ret1 becomes NaN), but still drops -20% on day 2!
    panel_ret1 = pd.DataFrame(
        {
            "AAA": [104.0 / 102.0 - 1.0, 106.0 / 104.0 - 1.0, 108.0 / 106.0 - 1.0, 110.0 / 108.0 - 1.0],
            "REMOVED": [40.0 / 50.0 - 1.0, np.nan, np.nan, np.nan],
            "DELISTED": [0.0, np.nan, np.nan, np.nan],
        },
        index=dates[:4],
    )
    ret1_m = m06.build_stock_ret1_open_matrix(panel_ret1, wide_open, wide_close, dates[:4])
    # Day 1 for REMOVED: open[2]=40 -> open[3]=32 => -20% (NOT 0.0!)
    assert np.isclose(ret1_m.loc[dates[1], "REMOVED"], 32.0 / 40.0 - 1.0)
    # Day 2 for DELISTED: no price data => 0.0 fallback
    assert ret1_m.loc[dates[2], "DELISTED"] == 0.0


# ---------------------------------------------------------------------------
# 3. [L-2] & [H-9] YAML 1.1 ON ticker coercion & PIT rename date bounds
# ---------------------------------------------------------------------------

def test_l2_h9_yaml_ticker_on_not_coerced_to_bool_and_pit_rename_bounds(tmp_path: Path, monkeypatch) -> None:
    m01 = _load_module("m01_pit", "01_build_universe_and_news_input.py")

    sample_yaml = """
tickers_on_Jan_1:
  - AAPL
  - ON
  - NO
  - YES
  - OFF
changes:
  2023-06-20:
    difference:
      - OFF
    union:
      - NVDA
"""
    parsed = m01.safe_load_yaml_tickers(sample_yaml)
    assert parsed["tickers_on_Jan_1"] == ["AAPL", "ON", "NO", "YES", "OFF"]
    assert all(isinstance(x, str) for x in parsed["tickers_on_Jan_1"])

    # Verify load_ndx_snapshots preserves "ON" (never "TRUE")
    ndx_dir = tmp_path / "universes" / "NDX"
    ndx_dir.mkdir(parents=True)
    (ndx_dir / "2023.yaml").write_text(sample_yaml, encoding="utf-8")
    monkeypatch.setattr(m01, "CBQ_DATA", tmp_path)
    snaps, all_ndx = m01.load_ndx_snapshots(rename=m01.make_renamer({}))
    assert "ON" in all_ndx
    assert "TRUE" not in all_ndx
    assert "ON" in snaps[0][1]

    # PIT rename with (valid_from, valid_to) date bounds prevents ticker reuse collision
    ren = m01.make_renamer(
        {"FB": "META", "VIAB": ("PARA", "2006-01-01", "2019-12-04")},
        date_bounds={"FB": ("2012-05-18", "2022-06-09")},
    )
    assert ren("FB", as_of="2020-01-01") == "META"
    assert ren("FB", as_of="2010-01-01") == "FB"      # before valid_from
    assert ren("FB", as_of="2023-01-01") == "FB"      # after valid_to
    assert ren("VIAB", as_of="2018-06-01") == "PARA"
    assert ren("VIAB", as_of="2021-01-01") == "VIAB"
    # Backward compatible without as_of
    assert ren("FB") == "META"

    # Default make_renamer() automatically inherits news_core TICKER_REUSE_EFFECTIVE/EXPIRY bounds
    ren_default = m01.make_renamer({"HCP": "DOC", "FI": "FISV", "CDAY": "DAY"})
    assert ren_default("HCP", as_of="2018-06-01") == "DOC"
    assert ren_default("HCP", as_of="2022-06-01") == "HCP"  # post-2019-12-31 HashiCorp HCP
    assert ren_default("FI", as_of="2019-06-01") == "FI"    # pre-2023-06-07 Frank's International FI
    assert ren_default("FI", as_of="2024-06-01") == "FISV"  # post-2023-06-07 Fiserv FI
    assert ren_default("CDAY", as_of="2020-06-01") == "DAY" # non-reused ticker stays mapped


# ---------------------------------------------------------------------------
# 4. [M-2] exp_b causal sign estimation & cutoff-bounded ticker company map
# ---------------------------------------------------------------------------

def test_m2_exp_b_causal_sign_ignores_post_2018_oos() -> None:
    exp_b = _load_module("exp_b_m2", "experiments/exp_b_decomp_audit_and_train.py")

    dates = pd.bdate_range("2016-01-04", "2019-06-28")
    rng = np.random.default_rng(123)
    rows = []
    syms = [f"S{i:02d}" for i in range(25)]
    for d in dates:
        f_vals = rng.normal(size=len(syms))
        # Pre-2018: strongly positive IC; Post-2018: strongly negative IC
        y_vals = (0.05 * f_vals + rng.normal(0, 0.01, size=len(syms))) if d < pd.Timestamp("2018-01-01") else (-0.05 * f_vals)
        for s, fv, yv in zip(syms, f_vals, y_vals):
            rows.append((d, s, fv, yv))
    panel = pd.DataFrame(rows, columns=["date", "symbol", "sig", "fwd_open_40"])

    sgn1 = exp_b.compute_causal_consistent_sign(panel, "sig", default_sign=-1, cutoff_date="2018-01-01")
    assert sgn1 == 1

    # Flip/corrupt all OOS (>= 2018-01-01) and embargo tail right before 2018-01-01 -> result MUST NOT change
    panel_mut = panel.copy()
    panel_mut.loc[panel_mut["date"] >= pd.Timestamp("2017-11-15"), "fwd_open_40"] *= -100.0
    sgn2 = exp_b.compute_causal_consistent_sign(panel_mut, "sig", default_sign=-1, cutoff_date="2018-01-01")
    assert sgn2 == sgn1


def test_m2_exp_b_qwen_ticker_company_map_respects_cutoff_date() -> None:
    qwen_mod = _load_module("qwen_m2", "experiments/exp_b_qwen_news.py")
    news_df = pd.DataFrame(
        {
            "trade_date": [
                "2016-05-01", "2016-06-01", "2016-07-01",
                "2022-05-01", "2022-06-01", "2022-07-01",
            ],
            "symbols": ["META", "META", "META", "META", "META", "META"],
            "headline": [
                "Facebook Inc (NASDAQ: META) beats estimates",
                "Facebook Inc (NASDAQ: META) raises guidance",
                "Facebook Inc (NASDAQ: META) expands ads",
                "Meta Platforms Inc (NASDAQ: META) launches VR",
                "Meta Platforms Inc (NASDAQ: META) reports Q2",
                "Meta Platforms Inc (NASDAQ: META) invests in AI",
            ],
        }
    )
    co_pre = qwen_mod.build_ticker_company_map(news_df, cutoff_date="2017-12-31")
    assert "META" in co_pre
    assert any("Facebook" in n for n in co_pre["META"])
    assert not any("Meta Platforms" in n for n in co_pre["META"])

    co_full = qwen_mod.build_ticker_company_map(news_df, cutoff_date="2023-12-31")
    assert any("Meta Platforms" in n for n in co_full["META"])


def test_p2_n3_stage1b_passes_prolonged_halt_haircut_030() -> None:
    """[P2-N3] execute_short_rev_whole_share passes prolonged_halt_haircut=0.30 when DailyEventRunner accepts it."""
    from types import SimpleNamespace
    from unittest.mock import patch

    stage1b = _load_module("stage1b_haircut", "experiments/stage1b_short_rev_eval.py")
    dates = ["20230103", "20230104", "20230105"]
    T, N = 3, 2
    bundle = SimpleNamespace(
        dates=dates,
        symbols=["AAA", "BBB"],
        ret1_open=np.zeros((T, N), dtype=np.float64),
        ret1_close=np.zeros((T, N), dtype=np.float64),
        exec_open=np.full((T, N), 100.0, dtype=np.float64),
        exec_close=np.full((T, N), 100.0, dtype=np.float64),
        beta=np.ones((T, N), dtype=np.float64),
        etf_open_r={"SPY": np.zeros(T), "BIL": np.zeros(T)},
        etf_close_r={"SPY": np.zeros(T), "BIL": np.zeros(T)},
        etf_exec_open={"SPY": np.full(T, 400.0), "BIL": np.full(T, 91.0)},
        etf_exec_close={"SPY": np.full(T, 400.0), "BIL": np.full(T, 91.0)},
    )
    captured: dict[str, object] = {}

    class _MockRunner:
        def __init__(self, strategy, view, broker, *, policy, trade_days=None, max_consec_halted_days=0, prolonged_halt_haircut=0.0):
            captured["max_consec_halted_days"] = max_consec_halted_days
            captured["prolonged_halt_haircut"] = prolonged_halt_haircut

        def run(self):
            return SimpleNamespace(equity=[100_000.0] * (T + 1), trades=[])

    with patch.object(stage1b, "DailyEventRunner", _MockRunner):
        stage1b.execute_short_rev_whole_share(
            bundle,
            scores=np.ones((T, N)),
            vol20=np.full((T, N), 0.2),
            long_allow=np.ones((T, N), dtype=bool),
            short_allow=np.ones((T, N), dtype=bool),
            mode="long_etf",
            hedge_etf="SPY",
            k=1,
            start_date=dates[0],
            end_date=dates[-1],
        )

    assert captured["max_consec_halted_days"] == 45
    assert captured["prolonged_halt_haircut"] == pytest.approx(0.30)


def test_06_backtest_main_tolerates_legacy_panel_columns_absent_in_wide_close(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure 06_backtest_and_stress.main() safely reindexes ret1_close_m when panel has legacy symbols absent in wide_close."""
    mod06 = _load_module("apex_06_col_reindex", "06_backtest_and_stress.py")
    dates = pd.bdate_range("2023-01-03", periods=45)
    rows = []
    for d in dates:
        for i, sym in enumerate(("AAA", "LEGACY_CTL")):
            rows.append(
                {
                    "date": d,
                    "symbol": sym,
                    "fwd_open_1": 0.002 if i == 0 else -0.001,
                    "raw_log_dv_20d": 18.0,
                    "beta_spy_60": 1.0,
                    "idio_mom_120d": 0.1 * (1 - i),
                    "fip_cont_60d": 0.1 * (1 - i),
                    "fip_cont_120d": 0.1 * (1 - i),
                    "mom_252_21": 0.1 * (1 - i),
                    "sharpe_mom_120d": 0.1 * (1 - i),
                    "high_252_ratio": 0.9,
                    "m5_late_early_diff_20d_fill": 0.01,
                    "anal_fb_60d": 0.1,
                    "fb_sent_20d": 0.1,
                    "fb_sent_accel": 0.05,
                    "earn_pead_score": 0.1,
                    "earn_fb_decay": 0.1,
                    "m5_amihud_20d_fill": 0.01,
                    "ivol_60d": 0.02,
                    "max_ret_20d": 0.03,
                }
            )
    pd.DataFrame(rows).to_parquet(tmp_path / "us_apex_panel.parquet", index=False)
    tree_df = pd.DataFrame(
        {
            "date": [r["date"] for r in rows],
            "symbol": [r["symbol"] for r in rows],
            "fwd_open_1": [r["fwd_open_1"] for r in rows],
            "raw_log_dv_20d": [r["raw_log_dv_20d"] for r in rows],
            "pred_lgb_mono": 0.1,
            "pred_cat_mono": 0.1,
            "pred_nofb_mono": 0.1,
            "pred_no5m_mono": 0.1,
        }
    )
    tree_df.to_parquet(tmp_path / "pred_monotone_trees.parquet", index=False)
    # Note: wide_open / wide_close deliberately omit LEGACY_CTL!
    w_cols = {"AAA": np.linspace(100, 110, len(dates)), "SPY": np.linspace(400, 420, len(dates)), "QQQ": np.linspace(300, 320, len(dates)), "SPMO": np.linspace(60, 65, len(dates)), "IWM": np.linspace(180, 190, len(dates)), "GLD": np.linspace(170, 175, len(dates)), "BIL": np.full(len(dates), 91.5)}
    pd.DataFrame(w_cols, index=dates).to_parquet(tmp_path / "wide_open.parquet")
    pd.DataFrame(w_cols, index=dates).to_parquet(tmp_path / "wide_close.parquet")
    pd.DataFrame(
        {"spy_above_sma200": 1.0, "spy_sma50_200": 1.0, "spy_mom_20d": 0.02, "spx_breadth_200": 0.6, "gld_mom_60d": 0.03},
        index=dates,
    ).to_parquet(tmp_path / "market_state.parquet")

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    monkeypatch.setattr(mod06, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(mod06, "OUT_DIR", out_dir)
    mod06.main()
    assert (out_dir / "us_apex_backtest_report.txt").is_file()

