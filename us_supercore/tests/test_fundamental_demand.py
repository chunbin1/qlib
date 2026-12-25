"""Comprehensive zero-lookahead, truncation-invariance, read-only & real-ticker tests for `us_supercore` fundamental demand."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from us_supercore.fundamental_demand import (
    FUNDAMENTAL_SIGNAL_COLS,
    PIT_DEMAND_RAW_COLS,
    SC_RESONANCE_COLS,
    align_snapshots_to_calendar,
    build_cik_demand_timeline_from_obj,
    build_pit_demand_panel,
    compute_supply_chain_resonance,
)
from us_supercore.score_single_ticker import score_single_ticker
from us_supercore.supply_chain_graph import (
    AI_REGIME_VALID_FROM,
    MSTR_BTC_TREASURY_VALID_FROM,
    build_supply_chain_map,
    resolve_ecosystem_edges_as_of,
    resolve_symbol_ecosystem,
)


def _synthetic_sec_companyfacts(*, include_future_restatement: bool = False) -> dict:
    """Construct minimal deterministic SEC XBRL companyfacts JSON with known filed dates."""
    # 5 quarters of revenue & inventory so YoY + QoQ metrics are well-defined on Q5 filing (2025-05-05)
    rev_recs = [
        {"start": "2024-01-01", "end": "2024-03-31", "val": 1000e6, "filed": "2024-05-02", "form": "10-Q", "accn": "a1"},
        {"start": "2024-04-01", "end": "2024-06-30", "val": 1100e6, "filed": "2024-08-02", "form": "10-Q", "accn": "a2"},
        {"start": "2024-07-01", "end": "2024-09-30", "val": 1200e6, "filed": "2024-11-04", "form": "10-Q", "accn": "a3"},
        {"start": "2024-10-01", "end": "2024-12-31", "val": 1300e6, "filed": "2025-02-18", "form": "10-K", "accn": "a4"},
        {"start": "2024-01-01", "end": "2024-12-31", "val": 4600e6, "filed": "2025-02-18", "form": "10-K", "accn": "a4"},
        {"start": "2025-01-01", "end": "2025-03-31", "val": 1500e6, "filed": "2025-05-05", "form": "10-Q", "accn": "a5"},
    ]
    if include_future_restatement:
        # Future restatement filed 2025-11-10 rewriting 2025-Q1 revenue from 1500M to 2500M
        rev_recs.append(
            {"start": "2025-01-01", "end": "2025-03-31", "val": 2500e6, "filed": "2025-11-10", "form": "10-Q/A", "accn": "a6"}
        )

    gp_recs = [
        {"start": "2024-10-01", "end": "2024-12-31", "val": 520e6, "filed": "2025-02-18", "form": "10-K", "accn": "a4"},
        {"start": "2024-01-01", "end": "2024-12-31", "val": 1840e6, "filed": "2025-02-18", "form": "10-K", "accn": "a4"},
        {"start": "2025-01-01", "end": "2025-03-31", "val": 675e6, "filed": "2025-05-05", "form": "10-Q", "accn": "a5"},
    ]
    inv_recs = [
        {"end": "2024-03-31", "val": 400e6, "filed": "2024-05-02", "form": "10-Q", "accn": "a1"},
        {"end": "2024-12-31", "val": 420e6, "filed": "2025-02-18", "form": "10-K", "accn": "a4"},
        {"end": "2025-03-31", "val": 440e6, "filed": "2025-05-05", "form": "10-Q", "accn": "a5"},
    ]
    bl_recs = [
        {"end": "2024-03-31", "val": 200e6, "filed": "2024-05-02", "form": "10-Q", "accn": "a1"},
        {"end": "2025-03-31", "val": 280e6, "filed": "2025-05-05", "form": "10-Q", "accn": "a5"},
    ]
    cap_recs = [
        {"start": "2024-01-01", "end": "2024-03-31", "val": 100e6, "filed": "2024-05-02", "form": "10-Q", "accn": "a1"},
        {"start": "2024-04-01", "end": "2024-06-30", "val": 100e6, "filed": "2024-08-02", "form": "10-Q", "accn": "a2"},
        {"start": "2024-07-01", "end": "2024-09-30", "val": 100e6, "filed": "2024-11-04", "form": "10-Q", "accn": "a3"},
        {"start": "2024-10-01", "end": "2024-12-31", "val": 100e6, "filed": "2025-02-18", "form": "10-K", "accn": "a4"},
        {"start": "2025-01-01", "end": "2025-03-31", "val": 160e6, "filed": "2025-05-05", "form": "10-Q", "accn": "a5"},
    ]
    return {
        "facts": {
            "us-gaap": {
                "Revenues": {"units": {"USD": rev_recs}},
                "GrossProfit": {"units": {"USD": gp_recs}},
                "InventoryNet": {"units": {"USD": inv_recs}},
                "ContractWithCustomerLiability": {"units": {"USD": bl_recs}},
                "PaymentsToAcquirePropertyPlantAndEquipment": {"units": {"USD": cap_recs}},
            }
        }
    }


def test_supply_chain_graph_structure_coverage_and_fallback() -> None:
    sc_map = build_supply_chain_map()
    ecos = sc_map["ecosystems"]
    assert 20 <= len(ecos) <= 25
    for req_key in (
        "memory_storage",
        "ai_compute_logic",
        "semi_equipment",
        "networking_optical",
        "hyperscale_cloud",
        "cybersecurity",
        "enterprise_saas",
        "power_grid_nuclear",
        "fintech_payments",
        "biopharma",
        "defense_aerospace",
        "oil_gas",
    ):
        assert req_key in ecos
        assert ecos[req_key]["label"]
        assert ecos[req_key]["demand_focus"]
        assert len(ecos[req_key]["upstream"]) >= 3
        assert len(ecos[req_key]["downstream"]) >= 3

    mem = ecos["memory_storage"]
    for sym in ("MU", "WDC", "STX", "SNDK", "NTAP", "PSTG"):
        assert sym in mem["peers"]
        assert sc_map["symbol_to_ecosystem"][sym] == "memory_storage"
    for up in ("LRCX", "AMAT", "KLAC", "ASML"):
        assert up in mem["upstream"]
    for dn in ("MSFT", "GOOGL", "AMZN", "META", "NVDA", "AVGO", "DELL", "ORCL"):
        assert dn in mem["downstream"]

    # Out-of-pool ETF & keyword fallback
    k_etf, _ = resolve_symbol_ecosystem("QQQ", company_name="Invesco QQQ Trust", is_etf=True, sc_map=sc_map)
    assert k_etf == "etf_broad_sector"
    k_baba, _ = resolve_symbol_ecosystem("BABA", company_name="Alibaba Group Holding Limited", is_etf=False, sc_map=sc_map)
    assert k_baba == "consumer_internet_media"
    k_q, _ = resolve_symbol_ecosystem("IONQ", company_name="IonQ, Inc. Quantum Computing", is_etf=False, sc_map=sc_map)
    assert k_q == "ai_compute_logic"


def test_pit_filed_plus_1td_and_zero_restatement_leakage() -> None:
    cal = [
        date(2025, 5, 2),
        date(2025, 5, 5),   # Filing date of Q1 2025 10-Q -> MUST NOT be visible on this day!
        date(2025, 5, 6),   # filed + 1td -> MUST become visible here!
        date(2025, 11, 10), # Filing date of 10-Q/A restatement -> MUST NOT be visible on this day!
        date(2025, 11, 11), # restatement effective date
    ]

    tl_orig = build_cik_demand_timeline_from_obj(_synthetic_sec_companyfacts(include_future_restatement=False))
    tl_rest = build_cik_demand_timeline_from_obj(_synthetic_sec_companyfacts(include_future_restatement=True))

    arr_orig, ford_orig = align_snapshots_to_calendar(tl_orig["snapshots"], cal)
    arr_rest, ford_rest = align_snapshots_to_calendar(tl_rest["snapshots"], cal)

    # On 2025-05-05 (filed date itself), Q1 2025 (rev_yoy = +50%) MUST NOT be visible yet
    assert np.isnan(arr_orig["pit_rev_yoy"][1])
    assert ford_orig[1] == date(2025, 2, 18).toordinal()

    # On 2025-05-06 (filed + 1td), Q1 2025 becomes visible!
    assert ford_orig[2] == date(2025, 5, 5).toordinal()
    # rev_yoy = (1500 - 1000) / 1000 = +0.50; inv_yoy = (440 - 400) / 400 = +0.10 -> tightness = +0.40
    assert arr_orig["pit_rev_yoy"][2] == pytest.approx(0.50, abs=1e-4)
    assert arr_orig["pit_inv_tightness"][2] == pytest.approx(0.40, abs=1e-4)
    # GM QoQ: Q1 2025 = 675/1500 = 0.45 vs Q4 2024 = 520/1300 = 0.40 -> +0.05
    assert arr_orig["pit_gm_qoq_delta"][2] == pytest.approx(0.05, abs=1e-4)
    # Backlog YoY: (280 - 200) / 200 = +0.40
    assert arr_orig["pit_backlog_yoy"][2] == pytest.approx(0.40, abs=1e-4)
    # CapEx YoY: (160 - 100) / 100 = +0.60
    assert arr_orig["pit_capex_yoy"][2] == pytest.approx(0.60, abs=1e-4)

    # Zero backward restatement leakage: dates <= 2025-11-10 MUST be bit-for-bit identical!
    for c in PIT_DEMAND_RAW_COLS:
        np.testing.assert_allclose(arr_orig[c][:4], arr_rest[c][:4], equal_nan=True, rtol=0.0, atol=0.0)
    # On 2025-11-11 (restatement filed + 1td), restated rev_yoy = (2500 - 1000)/1000 = +1.50 takes effect
    assert arr_rest["pit_rev_yoy"][4] == pytest.approx(1.50, abs=1e-4)


def test_leave_one_out_peer_breadth_and_blowoff_gate_safety() -> None:
    sc_map = build_supply_chain_map()
    d = pd.Timestamp("2026-12-22")

    def _make_df(mu_idio: float) -> pd.DataFrame:
        return pd.DataFrame(
            [
                # Memory storage peers: MU, WDC, STX, SNDK, NTAP
                {"date": d, "symbol": "MU", "idio_mom_120d": mu_idio, "anal_fb_60d": 1.0, "mom_252_21": 1.25, "high_252_ratio": 0.62, "log_dv_20d": 23.5, "z_rule_35": 0.8, "pit_inv_tightness": 0.5, "pit_capex_yoy": 0.4},
                {"date": d, "symbol": "WDC", "idio_mom_120d": -0.5, "anal_fb_60d": -1.0, "mom_252_21": 0.45, "high_252_ratio": 0.44, "log_dv_20d": 20.8, "z_rule_35": -1.2, "pit_inv_tightness": 0.2, "pit_capex_yoy": 0.3},
                {"date": d, "symbol": "STX", "idio_mom_120d": -0.3, "anal_fb_60d": -0.5, "mom_252_21": 0.55, "high_252_ratio": 0.52, "log_dv_20d": 20.9, "z_rule_35": -1.1, "pit_inv_tightness": 0.3, "pit_capex_yoy": 0.5},
                {"date": d, "symbol": "SNDK", "idio_mom_120d": -1.0, "anal_fb_60d": -1.0, "mom_252_21": 1.65, "high_252_ratio": 0.30, "log_dv_20d": 22.8, "z_rule_35": -0.7, "pit_inv_tightness": 0.5, "pit_capex_yoy": 0.0},
                {"date": d, "symbol": "NTAP", "idio_mom_120d": 1.3, "anal_fb_60d": 2.4, "mom_252_21": 0.40, "high_252_ratio": 0.83, "log_dv_20d": 19.0, "z_rule_35": 1.0, "pit_inv_tightness": -0.2, "pit_capex_yoy": 0.2},
                # Bear-market bottom recovery stock (mom_252_21 <= 0.50 -> NEVER killed as blowoff!)
                {"date": d, "symbol": "ACN", "idio_mom_120d": -0.05, "anal_fb_60d": 5.0, "mom_252_21": -0.20, "high_252_ratio": 0.65, "log_dv_20d": 20.2, "z_rule_35": 1.5, "pit_inv_tightness": np.nan, "pit_capex_yoy": 0.2},
                # Upstream & downstream nodes
                {"date": d, "symbol": "LRCX", "idio_mom_120d": -1.4, "anal_fb_60d": -0.9, "mom_252_21": 0.05, "high_252_ratio": 0.42, "log_dv_20d": 21.0, "z_rule_35": -0.8, "pit_inv_tightness": 0.3, "pit_capex_yoy": 0.2},
                {"date": d, "symbol": "MSFT", "idio_mom_120d": 1.2, "anal_fb_60d": 4.0, "mom_252_21": 0.05, "high_252_ratio": 0.85, "log_dv_20d": 22.5, "z_rule_35": 0.9, "pit_inv_tightness": np.nan, "pit_capex_yoy": 0.95},
            ]
        )

    r_pos = compute_supply_chain_resonance(_make_df(+1.5), sc_map=sc_map).set_index("symbol")
    r_neg = compute_supply_chain_resonance(_make_df(-0.15), sc_map=sc_map).set_index("symbol")

    # Strict leave-one-out: flipping MU's own idio_mom_120d does NOT change MU's own sc_peer_breadth (1/4 = 0.25)!
    assert r_pos.loc["MU", "sc_peer_breadth"] == pytest.approx(0.25, abs=1e-6)
    assert r_neg.loc["MU", "sc_peer_breadth"] == pytest.approx(0.25, abs=1e-6)
    # Whereas SNDK's sc_peer_breadth DOES reflect MU flipping from healthy (2/4=0.50) to unhealthy (1/4=0.25)!
    assert r_pos.loc["SNDK", "sc_peer_breadth"] == pytest.approx(0.50, abs=1e-6)
    assert r_neg.loc["SNDK", "sc_peer_breadth"] == pytest.approx(0.25, abs=1e-6)

    # Blowoff gate triggers on MU (when idio < 0) & SNDK, NEVER on bear-market recovery ACN!
    assert bool(r_neg.loc["MU", "is_blowoff_reversal"]) is True
    assert str(r_neg.loc["MU", "demand_cycle_stage"]) == "reversal_risk"
    assert bool(r_neg.loc["SNDK", "is_blowoff_reversal"]) is True
    assert bool(r_neg.loc["ACN", "is_blowoff_reversal"]) is False
    # Conditioned liquidity turns negative for blowoff stocks with high volume
    assert float(r_neg.loc["MU", "cond_log_dv_20d"]) < 0.0
    assert float(r_pos.loc["MU", "cond_log_dv_20d"]) > 0.0


@pytest.mark.skipif(
    not Path("~/.qlib/us_opt_roadmap/stage3/raw_sec/companyfacts").expanduser().is_dir(),
    reason="Local Stage-3 SEC companyfacts not installed",
)
def test_truncation_invariance_real_sec_data() -> None:
    """Truncating at end_date=2025-06-30 must produce 0.0 max diff vs full 2024..2026 build on all dates <= 2025-06-30."""
    syms = ["MU", "SNDK", "WDC", "STX", "NVDA", "MSFT", "ACN", "LRCX", "JPM"]
    dates_full = pd.bdate_range("2024-06-01", "2026-12-22")
    cutoff = pd.Timestamp("2025-06-30")

    keys_full = pd.MultiIndex.from_product([dates_full, syms], names=["date", "symbol"]).to_frame(index=False)
    p_full, meta_full, _ = build_pit_demand_panel(keys_full)
    p_trunc, meta_trunc, _ = build_pit_demand_panel(keys_full, end_date=cutoff)

    # Zero lookahead: every filing row has date_ord > last_filed_ord
    for m in (meta_full, meta_trunc):
        hf = m["last_filed_ord"] > 0
        assert int((m.loc[hf, "date_ord"] <= m.loc[hf, "last_filed_ord"]).sum()) == 0

    sub_full = p_full[p_full["date"] <= cutoff].sort_values(["date", "symbol"]).reset_index(drop=True)
    sub_trunc = p_trunc.sort_values(["date", "symbol"]).reset_index(drop=True)
    assert len(sub_full) == len(sub_trunc)
    for c in PIT_DEMAND_RAW_COLS:
        np.testing.assert_allclose(
            sub_full[c].to_numpy(dtype=np.float64),
            sub_trunc[c].to_numpy(dtype=np.float64),
            equal_nan=True,
            rtol=0.0,
            atol=0.0,
        )

    # Asset-light JPM and ACN have NaN inventory metrics (never crash or fabricate DIO)
    jpm_rows = sub_full[sub_full["symbol"] == "JPM"]
    acn_rows = sub_full[sub_full["symbol"] == "ACN"]
    assert jpm_rows["pit_inv_tightness"].isna().all()
    assert acn_rows["pit_inv_tightness"].isna().all()
    # Physical semi MU has valid DIO and tightness
    mu_rows = sub_full[sub_full["symbol"] == "MU"]
    assert mu_rows["pit_dio_days"].notna().mean() > 0.90
    assert mu_rows["pit_inv_tightness"].notna().mean() > 0.90


@pytest.mark.skipif(
    not Path("~/.qlib/us_supercore_cache/supercore_overnight_signals.parquet").expanduser().is_file(),
    reason="Local SuperCore cache not installed",
)
def test_score_single_ticker_fundamental_readonly_and_real_tickers() -> None:
    ov_p = Path("~/.qlib/us_supercore_cache/supercore_overnight_signals.parquet").expanduser()
    fund_p = Path("~/.qlib/us_supercore_cache/supercore_fundamental_signals.parquet").expanduser()
    ov_mtime_before = ov_p.stat().st_mtime_ns
    fund_mtime_before = fund_p.stat().st_mtime_ns if fund_p.is_file() else None

    for sym in ("MU", "SNDK", "ACN", "BABA"):
        res = score_single_ticker(sym, history_days=3, allow_network=False)
        assert res["ready"] is True
        fblk = res.get("fundamental")
        assert isinstance(fblk, dict) and fblk["available"] is True
        assert fblk["demand_cycle_stage"] in {"expansion", "divergence", "reversal_risk", "recovery", "neutral"}
        assert isinstance(fblk["metrics"], dict)
        for mk in (*PIT_DEMAND_RAW_COLS, *SC_RESONANCE_COLS):
            assert mk in fblk["metrics"]
        assert isinstance(fblk["supply_chain"], dict)
        assert set(fblk["supply_chain"].keys()) == {"downstream", "upstream", "peers"}

        if sym in ("MU", "SNDK"):
            assert fblk["sc_ecosystem"] == "memory_storage"
            assert fblk["is_blowoff_reversal"] is True
            assert fblk["demand_cycle_stage"] == "reversal_risk"
            assert fblk["blowoff_reason"]
            assert fblk["metrics"]["sc_peer_breadth"] is not None
            assert fblk["metrics"]["sc_peer_breadth"] <= 0.35
            if fblk["score_supercore_fund"] is not None:
                assert fblk["score_supercore_fund"] == -9.0
        elif sym == "ACN":
            assert fblk["is_blowoff_reversal"] is False
            assert fblk["metrics"]["pit_inv_tightness"] is None
        elif sym == "BABA":
            assert res["found_in_pool"] is False
            assert fblk["sc_ecosystem"] == "consumer_internet_media"

    # Strictly read-only on production Parquets!
    assert ov_p.stat().st_mtime_ns == ov_mtime_before
    if fund_mtime_before is not None:
        assert fund_p.stat().st_mtime_ns == fund_mtime_before


@pytest.mark.skipif(
    not Path("~/.qlib/us_supercore_cache/supercore_fundamental_signals.parquet").expanduser().is_file(),
    reason="supercore_fundamental_signals.parquet not yet published",
)
def test_published_fundamental_contract_schema_and_invariants() -> None:
    fund_p = Path("~/.qlib/us_supercore_cache/supercore_fundamental_signals.parquet").expanduser()
    df = pd.read_parquet(fund_p)
    assert list(df.columns) == list(FUNDAMENTAL_SIGNAL_COLS)
    assert len(df) > 1_000_000
    assert df["score_supercore_fund"].dtype == np.float64
    assert df["score_fund_raw_pre_veto"].dtype == np.float64
    assert df["z_demand_fund"].dtype == np.float32
    assert df["z_tree_cond"].dtype == np.float32
    assert df["is_blowoff_reversal"].dtype == bool

    for col in ("score_supercore_fund", "score_fund_raw_pre_veto", "z_demand_fund", "z_tree_cond"):
        assert np.isfinite(df[col].to_numpy(dtype=np.float64)).all(), f"Non-finite in {col}"

    valid_stages = {"expansion", "divergence", "reversal_risk", "recovery", "neutral"}
    assert set(df["demand_cycle_stage"].unique()).issubset(valid_stages)

    # Every blowoff-flagged row MUST be hard-vetoed to -9.0
    blow_rows = df[df["is_blowoff_reversal"]]
    assert not blow_rows.empty
    assert (blow_rows["score_supercore_fund"] == -9.0).all()


def test_fundamental_refresh_fail_closed_missing_seed_and_insample_recompute(tmp_path: Path) -> None:
    """Verify P1-a & P1-b: refuse last-fold in-sample history backfill when OOS seed is missing or recompute < fold_start."""
    import json

    from us_supercore.daily_refresh import SuperCoreRefreshError, run_fundamental_refresh

    cache_dir = tmp_path / "sc_cache"
    models_dir = tmp_path / "sc_models"
    apex_dir = tmp_path / "apex_cache"
    (cache_dir / "internal").mkdir(parents=True, exist_ok=True)
    (models_dir / "fund_v1").mkdir(parents=True, exist_ok=True)
    apex_dir.mkdir(parents=True, exist_ok=True)

    # Minimal fund_v1_meta.json with last_fold.fold_start = 2026-07-01
    (models_dir / "fund_v1" / "fund_v1_meta.json").write_text(
        json.dumps(
            {
                "folds": {
                    "fund_v1_h40": {"last_fold": {"fold_start": "2026-07-01", "train_end_date": "2026-04-30"}},
                    "fund_v1_h20": {"last_fold": {"fold_start": "2026-07-01", "train_end_date": "2026-05-29"}},
                    "fund_v1_mg_5s": {"last_fold": {"fold_start": "2026-07-01", "train_end_date": "2026-05-29"}},
                }
            }
        ),
        encoding="utf-8",
    )

    # P1-a: missing supercore_fundamental_signals.parquet -> MUST fail-closed (no full-history in-sample backfill!)
    with pytest.raises(SuperCoreRefreshError, match="样本外种子表"):
        run_fundamental_refresh(
            cache_dir=cache_dir,
            models_dir=models_dir,
            apex_cache_dir=apex_dir,
            hub_root=None,
            sync_hub=False,
        )

    # Create minimal seed + dummy upstream parquets to test P1-b
    pd.DataFrame(
        [{"date": "2026-12-21", "symbol": "MU", "score_supercore_fund": -9.0}]
    ).to_parquet(cache_dir / "supercore_fundamental_signals.parquet", index=False)
    for p in (
        cache_dir / "internal" / "alphapilot_stock_orth_d1.parquet",
        cache_dir / "internal" / "opt_iv_stock_d1.parquet",
        cache_dir / "internal" / "market_treasury_macro_d1.parquet",
        apex_dir / "market_state.parquet",
        apex_dir / "market_opt_iv_d1.parquet",
    ):
        pd.DataFrame({"date": [pd.Timestamp("2026-12-21")], "symbol": ["MU"]}).to_parquet(p, index=False)

    base_cols = [
        "date", "symbol", "vol_20d", "log_dv_20d",
        "idio_mom_120d", "fip_cont_60d", "fip_cont_120d", "mom_252_21", "sharpe_mom_120d",
        "high_252_ratio", "m5_late_early_diff_20d_fill", "anal_fb_60d", "fb_sent_20d",
        "fb_sent_accel", "earn_pead_score", "earn_fb_decay", "m5_amihud_20d_fill",
        "ivol_60d", "max_ret_20d",
    ]
    row_base = {c: 0.0 for c in base_cols}
    row_base["date"] = pd.Timestamp("2022-06-15")
    row_base["symbol"] = "MU"
    pd.DataFrame([row_base]).to_parquet(apex_dir / "us_apex_panel.parquet", index=False)

    # P1-b: recomputing historical date 2022-06-15 (< fold_start 2026-07-01) MUST fail-closed!
    with pytest.raises(SuperCoreRefreshError, match="样本内历史日期"):
        run_fundamental_refresh(
            recompute_dates=["2022-06-15"],
            cache_dir=cache_dir,
            models_dir=models_dir,
            apex_cache_dir=apex_dir,
            hub_root=None,
            sync_hub=False,
        )


def test_reused_ticker_date_bounded_cik_isolation(tmp_path: Path) -> None:
    """Verify P2-1: reused tickers strictly gate each CIK's SEC facts to its active [from, to] interval."""
    import gzip
    import json

    facts_dir = tmp_path / "facts"
    facts_dir.mkdir(parents=True, exist_ok=True)
    # Company A (old CIK 0000000001 active <= 2024-12-31) vs Company B (new CIK 0000000002 active >= 2025-01-01)
    obj_a = _synthetic_sec_companyfacts(include_future_restatement=False)
    obj_b = _synthetic_sec_companyfacts(include_future_restatement=True)
    with gzip.open(facts_dir / "CIK0000000001.json.gz", "wt", encoding="utf-8") as fh:
        json.dump(obj_a, fh)
    with gzip.open(facts_dir / "CIK0000000002.json.gz", "wt", encoding="utf-8") as fh:
        json.dump(obj_b, fh)

    ciks_p = tmp_path / "ciks_us.parquet"
    pd.DataFrame(
        [
            {"symbol": "REUSED", "cik": "0000000001", "from": pd.Timestamp("2020-01-01"), "to": pd.Timestamp("2025-06-30")},
            {"symbol": "REUSED", "cik": "0000000002", "from": pd.Timestamp("2025-07-01"), "to": pd.Timestamp("2026-12-31")},
        ]
    ).to_parquet(ciks_p, index=False)

    keys = pd.DataFrame(
        {
            "date": [pd.Timestamp("2025-05-06"), pd.Timestamp("2025-11-11")],
            "symbol": ["REUSED", "REUSED"],
        }
    )
    panel, _, _ = build_pit_demand_panel(
        keys,
        stage3_facts_dir=facts_dir,
        stage3_cik_map_path=tmp_path / "none.json",
        ciks_parquet_path=ciks_p,
        allow_network=False,
    )
    # 2025-05-06 gets Company A (+0.50), 2025-11-11 gets Company B (+1.50)
    assert panel.iloc[0]["pit_rev_yoy"] == pytest.approx(0.50, abs=1e-4)
    assert panel.iloc[1]["pit_rev_yoy"] == pytest.approx(1.50, abs=1e-4)


def test_h5_ai_supply_chain_regime_date_gate_prevents_pre2023_leak_and_blowoff_exemption() -> None:
    """[H-5] Adversarial regression: pre-2023-06-01 backtests MUST NOT see 2023-2026 AI power/HBM/800G cross-bindings
    or MSTR-in-SaaS, and MUST NOT falsely exempt pre-2023 utility blowoffs via future AI cloud/HVAC expansion.
    """
    sc_map = build_supply_chain_map()
    assert sc_map["ai_regime_valid_from"] == AI_REGIME_VALID_FROM == "2023-06-01"

    # 1. MSTR PIT ecosystem gate: SaaS before 2020-08-11, Fintech/Crypto from 2020-08-11 onward
    ek_mstr_2019, _ = resolve_symbol_ecosystem("MSTR", sc_map=sc_map, as_of_date="2019-06-15")
    ek_mstr_2021, _ = resolve_symbol_ecosystem("MSTR", sc_map=sc_map, as_of_date="2021-06-15")
    ek_mstr_now, _ = resolve_symbol_ecosystem("MSTR", sc_map=sc_map)
    assert ek_mstr_2019 == "enterprise_saas"
    assert ek_mstr_2021 == "fintech_payments"
    assert ek_mstr_now == "fintech_payments"
    assert MSTR_BTC_TREASURY_VALID_FROM == "2020-08-11"

    # 2. HVAC / electrical equipment (VRT, FIX, EME, ETN) are industrial_automation before 2023-06-01
    for hvac_sym in ("VRT", "FIX", "EME", "ETN"):
        ek_pre, _ = resolve_symbol_ecosystem(hvac_sym, sc_map=sc_map, as_of_date="2021-06-15")
        ek_post, _ = resolve_symbol_ecosystem(hvac_sym, sc_map=sc_map, as_of_date="2024-06-17")
        assert ek_pre == "industrial_automation", f"{hvac_sym} leaked into {ek_pre} pre-2023!"
        assert ek_post == "power_grid_nuclear"

    # 3. Direct edge gating checks on power_grid_nuclear, memory_storage, networking_optical, hyperscale_cloud
    pg_2021 = resolve_ecosystem_edges_as_of("power_grid_nuclear", "2021-06-15", sc_map=sc_map)
    pg_2024 = resolve_ecosystem_edges_as_of("power_grid_nuclear", "2024-06-17", sc_map=sc_map)
    for cloud_s in ("MSFT", "AMZN", "GOOGL", "META", "ORCL", "EQIX", "DLR", "CRWV"):
        assert cloud_s not in pg_2021["downstream"]
    for cloud_s in ("MSFT", "AMZN", "GOOGL", "META", "ORCL", "EQIX", "DLR"):
        assert cloud_s in pg_2024["downstream"]
    # CRWV IPO'd 2025-03-28 -> still excluded in 2024-06-17, active in 2025-06-17!
    assert "CRWV" not in pg_2024["downstream"]
    assert "CRWV" in resolve_ecosystem_edges_as_of("power_grid_nuclear", "2025-06-17", sc_map=sc_map)["downstream"]

    mem_2021 = resolve_ecosystem_edges_as_of("memory_storage", "2021-06-15", sc_map=sc_map)
    for ai_dn in ("NVDA", "AVGO", "SMCI", "ORCL"):
        assert ai_dn not in mem_2021["downstream"]
    opt_2021 = resolve_ecosystem_edges_as_of("networking_optical", "2021-06-15", sc_map=sc_map)
    assert "NVDA" not in opt_2021["upstream"] and "ALAB" not in opt_2021["upstream"]
    assert "CRWV" not in opt_2021["downstream"] and "ORCL" not in opt_2021["downstream"]

    # 4. End-to-end resonance & blowoff exemption invariance to hyperscale cloud CapEx prior to 2023-06-01
    def _build_cross_section(dt_str: str, cloud_capex: float) -> pd.DataFrame:
        d_ts = pd.Timestamp(dt_str)
        rows = [
            # Target utility CEG in blowoff pullback shape (mom_252_21 > 0.50, idio < 0, hi252 < 0.75)
            {"date": d_ts, "symbol": "CEG", "idio_mom_120d": -0.25, "anal_fb_60d": 0.4, "mom_252_21": 0.90, "high_252_ratio": 0.68, "log_dv_20d": 20.5, "z_rule_35": 0.2, "pit_inv_tightness": 0.6, "pit_gm_qoq_delta": 0.04, "pit_rev_accel": 0.15, "pit_rev_yoy": 0.25, "pit_backlog_yoy": 0.30, "pit_capex_yoy": 0.2},
            # Traditional utilities weak on this date
            {"date": d_ts, "symbol": "SO", "idio_mom_120d": -0.6, "anal_fb_60d": -0.5, "mom_252_21": 0.05, "high_252_ratio": 0.85, "log_dv_20d": 19.8, "z_rule_35": -0.5, "pit_gm_qoq_delta": -0.02, "pit_rev_accel": -0.05, "pit_capex_yoy": -0.1},
            {"date": d_ts, "symbol": "DUK", "idio_mom_120d": -0.4, "anal_fb_60d": -0.4, "mom_252_21": 0.04, "high_252_ratio": 0.84, "log_dv_20d": 19.7, "z_rule_35": -0.4, "pit_gm_qoq_delta": -0.01, "pit_rev_accel": -0.04, "pit_capex_yoy": -0.1},
            {"date": d_ts, "symbol": "NEE", "idio_mom_120d": -0.5, "anal_fb_60d": -0.3, "mom_252_21": 0.06, "high_252_ratio": 0.82, "log_dv_20d": 20.1, "z_rule_35": -0.3, "pit_gm_qoq_delta": -0.01, "pit_rev_accel": -0.03, "pit_capex_yoy": -0.05},
            # HVAC / electrical contractors booming
            {"date": d_ts, "symbol": "VRT", "idio_mom_120d": 1.8, "anal_fb_60d": 2.5, "mom_252_21": 0.80, "high_252_ratio": 0.96, "log_dv_20d": 21.0, "z_rule_35": 1.4, "pit_inv_tightness": 0.5, "pit_gm_qoq_delta": 0.05, "pit_capex_yoy": 0.5},
            {"date": d_ts, "symbol": "ETN", "idio_mom_120d": 1.5, "anal_fb_60d": 2.0, "mom_252_21": 0.50, "high_252_ratio": 0.95, "log_dv_20d": 21.2, "z_rule_35": 1.2, "pit_inv_tightness": 0.4, "pit_gm_qoq_delta": 0.03, "pit_capex_yoy": 0.4},
            {"date": d_ts, "symbol": "FIX", "idio_mom_120d": 1.6, "anal_fb_60d": 1.9, "mom_252_21": 0.60, "high_252_ratio": 0.94, "log_dv_20d": 20.4, "z_rule_35": 1.3, "pit_inv_tightness": 0.4, "pit_gm_qoq_delta": 0.04, "pit_capex_yoy": 0.45},
            {"date": d_ts, "symbol": "EME", "idio_mom_120d": 1.4, "anal_fb_60d": 1.7, "mom_252_21": 0.45, "high_252_ratio": 0.93, "log_dv_20d": 20.3, "z_rule_35": 1.1, "pit_inv_tightness": 0.3, "pit_gm_qoq_delta": 0.03, "pit_capex_yoy": 0.35},
            # Hyperscale cloud CapEx shock
            {"date": d_ts, "symbol": "MSFT", "idio_mom_120d": 1.2, "anal_fb_60d": 3.0, "mom_252_21": 0.35, "high_252_ratio": 0.95, "log_dv_20d": 23.0, "z_rule_35": 1.1, "pit_gm_qoq_delta": 0.02, "pit_rev_accel": 0.08, "pit_capex_yoy": cloud_capex},
            {"date": d_ts, "symbol": "AMZN", "idio_mom_120d": 1.1, "anal_fb_60d": 2.8, "mom_252_21": 0.30, "high_252_ratio": 0.94, "log_dv_20d": 23.1, "z_rule_35": 1.0, "pit_gm_qoq_delta": 0.02, "pit_rev_accel": 0.07, "pit_capex_yoy": cloud_capex},
            {"date": d_ts, "symbol": "GOOGL", "idio_mom_120d": 1.0, "anal_fb_60d": 2.5, "mom_252_21": 0.28, "high_252_ratio": 0.93, "log_dv_20d": 22.9, "z_rule_35": 0.9, "pit_gm_qoq_delta": 0.01, "pit_rev_accel": 0.06, "pit_capex_yoy": cloud_capex},
            {"date": d_ts, "symbol": "META", "idio_mom_120d": 1.3, "anal_fb_60d": 2.9, "mom_252_21": 0.40, "high_252_ratio": 0.96, "log_dv_20d": 22.8, "z_rule_35": 1.2, "pit_gm_qoq_delta": 0.03, "pit_rev_accel": 0.09, "pit_capex_yoy": cloud_capex},
            # Traditional industrial/commercial downstream & upstream
            {"date": d_ts, "symbol": "CAT", "idio_mom_120d": 0.9, "anal_fb_60d": -1.2, "mom_252_21": 0.10, "high_252_ratio": 0.85, "log_dv_20d": 21.1, "z_rule_35": 0.1, "pit_inv_tightness": -0.2, "pit_capex_yoy": -0.35},
            {"date": d_ts, "symbol": "DOW", "idio_mom_120d": -0.8, "anal_fb_60d": -1.5, "mom_252_21": -0.10, "high_252_ratio": 0.72, "log_dv_20d": 20.0, "z_rule_35": -0.9, "pit_inv_tightness": -0.3, "pit_capex_yoy": -0.40},
            {"date": d_ts, "symbol": "NUE", "idio_mom_120d": 0.7, "anal_fb_60d": -1.0, "mom_252_21": 0.08, "high_252_ratio": 0.83, "log_dv_20d": 20.2, "z_rule_35": 0.0, "pit_inv_tightness": -0.1, "pit_capex_yoy": -0.30},
            {"date": d_ts, "symbol": "XOM", "idio_mom_120d": 0.8, "anal_fb_60d": 1.2, "mom_252_21": 0.20, "high_252_ratio": 0.90, "log_dv_20d": 22.0, "z_rule_35": 0.7, "pit_inv_tightness": 0.2, "pit_capex_yoy": 0.10},
            # Pre-IPO / unlisted inactive row (`in_univ = 0`) MUST be completely ignored even if carrying extreme values
            {"date": d_ts, "symbol": "CRWV", "in_univ": 0, "close": np.nan, "idio_mom_120d": 9.9, "anal_fb_60d": 9.9, "mom_252_21": 2.0, "high_252_ratio": 1.0, "log_dv_20d": 25.0, "z_rule_35": 5.0, "pit_capex_yoy": 9.9},
        ]
        return pd.DataFrame(rows)

    res_2021 = compute_supply_chain_resonance(_build_cross_section("2021-06-15", +2.5), sc_map=sc_map).set_index("symbol")
    # In 2021 (< 2023-06-01): CEG peer breadth only looks at traditional utilities (SO, DUK, NEE -> 0/3 = 0.0, NOT VRT/ETN/FIX/EME!),
    # downstream pull is negative (CAT/DOW/NUE contracting, NOT MSFT/AMZN/GOOGL/META booming), and blowoff reversal is NOT exempted!
    assert res_2021.loc["CEG", "sc_peer_breadth"] == pytest.approx(0.0, abs=1e-6)
    assert float(res_2021.loc["CEG", "sc_customer_capex_pull"]) < 0.0
    assert bool(res_2021.loc["CEG", "is_blowoff_reversal"]) is True
    assert res_2021.loc["VRT", "sc_ecosystem"] == "industrial_automation"

    # In 2024 (>= 2023-06-01): AI regime activates -> VRT/ETN/FIX/EME join power_grid_nuclear (4/7 > 0.57 peer breadth)
    # and hyperscale cloud CapEx drives positive sc_customer_capex_pull for CEG!
    res_2024 = compute_supply_chain_resonance(_build_cross_section("2024-06-17", +2.5), sc_map=sc_map).set_index("symbol")
    assert res_2024.loc["VRT", "sc_ecosystem"] == "power_grid_nuclear"
    assert float(res_2024.loc["CEG", "sc_peer_breadth"]) == pytest.approx(4.0 / 7.0, abs=1e-6)
    assert float(res_2024.loc["CEG", "sc_customer_capex_pull"]) > 0.5

    # Mixed multi-date panel invariance: running 2021 + 2024 together yields exact same 2021 row as 2021-only!
    both_df = pd.concat([_build_cross_section("2021-06-15", +2.5), _build_cross_section("2024-06-17", +2.5)], ignore_index=True)
    res_both = compute_supply_chain_resonance(both_df, sc_map=sc_map)
    r21_from_both = res_both[res_both["date"] == pd.Timestamp("2021-06-15")].set_index("symbol")
    for col in ("sc_customer_capex_pull", "sc_upstream_confirm", "sc_peer_breadth", "z_demand_fund"):
        np.testing.assert_allclose(
            res_2021[col].to_numpy(dtype=np.float64),
            r21_from_both.loc[res_2021.index, col].to_numpy(dtype=np.float64),
            equal_nan=True,
            atol=1e-6,
        )


