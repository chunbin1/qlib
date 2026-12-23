"""Unit tests for zero-lookahead dynamic sector self-discovery & causal lead-lag engine."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from us_supercore.dynamic_cluster_engine import (
    DYNAMIC_ANCHORS_FILENAME,
    align_incremental_dynamic_anchors_and_signals,
    attach_ticker_to_dynamic_cluster_on_date,
    build_dynamic_clusters_and_resonance,
    build_snn_sparse_affinity,
    compute_eqw_stripped_corr,
    compute_pit_news_comention_affinity,
    discover_balanced_communities,
    discover_causal_cluster_edges,
    extract_cik_xbrl_earliest_filed,
    query_pit_xbrl_flags_at_date,
)


def test_eqw_stripped_snn_louvain_recovers_latent_themes_under_macro_crash() -> None:
    """Even when a huge market-wide crash factor dominates raw returns, eqw-stripping + SNN Louvain recovers pure clusters."""
    rng = np.random.default_rng(42)
    T = 160
    # 3 distinct 6-stock latent themes + huge common market factor (3x volatility of theme factor!)
    mkt = rng.normal(0.0, 0.025, size=(T, 1))
    theme_f = rng.normal(0.0, 0.012, size=(T, 3))
    noise = rng.normal(0.0, 0.006, size=(T, 18))

    rets = np.zeros((T, 18), dtype=np.float64)
    for g in range(3):
        sl = slice(g * 6, (g + 1) * 6)
        betas = rng.uniform(0.85, 1.25, size=(1, 6))
        rets[:, sl] = mkt @ betas + theme_f[:, [g]] + noise[:, sl]

    corr, ok = compute_eqw_stripped_corr(rets, min_obs=20, shrinkage=0.10)
    assert ok.all()
    snn = build_snn_sparse_affinity(np.maximum(0.0, corr), k=5)
    labels = discover_balanced_communities(snn, np.maximum(0.0, corr), min_size=4, max_size=10)

    # All 3 ground-truth blocks must be cleanly separated with 100% purity
    g0, g1, g2 = set(labels[0:6]), set(labels[6:12]), set(labels[12:18])
    assert len(g0) == 1 and len(g1) == 1 and len(g2) == 1
    assert len(g0 | g1 | g2) == 3


def test_causal_directed_lead_lag_discovers_true_direction_only() -> None:
    """When Cluster A's 10d impulse Granger-leads Cluster B's next-10d return, edge A -> B fires and B -> A does not."""
    rng = np.random.default_rng(123)
    n_blocks = 24
    block_len = 10
    W = n_blocks * block_len
    N = 15  # 5 stocks in A (0..4), 5 in B (5..9), 5 in neutral background C (10..14)

    a_blk = rng.normal(0.0, 0.04, size=n_blocks)
    b_blk = np.zeros(n_blocks, dtype=np.float64)
    b_blk[0] = rng.normal(0.0, 0.02)
    for k in range(1, n_blocks):
        b_blk[k] = 0.80 * a_blk[k - 1] + rng.normal(0.0, 0.015)
    c_blk = rng.normal(0.0, 0.03, size=n_blocks)

    # Add common daily market return so equal-weight stripping is exercised
    mkt = rng.normal(0.0, 0.01, size=(W, 1))
    rets = np.zeros((W, N), dtype=np.float64)
    for k in range(n_blocks):
        t0, t1 = k * block_len, (k + 1) * block_len
        rets[t0:t1, 0:5] = mkt[t0:t1] + a_blk[k] / block_len + rng.normal(0.0, 0.002, size=(block_len, 5))
        rets[t0:t1, 5:10] = mkt[t0:t1] + b_blk[k] / block_len + rng.normal(0.0, 0.002, size=(block_len, 5))
        rets[t0:t1, 10:15] = mkt[t0:t1] + c_blk[k] / block_len + rng.normal(0.0, 0.002, size=(block_len, 5))

    clusters = {"dyn_c001": [0, 1, 2, 3, 4], "dyn_c002": [5, 6, 7, 8, 9], "dyn_c003": [10, 11, 12, 13, 14]}
    syms = [f"A{i}" for i in range(5)] + [f"B{i}" for i in range(5)] + [f"C{i}" for i in range(5)]
    empty_q = np.full((6, N), np.nan, dtype=np.float64)
    raw_aff = np.full((N, N), 0.1, dtype=np.float64)
    np.fill_diagonal(raw_aff, 0.0)

    edges, dn_by_c, up_by_c, net_flow = discover_causal_cluster_edges(
        clusters,
        ret_window_252=rets,
        anal_window_252=np.zeros_like(rets),
        capex_q_hist=empty_q,
        backlog_q_hist=empty_q,
        rev_acc_q_hist=empty_q,
        gm_qoq_q_hist=empty_q,
        news_sim=np.zeros((N, N), dtype=np.float64),
        raw_aff=raw_aff,
        syms_active=syms,
    )

    ab_edges = [e for e in edges if e["source"] == "dyn_c001" and e["target"] == "dyn_c002"]
    ba_edges = [e for e in edges if e["source"] == "dyn_c002" and e["target"] == "dyn_c001"]
    assert len(ab_edges) == 1
    assert len(ba_edges) == 0
    assert ab_edges[0]["ret_lead_tstat"] > 2.5
    assert net_flow["dyn_c001"] > 0.0 and net_flow["dyn_c002"] < 0.0
    assert any(s.startswith("A") for s in dn_by_c["dyn_c002"])
    assert any(s.startswith("B") for s in up_by_c["dyn_c001"])


def test_xbrl_dna_cutoff_filed_strictly_blocks_future_filings() -> None:
    obj = {
        "facts": {
            "us-gaap": {
                "Deposits": {"units": {"USD": [{"val": 100, "filed": "2024-03-01"}]}},
                "ResearchAndDevelopmentExpense": {"units": {"USD": [{"val": 50, "filed": "2025-08-10"}]}},
            }
        }
    }
    res_early = extract_cik_xbrl_earliest_filed(obj, cutoff_filed=date(2025, 1, 1))
    assert "is_bank" in res_early
    assert "has_rd" not in res_early

    res_late = extract_cik_xbrl_earliest_filed(obj, cutoff_filed=date(2025, 8, 10))
    assert res_late["has_rd"] == date(2025, 8, 10)


def test_dynamic_cluster_pipeline_truncation_invariance_and_loo_breadth(tmp_path: Path) -> None:
    """Truncating panel & price inputs at `end_date = D` must yield 0.0 diff on all dates <= D."""
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2023-01-02", periods=95)
    syms = [f"S{i:02d}" for i in range(15)]

    # Build wide_close with 3 distinct themes
    mkt = rng.normal(0.0004, 0.012, size=(len(dates), 1))
    tf = rng.normal(0.0, 0.010, size=(len(dates), 3))
    r_mat = np.zeros((len(dates), len(syms)), dtype=np.float64)
    for g in range(3):
        sl = slice(g * 5, (g + 1) * 5)
        r_mat[:, sl] = mkt + tf[:, [g]] + rng.normal(0.0, 0.003, size=(len(dates), 5))
    px = 100.0 * np.cumprod(1.0 + r_mat, axis=0)
    wc = pd.DataFrame(px, index=dates, columns=syms)
    wc_p = tmp_path / "wide_close.parquet"
    wc.to_parquet(wc_p)

    prof = pd.DataFrame({
        "symbol": syms,
        "companyName": (
            [f"Alpha Semiconductor Chip {i} Inc" for i in range(5)]
            + [f"Beta Bancorp Banking {i} Corp" for i in range(5)]
            + [f"Gamma Biopharma Therapeutics {i} Ltd" for i in range(5)]
        ),
    })
    prof_p = tmp_path / "profile_us.parquet"
    prof.to_parquet(prof_p, index=False)

    rows = []
    for t_i, d in enumerate(dates):
        for s_i, s in enumerate(syms):
            rows.append({
                "date": d,
                "symbol": s,
                "close": float(px[t_i, s_i]),
                "idio_mom_120d": float(rng.normal(0.1, 0.6)),
                "anal_fb_60d": float(rng.normal(0.2, 1.0)),
                "mom_252_21": float(rng.uniform(-0.2, 1.1)),
                "high_252_ratio": float(rng.uniform(0.60, 0.99)),
                "log_dv_20d": float(19.0 + s_i * 0.1),
                "z_rule_35": float(rng.normal(0.0, 1.0)),
                "pit_inv_tightness": float(rng.normal(0.0, 0.4)) if s_i < 5 else np.nan,
                "pit_dio_days": 65.0 if s_i < 5 else np.nan,
                "pit_gm_ttm": 0.55,
                "pit_gm_qoq_delta": float(rng.normal(0.0, 0.02)),
                "pit_rev_yoy": float(rng.normal(0.12, 0.15)),
                "pit_rev_accel": float(rng.normal(0.01, 0.05)),
                "pit_backlog_yoy": np.nan,
                "pit_capex_yoy": float(rng.normal(0.15, 0.25)),
            })
    panel = pd.DataFrame(rows)
    cutoff_d = dates[55]

    kw = dict(
        wide_close_path=wc_p,
        finbert_path=tmp_path / "no_fb.parquet",
        profile_path=prof_p,
        stage3_facts_dir=tmp_path / "no_facts",
        stage3_cik_map_path=tmp_path / "no_map.json",
        on_demand_dir=tmp_path / "no_od",
        ciks_parquet_path=tmp_path / "no_ciks.parquet",
        anchor_step_td=20,
    )
    full_res, anc_full, _ = build_dynamic_clusters_and_resonance(panel, **kw)
    trunc_res, anc_trunc, _ = build_dynamic_clusters_and_resonance(panel, end_date=cutoff_d, **kw)

    sub_f = full_res[full_res["date"] <= cutoff_d].reset_index(drop=True)
    sub_t = trunc_res.reset_index(drop=True)
    assert (sub_f["sc_ecosystem"] == sub_t["sc_ecosystem"]).all()
    assert (sub_f["sc_ecosystem_label"] == sub_t["sc_ecosystem_label"]).all()
    for col in ("sc_customer_capex_pull", "sc_upstream_confirm", "sc_peer_breadth", "z_demand_fund", "dyn_knn_rel_mom_20d"):
        np.testing.assert_allclose(
            sub_f[col].to_numpy(dtype=np.float64),
            sub_t[col].to_numpy(dtype=np.float64),
            equal_nan=True,
            rtol=0.0,
            atol=0.0,
        )

    # Non-anchor day LOO check: flipping S00's idio_mom_120d on dates[50] must NOT alter S00's own sc_peer_breadth!
    panel_flip = panel.copy()
    m_flip = (panel_flip["date"] == dates[50]) & (panel_flip["symbol"] == "S00")
    panel_flip.loc[m_flip, "idio_mom_120d"] = -5.0
    panel.loc[m_flip, "idio_mom_120d"] = +5.0
    r_a, _, _ = build_dynamic_clusters_and_resonance(panel, **kw)
    r_b, _, _ = build_dynamic_clusters_and_resonance(panel_flip, **kw)
    b_a = float(r_a.loc[(r_a["date"] == dates[50]) & (r_a["symbol"] == "S00"), "sc_peer_breadth"].iloc[0])
    b_b = float(r_b.loc[(r_b["date"] == dates[50]) & (r_b["symbol"] == "S00"), "sc_peer_breadth"].iloc[0])
    assert b_a == pytest.approx(b_b, abs=1e-7)


def test_cr_regressions_multi_cik_future_news_and_incremental_anchor_alignment(tmp_path: Path) -> None:
    """Verify CR P0/P1 regressions: multi-CIK no future leak, future FinBERT blocked, pre-first-anchor None, and anchor ID continuity."""
    import json
    from us_supercore.daily_refresh import SuperCoreRefreshError, _resolve_model_oos_safe_start
    from us_supercore.dynamic_cluster_engine import _XBRL_DNA_TAGS

    flag_keys = list(_XBRL_DNA_TAGS.keys())
    bank_idx = flag_keys.index("is_bank")
    rd_idx = flag_keys.index("has_rd")

    # 1. Multi-CIK reuse: future interval (fd=2025-01-01 > anchor_d=2023-06-01) must NEVER leak bank DNA onto 2023
    dna_index = {
        "REUSE": [
            (date(2018, 1, 1), date(2021, 12, 31), {"has_rd": date(2019, 3, 1)}),
            (date(2025, 1, 1), None, {"is_bank": date(2020, 4, 1)}),
        ],
        "FUTURE_ONLY": [
            (date(2025, 1, 1), None, {"is_bank": date(2020, 4, 1)}),
        ],
    }
    flags = query_pit_xbrl_flags_at_date(dna_index, ["REUSE", "FUTURE_ONLY"], date(2023, 6, 1))
    assert flags[0, bank_idx] == 0.0  # future bank CIK blocked!
    assert flags[0, rd_idx] == 1.0  # prior historical interval <= anchor_d preserved
    assert flags[1].sum() == 0.0  # future-only CIK strictly all zeros

    # 2. FinBERT co-mention strictly ignores trade_date > anchor_ord
    events = [
        (date(2024, 5, 1).toordinal(), ("NVDA", "SMCI")),
        (date(2024, 5, 15).toordinal(), ("NVDA", "MU")),  # future relative to 2024-05-10!
    ]
    aff_news, _ = compute_pit_news_comention_affinity(
        events, date(2024, 5, 10).toordinal(), {"NVDA": 0, "SMCI": 1, "MU": 2}, 3
    )
    assert aff_news[0, 1] > 0.0
    assert aff_news[0, 2] == 0.0  # future co-mention strictly zero

    # 3. attach_ticker_to_dynamic_cluster_on_date returns None when eff_ts < earliest anchor (zero future anchor fallback)
    anc_old = pd.DataFrame(
        [
            {
                "anchor_date": "2024-05-10",
                "cluster_id": "dyn_c941",
                "label": "动态自聚 #941 · 存储芯片",
                "short_label": "存储芯片·MU/WDC",
                "theme_zh": "存储芯片",
                "demand_focus": "DIO与毛利",
                "chain_tier": 2,
                "chain_slot": 0,
                "cohesion": 0.62,
                "lifecycle": "stable",
                "lifecycle_label": "稳态共振簇",
                "jaccard_prev": 0.9,
                "age_anchors": 8,
                "parent_cluster_id": "",
                "leaders_json": json.dumps(["MU", "WDC"]),
                "peers_json": json.dumps(["MU", "WDC", "STX", "SNDK", "NTAP"]),
                "downstream_json": json.dumps(["MSFT"]),
                "upstream_json": json.dumps(["AMAT"]),
                "edges_json": json.dumps([]),
            },
            {
                "anchor_date": "2024-05-10",
                "cluster_id": "dyn_c500",
                "label": "动态自聚 #500 · 银行金融",
                "short_label": "银行金融·JPM/BAC",
                "theme_zh": "银行金融",
                "demand_focus": "利差",
                "chain_tier": 0,
                "chain_slot": 0,
                "cohesion": 0.55,
                "lifecycle": "stable",
                "lifecycle_label": "稳态共振簇",
                "jaccard_prev": 1.0,
                "age_anchors": 12,
                "parent_cluster_id": "",
                "leaders_json": json.dumps(["JPM", "BAC"]),
                "peers_json": json.dumps(["JPM", "BAC", "GS", "MS", "C"]),
                "downstream_json": json.dumps([]),
                "upstream_json": json.dumps([]),
                "edges_json": json.dumps([]),
            },
        ]
    )
    anc_old.to_parquet(tmp_path / DYNAMIC_ANCHORS_FILENAME, index=False)
    assert (
        attach_ticker_to_dynamic_cluster_on_date(
            "MU",
            pd.Series([100.0, 101.0], index=pd.to_datetime(["2024-05-01", "2024-05-02"])),
            pd.Timestamp("2024-05-02"),
            cache_dir=tmp_path,
        )
        is None
    )

    # 4. Incremental anchor alignment preserves frozen historical IDs (dyn_c941, dyn_c500) and mints >941 for newborn cluster
    anc_new = pd.DataFrame(
        [
            {
                "anchor_date": "2024-05-10",
                "cluster_id": "dyn_c001",  # even if recomputed IDs shifted, frozen < min_target_iso must stay untouched!
                "label": "WRONG_OVERWRITE",
                "short_label": "WRONG",
                "theme_zh": "WRONG",
                "demand_focus": "",
                "chain_tier": 2,
                "chain_slot": 0,
                "cohesion": 0.1,
                "lifecycle": "newly_born",
                "lifecycle_label": "新涌现",
                "jaccard_prev": 0.0,
                "age_anchors": 1,
                "parent_cluster_id": "",
                "leaders_json": "[]",
                "peers_json": json.dumps(["MU", "WDC", "STX", "SNDK", "NTAP"]),
                "downstream_json": "[]",
                "upstream_json": "[]",
                "edges_json": "[]",
            },
            {
                "anchor_date": "2024-06-07",
                "cluster_id": "dyn_c007",
                "label": "动态自聚 #007 · 存储芯片",
                "short_label": "存储芯片·MU/WDC",
                "theme_zh": "存储芯片",
                "demand_focus": "DIO",
                "chain_tier": 2,
                "chain_slot": 0,
                "cohesion": 0.65,
                "lifecycle": "stable",
                "lifecycle_label": "稳态共振簇",
                "jaccard_prev": 0.8,
                "age_anchors": 2,
                "parent_cluster_id": "",
                "leaders_json": json.dumps(["MU", "WDC"]),
                "peers_json": json.dumps(["MU", "WDC", "STX", "SNDK", "PURE"]),
                "downstream_json": "[]",
                "upstream_json": "[]",
                "edges_json": json.dumps([{"source": "dyn_c007", "target": "dyn_c008", "weight": 3}]),
            },
            {
                "anchor_date": "2024-06-07",
                "cluster_id": "dyn_c008",
                "label": "动态自聚 #008 · 核电与机房",
                "short_label": "核电与机房·CEG/VST",
                "theme_zh": "核电与机房",
                "demand_focus": "电力",
                "chain_tier": 3,
                "chain_slot": 0,
                "cohesion": 0.59,
                "lifecycle": "newly_born",
                "lifecycle_label": "新涌现",
                "jaccard_prev": 0.0,
                "age_anchors": 1,
                "parent_cluster_id": "",
                "leaders_json": json.dumps(["CEG", "VST"]),
                "peers_json": json.dumps(["CEG", "VST", "NRG", "EQIX", "DLR"]),
                "downstream_json": "[]",
                "upstream_json": "[]",
                "edges_json": json.dumps([{"source": "dyn_c007", "target": "dyn_c008", "weight": 3}]),
            },
        ]
    )
    dyn_sub = pd.DataFrame(
        [
            {"date": pd.Timestamp("2024-05-20"), "symbol": "MU", "sc_ecosystem": "dyn_c001", "sc_ecosystem_label": "WRONG"},
            {"date": pd.Timestamp("2024-06-10"), "symbol": "MU", "sc_ecosystem": "dyn_c007", "sc_ecosystem_label": "存储芯片·MU/WDC"},
            {"date": pd.Timestamp("2024-06-10"), "symbol": "VST", "sc_ecosystem": "dyn_c008", "sc_ecosystem_label": "核电与机房·CEG/VST"},
        ]
    )
    sub_aligned, anc_aligned, latest_map = align_incremental_dynamic_anchors_and_signals(
        dyn_sub=dyn_sub,
        dyn_anchors_new=anc_new,
        anchors_old=anc_old,
        min_target_iso="2024-05-20",
        min_publish_anchor_iso="2018-01-01",
    )
    # 2024-05-10 frozen anchor preserved untouched!
    a_may = anc_aligned[anc_aligned["anchor_date"] == "2024-05-10"]
    assert set(a_may["cluster_id"]) == {"dyn_c941", "dyn_c500"}
    assert "WRONG_OVERWRITE" not in set(a_may["label"])
    # 2024-06-07 inherited dyn_c941 for MU/WDC/STX/SNDK and minted dyn_c942 (> 941) for newborn CEG/VST!
    a_jun = anc_aligned[anc_aligned["anchor_date"] == "2024-06-07"]
    assert set(a_jun["cluster_id"]) == {"dyn_c941", "dyn_c942"}
    assert sub_aligned.loc[0, "sc_ecosystem"] == "dyn_c941"
    assert sub_aligned.loc[1, "sc_ecosystem"] == "dyn_c941"
    assert sub_aligned.loc[2, "sc_ecosystem"] == "dyn_c942"
    assert latest_map["edges"][0]["source"] == "dyn_c941" and latest_map["edges"][0]["target"] == "dyn_c942"

    # 5. _resolve_model_oos_safe_start requires ALL 3 dyn_v2 folds (fail-closed if any missing)
    mdir = tmp_path / "models"
    (mdir / "dyn_v2").mkdir(parents=True)
    (mdir / "dyn_v2" / "dyn_v2_meta.json").write_text(
        json.dumps({"folds": {"dyn_v2_h40": {"last_fold": {"fold_start": "2026-07-01"}}}}),
        encoding="utf-8",
    )
    with pytest.raises(SuperCoreRefreshError, match="missing last_fold.fold_start"):
        _resolve_model_oos_safe_start(mdir, model_subdir="dyn_v2", file_prefix="dyn_v2")
    (mdir / "dyn_v2" / "dyn_v2_meta.json").write_text(
        json.dumps(
            {
                "folds": {
                    "dyn_v2_h40": {"last_fold": {"fold_start": "2026-07-01"}},
                    "dyn_v2_h20": {"last_fold": {"fold_start": "2026-07-05"}},
                    "dyn_v2_mg_5s": {"last_fold": {"fold_start": "2026-07-03"}},
                }
            }
        ),
        encoding="utf-8",
    )
    assert _resolve_model_oos_safe_start(mdir, model_subdir="dyn_v2", file_prefix="dyn_v2") == "2026-07-05"
