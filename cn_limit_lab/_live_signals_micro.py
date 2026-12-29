"""Micro-cap M1/M2/R1 live scoring, stateful target simulation, and signal exporters."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.append(str(_REPO_ROOT))

from cn_data_hub.v2.micro_5m import MICRO_5M_CORE8_COLS
from cn_data_hub.v2.query import HubStore
from cn_limit_lab._live_signals_common import (
    DEFAULT_HUB_ROOT,
    DEFAULT_M1_MODEL_DIR,
    DEFAULT_M1_OOF_PQ,
    DEFAULT_OUT_ROOT,
    ETF_CN_NAMES,
    STRATEGY_SPECS,
    _compute_raw_bar_returns_np,
    _opt_finite_round,
    infer_cn_board_label,
    latest_hub_equity_date,
    load_security_names,
    lot_size_for_code,
    resolve_first_valid_live_score_date,
    to_qlib_code,
)
from cn_limit_lab._live_signals_io import (
    _build_daily_series_payload,
    _format_dual_metrics,
    _resolve_trades_payload_for_write,
    _write_strategy_outputs,
    build_trades_from_daily_targets,
)
from signal_health._cn_hub_loaders import maybe_append_m2_live_health_scores


def score_live_m1_dates_from_hub(
    target_dates: list[pd.Timestamp],
    hub_root: Path = DEFAULT_HUB_ROOT,
    model_dir: Path = DEFAULT_M1_MODEL_DIR,
) -> pd.DataFrame:
    """Score `focal_minesweep_blend` on `target_dates` (`>= 2026-12-15`) in `< 1s` using live fold weights."""
    import lightgbm as lgb
    from catboost import CatBoostRegressor
    from cn_limit_lab.micro_limit.export_live_m1_on_colab import quantize_domain_features_u8

    meta_p = model_dir / "live_meta.json"
    if not meta_p.is_file():
        raise FileNotFoundError(f"Missing M1 live production weights: {meta_p}")
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    feat_cols: list[str] = list(meta["feature_cols"])

    hs = HubStore(hub_root)
    d_min = min(target_dates).strftime("%Y-%m-%d")
    d_max = max(target_dates).strftime("%Y-%m-%d")
    fg_df = hs.load_features(
        columns=feat_cols + ["in_bot400", "in_bot800", "in_bot1500"],
        start=d_min,
        end=d_max,
        universe_mask="in_bot1500",
    )
    eq_df = hs.load_bars(
        "equities",
        columns=["listed_days", "is_st", "exact_pit_fin_risk"],
        start=d_min,
        end=d_max,
    )
    assert isinstance(fg_df, pd.DataFrame) and isinstance(eq_df, pd.DataFrame)
    fg_df["date"] = pd.to_datetime(fg_df["date"]).dt.tz_localize(None)
    eq_df["date"] = pd.to_datetime(eq_df["date"]).dt.tz_localize(None)
    tset = set(pd.DatetimeIndex(target_dates))
    df = fg_df[fg_df["date"].isin(tset)].merge(eq_df[eq_df["date"].isin(tset)], on=["date", "code"], how="inner")
    dom = (
        (df["listed_days"] >= 1095.0)
        & (~df["is_st"].fillna(False).astype(bool))
        & (~df["exact_pit_fin_risk"].fillna(False).astype(bool))
    )
    df = df.loc[dom].sort_values(["date", "code"], kind="mergesort").reset_index(drop=True)
    if df.empty:
        return pd.DataFrame(columns=["date", "code", "focal_minesweep_blend"])

    X_u8 = quantize_domain_features_u8(df, feat_cols)
    X = np.where(X_u8 == 0, np.nan, X_u8.astype(np.float32) / 250.0).astype(np.float32)
    dates_ns = pd.DatetimeIndex(df["date"]).asi8
    chg = np.flatnonzero(dates_ns[1:] != dates_ns[:-1]) + 1
    starts = np.concatenate(([0], chg))
    ends = np.concatenate((chg, [len(dates_ns)]))

    comp_z: list[np.ndarray] = []
    comp_map: dict[str, np.ndarray] = {}
    for comp in meta["blend_components"]:
        comp_models = [
            m for m in meta["models"]
            if f"focal_{'lgb' if m['family']=='lightgbm' else 'cat'}_{m['target']}" == comp
        ]
        raw_p = np.zeros(len(df), dtype=np.float64)
        for m in comp_models:
            fp = model_dir / m["file"]
            if m["family"] == "lightgbm":
                bst = lgb.Booster(model_file=str(fp))
                raw_p += bst.predict(X) / len(comp_models)
            else:
                cb = CatBoostRegressor()
                cb.load_model(str(fp))
                raw_p += np.asarray(cb.predict(X), dtype=np.float64) / len(comp_models)
        z_arr = np.zeros(len(df), dtype=np.float64)
        for s, e in zip(starts, ends):
            blk = raw_p[s:e]
            mu = float(np.mean(blk))
            sd = float(np.std(blk))
            z_arr[s:e] = np.clip((blk - mu) / max(sd, 1e-10), -3.0, 3.0) if sd > 1e-10 else 0.0
        comp_z.append(z_arr)
        comp_map[str(comp)] = raw_p.astype(np.float32)

    blend = (sum(comp_z) / float(len(comp_z))).astype(np.float32)
    out_df = pd.DataFrame({"date": df["date"].values, "code": df["code"].astype(str).values, "focal_minesweep_blend": blend})
    # 顺手将全截面实盘打分追加至信号健康目录（仅非测试环境且真实 hub_root，零额外推理耗时）
    if (
        os.environ.get("CBQ_ENV", "").lower() != "test"
        and Path(hub_root).resolve() == DEFAULT_HUB_ROOT.resolve()
    ):
        try:
            from signal_health.live_scores import append_live_scores

            health_df = out_df.copy()
            for cname, carr in comp_map.items():
                health_df[cname] = carr
            for dt_val, grp in health_df.groupby("date"):
                append_live_scores(
                    "cn_micro_m1",
                    dt_val,
                    grp,
                    symbol_col="code",
                    score_col="focal_minesweep_blend",
                    sub_cols=list(comp_map.keys()),
                )
        except Exception as exc:
            print(f"[WARN] Failed appending signal health scores for cn_micro_m1: {exc}", file=sys.stderr, flush=True)
    return out_df


# ---------------------------------------------------------------------------
# Stateful Daily Target Portfolio Extractor (Matches Hysteresis/Buffer Engine)
# ---------------------------------------------------------------------------


def simulate_stateful_daily_targets_micro(
    cal: pd.DatetimeIndex,
    codes: list[str],
    sc_score_np: np.ndarray,
    sc_elig_np: np.ndarray,
    sc_hold_np: np.ndarray,
    raw_close_np: np.ndarray,
    exp_s: pd.Series,
    etf_codes: list[str],
    etf_w_np: np.ndarray,
    etf_close_np: np.ndarray,
    *,
    mode: str,
    top_k: int,
    hold_buffer: int,
    n_drop: int = 1,
    rebal_freq: int = 5,
    start_date: str = "2020-01-02",
) -> dict[str, list[dict[str, Any]]]:
    """Track causal end-of-day target portfolio & top-25 candidates on every date `>= start_date`."""
    start_i = int(cal.searchsorted(pd.Timestamp(start_date)))
    held: list[int] = []
    hold_age: dict[int, int] = {}
    rebal_step = 0
    out_by_date: dict[str, list[dict[str, Any]]] = {}

    qlib_codes = [to_qlib_code(c) for c in codes]
    qcode_tie_rank = np.empty(len(qlib_codes), dtype=np.int64)
    for order_pos, orig_idx in enumerate(sorted(range(len(qlib_codes)), key=lambda i: qlib_codes[i])):
        qcode_tie_rank[orig_idx] = order_pos

    for t in range(start_i, len(cal)):
        dt_str = cal[t].strftime("%Y-%m-%d")
        sig = sc_score_np[t]
        elig = sc_elig_np[t]
        h_safe = sc_hold_np[t]
        rc = raw_close_np[t]

        # Rank strictly inside the `elig` (`buy_eligible`) safety pool (`1..N` continuous) for 1:1 parity
        # with `micro_limit_engine.run_account_lot_sim` and `cb-quant` `planner_cn.py` (`rank_against_hold_eligible=False`).
        cand_open = np.flatnonzero(elig & np.isfinite(sig) & np.isfinite(rc) & (rc > 0.0))
        ord_full = (
            cand_open[np.lexsort((qcode_tie_rank[cand_open], -sig[cand_open].astype(np.float64)))]
            if len(cand_open) > 0
            else np.empty(0, dtype=np.int64)
        )
        rank_map = {int(idx): r + 1 for r, idx in enumerate(ord_full)}

        sc_exp = float(np.clip(exp_s.iloc[t], 0.0, 1.0))
        def_exp = round(max(0.0, 1.0 - sc_exp), 6)

        if sc_exp <= 1e-6:
            held = []
            hold_age = {}
        elif len(ord_full) > 0:
            if mode == "buffer":
                do_reb = (rebal_step % rebal_freq == 0) or (len(held) == 0)
                rebal_step += 1
                if do_reb:
                    kept = [j for j in held if rank_map.get(j, 10**9) <= hold_buffer and bool(h_safe[j])]
                    kept_set = set(kept)
                    for j_idx_cand in ord_full:
                        ji = int(j_idx_cand)
                        if len(kept) >= top_k:
                            break
                        if ji not in kept_set:
                            kept.append(ji)
                            kept_set.add(ji)
                    held = kept[:top_k]
            else:
                # Cascade hysteresis (`hold_thresh=5, rank_keep_buffer=hold_buffer, n_drop=1`)
                for j in list(held):
                    hold_age[j] = hold_age.get(j, 0) + 1
                kept = [j for j in held if bool(h_safe[j])]
                droppable = [
                    j for j in kept
                    if hold_age.get(j, 1) >= 5 and rank_map.get(j, 10**9) > hold_buffer
                ]
                droppable.sort(key=lambda j: (-rank_map.get(j, 10**9), j))
                to_drop = set(droppable[:n_drop])
                kept = [j for j in kept if j not in to_drop]
                for j in to_drop:
                    hold_age.pop(j, None)
                kept_set = set(kept)
                for j_idx_cand in ord_full:
                    ji = int(j_idx_cand)
                    if len(kept) >= top_k:
                        break
                    if ji not in kept_set:
                        kept.append(ji)
                        kept_set.add(ji)
                        hold_age[ji] = 0
                held = kept[:top_k]

        rows_t: list[dict[str, Any]] = []
        held_set = set(held)
        eq_slot_w = (sc_exp / float(len(held))) if (sc_exp > 1e-6 and len(held) > 0) else 0.0

        # Active held stocks first (ordered by current rank / score), then backup top candidates up to 25 rows
        ordered_held = sorted(held, key=lambda j: (rank_map.get(j, 9999), -float(sig[j]) if np.isfinite(sig[j]) else 0.0))
        for j in ordered_held:
            px = float(rc[j]) if np.isfinite(rc[j]) and rc[j] > 0 else 0.0
            rows_t.append(
                {
                    "code": codes[j],
                    "asset_type": "stock",
                    "sleeve": "small_cap",
                    "target_weight": round(eq_slot_w, 6),
                    "score": round(float(sig[j]) if np.isfinite(sig[j]) else -99.0, 6),
                    "rank": int(rank_map.get(j, 999)),
                    "close": round(px, 2),
                }
            )
        added_watch = 0
        for j_c in ord_full:
            ji = int(j_c)
            if ji in held_set:
                continue
            if len(rows_t) >= 25 or added_watch >= 19:
                break
            rows_t.append(
                {
                    "code": codes[ji],
                    "asset_type": "stock",
                    "sleeve": "small_cap",
                    "target_weight": 0.0,
                    "score": round(float(sig[ji]), 6),
                    "rank": int(rank_map[ji]),
                    "close": round(float(rc[ji]), 2),
                }
            )
            added_watch += 1

        # Defensive ETF sleeve weights
        ew_t = etf_w_np[t]
        etf_pairs = [(e_i, float(ew_t[e_i])) for e_i in range(len(etf_codes)) if float(ew_t[e_i]) > 1e-6]
        etf_pairs.sort(key=lambda x: (-x[1], x[0]))
        actual_def_exp = 0.0
        for e_rk, (e_i, w_rel) in enumerate(etf_pairs, start=1):
            w_port = round(def_exp * w_rel, 6)
            actual_def_exp += w_port
            epx = float(etf_close_np[t, e_i]) if np.isfinite(etf_close_np[t, e_i]) else 0.0
            if w_port > 1e-6 or e_rk <= 2:
                rows_t.append(
                    {
                        "code": etf_codes[e_i],
                        "asset_type": "etf",
                        "sleeve": "etf_def",
                        "target_weight": w_port,
                        "score": round(w_rel, 6),
                        "rank": e_rk,
                        "close": round(epx, 3),
                    }
                )

        out_by_date[dt_str] = rows_t
    return out_by_date


def build_pure_ranked_daily_signals_micro(
    *,
    cal: pd.DatetimeIndex,
    codes: list[str],
    sc_np: np.ndarray,
    el_np: np.ndarray,
    hm_np: np.ndarray,
    pool_mask: np.ndarray,
    rc_np: np.ndarray,
    exp_s: pd.Series,
    etf_codes: list[str],
    etf_w_np: np.ndarray,
    etf_close_np: np.ndarray,
    export_dates: list[str],
    names_map: dict[str, str] | None = None,
    industry_id_np: np.ndarray | None = None,
    circ_mv_np: np.ndarray | None = None,
    ret1_np: np.ndarray | None = None,
    roc5_np: np.ndarray | None = None,
    amt_med20_np: np.ndarray | None = None,
    turn20_np: np.ndarray | None = None,
    mine_rank_pct_np: np.ndarray | None = None,
    etf_adj_close_np: np.ndarray | None = None,
    etf_amt_med20_np: np.ndarray | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    """Build account-independent daily ranked signals for M1 / M2 / R1 (full pool, no demo holdings)."""
    exp_arr = exp_s.reindex(cal).fillna(1.0).clip(0.0, 1.0).to_numpy(dtype=np.float64)
    dt_to_idx = {d.strftime("%Y-%m-%d"): idx for idx, d in enumerate(cal)}
    names_lookup = names_map or {}
    out_by_date: dict[str, list[dict[str, Any]]] = {}
    def_etfs_by_date: dict[str, list[dict[str, Any]]] = {}
    etf_ret1_np: np.ndarray | None = None
    etf_roc5_np: np.ndarray | None = None
    if etf_adj_close_np is not None:
        etf_ret1_np, etf_roc5_np = _compute_raw_bar_returns_np(etf_adj_close_np)

    for dt_str in export_dates:
        t = dt_to_idx.get(dt_str)
        if t is None:
            continue
        sig = sc_np[t]
        elig = el_np[t]
        h_safe = hm_np[t]
        pmask = pool_mask[t]
        rc = rc_np[t]
        sc_exp = float(np.clip(exp_arr[t], 0.0, 1.0))
        def_exp = round(max(0.0, 1.0 - sc_exp), 6)

        # Rank strictly inside the `elig` (`buy_eligible`) safety pool (`1..N` continuous) for 1:1 parity
        # with `micro_limit_engine.run_account_lot_sim` and `cb-quant` `planner_cn.py` (`rank_against_hold_eligible=False`).
        # Non-open-pool `hold_safe` / `pmask` rows use `rank=0` while preserving `score` and `hold_safe`.
        buy_idx = np.flatnonzero(elig & np.isfinite(sig) & np.isfinite(rc) & (rc > 0))
        buy_order = sorted(
            (int(j) for j in buy_idx),
            key=lambda j: (-float(sig[j]), to_qlib_code(codes[j])),
        )
        buy_set = set(buy_order)

        rej_idx = np.flatnonzero((pmask | h_safe) & np.isfinite(rc) & (rc > 0))
        rej_order = sorted(
            (int(j) for j in rej_idx if int(j) not in buy_set),
            key=lambda j: (
                0 if np.isfinite(sig[j]) else 1,
                -float(sig[j]) if np.isfinite(sig[j]) else 0.0,
                to_qlib_code(codes[j]),
            ),
        )

        rows_t: list[dict[str, Any]] = []
        for rk, j in enumerate(buy_order, start=1):
            qc = to_qlib_code(codes[j])
            iid = (
                int(industry_id_np[t, j])
                if (industry_id_np is not None and np.isfinite(industry_id_np[t, j]))
                else -1
            )
            rows_t.append(
                {
                    "code": qc,
                    "asset_type": "stock",
                    "sleeve": "small_cap",
                    "target_weight": 0.0,
                    "score": round(float(sig[j]), 6),
                    "rank": rk,
                    "close": round(float(rc[j]), 2),
                    "board": infer_cn_board_label(qc, "stock"),
                    "in_open_pool": True,
                    "buy_eligible": True,
                    "hold_safe": bool(h_safe[j]),
                    "industry_id": iid,
                    "def_etf_weight": 0.0,
                    "circ_mv_yi": _opt_finite_round(circ_mv_np, t, j, scale=1e-8, digits=2),
                    "ret_1d": _opt_finite_round(ret1_np, t, j, scale=100.0, digits=2),
                    "ret_5d": _opt_finite_round(roc5_np, t, j, scale=100.0, digits=2),
                    "amt_med20_wan": _opt_finite_round(amt_med20_np, t, j, scale=1e-4, digits=1),
                    "turn_20d": _opt_finite_round(turn20_np, t, j, scale=1.0, digits=2),
                    "mine_rank_pct": _opt_finite_round(mine_rank_pct_np, t, j, scale=1.0, digits=4),
                }
            )
        for j in rej_order:
            qc = to_qlib_code(codes[j])
            iid = (
                int(industry_id_np[t, j])
                if (industry_id_np is not None and np.isfinite(industry_id_np[t, j]))
                else -1
            )
            sc_val = round(float(sig[j]), 6) if np.isfinite(sig[j]) else None
            rows_t.append(
                {
                    "code": qc,
                    "asset_type": "stock",
                    "sleeve": "small_cap",
                    "target_weight": 0.0,
                    "score": sc_val,
                    "rank": 0,
                    "close": round(float(rc[j]), 2),
                    "board": infer_cn_board_label(qc, "stock"),
                    "in_open_pool": False,
                    "buy_eligible": False,
                    "hold_safe": bool(h_safe[j]),
                    "industry_id": iid,
                    "def_etf_weight": 0.0,
                    "circ_mv_yi": _opt_finite_round(circ_mv_np, t, j, scale=1e-8, digits=2),
                    "ret_1d": _opt_finite_round(ret1_np, t, j, scale=100.0, digits=2),
                    "ret_5d": _opt_finite_round(roc5_np, t, j, scale=100.0, digits=2),
                    "amt_med20_wan": _opt_finite_round(amt_med20_np, t, j, scale=1e-4, digits=1),
                    "turn_20d": _opt_finite_round(turn20_np, t, j, scale=1.0, digits=2),
                    "mine_rank_pct": _opt_finite_round(mine_rank_pct_np, t, j, scale=1.0, digits=4),
                }
            )

        ew_t = etf_w_np[t]
        etf_pairs = [(e_i, float(ew_t[e_i])) for e_i in range(len(etf_codes)) if float(ew_t[e_i]) > 1e-6]
        etf_pairs.sort(key=lambda x: (-x[1], x[0]))
        def_list: list[dict[str, Any]] = []
        for e_rk, (e_i, w_rel) in enumerate(etf_pairs, start=1):
            eqc = to_qlib_code(etf_codes[e_i])
            w_port = round(def_exp * w_rel, 6)
            epx = float(etf_close_np[t, e_i]) if np.isfinite(etf_close_np[t, e_i]) else 0.0
            def_entry = {
                "code": eqc,
                "name": names_lookup.get(eqc, ETF_CN_NAMES.get(eqc, eqc)),
                "weight_rel": round(w_rel, 6),
                "target_weight": w_port,
                "close": round(epx, 3),
                "lot_size": lot_size_for_code(eqc),
            }
            def_list.append(def_entry)
            if w_port > 1e-6 or e_rk <= 2:
                rows_t.append(
                    {
                        "code": eqc,
                        "asset_type": "etf",
                        "sleeve": "etf_def",
                        "target_weight": w_port,
                        "score": round(w_rel, 6),
                        "rank": e_rk,
                        "close": round(epx, 3),
                        "board": "ETF",
                        "buy_eligible": True,
                        "hold_safe": True,
                        "industry_id": -1,
                        "def_etf_weight": round(w_rel, 6),
                        "circ_mv_yi": None,
                        "ret_1d": _opt_finite_round(etf_ret1_np, t, e_i, scale=100.0, digits=2),
                        "ret_5d": _opt_finite_round(etf_roc5_np, t, e_i, scale=100.0, digits=2),
                        "amt_med20_wan": _opt_finite_round(etf_amt_med20_np, t, e_i, scale=1e-4, digits=1),
                        "turn_20d": None,
                        "mine_rank_pct": None,
                    }
                )
        out_by_date[dt_str] = rows_t
        def_etfs_by_date[dt_str] = def_list

    return out_by_date, def_etfs_by_date


def build_m2_zero_ml_5m_composite(
    fg_5m_df: pd.DataFrame | None,
    cal: pd.DatetimeIndex,
    codes: list[str],
    pm_base: np.ndarray,
    *,
    min_factors: int = 4,
) -> np.ndarray:
    """Strictly IS-locked (2020-2022) 8-factor zero-ML 5m mine-sweeping composite (all sign = -1).

    Computes equal-weight cross-sectional percentile rank of ``-f_k`` inside ``pm_base`` (Bot400 20M)
    per trading day, requiring at least ``min_factors`` finite factors per stock-day.
    """
    from cn_limit_lab.micro_limit.micro_limit_engine import cs_rank_pct_np
    from cn_limit_lab.micro_limit.run_axis_b_hybrid import pivot_pred_col

    n_cal, n_stocks = len(cal), len(codes)
    if fg_5m_df is None or fg_5m_df.empty:
        return np.full((n_cal, n_stocks), np.nan, dtype=np.float32)

    missing_cols = [col for col in MICRO_5M_CORE8_COLS if col not in fg_5m_df.columns]
    if missing_cols:
        print(
            f"[M2 MicroSoft][WARN] fg_micro_5m missing required core columns {missing_cols}; "
            f"returning NaN to trigger safe 100% FocalMS fallback.",
            file=sys.stderr,
            flush=True,
        )
        return np.full((n_cal, n_stocks), np.nan, dtype=np.float32)

    df = fg_5m_df
    if not pd.api.types.is_datetime64_any_dtype(df["date"]):
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    elif getattr(df["date"].dt, "tz", None) is not None:
        df = df.copy()
        df["date"] = df["date"].dt.tz_localize(None)

    acc = np.zeros((n_cal, n_stocks), dtype=np.float64)
    cnt = np.zeros((n_cal, n_stocks), dtype=np.float64)
    for col in MICRO_5M_CORE8_COLS:
        mat = pivot_pred_col(df, col, cal, codes)
        rk = cs_rank_pct_np(-mat, pm_base)
        fin = np.isfinite(rk)
        acc[fin] += rk[fin]
        cnt[fin] += 1.0
    out = np.where(cnt >= float(min_factors), acc / np.maximum(cnt, 1.0), np.nan).astype(np.float32)
    return out


def blend_m2_microsoft_signal(
    fms: np.ndarray,
    score_5m: np.ndarray | None,
    pm_base: np.ndarray,
    *,
    w_daily: float = 0.85,
    w_5m: float = 0.15,
    min_coverage: float = 0.80,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Blend ``0.85 * Z(FocalMS) + 0.15 * Z(score_5m)`` per day with graceful ``<80%`` fallback.

    Strictly cross-sectional per day (0.0 truncation diff guaranteed):
    - On days where ``valid_5m / bot400 >= min_coverage``: returns ``w_daily * Z(fms) + w_5m * Z(score_5m)``.
    - On days where 5m data is absent or coverage ``< min_coverage``: safely falls back to ``Z(fms)``
      (100% FocalMS ranking preserved) and sets ``fallback_mask[t] = True``.
    """
    from cn_limit_lab.micro_limit.micro_limit_engine import cs_zscore_np

    n_cal, n_stocks = fms.shape
    has_b = np.isfinite(fms)
    zb = np.nan_to_num(cs_zscore_np(fms, pm_base, clip=3.0), nan=0.0).astype(np.float32)

    pool_cnt = np.sum(pm_base, axis=1)
    if score_5m is None:
        valid_5m_cnt = np.zeros(n_cal, dtype=np.int64)
        z5 = np.zeros_like(zb)
    else:
        valid_5m_cnt = np.sum(pm_base & np.isfinite(score_5m), axis=1)
        z5 = np.nan_to_num(cs_zscore_np(score_5m, pm_base, clip=3.0), nan=0.0).astype(np.float32)

    coverage_by_day = np.where(pool_cnt > 0, valid_5m_cnt / np.maximum(pool_cnt, 1), 0.0).astype(np.float64)
    fallback_mask = (pool_cnt == 0) | (coverage_by_day < float(min_coverage))

    blended_core = np.where(
        fallback_mask[:, None],
        zb,
        (float(w_daily) * zb + float(w_5m) * z5).astype(np.float32),
    )
    sig = np.where(has_b, blended_core, np.nan).astype(np.float32)
    return sig, {
        "coverage_by_day": coverage_by_day,
        "fallback_mask": fallback_mask,
        "pool_cnt": pool_cnt,
        "valid_5m_cnt": valid_5m_cnt,
    }


def _persist_live_focal_preds(
    live_pred_df: pd.DataFrame,
    *,
    hub_root: Path,
    allow_overwrite: bool = False,
) -> Path | None:
    """Atomically append post-OOF live FocalMS predictions (Append-Only by default: keep='first')."""
    if live_pred_df is None or live_pred_df.empty:
        return None
    req = ["date", "code", "focal_minesweep_blend"]
    if not all(c in live_pred_df.columns for c in req):
        return None
    clean = live_pred_df[req].copy()
    clean["date"] = pd.to_datetime(clean["date"]).dt.tz_localize(None)
    clean["code"] = clean["code"].astype(str)
    vals = clean["focal_minesweep_blend"].to_numpy(dtype=np.float64, na_value=np.nan)
    clean = clean[np.isfinite(vals)].copy()
    if clean.empty:
        return None
    clean["focal_minesweep_blend"] = clean["focal_minesweep_blend"].astype(np.float32)

    import threading
    from cn_data_hub.io import StoreLock

    out_dir = Path(hub_root).expanduser() / "models" / "micro_m1_focal_live"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "live_focal_preds.parquet"

    with StoreLock(out_dir, name=".live_focal_preds.lock", timeout_sec=60):
        if out_path.is_file():
            old_df = pd.read_parquet(out_path, columns=req)
            old_df["date"] = pd.to_datetime(old_df["date"]).dt.tz_localize(None)
            old_df["code"] = old_df["code"].astype(str)
            old_df["focal_minesweep_blend"] = old_df["focal_minesweep_blend"].astype(np.float32)
            merged = pd.concat([old_df, clean], ignore_index=True)
        else:
            merged = clean

        merged = (
            merged.drop_duplicates(subset=["date", "code"], keep="last" if allow_overwrite else "first")
            .sort_values(["date", "code"], kind="mergesort")
            .reset_index(drop=True)
        )
        tmp_path = out_dir / f".live_focal_preds.{os.getpid()}.{threading.get_ident()}.tmp.parquet"
        try:
            merged.to_parquet(tmp_path, index=False, compression="zstd")
            os.replace(tmp_path, out_path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
    return out_path


def export_micro_m1_or_r1(
    strategy_key: str,
    *,
    hub_root: Path = DEFAULT_HUB_ROOT,
    out_root: Path = DEFAULT_OUT_ROOT,
    target_date: str | None = None,
    history_days: int = 20,
    skip_backtest: bool = False,
    shared_store: Any = None,
    names_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    from cn_limit_lab.micro_limit.hub_v2_loader import load_fast_market_store_from_hub
    from cn_limit_lab.micro_limit.micro_limit_engine import (
        AccountSimConfig,
        PortfolioSpec,
        build_causal_micro_regime,
        build_eligibility_and_pools,
        build_pure_panel_factors,
        cs_rank_pct_np,
        precompute_daily_orders,
        run_account_lot_sim,
    )
    from cn_limit_lab.micro_limit.run_axis_a_rules import build_rule_family_signals
    from cn_limit_lab.micro_limit.run_axis_b_hybrid import pivot_pred_col
    from cn_limit_lab.micro_limit.run_axis_c_asymmetry import build_causal_etf_sleeve_weights, overlay_twostage_panic_vbottom

    spec = STRATEGY_SPECS[strategy_key]
    names = names_map or load_security_names(hub_root)

    hs = HubStore(hub_root)
    max_hub_dt = latest_hub_equity_date(hs)
    eff_end = target_date or max_hub_dt

    store = shared_store if (shared_store is not None and shared_store.cal[-1].strftime("%Y-%m-%d") == eff_end) else load_fast_market_store_from_hub(
        truncate_end_date=eff_end, hub_root=hub_root, legacy_end_date=eff_end
    )
    # NEVER forward-fill ETF amount_yuan, raw_open, or adj_open (halted ETFs must retain 0/NaN turnover!).
    # Only forward-fill close series for MA40 trend / close display if a trailing bar is absent.
    if store.etfs is not None:
        if not hasattr(store.etfs, "_raw_adj_close"):
            setattr(store.etfs, "_raw_adj_close", np.array(store.etfs.adj_close, dtype=np.float64, copy=True))
        if not hasattr(store.etfs, "_raw_amount_yuan"):
            setattr(store.etfs, "_raw_amount_yuan", np.array(store.etfs.amount_yuan, dtype=np.float64, copy=True))
        for attr in ("raw_close", "adj_close"):
            arr = pd.DataFrame(getattr(store.etfs, attr), index=store.cal, columns=store.etfs.codes).ffill()
            setattr(store.etfs, attr, np.ascontiguousarray(arr.to_numpy(dtype=np.float64)))
        store.etfs.adj_close_df = pd.DataFrame(store.etfs.adj_close, index=store.cal, columns=store.etfs.codes)

    facs = build_pure_panel_factors(store)
    pools_10m = build_eligibility_and_pools(store, min_listed_days=1095, min_price=2.0, min_amt_med20=1.0e7, boards="all")
    pools_20m = build_eligibility_and_pools(store, min_listed_days=1095, min_price=2.0, min_amt_med20=2.0e7, boards="all")
    regime_df = build_causal_micro_regime(store, pool_bot400=pools_20m["bot400"])
    etf_w_np = build_causal_etf_sleeve_weights(store, "gold_nasdaq_trend_bond", rebal_freq=5)

    model_meta: dict[str, Any] = {}
    day_extra_regime_by_date: dict[str, dict[str, Any]] | None = None
    if strategy_key in ("micro_m1_focal_k6_etf", "micro_m2_microsoft_k6_etf"):
        if (DEFAULT_M1_MODEL_DIR / "live_meta.json").is_file():
            model_meta = json.loads((DEFAULT_M1_MODEL_DIR / "live_meta.json").read_text(encoding="utf-8"))
        oof_df = pd.read_parquet(DEFAULT_M1_OOF_PQ, columns=["date", "code", "focal_minesweep_blend"])
        oof_df["date"] = pd.to_datetime(oof_df["date"]).dt.tz_localize(None)
        oof_valid_df = oof_df[np.isfinite(oof_df["focal_minesweep_blend"].to_numpy(dtype=np.float64, na_value=np.nan))]
        max_oof_dt = oof_valid_df["date"].max() if len(oof_valid_df) else pd.Timestamp("2020-01-01")

        # Append-Only anti-backfill: read frozen historical live ledger FIRST so retrains never rewrite past live scores
        frozen_live_path = Path(hub_root).expanduser() / "models" / "micro_m1_focal_live" / "live_focal_preds.parquet"
        frozen_live_df = pd.DataFrame(columns=["date", "code", "focal_minesweep_blend"])
        if frozen_live_path.is_file():
            frozen_live_df = pd.read_parquet(frozen_live_path, columns=["date", "code", "focal_minesweep_blend"])
            frozen_live_df["date"] = pd.to_datetime(frozen_live_df["date"]).dt.tz_localize(None)
            frozen_live_df = frozen_live_df[
                (frozen_live_df["date"] > max_oof_dt)
                & np.isfinite(frozen_live_df["focal_minesweep_blend"].to_numpy(dtype=np.float64, na_value=np.nan))
            ]
        frozen_dates = set(frozen_live_df["date"].unique()) if not frozen_live_df.empty else set()
        missing_live_dates = [d for d in store.cal if d > max_oof_dt and d not in frozen_dates]

        new_live_df = pd.DataFrame(columns=["date", "code", "focal_minesweep_blend"])
        if missing_live_dates:
            min_safe_dt = resolve_first_valid_live_score_date(model_meta)
            if min_safe_dt is not None:
                viol = [d for d in missing_live_dates if d < min_safe_dt]
                if viol:
                    raise ValueError(
                        f"Anti-backfill gate blocked M1/M2 live scoring for {[d.strftime('%Y-%m-%d') for d in viol[:5]]}: "
                        f"earlier than first_valid_live_score_date={min_safe_dt.strftime('%Y-%m-%d')}"
                    )
            new_live_df = score_live_m1_dates_from_hub(missing_live_dates, hub_root=hub_root, model_dir=DEFAULT_M1_MODEL_DIR)
            _persist_live_focal_preds(new_live_df, hub_root=hub_root, allow_overwrite=False)

        parts_pred = [df for df in (oof_valid_df, frozen_live_df, new_live_df) if not df.empty]
        pred_all = pd.concat(parts_pred, ignore_index=True) if parts_pred else oof_valid_df
        if len(parts_pred) > 1:
            pred_all = pred_all.drop_duplicates(subset=["date", "code"], keep="first").reset_index(drop=True)

        fms = pivot_pred_col(pred_all, "focal_minesweep_blend", store.cal, store.codes)
        if strategy_key == "micro_m2_microsoft_k6_etf":
            fg_5m_df: pd.DataFrame | None = None
            micro_5m_max_date: str | None = None
            try:
                if (hs.features_dir / "fg_micro_5m").is_dir():
                    loaded_5m = hs.load_features(
                        groups=["fg_micro_5m"],
                        columns=list(MICRO_5M_CORE8_COLS),
                        end=eff_end,
                    )
                    if isinstance(loaded_5m, pd.DataFrame) and not loaded_5m.empty:
                        fg_5m_df = loaded_5m
                        micro_5m_max_date = pd.to_datetime(fg_5m_df["date"]).max().strftime("%Y-%m-%d")
            except Exception as exc:
                print(f"[M2 MicroSoft][WARN] Failed loading fg_micro_5m ({exc}); falling back to 100% FocalMS.", file=sys.stderr, flush=True)
            score_5m = build_m2_zero_ml_5m_composite(fg_5m_df, store.cal, store.codes, pools_20m["bot400"])
            sig_for_sweep, diag_5m = blend_m2_microsoft_signal(fms, score_5m, pools_20m["bot400"], w_daily=0.85, w_5m=0.15, min_coverage=0.80)
            maybe_append_m2_live_health_scores(
                cal=store.cal, codes=store.codes, pool_bot400=pools_20m["bot400"], sig_for_sweep=sig_for_sweep,
                fms=fms, score_5m=score_5m, fallback_mask=diag_5m["fallback_mask"],
                export_dates=[d.strftime("%Y-%m-%d") for d in store.cal[-5:]], hub_root=Path(hub_root), default_hub_root=DEFAULT_HUB_ROOT,
            )
            last_idx = len(store.cal) - 1
            last_cal_str = store.cal[last_idx].strftime("%Y-%m-%d") if last_idx >= 0 else eff_end
            latest_fb = bool(diag_5m["fallback_mask"][last_idx]) if last_idx >= 0 else True
            latest_cov = float(diag_5m["coverage_by_day"][last_idx]) if last_idx >= 0 else 0.0
            recent_start = max(0, len(store.cal) - max(1, history_days))
            recent_fb_dates = [store.cal[i].strftime("%Y-%m-%d") for i in range(recent_start, len(store.cal)) if bool(diag_5m["fallback_mask"][i])]
            day_extra_regime_by_date = {
                store.cal[i].strftime("%Y-%m-%d"): {
                    "micro_5m_fallback": bool(diag_5m["fallback_mask"][i]),
                    "micro_5m_coverage": round(float(diag_5m["coverage_by_day"][i]), 4),
                    "micro_5m_max_date": micro_5m_max_date,
                }
                for i in range(len(store.cal))
            }
            if latest_fb:
                print(
                    f"[M2 MicroSoft][WARN] 5m coverage on {last_cal_str} is {latest_cov:.1%} (<80.0%); "
                    f"gracefully fell back to 100% FocalMS (fg_micro_5m max_date={micro_5m_max_date}).",
                    file=sys.stderr,
                    flush=True,
                )
            model_meta = {
                **model_meta,
                "strategy_alias": "M2 MicroSoft (ZeroML5m_85_15)",
                "micro_5m_blend_weights": {"daily_focal_ms": 0.85, "zero_ml_5m": 0.15},
                "micro_5m_core8_cols": list(MICRO_5M_CORE8_COLS),
                "micro_5m_min_coverage": 0.80,
                "micro_5m_fallback": latest_fb,
                "micro_5m_latest_coverage": round(latest_cov, 4),
                "micro_5m_max_date": micro_5m_max_date,
                "micro_5m_fallback_dates_recent": recent_fb_dates,
            }
        else:
            sig_for_sweep = fms

        pm = pools_20m["bot400"] & np.isfinite(sig_for_sweep)
        rk_fms_raw = cs_rank_pct_np(sig_for_sweep, pm).astype(np.float32)
        rk_fms = np.nan_to_num(rk_fms_raw, nan=0.5).astype(np.float32)
        el_np = pm & (rk_fms >= 0.45)
        hm_np = pools_20m["hold_safe"]
        # Continuous score across `(el_np | hm_np)` so held stocks outside open pool preserve HoldBuffer rank
        sc_np = np.where(el_np | hm_np, facs["neg_mv"], np.nan).astype(np.float32)
        mine_rank_pct_np: np.ndarray | None = np.where(pm, rk_fms_raw, np.nan).astype(np.float32)
        pspec = PortfolioSpec(mode="buffer", top_k=6, hold_buffer=18, rebal_freq=5, rebal_harvest_band=0.20, rebal_harvest_freq=5)
        exp_s = overlay_twostage_panic_vbottom(
            regime_df, brake_exp=0.0, dd10_trig=-0.075, limdn_trig=0.045, breadth_trig=0.22, v_bounce_trig=0.045,
            use_rel_strength_bleed=True, bleed_exp=0.0,
        )
    else:
        sc_np, el_np = build_rule_family_signals(store, facs, pools_10m["bot400"])["R4b_KongZone_PureSize"]
        mine_rank_pct_np = None
        hm_np = pools_10m["hold_safe"]
        sc_np = np.where(np.isfinite(sc_np), sc_np, np.where(hm_np, facs["neg_mv"], np.nan)).astype(np.float32)
        pspec = PortfolioSpec(mode="cascade", top_k=6, n_drop=1, hold_thresh=5, rank_keep_buffer=18, rebal_harvest_band=0.0, rebal_harvest_freq=5)
        exp_s = overlay_twostage_panic_vbottom(
            regime_df, brake_exp=0.0, dd10_trig=-0.075, limdn_trig=0.045, breadth_trig=0.22, v_bounce_trig=0.045,
        )
        model_meta = {"mode": "zero_ml_pure_rule", "pit_source": "hub_v2.fg_pit_fundamental"}

    assert store.etfs is not None
    pool_mask_base = pools_20m["bot400"] if strategy_key in ("micro_m1_focal_k6_etf", "micro_m2_microsoft_k6_etf") else pools_10m["bot400"]
    picks_by_date = simulate_stateful_daily_targets_micro(
        store.cal, store.codes, sc_np, el_np, hm_np, store.raw_close, exp_s,
        store.etfs.codes, etf_w_np, store.etfs.raw_close,
        mode=pspec.mode, top_k=6, hold_buffer=18, n_drop=1, rebal_freq=5, start_date="2020-01-02",
    )
    cal_dates_all = sorted(picks_by_date.keys())
    dt_to_row = {d.strftime("%Y-%m-%d"): idx for idx, d in enumerate(store.cal)}
    sc_exp_map: dict[str, float] = {}
    def_exp_map: dict[str, float] = {}
    pool_count_map: dict[str, int] = {}
    eligible_count_map: dict[str, int] = {}
    for dt_s in cal_dates_all:
        rlist = picks_by_date[dt_s]
        sc_exp_map[dt_s] = round(sum(float(x["target_weight"]) for x in rlist if x["asset_type"] == "stock"), 6)
        def_exp_map[dt_s] = round(sum(float(x["target_weight"]) for x in rlist if x["asset_type"] == "etf"), 6)
        ri = dt_to_row[dt_s]
        p_c = int(pool_mask_base[ri].sum())
        e_c = int(el_np[ri].sum())
        pool_count_map[dt_s] = max(p_c, e_c)
        eligible_count_map[dt_s] = e_c

    if target_date is not None:
        export_dates = [target_date] if target_date in picks_by_date else [store.cal[-1].strftime("%Y-%m-%d")]
    else:
        all_dts = [d.strftime("%Y-%m-%d") for d in store.cal if d >= pd.Timestamp("2020-01-02")]
        export_dates = all_dts[-max(1, history_days) :]

    out_dir = out_root / strategy_key
    sc_col_map = {to_qlib_code(c): j for j, c in enumerate(store.codes)}
    etf_col_map = {to_qlib_code(c): j for j, c in enumerate(store.etfs.codes)}

    def _micro_open_px(exec_dt: str, code: str) -> float | None:
        ri = dt_to_row.get(exec_dt)
        if ri is None:
            return None
        cj = sc_col_map.get(code)
        if cj is not None:
            if store.m5_amt_0935 is not None and math.isfinite(float(store.m5_amt_0935[ri, cj])) and float(store.m5_amt_0935[ri, cj]) <= 0.0:
                return None
            if store.m5_c_0935 is not None and math.isfinite(float(store.m5_c_0935[ri, cj])) and float(store.m5_c_0935[ri, cj]) > 0.0:
                return round(float(store.m5_c_0935[ri, cj]), 2)
            v = float(store.raw_open[ri, cj])
            return v if math.isfinite(v) and v > 0.0 and float(store.amount_yuan[ri, cj]) > 0.0 else None
        ej = etf_col_map.get(code)
        if ej is not None:
            if store.etfs.morning_halted is not None and bool(store.etfs.morning_halted[ri, ej]):
                return None
            if store.etfs.m5_amt_0935 is not None and math.isfinite(float(store.etfs.m5_amt_0935[ri, ej])) and float(store.etfs.m5_amt_0935[ri, ej]) <= 0.0:
                return None
            if store.etfs.m5_c_0935 is not None and math.isfinite(float(store.etfs.m5_c_0935[ri, ej])) and float(store.etfs.m5_c_0935[ri, ej]) > 0.0:
                return round(float(store.etfs.m5_c_0935[ri, ej]), 3)
            amt_e = float(store.etfs.amount_yuan[ri, ej])
            v = float(store.etfs.raw_open[ri, ej])
            return v if math.isfinite(v) and v > 0.0 and math.isfinite(amt_e) and amt_e > 0.0 else None
        return None

    fresh_trades = build_trades_from_daily_targets(
        strategy_key, spec, cal_dates_all, picks_by_date, sc_exp_map, def_exp_map,
        _micro_open_px, names, min_weight_delta=0.01, is_macro_etf=False,
    )
    trades_to_write = _resolve_trades_payload_for_write(out_dir, fresh_trades, skip_backtest=skip_backtest)

    bt_payload: dict[str, Any] | None = None
    if not skip_backtest or not (out_dir / "backtest_summary.json").is_file():
        ord_pre = precompute_daily_orders(sc_np, el_np)
        bt_1x = run_account_lot_sim(
            store=store, sc_score_np=sc_np, sc_buy_elig_np=el_np, sc_hold_elig_np=hm_np, pspec=pspec,
            cfg=AccountSimConfig(
                capital=spec["default_capital"], end_date=eff_end, min_comm=spec["min_comm"],
                sc_slip_rt_bps=30.0, def_stock_slip_rt_bps=10.0, etf_slip_rt_bps=10.0, def_mode="etf_lot",
                stock_exec_time="09:35", etf_exec_time="09:35",
            ),
            exposure_s=exp_s, etf_target_weights_np=etf_w_np, def_stock_share_of_def=0.0, sc_pre_ord=ord_pre,
        )
        bt_2x = run_account_lot_sim(
            store=store, sc_score_np=sc_np, sc_buy_elig_np=el_np, sc_hold_elig_np=hm_np, pspec=pspec,
            cfg=AccountSimConfig(
                capital=spec["default_capital"], end_date=eff_end, min_comm=spec["min_comm"],
                sc_slip_rt_bps=60.0, def_stock_slip_rt_bps=20.0, etf_slip_rt_bps=20.0, def_mode="etf_lot",
                stock_exec_time="09:35", etf_exec_time="09:35",
            ),
            exposure_s=exp_s, etf_target_weights_np=etf_w_np, def_stock_share_of_def=0.0, sc_pre_ord=ord_pre,
        )
        csi_s = store.benchmarks["SH000300"] if "SH000300" in store.benchmarks.columns else pd.Series(1.0, index=store.cal)
        mew_s = regime_df["micro_ew"]

        end_yr = eff_end[:4]
        w_key_full = f"2020-{end_yr}"
        w_key_oos = f"2023-{end_yr}"
        windows_out: dict[str, Any] = {}
        for w_key, w_alias, w_lbl, w_s in [
            (w_key_full, "full_from_2020", f"2020–{end_yr}（完整周期·整手精确回测）", "2020-01-02"),
            (w_key_oos, "oos_from_2023", f"2023–{end_yr}（纯样本外OOS·整手精确回测）", "2023-01-03"),
        ]:
            m1, ann1 = _format_dual_metrics(bt_1x["nav"], bt_1x["turnover"], bt_1x["exposure"], w_s, eff_end)
            m2, _ = _format_dual_metrics(bt_2x["nav"], bt_2x["turnover"], bt_2x["exposure"], w_s, eff_end)
            ser = _build_daily_series_payload(bt_1x["nav"], bt_1x["sc_exposure"], bt_1x["def_exposure"], csi_s, mew_s, w_s, eff_end)
            w_trade_cnt = sum(1 for tr in fresh_trades["trades"] if w_s <= tr["date"] <= eff_end)
            win_entry = {
                "label": w_lbl,
                "start_date": w_s,
                "end_date": eff_end,
                "strategies": {
                    strategy_key: {
                        "meta": spec,
                        "metrics": m1,
                        "annual": ann1,
                        "slippage_stress": {
                            "30bps": {w_key: m1},
                            "60bps": {w_key: m2},
                            "1x": m1,
                            "2x": m2,
                        },
                        "stats": bt_1x["stats"],
                        "trade_count": w_trade_cnt,
                        "series": ser,
                    }
                },
            }
            windows_out[w_key] = win_entry
            windows_out[w_alias] = win_entry
        bt_payload = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "engine": "cn_data_hub_v2_lot_sim",
            "default_strategy": strategy_key,
            "default_window": w_key_full,
            "default_oos_window": w_key_oos,
            "fee_model": "买万1.1(最低5元) / 股票卖万6.1 / ETF免印花税(万1.1) / 股票30bps·ETF10bps双边滑点 / T+1开盘涨跌停停牌锁仓",
            "windows": windows_out,
        }

    amt_med20_np = (
        pd.DataFrame(store.amount_yuan.astype(np.float64))
        .rolling(20, min_periods=5)
        .median()
        .to_numpy(dtype=np.float32)
    )
    raw_etf_adj = getattr(store.etfs, "_raw_adj_close", getattr(store.etfs, "adj_close", None))
    raw_etf_amt = getattr(store.etfs, "_raw_amount_yuan", getattr(store.etfs, "amount_yuan", None))
    etf_amt_med20_np = (
        pd.DataFrame(np.asarray(raw_etf_amt, dtype=np.float64))
        .where(lambda d: d >= 0.0)
        .rolling(20, min_periods=5)
        .median()
        .to_numpy(dtype=np.float64)
        if raw_etf_amt is not None
        else None
    )
    pure_picks_by_date, pure_def_etfs_by_date = build_pure_ranked_daily_signals_micro(
        cal=store.cal,
        codes=store.codes,
        sc_np=sc_np,
        el_np=el_np,
        hm_np=hm_np,
        pool_mask=pool_mask_base,
        rc_np=store.raw_close,
        exp_s=exp_s,
        etf_codes=store.etfs.codes,
        etf_w_np=etf_w_np,
        etf_close_np=store.etfs.raw_close,
        export_dates=export_dates,
        industry_id_np=getattr(store, "industry_map", None),
        names_map=names,
        circ_mv_np=store.circ_mv,
        ret1_np=facs.get("ret1"),
        roc5_np=facs.get("roc5"),
        amt_med20_np=amt_med20_np,
        turn20_np=facs.get("turn20"),
        mine_rank_pct_np=mine_rank_pct_np,
        etf_adj_close_np=raw_etf_adj,
        etf_amt_med20_np=etf_amt_med20_np,
    )
    exp_arr_micro = exp_s.reindex(store.cal).fillna(1.0).clip(0.0, 1.0).to_numpy(dtype=np.float64)
    pure_sc_exp_map = {
        dt_s: round(float(exp_arr_micro[dt_to_row[dt_s]]), 6)
        for dt_s in export_dates
        if dt_s in dt_to_row
    }
    pure_def_exp_map = {
        dt_s: round(max(0.0, 1.0 - pure_sc_exp_map[dt_s]), 6)
        for dt_s in pure_sc_exp_map
    }

    return _write_strategy_outputs(
        strategy_key, spec, export_dates, pure_picks_by_date, pure_sc_exp_map, pure_def_exp_map, names, out_dir,
        model_meta=model_meta, backtest_payload=bt_payload, trades_payload=trades_to_write,
        pool_count_by_date=pool_count_map, eligible_count_by_date=eligible_count_map, is_macro_etf=False,
        day_extra_regime_by_date=day_extra_regime_by_date,
        signal_mode="pure_ranked_signal",
        defensive_etfs_by_date=pure_def_etfs_by_date,
    )
