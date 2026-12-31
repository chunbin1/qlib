"""Stage 6 blind-OOS champion `C4_Dual20_SuperCat` (`dual20_c4_k12_supercat_etf`) live signal exporter."""
from __future__ import annotations

from datetime import datetime, timezone
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.append(str(_REPO_ROOT))

from cn_data_hub import io as hub_io
from cn_data_hub.v2.query import HubStore
from cn_limit_lab._live_signals_common import (
    DEFAULT_HUB_ROOT,
    DEFAULT_OUT_ROOT,
    DEFAULT_STAGE6_AP_DIR,
    DEFAULT_STAGE6_EXP_DIR,
    ETF_CN_NAMES,
    STRATEGY_SPECS,
    _compute_raw_bar_returns_np,
    _opt_finite_round,
    infer_cn_board_label,
    latest_hub_equity_date,
    load_security_names,
    lot_size_for_code,
    to_qlib_code,
)
from cn_limit_lab._live_signals_io import (
    _build_daily_series_payload,
    _format_dual_metrics,
    _resolve_trades_payload_for_write,
    _write_strategy_outputs,
    build_trades_from_daily_targets,
)
from signal_health._cn_hub_loaders import maybe_append_c4_live_health_scores

# Frozen Stage 6 IS-selected champion parameters for C4_Dual20_SuperCat (K=12, surgical blowoff_only veto)
DEFAULT_C4_DUAL20_CFG: dict[str, Any] = {
    "w_expA": 1.0,
    "w_expB": 0.0,
    "w_expC": 0.0,
    "w_elasticity": 0.20,
    "sweep_cut": 0.50,
    "veto_mode": "blowoff_only",
    "regime_mode": "therm_etf",
    "macro_gate_mode": "none",
    "macro_stress_floor": 0.50,
    "top_k": 12,
    "hold_buffer": 72,
    "max_per_ind": 2,
}

C4_OOF_REQUIRED_COLS: tuple[str, ...] = ("c4_expA_10d", "c4_expA_5d")
C4_OOF_ALL_COLS: tuple[str, ...] = (
    "c4_expA_10d",
    "c4_expA_5d",
    "c4_expB_10d",
    "c4_expB_5d",
    "c4_expC_mg10",
    "c4_expC_mg5",
)


def compute_blowoff_reversal_cn_mask(
    bundle: Any,
    veto_mats: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Return strictly causal `is_blowoff_reversal_cn` boolean mask `(n_cal, n_stocks)`.

    Uses audited `is_blowoff_reversal_cn` from Stage 6 AlphaPilot panel when available,
    otherwise computes exact causal OHLCV fried-board / blowoff reversal detection.
    """
    store = bundle.store
    n_cal, n_st = store.raw_close.shape
    if veto_mats and "is_blowoff_reversal_cn" in veto_mats:
        arr = veto_mats["is_blowoff_reversal_cn"]
        return np.isfinite(arr) & (arr >= 0.5)

    facs = bundle.facs
    lim_pct = np.full((n_cal, n_st), 0.10, dtype=np.float32)
    lim_pct[:, store.is_star] = 0.20
    is_cn = np.array([c.startswith("SZ30") for c in store.codes], dtype=bool)
    cn20 = np.asarray(store.cal >= pd.Timestamp("2020-08-24"), dtype=bool)
    lim_pct[np.ix_(cn20, is_cn)] = 0.20
    prev_rc = pd.DataFrame(store.raw_close).ffill().shift(1).to_numpy(dtype=np.float32)
    touched_up = (store.raw_high >= prev_rc * (1.0 + lim_pct - 0.002)) & (store.amount_yuan > 0.0)
    fried_board = touched_up & (~store.limit_up_close)
    turn_spike = np.isfinite(facs["turn_ratio_5_20"]) & (facs["turn_ratio_5_20"] >= 3.0)
    heavy_ushad = np.isfinite(facs["upper_shadow_5d"]) & (facs["upper_shadow_5d"] >= 0.045)
    return fried_board | (turn_spike & heavy_ushad & (facs["roc5"] >= 0.20))


def build_dual20_3y_context(bundle: Any) -> dict[str, Any]:
    """Build Dual20_3y (`SZ30* + SH68* >= 3y`) pool, hold_safe, thermometer exposure, and defensive ETF weights."""
    from cn_limit_lab.micro_limit.run_axis_c_asymmetry import build_causal_etf_sleeve_weights

    store = bundle.store
    cal, codes = store.cal, store.codes
    is_20cm = np.array([c.startswith(("SZ30", "SH68")) for c in codes], dtype=bool)
    tradable = (
        (store.amount_yuan > 0.0)
        & np.isfinite(store.circ_mv)
        & (store.circ_mv > 0.0)
        & np.isfinite(store.adj_close)
        & (store.adj_close > 0.0)
        & np.isfinite(store.raw_close)
        & (store.raw_close > 0.0)
    )
    amt_med20 = bundle.pools_20m["amt_med20"]
    hygiene = (
        tradable
        & (~store.is_st)
        & (store.listed_days >= 1095.0)
        & (store.raw_close >= 3.0)
        & (~store.pit_fin_risk)
        & is_20cm[None, :]
    )
    dual20_3y_pool = hygiene & (amt_med20 >= 2e7)
    hold_safe = (
        tradable
        & (~store.is_st)
        & (~store.pit_fin_risk)
        & (store.raw_close >= 2.0)
        & is_20cm[None, :]
        & (store.listed_days >= 1095.0)
    )

    ac_df = pd.DataFrame(store.adj_close.astype(np.float64), index=cal, columns=codes)
    ma20 = ac_df.rolling(20, min_periods=10).mean()
    d20_df = pd.DataFrame(dual20_3y_pool, index=cal, columns=codes)
    br20 = (ac_df > ma20).astype(float).where(d20_df).mean(axis=1).fillna(0.5)
    ld_df = pd.DataFrame(store.limit_down_close, index=cal, columns=codes)
    ld_ratio = ld_df.astype(float).where(d20_df).mean(axis=1).fillna(0.0)

    raw_exp = pd.Series(1.0, index=cal, dtype=np.float64)
    raw_exp[br20 < 0.30] = 0.5
    raw_exp[(br20 < 0.18) | (ld_ratio >= 0.04)] = 0.0
    wk_mask = (np.arange(len(cal)) % 5) == 0
    exp_wk = raw_exp.where(wk_mask).ffill().fillna(1.0)
    exp_therm = np.minimum(exp_wk, np.where((br20 < 0.18) | (ld_ratio >= 0.04), 0.0, 1.0))
    exp_therm_s = pd.Series(exp_therm, index=cal, dtype=np.float64)

    etf_s2 = (
        build_causal_etf_sleeve_weights(store, "gold_nasdaq_trend_bond", rebal_freq=5)
        if store.etfs is not None
        else np.zeros((len(cal), 0), dtype=np.float32)
    )
    return {
        "dual20_3y_pool": dual20_3y_pool,
        "hold_safe": hold_safe,
        "exp_therm": exp_therm_s,
        "etf_s2": etf_s2,
    }


def _resolve_c4_config(
    stage6_exp_dir: Path,
    override_cfg: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], str | None]:
    """Resolve frozen IS C4 Dual20 config (verifying SHA-256 when frozen config exists)."""
    from cn_limit_lab.stage6.evaluate import load_and_verify_frozen_is_config

    cfg = dict(DEFAULT_C4_DUAL20_CFG)
    frozen_sha: str | None = None
    frozen_path = stage6_exp_dir / "frozen_cn_stage6_is_config.json"
    if frozen_path.is_file():
        doc = load_and_verify_frozen_is_config(frozen_path)
        frozen_sha = str(doc.get("sha256") or "") or None
        body_c4 = (doc.get("config_body") or {}).get("c4_dual20")
        if isinstance(body_c4, dict):
            cfg.update(body_c4)
    if override_cfg:
        cfg.update(override_cfg)
    return cfg, frozen_sha


def _load_c4_oof_frame(
    *,
    stage6_exp_dir: Path,
    hub_root: Path,
    truncate_end_date: str | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Fail-Closed loader for Stage 6 C4 OOF + optional Append-Only live prediction ledger."""
    oof_path = stage6_exp_dir / "c4_stage6_oof.parquet"
    live_path = hub_root / "models" / "dual20_c4_live" / "live_c4_dual20_preds.parquet"

    frames: list[pd.DataFrame] = []
    sources: list[str] = []
    for src_p in (oof_path, live_path):
        if not src_p.is_file():
            continue
        df = pd.read_parquet(src_p)
        if "date" not in df.columns and "datetime" in df.columns:
            df = df.rename(columns={"datetime": "date"})
        if "code" not in df.columns and "symbol" in df.columns:
            df = df.rename(columns={"symbol": "code"})
        if not {"date", "code"}.issubset(df.columns):
            raise ValueError(f"Stage 6 C4 预测表缺少 date/code 列: {src_p}")
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
        df["code"] = df["code"].astype(str).str.strip().str.upper()
        if truncate_end_date is not None:
            df = df[df["date"] <= pd.Timestamp(truncate_end_date)]
        if not df.empty:
            frames.append(df)
            sources.append(str(src_p))

    if not frames:
        raise FileNotFoundError(
            f"缺失 Stage 6 C4 OOF/模型缓存（期望 {oof_path} 或 {live_path}）；"
            "请先运行 Stage 6 训练与导出（cn_limit_lab/stage6/colab_trainer.py）后再导出 dual20_c4_k12_supercat_etf 信号。"
        )

    merged = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["date", "code"], keep="first")
    missing_req = [c for c in C4_OOF_REQUIRED_COLS if c not in merged.columns]
    if missing_req:
        raise ValueError(
            f"Stage 6 C4 预测缓存缺少必填信号列 {missing_req}（来源: {sources}）；"
            "请重新运行 Stage 6 导出生成完整 c4_stage6_oof.parquet。"
        )
    for col in C4_OOF_ALL_COLS:
        if col not in merged.columns:
            merged[col] = np.nan
    return merged, sources


def build_c4_dual20_signal_matrices(
    bundle: Any,
    dual20_ctx: dict[str, Any],
    c4_mats: dict[str, np.ndarray],
    c4_cfg: dict[str, Any],
    *,
    veto_mats: dict[str, np.ndarray] | None = None,
    ap_macro_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Compute Stage 6 C4 Dual20 SuperCat score, eligibility, surgical blowoff veto, and exposure."""
    from cn_limit_lab.micro_limit.micro_limit_engine import cs_rank_pct_np, cs_zscore_np
    from cn_limit_lab.stage6.evaluate import build_margin_macro_risk_mult, build_single_sided_veto_mask

    store = bundle.store
    cal = store.cal
    pool = dual20_ctx["dual20_3y_pool"]
    hold_safe = dual20_ctx["hold_safe"]

    def _branch(col_10d: str, col_5d: str) -> np.ndarray:
        a10 = c4_mats.get(col_10d)
        a5 = c4_mats.get(col_5d)
        z10 = (
            np.nan_to_num(cs_zscore_np(a10, hold_safe, 3.0), nan=0.0)
            if (a10 is not None and np.isfinite(a10).any())
            else np.zeros(pool.shape, dtype=np.float32)
        )
        z5 = (
            np.nan_to_num(cs_zscore_np(a5, hold_safe, 3.0), nan=0.0)
            if (a5 is not None and np.isfinite(a5).any())
            else np.zeros(pool.shape, dtype=np.float32)
        )
        return (0.6 * z10 + 0.4 * z5).astype(np.float32)

    mA = _branch("c4_expA_10d", "c4_expA_5d")
    mB = _branch("c4_expB_10d", "c4_expB_5d")
    mC = _branch("c4_expC_mg10", "c4_expC_mg5")

    wA, wB, wC = float(c4_cfg["w_expA"]), float(c4_cfg["w_expB"]), float(c4_cfg["w_expC"])
    expert_z = (wA * mA + wB * mB + wC * mC).astype(np.float32)

    has_exp = np.zeros(pool.shape, dtype=bool)
    for col in ("c4_expA_10d", "c4_expA_5d", "c4_expB_10d", "c4_expB_5d", "c4_expC_mg10", "c4_expC_mg5"):
        arr = c4_mats.get(col)
        if arr is not None:
            has_exp |= np.isfinite(arr)
    expert_z = np.where(has_exp & hold_safe, expert_z, np.nan).astype(np.float32)

    w_el = float(c4_cfg.get("w_elasticity", 0.20))
    exp_rk = cs_rank_pct_np(expert_z, hold_safe)
    el_rk = np.nan_to_num(cs_rank_pct_np(-store.circ_mv, hold_safe), nan=0.5)
    score = np.where(hold_safe & np.isfinite(exp_rk), (1.0 - w_el) * exp_rk + w_el * el_rk, np.nan).astype(np.float32)

    vmode = str(c4_cfg.get("veto_mode", "blowoff_only"))
    if vmode == "blowoff_only":
        veto_mask = compute_blowoff_reversal_cn_mask(bundle, veto_mats)
    else:
        veto_mask = build_single_sided_veto_mask(bundle, veto_mats or {}, pool, mode=vmode)

    pool_rk = cs_rank_pct_np(expert_z, pool & (~veto_mask))
    sweep_cut = float(c4_cfg.get("sweep_cut", 0.50))
    buy_elig = pool & (~veto_mask) & (np.nan_to_num(pool_rk, nan=0.0) >= sweep_cut) & np.isfinite(score)

    if str(c4_cfg.get("regime_mode", "therm_etf")) == "untimed":
        exp_s = pd.Series(1.0, index=cal, dtype=np.float64)
    else:
        risk_mult = build_margin_macro_risk_mult(
            bundle,
            ap_macro_df,
            mode=str(c4_cfg.get("macro_gate_mode", "none")),
            stress_floor=float(c4_cfg.get("macro_stress_floor", 0.50)),
        )
        exp_s = (dual20_ctx["exp_therm"] * risk_mult).clip(0.0, 1.0)

    return {
        "score": score,
        "expert_z": expert_z,
        "buy_elig": buy_elig,
        "hold_safe": hold_safe,
        "pool": pool,
        "veto_mask": veto_mask,
        "pool_rk": pool_rk,
        "exp_s": exp_s,
    }


def simulate_stateful_daily_targets_dual20_c4(
    *,
    cal: pd.DatetimeIndex,
    codes: list[str],
    score_np: np.ndarray,
    buy_elig_np: np.ndarray,
    hold_safe_np: np.ndarray,
    pool_np: np.ndarray,
    rc_np: np.ndarray,
    ind_np: np.ndarray | None,
    exp_s: pd.Series,
    etf_codes: list[str],
    etf_w_np: np.ndarray,
    etf_close_np: np.ndarray,
    top_k: int = 12,
    hold_buffer: int = 72,
    rebal_freq: int = 5,
    max_per_ind: int = 2,
    start_date: str = "2020-01-02",
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, float], dict[str, float], dict[str, int], dict[str, int]]:
    """Track daily target weights for `dual20_c4_k12_supercat_etf` (`trades.json` extraction)."""
    sim_start_i = int(cal.searchsorted(pd.Timestamp(start_date)))
    held_idx: list[int] = []
    picks_by_date: dict[str, list[dict[str, Any]]] = {}
    sc_exp_map: dict[str, float] = {}
    def_exp_map: dict[str, float] = {}
    pool_count_map: dict[str, int] = {}
    eligible_count_map: dict[str, int] = {}

    for t in range(sim_start_i, len(cal)):
        dt_str = cal[t].strftime("%Y-%m-%d")
        sc_row = score_np[t]
        el_row = buy_elig_np[t]
        hs_row = hold_safe_np[t]
        rc_row = rc_np[t]
        ind_row = ind_np[t] if ind_np is not None else None

        hold_cands = [
            j
            for j in range(len(codes))
            if bool(hs_row[j]) and np.isfinite(sc_row[j]) and np.isfinite(rc_row[j]) and float(rc_row[j]) > 0.0
        ]
        hold_cands.sort(key=lambda j: (-float(sc_row[j]), codes[j]))
        rk_map = {j: idx + 1 for idx, j in enumerate(hold_cands)}

        buy_cands = [j for j in hold_cands if bool(el_row[j])]
        sc_exp = float(np.clip(exp_s.iloc[t], 0.0, 1.0))
        def_exp = round(max(0.0, 1.0 - sc_exp), 6)

        if sc_exp <= 1e-6:
            held_idx = []
        elif buy_cands:
            do_reb = ((t - sim_start_i) % max(1, int(rebal_freq)) == 0) or (len(held_idx) == 0)
            if do_reb:
                kept: list[int] = []
                ind_cnt: dict[int, int] = {}
                for j in held_idx:
                    if rk_map.get(j, 10**9) <= hold_buffer and bool(hs_row[j]):
                        iid = int(ind_row[j]) if (ind_row is not None and np.isfinite(ind_row[j])) else -1
                        if max_per_ind <= 0 or iid < 0 or ind_cnt.get(iid, 0) < max_per_ind:
                            kept.append(j)
                            if iid >= 0:
                                ind_cnt[iid] = ind_cnt.get(iid, 0) + 1
                kept_set = set(kept)
                for j in buy_cands:
                    if len(kept) >= top_k:
                        break
                    if j in kept_set:
                        continue
                    iid = int(ind_row[j]) if (ind_row is not None and np.isfinite(ind_row[j])) else -1
                    if max_per_ind > 0 and iid >= 0 and ind_cnt.get(iid, 0) >= max_per_ind:
                        continue
                    kept.append(j)
                    kept_set.add(j)
                    if iid >= 0:
                        ind_cnt[iid] = ind_cnt.get(iid, 0) + 1
                held_idx = kept[:top_k]

        rows_t: list[dict[str, Any]] = []
        slot_w = (sc_exp / float(len(held_idx))) if (sc_exp > 1e-6 and held_idx) else 0.0
        for j in sorted(held_idx, key=lambda idx: (rk_map.get(idx, 9999), codes[idx])):
            rows_t.append(
                {
                    "code": to_qlib_code(codes[j]),
                    "asset_type": "stock",
                    "sleeve": "dual20_c4_equity",
                    "target_weight": round(slot_w, 6),
                    "score": round(float(sc_row[j]), 6) if np.isfinite(sc_row[j]) else 0.0,
                    "rank": int(rk_map.get(j, 999)),
                    "close": round(float(rc_row[j]), 2),
                }
            )

        actual_def = 0.0
        if def_exp > 1e-6 and len(etf_codes) > 0:
            w_row = etf_w_np[t]
            pos_etfs = [i for i in range(len(etf_codes)) if float(w_row[i]) > 1e-6]
            w_sum = sum(float(w_row[i]) for i in pos_etfs)
            if w_sum > 1e-6:
                for rk_i, ei in enumerate(sorted(pos_etfs, key=lambda idx: -float(w_row[idx])), start=1):
                    w_rel = float(w_row[ei]) / w_sum
                    tw = round(def_exp * w_rel, 6)
                    epx = float(etf_close_np[t, ei]) if np.isfinite(etf_close_np[t, ei]) else 0.0
                    rows_t.append(
                        {
                            "code": to_qlib_code(etf_codes[ei]),
                            "asset_type": "etf",
                            "sleeve": "etf_def",
                            "target_weight": tw,
                            "score": round(w_rel, 6),
                            "rank": rk_i,
                            "close": round(epx, 3),
                        }
                    )
                    actual_def += tw

        picks_by_date[dt_str] = rows_t
        sc_exp_map[dt_str] = round(sum(float(x["target_weight"]) for x in rows_t if x["asset_type"] == "stock"), 6)
        def_exp_map[dt_str] = round(min(1.0, actual_def), 6)
        p_c = int(pool_np[t].sum())
        e_c = int(buy_elig_np[t].sum())
        pool_count_map[dt_str] = max(p_c, e_c)
        eligible_count_map[dt_str] = e_c

    return picks_by_date, sc_exp_map, def_exp_map, pool_count_map, eligible_count_map


def build_pure_ranked_daily_signals_dual20_c4(
    *,
    cal: pd.DatetimeIndex,
    codes: list[str],
    score_np: np.ndarray,
    buy_elig_np: np.ndarray,
    hold_safe_np: np.ndarray,
    pool_np: np.ndarray,
    rc_np: np.ndarray,
    ind_np: np.ndarray | None,
    exp_s: pd.Series,
    etf_codes: list[str],
    etf_w_np: np.ndarray,
    etf_close_np: np.ndarray,
    export_dates: list[str],
    names_map: dict[str, str] | None = None,
    circ_mv_np: np.ndarray | None = None,
    ret1_np: np.ndarray | None = None,
    roc5_np: np.ndarray | None = None,
    amt_med20_np: np.ndarray | None = None,
    turn20_np: np.ndarray | None = None,
    pool_rk_np: np.ndarray | None = None,
    etf_adj_close_np: np.ndarray | None = None,
    etf_amt_med20_np: np.ndarray | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    """Build account-independent pure ranked signals (schema v2) for `dual20_c4_k12_supercat_etf`."""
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
        sc_row = score_np[t]
        el_row = buy_elig_np[t]
        hs_row = hold_safe_np[t]
        pm_row = pool_np[t]
        rc_row = rc_np[t]
        ind_row = ind_np[t] if ind_np is not None else None

        sc_exp = float(np.clip(exp_s.iloc[t], 0.0, 1.0))
        def_exp = round(max(0.0, 1.0 - sc_exp), 6)

        ranked_hold = [
            j
            for j in range(len(codes))
            if bool(hs_row[j]) and np.isfinite(sc_row[j]) and np.isfinite(rc_row[j]) and float(rc_row[j]) > 0.0
        ]
        ranked_hold.sort(key=lambda j: (-float(sc_row[j]), to_qlib_code(codes[j])))
        rk_map = {j: i + 1 for i, j in enumerate(ranked_hold)}

        included = [
            j
            for j in range(len(codes))
            if (bool(el_row[j]) or bool(hs_row[j]) or bool(pm_row[j]))
            and np.isfinite(rc_row[j])
            and float(rc_row[j]) > 0.0
        ]
        included.sort(
            key=lambda j: (
                0 if j in rk_map else 1,
                rk_map.get(j, 10**9),
                -float(sc_row[j]) if np.isfinite(sc_row[j]) else 0.0,
                to_qlib_code(codes[j]),
            )
        )

        rows_t: list[dict[str, Any]] = []
        for j in included:
            qc = to_qlib_code(codes[j])
            iid = int(ind_row[j]) if (ind_row is not None and np.isfinite(ind_row[j])) else -1
            sc_val = round(float(sc_row[j]), 6) if np.isfinite(sc_row[j]) else None
            rows_t.append(
                {
                    "code": qc,
                    "asset_type": "stock",
                    "sleeve": "dual20_c4_equity",
                    "target_weight": 0.0,
                    "score": sc_val,
                    "rank": int(rk_map.get(j, 0)),
                    "close": round(float(rc_row[j]), 2),
                    "board": infer_cn_board_label(qc, "stock"),
                    "in_open_pool": bool(pm_row[j]),
                    "buy_eligible": bool(el_row[j]),
                    "hold_safe": bool(hs_row[j]),
                    "industry_id": iid,
                    "def_etf_weight": 0.0,
                    "circ_mv_yi": _opt_finite_round(circ_mv_np, t, j, scale=1e-8, digits=2),
                    "ret_1d": _opt_finite_round(ret1_np, t, j, scale=100.0, digits=2),
                    "ret_5d": _opt_finite_round(roc5_np, t, j, scale=100.0, digits=2),
                    "amt_med20_wan": _opt_finite_round(amt_med20_np, t, j, scale=1e-4, digits=1),
                    "turn_20d": _opt_finite_round(turn20_np, t, j, scale=1.0, digits=2),
                    "mine_rank_pct": _opt_finite_round(pool_rk_np, t, j, scale=1.0, digits=4),
                }
            )

        def_list: list[dict[str, Any]] = []
        if len(etf_codes) > 0:
            w_row = etf_w_np[t]
            pos_etfs = [i for i in range(len(etf_codes)) if float(w_row[i]) > 1e-6]
            w_sum = sum(float(w_row[i]) for i in pos_etfs)
            if w_sum > 1e-6:
                for rk_i, ei in enumerate(sorted(pos_etfs, key=lambda idx: -float(w_row[idx])), start=1):
                    eqc = to_qlib_code(etf_codes[ei])
                    w_rel = round(float(w_row[ei]) / w_sum, 6)
                    w_port = round(def_exp * w_rel, 6) if def_exp > 1e-6 else 0.0
                    epx = float(etf_close_np[t, ei]) if np.isfinite(etf_close_np[t, ei]) else 0.0
                    def_list.append(
                        {
                            "code": eqc,
                            "name": names_lookup.get(eqc, ETF_CN_NAMES.get(eqc, eqc)),
                            "weight_rel": w_rel,
                            "target_weight": w_port,
                            "close": round(epx, 3),
                            "lot_size": lot_size_for_code(eqc),
                        }
                    )
                    rows_t.append(
                        {
                            "code": eqc,
                            "asset_type": "etf",
                            "sleeve": "etf_def",
                            "target_weight": w_port,
                            "score": w_rel,
                            "rank": rk_i,
                            "close": round(epx, 3),
                            "board": "ETF",
                            "buy_eligible": True,
                            "hold_safe": True,
                            "industry_id": -1,
                            "def_etf_weight": w_rel,
                            "ret_1d": _opt_finite_round(etf_ret1_np, t, ei, scale=100.0, digits=2),
                            "ret_5d": _opt_finite_round(etf_roc5_np, t, ei, scale=100.0, digits=2),
                            "amt_med20_wan": _opt_finite_round(etf_amt_med20_np, t, ei, scale=1e-4, digits=1),
                        }
                    )

        out_by_date[dt_str] = rows_t
        def_etfs_by_date[dt_str] = def_list

    return out_by_date, def_etfs_by_date


def export_dual20_c4_k12_supercat_etf(
    *,
    hub_root: Path | str = DEFAULT_HUB_ROOT,
    out_root: Path | str = DEFAULT_OUT_ROOT,
    target_date: str | None = None,
    history_days: int = 20,
    skip_backtest: bool = False,
    names_map: dict[str, str] | None = None,
    stage6_exp_dir: Path | str = DEFAULT_STAGE6_EXP_DIR,
    stage6_ap_dir: Path | str = DEFAULT_STAGE6_AP_DIR,
    c4_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export Stage 6 blind-OOS champion `C4_Dual20_SuperCat` (`dual20_c4_k12_supercat_etf`).

    Writes standard Hub-v2 contract files into `<out_root>/dual20_c4_k12_supercat_etf/`:
      - `picks_YYYY-MM-DD.csv` (24-column `PICKS_CSV_COLUMNS`, `signal_mode="pure_ranked_signal"`)
      - `picks_YYYY-MM-DD.meta.json`
      - `latest.json`
      - `backtest_summary.json`
      - `trades.json`
      - `meta.json`

    Fail-Closed: raises `FileNotFoundError` immediately when Stage 6 C4 OOF/model cache is absent.
    """
    from cn_limit_lab.stage6.engine import (
        Stage6PortfolioSpec,
        Stage6SimConfig,
        load_stage6_market_bundle,
        run_stage6_lot_sim,
        scatter_panel_multi_f32,
    )
    from cn_limit_lab.stage6.evaluate import load_stage6_artifacts_truncated

    strategy_key = "dual20_c4_k12_supercat_etf"
    spec = STRATEGY_SPECS[strategy_key]
    h_root = Path(hub_root).expanduser()
    o_root = Path(out_root).expanduser()
    exp_dir = Path(stage6_exp_dir).expanduser()
    ap_dir = Path(stage6_ap_dir).expanduser()

    # 1. Fail-Closed preflight check on Stage 6 C4 OOF/model cache BEFORE loading heavy market bundle
    c4_oof_df, oof_sources = _load_c4_oof_frame(
        stage6_exp_dir=exp_dir,
        hub_root=h_root,
        truncate_end_date=target_date,
    )
    resolved_cfg, frozen_sha = _resolve_c4_config(exp_dir, override_cfg=c4_cfg)

    oof_min_dt = c4_oof_df["date"].min().strftime("%Y-%m-%d")
    oof_max_dt = c4_oof_df["date"].max().strftime("%Y-%m-%d")

    hs = HubStore(h_root)
    max_hub_dt = latest_hub_equity_date(hs)
    eff_end = target_date or max_hub_dt

    degraded_reasons: list[str] = []
    if target_date is not None:
        has_target_rows = bool((c4_oof_df["date"] == pd.Timestamp(target_date)).any())
        if not has_target_rows:
            raise ValueError(
                f"Stage 6 C4 预测缓存仅覆盖 {oof_min_dt}..{oof_max_dt}，缺失目标日期 {target_date}；"
                "请先运行 Stage 6 推理/导出（cn_limit_lab/stage6/colab_trainer.py）后再导出。"
            )
    elif oof_max_dt < eff_end:
        degraded_reasons.append(f"stage6_c4_oof_behind_hub:oof_max={oof_max_dt}<hub_max={eff_end}")
        eff_end = oof_max_dt

    names = names_map or load_security_names(h_root)
    bundle = load_stage6_market_bundle(
        hub_root=h_root,
        truncate_end_date=eff_end,
        end_date=eff_end,
        load_silver_1430=False,
    )
    store = bundle.store
    cal, codes = store.cal, store.codes
    if len(cal) == 0:
        raise RuntimeError(f"HubStore at {h_root} produced empty trading calendar up to {eff_end}")

    # Load optional AlphaPilot veto/macro panels (strictly truncated) and scatter C4 predictions
    art = load_stage6_artifacts_truncated(
        bundle,
        truncate_end_date=eff_end,
        exp_dir=exp_dir,
        ap_dir=ap_dir,
    )
    c4_mats = scatter_panel_multi_f32(c4_oof_df, list(C4_OOF_ALL_COLS), cal, codes)
    dual20_ctx = build_dual20_3y_context(bundle)
    sig_pkg = build_c4_dual20_signal_matrices(
        bundle,
        dual20_ctx,
        c4_mats,
        resolved_cfg,
        veto_mats=art.get("veto_mats"),
        ap_macro_df=art.get("ap_macro_df"),
    )

    score_np = sig_pkg["score"]
    expert_z_np = sig_pkg["expert_z"]
    buy_elig_np = sig_pkg["buy_elig"]
    hold_safe_np = sig_pkg["hold_safe"]
    pool_np = sig_pkg["pool"]
    veto_mask_np = sig_pkg["veto_mask"]
    pool_rk_np = sig_pkg["pool_rk"]
    exp_s = sig_pkg["exp_s"]

    etf_codes = list(store.etfs.codes) if store.etfs is not None else []
    etf_close_np = (
        store.etfs.raw_close.astype(np.float64)
        if store.etfs is not None
        else np.zeros((len(cal), 0), dtype=np.float64)
    )
    etf_adj_close_np = (
        store.etfs.adj_close.astype(np.float64)
        if store.etfs is not None
        else None
    )
    etf_amt_med20_np = (
        pd.DataFrame(store.etfs.amount_yuan.astype(np.float64)).rolling(20, min_periods=5).median().to_numpy(dtype=np.float64)
        if store.etfs is not None
        else None
    )
    etf_w_np = dual20_ctx["etf_s2"]

    first_valid_day_idx = int(np.argmax(np.isfinite(score_np).any(axis=1))) if np.isfinite(score_np).any() else 0
    sim_start_str = max(cal[first_valid_day_idx].strftime("%Y-%m-%d"), "2020-01-02") if cal[-1] >= pd.Timestamp("2020-01-02") else cal[first_valid_day_idx].strftime("%Y-%m-%d")

    top_k = int(resolved_cfg.get("top_k", spec["topk"]))
    hold_buffer = int(resolved_cfg.get("hold_buffer", spec["buffer_rank"]))
    max_per_ind = int(resolved_cfg.get("max_per_ind", 2))
    rebal_freq = int(spec.get("rebalance_period", 5))

    stateful_picks, sc_exp_map, def_exp_map, pool_count_map, eligible_count_map = (
        simulate_stateful_daily_targets_dual20_c4(
            cal=cal,
            codes=codes,
            score_np=score_np,
            buy_elig_np=buy_elig_np,
            hold_safe_np=hold_safe_np,
            pool_np=pool_np,
            rc_np=store.raw_close,
            ind_np=store.industry_map,
            exp_s=exp_s,
            etf_codes=etf_codes,
            etf_w_np=etf_w_np,
            etf_close_np=etf_close_np,
            top_k=top_k,
            hold_buffer=hold_buffer,
            rebal_freq=rebal_freq,
            max_per_ind=max_per_ind,
            start_date=sim_start_str,
        )
    )

    all_dts = sorted(stateful_picks.keys())
    if not all_dts:
        raise RuntimeError(f"dual20_c4_k12_supercat_etf produced zero exportable dates up to {eff_end}")

    if target_date is not None:
        export_dates = [target_date] if target_date in stateful_picks else [all_dts[-1]]
    else:
        export_dates = all_dts[-max(1, int(history_days)) :]
    maybe_append_c4_live_health_scores(
        cal=cal, codes=codes, hold_safe=hold_safe_np, expert_z_np=expert_z_np,
        c4_mats=c4_mats, export_dates=export_dates, hub_root=Path(hub_root), default_hub_root=DEFAULT_HUB_ROOT,
    )

    out_dir = o_root / strategy_key
    dt_row = {d.strftime("%Y-%m-%d"): idx for idx, d in enumerate(cal)}
    code_col = {to_qlib_code(c): j for j, c in enumerate(codes)}
    etf_open_map: dict[str, np.ndarray] = {}
    if store.etfs is not None:
        for ei, ec in enumerate(store.etfs.codes):
            etf_open_map[to_qlib_code(ec)] = store.etfs.raw_open[:, ei].astype(np.float64)

    def _c4_open_px(exec_dt: str, code: str) -> float | None:
        ri = dt_row.get(exec_dt)
        if ri is None:
            return None
        cj = code_col.get(code)
        if cj is not None:
            v = float(store.raw_open[ri, cj])
            return v if math.isfinite(v) and v > 0.0 else None
        earr = etf_open_map.get(code)
        if earr is not None and ri < len(earr):
            v = float(earr[ri])
            return v if math.isfinite(v) and v > 0.0 else None
        return None

    fresh_trades = build_trades_from_daily_targets(
        strategy_key,
        spec,
        all_dts,
        stateful_picks,
        sc_exp_map,
        def_exp_map,
        _c4_open_px,
        names,
        min_weight_delta=0.01,
        is_macro_etf=False,
    )
    trades_to_write = _resolve_trades_payload_for_write(out_dir, fresh_trades, skip_backtest=skip_backtest)

    bt_payload: dict[str, Any] | None = None
    if not skip_backtest or not (out_dir / "backtest_summary.json").is_file():
        pspec = Stage6PortfolioSpec(
            mode="buffer",
            top_k=top_k,
            hold_buffer=hold_buffer,
            rebal_freq=rebal_freq,
            rebal_harvest_band=0.25,
            rebal_harvest_freq=5,
            max_per_ind=max_per_ind,
            force_exit_vetoed=False,
        )
        v_arg = veto_mask_np if str(resolved_cfg.get("veto_mode", "blowoff_only")) != "none" else None
        def_mode = "etf_lot" if len(etf_codes) > 0 else "none_cash"
        bt_1x = run_stage6_lot_sim(
            store,
            score_np,
            buy_elig_np,
            hold_safe_np,
            pspec,
            Stage6SimConfig(
                capital=float(spec["default_capital"]),
                start_date=sim_start_str,
                end_date=eff_end,
                stock_slip_rt_bps=30.0,
                etf_slip_rt_bps=10.0,
                min_comm=float(spec["min_comm"]),
                def_mode=def_mode,
            ),
            exposure_s=exp_s,
            etf_target_weights_np=etf_w_np if len(etf_codes) > 0 else None,
            veto_mask_np=v_arg,
        )
        bt_2x = run_stage6_lot_sim(
            store,
            score_np,
            buy_elig_np,
            hold_safe_np,
            pspec,
            Stage6SimConfig(
                capital=float(spec["default_capital"]),
                start_date=sim_start_str,
                end_date=eff_end,
                stock_slip_rt_bps=60.0,
                etf_slip_rt_bps=20.0,
                min_comm=float(spec["min_comm"]),
                def_mode=def_mode,
            ),
            exposure_s=exp_s,
            etf_target_weights_np=etf_w_np if len(etf_codes) > 0 else None,
            veto_mask_np=v_arg,
        )

        is_20cm_cols = [j for j, c in enumerate(codes) if c.startswith(("SZ30", "SH68"))]
        if is_20cm_cols:
            ac_20 = pd.DataFrame(store.adj_close[:, is_20cm_cols].astype(np.float64), index=cal)
            d20_ew_ret = ac_20.pct_change(fill_method=None).mean(axis=1).fillna(0.0)
            d20_ew_nav = (1.0 + d20_ew_ret).cumprod()
        else:
            d20_ew_nav = pd.Series(1.0, index=cal)
        csi_s = (
            store.benchmarks["SH000300"]
            if (store.benchmarks is not None and "SH000300" in store.benchmarks.columns)
            else d20_ew_nav
        )

        nav1 = bt_1x["nav"]
        nav2 = bt_2x["nav"]
        turn1 = bt_1x["turnover"]
        turn2 = bt_2x["turnover"]
        sc_e1 = bt_1x["sc_exposure"]
        df_e1 = bt_1x["def_exposure"]
        exp1 = (sc_e1 + df_e1).clip(0.0, 1.0)
        exp2 = (bt_2x["sc_exposure"] + bt_2x["def_exposure"]).clip(0.0, 1.0)

        end_yr = eff_end[:4]
        w_key_full = f"2020-{end_yr}"
        w_key_oos = f"2023-{end_yr}"
        oos_start_eff = "2023-01-03" if nav1.index[-1] >= pd.Timestamp("2023-01-03") and nav1.index[0] <= pd.Timestamp("2023-01-03") else sim_start_str

        windows_out: dict[str, Any] = {}
        for w_key, w_alias, w_lbl, w_s in [
            (w_key_full, "full_from_2020", f"2020–{end_yr}（完整周期·双创Stage6 C4整手回测）", sim_start_str),
            (w_key_oos, "oos_from_2023", f"2023–{end_yr}（纯样本外盲测OOS·双创Stage6 C4整手回测）", oos_start_eff),
        ]:
            m1, ann1 = _format_dual_metrics(nav1, turn1, exp1, w_s, eff_end)
            m2, _ = _format_dual_metrics(nav2, turn2, exp2, w_s, eff_end)
            ser = _build_daily_series_payload(nav1, sc_e1, df_e1, csi_s, d20_ew_nav, w_s, eff_end)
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
                            "rt_30bps": m1,
                            "rt_60bps": m2,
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
            "engine": "cn_data_hub_v2_stage6_c4_lot_sim",
            "universe": "dual20_3y (SZ300* + SH688*, listed>=3y, ADV>=20M, blowoff_only veto)",
            "oos_range": [oos_start_eff, eff_end],
            "default_strategy": strategy_key,
            "default_window": w_key_full,
            "default_oos_window": w_key_oos,
            "fee_model": "买万1.1 / 股票卖万6.1 / ETF免印花税 / 股票30bps(2x=60bps)·ETF10bps双边滑点 / 科创200+1股·创业100股整手",
            "windows": windows_out,
        }

    pure_picks, pure_def_etfs = build_pure_ranked_daily_signals_dual20_c4(
        cal=cal,
        codes=codes,
        score_np=score_np,
        buy_elig_np=buy_elig_np,
        hold_safe_np=hold_safe_np,
        pool_np=pool_np,
        rc_np=store.raw_close,
        ind_np=store.industry_map,
        exp_s=exp_s,
        etf_codes=etf_codes,
        etf_w_np=etf_w_np,
        etf_close_np=etf_close_np,
        export_dates=export_dates,
        names_map=names,
        circ_mv_np=store.circ_mv,
        ret1_np=bundle.facs.get("ret1"),
        roc5_np=bundle.facs.get("roc5"),
        amt_med20_np=bundle.pools_20m.get("amt_med20"),
        turn20_np=bundle.facs.get("turn20"),
        pool_rk_np=pool_rk_np,
        etf_adj_close_np=etf_adj_close_np,
        etf_amt_med20_np=etf_amt_med20_np,
    )

    pure_sc_exp_map = {
        dt_s: round(float(np.clip(exp_s.iloc[dt_row[dt_s]], 0.0, 1.0)), 6)
        for dt_s in export_dates
        if dt_s in dt_row
    }
    pure_def_exp_map = {
        dt_s: round(
            sum(float(x.get("target_weight", 0.0)) for x in pure_def_etfs.get(dt_s, [])),
            6,
        )
        for dt_s in export_dates
    }

    model_meta: dict[str, Any] = {
        "mode": "stage6_c4_dual20_supercat",
        "c4_config": resolved_cfg,
        "frozen_config_sha256": frozen_sha,
        "oof_sources": oof_sources,
        "oof_date_range": [oof_min_dt, oof_max_dt],
        "veto_source": "alphapilot_panel" if (art.get("veto_mats") and "is_blowoff_reversal_cn" in art["veto_mats"]) else "causal_ohlcv_blowoff",
        "degraded": bool(degraded_reasons),
        "degraded_reasons": degraded_reasons,
    }

    latest_payload = _write_strategy_outputs(
        strategy_key,
        spec,
        export_dates,
        pure_picks,
        pure_sc_exp_map,
        pure_def_exp_map,
        names,
        out_dir,
        model_meta=model_meta,
        backtest_payload=bt_payload,
        trades_payload=trades_to_write,
        pool_count_by_date=pool_count_map,
        eligible_count_by_date=eligible_count_map,
        is_macro_etf=False,
        signal_mode="pure_ranked_signal",
        defensive_etfs_by_date=pure_def_etfs,
    )

    # Write standardized strategy-level `meta.json` alongside `latest.json`
    meta_doc: dict[str, Any] = {
        "schema_version": "hub_v2.live_picks_meta.v1",
        "strategy_key": strategy_key,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "latest_date": latest_payload["latest_date"],
        "signal_mode": latest_payload["signal_mode"],
        "signal_schema_version": latest_payload["signal_schema_version"],
        "spec": spec,
        "c4_config": resolved_cfg,
        "frozen_config_sha256": frozen_sha,
        "oof_date_range": [oof_min_dt, oof_max_dt],
        "oof_sources": oof_sources,
        "degraded": bool(degraded_reasons),
        "degraded_reasons": degraded_reasons,
        "artifacts": {
            "latest_json": str(out_dir / "latest.json"),
            "picks_csv": latest_payload["picks_csv_path"],
            "backtest_summary_json": latest_payload["backtest_summary_path"],
            "trades_json": latest_payload["trades_path"],
            "meta_json": str(out_dir / "meta.json"),
        },
    }
    hub_io.save_json_atomic(out_dir / "meta.json", meta_doc)
    latest_payload["meta_path"] = str(out_dir / "meta.json")
    return latest_payload
