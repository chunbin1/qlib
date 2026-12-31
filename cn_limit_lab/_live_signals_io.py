"""Metrics formatting, causal trade ledger extraction, and atomic output writers for `cn_limit_lab.live_signals`."""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Callable

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.append(str(_REPO_ROOT))

from cn_data_hub import io as hub_io
from cn_limit_lab._live_signals_common import (
    PICKS_CSV_COLUMNS,
    classify_regime_code,
    infer_cn_board_label,
    lot_size_for_code,
    to_qlib_code,
    to_qmt_code,
)


def _format_dual_metrics(
    nav_s: pd.Series,
    turn_s: pd.Series,
    exp_s: pd.Series,
    start_dt: str,
    end_dt: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Produce unified metrics satisfying both `QlibMicroService` and `QlibStarService` UI contracts."""
    sub_mask = (nav_s.index >= pd.Timestamp(start_dt)) & (nav_s.index <= pd.Timestamp(end_dt))
    nav = nav_s.loc[sub_mask].astype(float)
    if len(nav) < 2:
        return {}, {}
    nav_norm = nav / float(nav.iloc[0])
    rets = nav_norm.pct_change().fillna(0.0).to_numpy(dtype=np.float64)
    rets[0] = 0.0
    n_days = len(nav_norm)
    tot_ret = float(nav_norm.iloc[-1] - 1.0)
    cagr_252 = float((1.0 + tot_ret) ** (252.0 / max(n_days - 1, 1)) - 1.0) if (1.0 + tot_ret) > 0 else -1.0
    cal_days = max(1, int((nav_norm.index[-1] - nav_norm.index[0]).days))
    cagr_cal = float((1.0 + tot_ret) ** (365.25 / cal_days) - 1.0) if (1.0 + tot_ret) > 0 else -1.0
    sd = float(np.std(rets[1:], ddof=1)) if n_days > 2 else 0.0
    mu = float(np.mean(rets[1:])) if n_days > 1 else 0.0
    sharpe = float((mu / sd) * math.sqrt(252.0)) if sd > 1e-12 else 0.0
    peak = np.maximum.accumulate(nav_norm.to_numpy(dtype=np.float64))
    dd_arr = nav_norm.to_numpy(dtype=np.float64) / np.maximum(peak, 1e-12) - 1.0
    mdd = float(np.min(dd_arr))
    calmar = float(cagr_252 / abs(mdd)) if abs(mdd) > 1e-9 else 0.0
    win_rate = float(np.mean(rets[1:] > 0.0) * 100.0) if n_days > 1 else 0.0
    turn_sub = turn_s.reindex(nav_norm.index).fillna(0.0)
    exp_sub = exp_s.reindex(nav_norm.index).fillna(0.0)
    ann_turn = float(turn_sub.mean() * 252.0)
    avg_exp = float(exp_sub.mean())

    def _win_ret(s_d: str, e_d: str) -> float:
        w = nav_norm.loc[(nav_norm.index >= pd.Timestamp(s_d)) & (nav_norm.index <= pd.Timestamp(e_d))]
        return round(float(w.iloc[-1] / w.iloc[0] - 1.0) * 100.0, 2) if len(w) >= 2 else 0.0

    ann_pct: dict[str, float] = {}
    ann_detail: dict[str, dict[str, Any]] = {}
    prev_end_val = float(nav_norm.iloc[0])
    for yr, grp in nav_norm.groupby(nav_norm.index.year):
        yr_ret = float(grp.iloc[-1] / prev_end_val - 1.0)
        prev_end_val = float(grp.iloc[-1])
        g_arr = grp.to_numpy(dtype=np.float64)
        g_pk = np.maximum.accumulate(g_arr)
        g_mdd = float(np.min(g_arr / np.maximum(g_pk, 1e-12) - 1.0))
        g_r = grp.pct_change().dropna().to_numpy(dtype=np.float64)
        g_sd = float(np.std(g_r, ddof=1)) if len(g_r) > 2 else 0.0
        g_sh = float((np.mean(g_r) / g_sd) * math.sqrt(252.0)) if g_sd > 1e-12 else 0.0
        ann_pct[str(yr)] = round(yr_ret * 100.0, 2)
        ann_detail[str(yr)] = {
            "trading_days": int(len(grp)),
            "total_return": round(yr_ret, 6),
            "total_ret_pct": round(yr_ret * 100.0, 2),
            "annualized_return": round(yr_ret, 6),
            "sharpe": round(g_sh, 4),
            "max_drawdown": round(g_mdd, 6),
            "mdd_pct": round(g_mdd * 100.0, 2),
            "avg_exposure": round(float(exp_sub.reindex(grp.index).mean()), 4),
            "daily_turnover": round(float(turn_sub.reindex(grp.index).mean()), 4),
        }

    metrics = {
        # Micro / CSI300 percentage fields
        "total_ret_pct": round(tot_ret * 100.0, 2),
        "cagr_252_pct": round(cagr_252 * 100.0, 2),
        "cagr_cal_pct": round(cagr_cal * 100.0, 2),
        "sharpe": round(sharpe, 3),
        "mdd_pct": round(mdd * 100.0, 2),
        "calmar": round(calmar, 3),
        "win_rate_pct": round(win_rate, 2),
        "n_days": int(n_days),
        "annual_returns_pct": ann_pct,
        "quake_2024_jf_pct": _win_ret("2024-01-02", "2024-02-07"),
        "reb_2024_fm_pct": _win_ret("2024-02-08", "2024-03-29"),
        "apr_2024_pct": _win_ret("2024-04-01", "2024-04-30"),
        "may_jun_2026_pct": _win_ret("2026-05-06", "2026-06-30"),
        "ann_turnover": round(ann_turn, 2),
        "avg_exposure_pct": round(avg_exp * 100.0, 1),
        # STAR decimal fields
        "trading_days": int(n_days),
        "total_return": round(tot_ret, 6),
        "annualized_return": round(cagr_252, 6),
        "max_drawdown": round(mdd, 6),
        "avg_exposure": round(avg_exp, 4),
        "daily_turnover": round(float(turn_sub.mean()), 4),
    }
    return metrics, ann_detail


def _build_daily_series_payload(
    nav_s: pd.Series,
    sc_exp_s: pd.Series,
    def_exp_s: pd.Series,
    bench_csi300: pd.Series,
    micro_ew_s: pd.Series,
    start_dt: str,
    end_dt: str,
    is_macro_etf: bool = False,
) -> list[dict[str, Any]]:
    mask = (nav_s.index >= pd.Timestamp(start_dt)) & (nav_s.index <= pd.Timestamp(end_dt))
    idx = nav_s.index[mask]
    if len(idx) == 0:
        return []
    nav_w = nav_s.loc[idx].astype(float)
    nav_w = nav_w / float(nav_w.iloc[0])
    csi_w = bench_csi300.reindex(idx).ffill().astype(float)
    csi_first = csi_w.dropna()
    csi_base = float(csi_first.iloc[0]) if len(csi_first) and float(csi_first.iloc[0]) > 0 else 1.0
    csi_w = (csi_w / csi_base).fillna(1.0)
    mew_w = micro_ew_s.reindex(idx).ffill().astype(float)
    mew_first = mew_w.dropna()
    mew_base = float(mew_first.iloc[0]) if len(mew_first) and float(mew_first.iloc[0]) > 0 else 1.0
    mew_w = (mew_w / mew_base).fillna(1.0)

    arr = nav_w.to_numpy(dtype=np.float64)
    pk = np.maximum.accumulate(arr)
    dd_pct = (arr / np.maximum(pk, 1e-12) - 1.0) * 100.0

    rows: list[dict[str, Any]] = []
    for i, ts in enumerate(idx):
        sc_e = float(sc_exp_s.reindex([ts]).fillna(0.0).iloc[0])
        df_e = float(def_exp_s.reindex([ts]).fillna(0.0).iloc[0])
        reg_code, _ = classify_regime_code(sc_e, df_e, is_macro_etf=is_macro_etf)
        nv = round(float(arr[i]), 4)
        ev = round(float(mew_w.iloc[i]), 4)
        cv = round(float(csi_w.iloc[i]), 4)
        rows.append(
            {
                "date": ts.strftime("%Y-%m-%d"),
                "nav": nv,
                "micro_ew_nav": ev,
                "ew_nav": ev,
                "csi300_nav": cv,
                "star50_nav": cv,
                "excess_ew": round(nv / max(ev, 1e-9) - 1.0, 4),
                "excess_star50": round(nv / max(cv, 1e-9) - 1.0, 4),
                "drawdown": round(float(dd_pct[i]), 2),
                "exposure": round(sc_e + df_e, 4),
                "stock_exposure": round(sc_e, 4),
                "def_exposure": round(df_e, 4),
                "csi300_rot_exp": round(df_e, 4),
                "regime": reg_code,
            }
        )
    return rows


def build_trades_from_daily_targets(
    strategy_key: str,
    spec: dict[str, Any],
    cal_dates: list[str],
    picks_by_date: dict[str, list[dict[str, Any]]],
    sc_exp_by_date: dict[str, float],
    def_exp_by_date: dict[str, float],
    price_lookup: Callable[[str, str], float | None],
    names_map: dict[str, str],
    *,
    min_weight_delta: float = 0.01,
    is_macro_etf: bool = False,
) -> dict[str, Any]:
    """Extract causal next-open trade ledger (`BUY`/`SELL`) from daily target weight transitions.

    Signal on close of `cal_dates[i]` executes at `T+1` open (`cal_dates[i + 1]`).
    Returns `{"strategy": key, "generated_at": ..., "total": N, "trades": [...]}` sorted newest-first.
    """
    buf = int(spec.get("buffer_rank", 18))
    if strategy_key == "micro_m1_focal_k6_etf":
        stock_buy_prefix = "Bot400 Focal排雷安全池小市值调入"
    elif strategy_key == "micro_m2_microsoft_k6_etf":
        stock_buy_prefix = "Bot400 M2 MicroSoft(85%Focal+15%5m排雷)安全池小市值调入"
    elif strategy_key == "micro_r1_rule_k6_etf":
        stock_buy_prefix = "Bot400 低关注度纯规则安全池调入"
    elif strategy_key == "star_c3_k6_catalyst_etf":
        stock_buy_prefix = "科创C3 PIT催化模型调入"
    elif strategy_key == "dual20_c4_k12_supercat_etf":
        stock_buy_prefix = "双创C4 Stage6 CleanFlow+炸板否决调入"
    elif strategy_key == "a1_div":
        stock_buy_prefix = "A1 低波红利与真注销回购现金牛调入"
    else:
        stock_buy_prefix = "策略信号调入"

    trades: list[dict[str, Any]] = []
    prev_weights: dict[str, float] = {}
    prev_meta: dict[str, dict[str, Any]] = {}
    prev_sc_exp = 0.0
    prev_def_exp = 0.0

    def _extract_day_state(
        sig_dt: str,
    ) -> tuple[dict[str, float], dict[str, dict[str, Any]], float, float, str]:
        rows_raw = picks_by_date.get(sig_dt, [])
        curr_weights: dict[str, float] = {}
        curr_info: dict[str, dict[str, Any]] = {}
        active_order: list[str] = []
        for r in rows_raw:
            qc = to_qlib_code(r["code"])
            w = round(float(r.get("target_weight", 0.0)), 6)
            curr_info[qc] = {
                "asset_type": str(r.get("asset_type") or "stock"),
                "sleeve": str(r.get("sleeve") or ""),
                "rank": int(r["rank"]) if r.get("rank") is not None else None,
                "close": float(r["close"]) if r.get("close") is not None else None,
            }
            if w > 1e-6:
                curr_weights[qc] = w
                active_order.append(qc)

        if active_order:
            tot_w = round(sum(curr_weights.values()), 6)
            if tot_w > 1.0:
                last_c = active_order[-1]
                curr_weights[last_c] = round(max(0.0, curr_weights[last_c] - round(tot_w - 1.0, 6)), 6)
                if curr_weights[last_c] <= 1e-6:
                    curr_weights.pop(last_c, None)

        sc_e = min(1.0, round(float(sc_exp_by_date.get(sig_dt, 0.0)), 6))
        df_e = min(1.0, round(float(def_exp_by_date.get(sig_dt, 0.0)), 6))
        reg_code, _ = classify_regime_code(sc_e, df_e, is_macro_etf=is_macro_etf)
        return curr_weights, curr_info, sc_e, df_e, reg_code

    def _build_reason(
        *,
        action: str,
        is_etf: bool,
        pw: float,
        cw: float,
        rk: int | None,
        sc_e: float,
        df_e: float,
        p_sc_exp: float,
        p_def_exp: float,
    ) -> str:
        if is_macro_etf:
            if action == "BUY":
                return f"CoreMacro5 三因子动量调入 (Rank #{rk})" if (pw <= 1e-6 and rk) else (
                    "CoreMacro5 三因子动量调入" if pw <= 1e-6 else f"CoreMacro5 动量加仓 (Rank #{rk})" if rk else "CoreMacro5 动量加仓"
                )
            if df_e <= 1e-6:
                return "绝对动量转弱空仓避险"
            if cw <= 1e-6 and df_e < p_def_exp - 0.05:
                return "绝对动量过滤调出降仓"
            if cw <= 1e-6:
                return f"CoreMacro5 动量轮换调出 (Rank #{rk})" if rk else "CoreMacro5 动量轮换调出"
            return "CoreMacro5 再平衡减仓"
        if is_etf:
            if action == "BUY":
                if sc_e <= 1e-6 and p_sc_exp > 1e-6:
                    return "急刹触发切换防守ETF"
                if pw <= 1e-6:
                    return "防守ETF调入"
                return "防守ETF袖口加仓"
            if df_e <= 1e-6 and sc_e > p_sc_exp:
                return "股票多头恢复清仓防守ETF"
            if cw <= 1e-6:
                return "防守ETF轮换调出"
            return "防守ETF再平衡减仓"
        if action == "BUY":
            if pw <= 1e-6:
                return f"{stock_buy_prefix} (Rank #{rk})" if rk else stock_buy_prefix
            if sc_e > p_sc_exp + 0.05:
                return "多头仓位恢复加仓"
            return "周度再平衡加仓"
        if sc_e <= 1e-6 and p_sc_exp > 1e-6:
            return "急刹触发切换防守ETF" if df_e > 1e-6 else "急刹触发空仓避险"
        if cw <= 1e-6:
            if rk is not None and rk > buf:
                return f"跌出缓冲池调出 (Rank #{rk} > {buf})"
            return f"跌出缓冲池调出 (Buffer {buf})"
        if sc_e < p_sc_exp - 0.05:
            return "仓位控险减仓"
        return "周度再平衡止盈减仓"

    for i in range(len(cal_dates) - 1):
        sig_dt = cal_dates[i]
        exec_dt = cal_dates[i + 1]
        curr_weights, curr_info, sc_e, df_e, reg_code = _extract_day_state(sig_dt)

        all_codes = sorted(set(prev_weights.keys()) | set(curr_weights.keys()))
        for code in all_codes:
            pw = prev_weights.get(code, 0.0)
            cw = curr_weights.get(code, 0.0)
            delta = cw - pw
            if abs(delta) <= min_weight_delta:
                continue

            action = "BUY" if delta > 0 else "SELL"
            info_c = curr_info.get(code)
            info_p = prev_meta.get(code)
            meta_ref = info_c or info_p or {}
            is_etf = str(meta_ref.get("asset_type") or "") == "etf"
            rk = info_c.get("rank") if info_c is not None else None

            raw_px = price_lookup(exec_dt, code)
            if raw_px is None or not math.isfinite(raw_px) or raw_px <= 0.0:
                fallback_px = (info_c or {}).get("close") or (info_p or {}).get("close")
                raw_px = float(fallback_px) if fallback_px is not None and math.isfinite(float(fallback_px)) and float(fallback_px) > 0.0 else None
            px_out = round(float(raw_px), 3 if is_etf else 2) if raw_px is not None else None

            reason = _build_reason(
                action=action,
                is_etf=is_etf,
                pw=pw,
                cw=cw,
                rk=rk,
                sc_e=sc_e,
                df_e=df_e,
                p_sc_exp=prev_sc_exp,
                p_def_exp=prev_def_exp,
            )

            trades.append(
                {
                    "date": exec_dt,
                    "code": code,
                    "name": names_map.get(code, code),
                    "action": action,
                    "price": px_out,
                    "weight_pct": round(cw * 100.0, 2),
                    "weight_change_pct": round(delta * 100.0, 2),
                    "regime": reg_code,
                    "reason": reason,
                }
            )

        prev_weights = curr_weights
        prev_meta = {c: curr_info[c] for c in curr_weights if c in curr_info}
        prev_sc_exp = sc_e
        prev_def_exp = df_e

    trades.sort(
        key=lambda x: (
            -int(str(x["date"]).replace("-", "")[:8] or "0"),
            0 if x["action"] == "SELL" else 1,
            -abs(float(x["weight_change_pct"])),
            str(x["code"]),
        )
    )

    backtest_end_date = cal_dates[-1] if cal_dates else None
    latest_trade_date = trades[0]["date"] if trades else None
    pending_signal_date = cal_dates[-1] if cal_dates else None
    pending_trades: list[dict[str, Any]] = []

    if cal_dates:
        last_sig_dt = cal_dates[-1]
        last_weights, last_info, last_sc_e, last_df_e, last_reg_code = _extract_day_state(last_sig_dt)
        all_pending_codes = sorted(set(prev_weights.keys()) | set(last_weights.keys()))
        for code in all_pending_codes:
            pw = prev_weights.get(code, 0.0)
            cw = last_weights.get(code, 0.0)
            delta = cw - pw
            if abs(delta) <= min_weight_delta:
                continue

            action = "BUY" if delta > 0 else "SELL"
            info_c = last_info.get(code)
            info_p = prev_meta.get(code)
            meta_ref = info_c or info_p or {}
            is_etf = str(meta_ref.get("asset_type") or "") == "etf"
            rk = info_c.get("rank") if info_c is not None else None

            close_px = (info_c or {}).get("close")
            if close_px is None or not math.isfinite(float(close_px)) or float(close_px) <= 0.0:
                close_px = (info_p or {}).get("close")
            if close_px is None or not math.isfinite(float(close_px)) or float(close_px) <= 0.0:
                close_px = price_lookup(last_sig_dt, code)
            px_out = (
                round(float(close_px), 3 if is_etf else 2)
                if close_px is not None and math.isfinite(float(close_px)) and float(close_px) > 0.0
                else None
            )

            reason = _build_reason(
                action=action,
                is_etf=is_etf,
                pw=pw,
                cw=cw,
                rk=rk,
                sc_e=last_sc_e,
                df_e=last_df_e,
                p_sc_exp=prev_sc_exp,
                p_def_exp=prev_def_exp,
            )

            pending_trades.append(
                {
                    "signal_date": last_sig_dt,
                    "code": code,
                    "name": names_map.get(code, code),
                    "action": action,
                    "price": px_out,
                    "weight_pct": round(cw * 100.0, 2),
                    "weight_change_pct": round(delta * 100.0, 2),
                    "regime": last_reg_code,
                    "reason": reason,
                }
            )

        pending_trades.sort(
            key=lambda x: (
                0 if x["action"] == "SELL" else 1,
                -abs(float(x["weight_change_pct"])),
                str(x["code"]),
            )
        )

    return {
        "strategy": strategy_key,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total": len(trades),
        "backtest_end_date": backtest_end_date,
        "latest_trade_date": latest_trade_date,
        "pending_signal_date": pending_signal_date,
        "pending_trades": pending_trades,
        "trades": trades,
    }


def _resolve_trades_payload_for_write(
    out_dir: Path,
    fresh_payload: dict[str, Any],
    *,
    skip_backtest: bool,
) -> dict[str, Any] | None:
    """Write full ledger normally; on `--skip-backtest`, preserve existing `trades.json` and update newer trades or metadata."""
    trades_path = out_dir / "trades.json"
    if not skip_backtest or not trades_path.is_file():
        return fresh_payload
    try:
        existing = json.loads(trades_path.read_text(encoding="utf-8"))
        old_trades = existing.get("trades") if isinstance(existing, dict) and isinstance(existing.get("trades"), list) else None
    except (OSError, json.JSONDecodeError):
        return fresh_payload
    if old_trades is None:
        return fresh_payload
    max_old_dt = max((str(it.get("date") or "") for it in old_trades if isinstance(it, dict)), default="")
    newer = [it for it in fresh_payload.get("trades", []) if str(it.get("date") or "") > max_old_dt]

    meta_keys = ("backtest_end_date", "pending_signal_date", "pending_trades")
    has_fresh_meta = any(k in fresh_payload for k in meta_keys)
    old_watermark = max(
        str(existing.get("backtest_end_date") or ""),
        str(existing.get("pending_signal_date") or ""),
        max_old_dt,
    )
    fresh_watermark_candidates = [
        str(fresh_payload[k])
        for k in ("backtest_end_date", "pending_signal_date")
        if k in fresh_payload and fresh_payload[k]
    ]
    is_historical_rerun = bool(old_watermark) and any(dt < old_watermark for dt in fresh_watermark_candidates)

    if has_fresh_meta and not is_historical_rerun:
        out_bt_end = fresh_payload["backtest_end_date"] if "backtest_end_date" in fresh_payload else existing.get("backtest_end_date")
        out_pending_dt = (
            fresh_payload["pending_signal_date"] if "pending_signal_date" in fresh_payload else existing.get("pending_signal_date")
        )
        out_pending_trades = (
            fresh_payload["pending_trades"] if "pending_trades" in fresh_payload else existing.get("pending_trades", [])
        )
        meta_changed = (
            ("backtest_end_date" in fresh_payload and ("backtest_end_date" not in existing or existing.get("backtest_end_date") != out_bt_end))
            or (
                "pending_signal_date" in fresh_payload
                and ("pending_signal_date" not in existing or existing.get("pending_signal_date") != out_pending_dt)
            )
            or (
                "pending_trades" in fresh_payload
                and ("pending_trades" not in existing or existing.get("pending_trades") != out_pending_trades)
            )
            or "latest_trade_date" not in existing
        )
    else:
        out_bt_end = existing.get("backtest_end_date")
        out_pending_dt = existing.get("pending_signal_date")
        out_pending_trades = existing.get("pending_trades")
        meta_changed = False

    if not newer and not meta_changed:
        return None

    if newer:
        merged = newer + old_trades
        merged.sort(
            key=lambda x: (
                -int(str(x.get("date") or "0").replace("-", "")[:8] or "0"),
                0 if str(x.get("action") or "").upper() == "SELL" else 1,
                -abs(float(x.get("weight_change_pct") or 0.0)),
                str(x.get("code") or ""),
            )
        )
    else:
        merged = old_trades

    latest_trade_date = (
        max((str(it.get("date") or "") for it in merged if isinstance(it, dict) and it.get("date")), default="")
        or None
    )
    out_payload: dict[str, Any] = {
        "strategy": fresh_payload["strategy"],
        "generated_at": fresh_payload["generated_at"],
        "total": len(merged),
    }
    if has_fresh_meta or any(k in existing for k in (*meta_keys, "latest_trade_date")):
        out_payload["backtest_end_date"] = out_bt_end
        out_payload["latest_trade_date"] = latest_trade_date
        out_payload["pending_signal_date"] = out_pending_dt
        out_payload["pending_trades"] = out_pending_trades if out_pending_trades is not None else []
    out_payload["trades"] = merged
    return out_payload


# ---------------------------------------------------------------------------
# Per-Strategy Export Builders
# ---------------------------------------------------------------------------


def _write_strategy_outputs(
    strategy_key: str,
    spec: dict[str, Any],
    cal_export_dates: list[str],
    picks_by_date: dict[str, list[dict[str, Any]]],
    sc_exp_by_date: dict[str, float],
    def_exp_by_date: dict[str, float],
    names_map: dict[str, str],
    out_dir: Path,
    *,
    model_meta: dict[str, Any] | None = None,
    backtest_payload: dict[str, Any] | None = None,
    trades_payload: dict[str, Any] | None = None,
    pool_count_by_date: dict[str, int] | None = None,
    eligible_count_by_date: dict[str, int] | None = None,
    is_macro_etf: bool = False,
    day_extra_regime_by_date: dict[str, dict[str, Any]] | None = None,
    signal_mode: str = "target_weight",
    defensive_etfs_by_date: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    is_pure_signal = signal_mode == "pure_ranked_signal"
    for dt_str in cal_export_dates:
        rows_raw = [dict(r) for r in picks_by_date.get(dt_str, [])]
        sc_e = min(1.0, round(float(sc_exp_by_date.get(dt_str, 0.0)), 6))
        df_e = min(1.0, round(float(def_exp_by_date.get(dt_str, 0.0)), 6))
        reg_code, reg_label = classify_regime_code(sc_e, df_e, is_macro_etf=is_macro_etf)

        if is_pure_signal:
            # Pure ranked signal: buy_eligible stocks by rank asc -> rejected stocks (by rank if >0, else -score, code) -> defensive ETFs
            def _pure_row_sort_key(r: dict[str, Any]) -> tuple[int, int, int, int, float, str]:
                raw_sc = r.get("score")
                has_sc = (
                    raw_sc is not None
                    and not isinstance(raw_sc, bool)
                    and isinstance(raw_sc, (int, float))
                    and math.isfinite(float(raw_sc))
                )
                rk = int(r["rank"]) if int(r.get("rank") or 0) > 0 else 10**9
                return (
                    0 if r["asset_type"] == "stock" else 1,
                    0 if r.get("buy_eligible", True) else 1,
                    rk,
                    0 if has_sc else 1,
                    -float(raw_sc) if has_sc else 0.0,
                    to_qlib_code(r["code"]),
                )

            rows_sorted = sorted(rows_raw, key=_pure_row_sort_key)
        else:
            # Legacy target-weight mode (e.g. T2 CoreMacro5): active holdings first, then watchlist
            rows_sorted = sorted(
                rows_raw,
                key=lambda r: (0 if float(r["target_weight"]) > 0 else 1, 0 if r["asset_type"] == "stock" else 1, int(r["rank"])),
            )
            pos_idx = [idx for idx, r in enumerate(rows_sorted) if float(r["target_weight"]) > 1e-6]
            if pos_idx:
                tot_w = round(sum(round(float(rows_sorted[i]["target_weight"]), 6) for i in pos_idx), 6)
                if tot_w > 1.0:
                    excess = round(tot_w - 1.0, 6)
                    last_i = pos_idx[-1]
                    rows_sorted[last_i]["target_weight"] = round(max(0.0, float(rows_sorted[last_i]["target_weight"]) - excess), 6)
                sc_e = min(1.0, round(sum(float(rows_sorted[i]["target_weight"]) for i in pos_idx if rows_sorted[i]["asset_type"] == "stock"), 6))
                df_e = min(1.0, round(sum(float(rows_sorted[i]["target_weight"]) for i in pos_idx if rows_sorted[i]["asset_type"] == "etf"), 6))

        import threading

        csv_path = out_dir / f"picks_{dt_str}.csv"
        tmp_csv = out_dir / f".picks_{dt_str}.{os.getpid()}.{threading.get_ident()}.csv.tmp"
        try:
            with tmp_csv.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(PICKS_CSV_COLUMNS))
                writer.writeheader()
                for r in rows_sorted:
                    qc = to_qlib_code(r["code"])
                    raw_score = r.get("score")
                    score_str = (
                        f"{float(raw_score):.6f}"
                        if (raw_score is not None and isinstance(raw_score, (int, float)) and math.isfinite(float(raw_score)))
                        else ""
                    )
                    board_lbl = str(r.get("board") or infer_cn_board_label(qc, r["asset_type"]))
                    b_elig = 1 if bool(r.get("buy_eligible", True)) else 0
                    h_safe = 1 if bool(r.get("hold_safe", True)) else 0
                    ind_id = int(r.get("industry_id", -1))
                    def_w_rel = float(r.get("def_etf_weight", 0.0))

                    def _fmt_opt_num(val: Any, digits: int) -> str:
                        if val is None or not isinstance(val, (int, float)):
                            return ""
                        fv = float(val)
                        return f"{fv:.{digits}f}" if math.isfinite(fv) else ""

                    raw_fin_broad = r.get("is_financial_broad")
                    fin_broad_str = "" if raw_fin_broad is None else ("1" if bool(raw_fin_broad) else "0")

                    writer.writerow(
                        {
                            "code": qc,
                            "name": names_map.get(qc, qc),
                            "asset_type": r["asset_type"],
                            "sleeve": r["sleeve"],
                            "target_weight": f"{float(r['target_weight']):.6f}",
                            "score": score_str,
                            "rank": int(r["rank"]),
                            "close": r["close"],
                            "lot_size": lot_size_for_code(qc),
                            "regime": reg_code,
                            "stock_exposure": f"{sc_e:.4f}",
                            "def_exposure": f"{df_e:.4f}",
                            "board": board_lbl,
                            "buy_eligible": b_elig,
                            "hold_safe": h_safe,
                            "industry_id": ind_id,
                            "def_etf_weight": f"{def_w_rel:.6f}",
                            "circ_mv_yi": _fmt_opt_num(r.get("circ_mv_yi"), 2),
                            "ret_1d": _fmt_opt_num(r.get("ret_1d"), 2),
                            "ret_5d": _fmt_opt_num(r.get("ret_5d"), 2),
                            "amt_med20_wan": _fmt_opt_num(r.get("amt_med20_wan"), 1),
                            "turn_20d": _fmt_opt_num(r.get("turn_20d"), 2),
                            "mine_rank_pct": _fmt_opt_num(r.get("mine_rank_pct"), 4),
                            "is_financial_broad": fin_broad_str,
                        }
                    )
            os.replace(tmp_csv, csv_path)
        except BaseException:
            tmp_csv.unlink(missing_ok=True)
            raise

        if is_pure_signal:
            active_holdings: list[dict[str, Any]] = []
        else:
            active_holdings = [
                {
                    "code": to_qlib_code(r["code"]),
                    "qmt_code": to_qmt_code(r["code"]),
                    "name": names_map.get(to_qlib_code(r["code"]), to_qlib_code(r["code"])),
                    "asset_type": r["asset_type"],
                    "sleeve": r["sleeve"],
                    "target_weight": round(float(r["target_weight"]), 6),
                    "weight_pct": round(float(r["target_weight"]) * 100.0, 2),
                    "score": round(float(r["score"]), 6) if r.get("score") is not None else None,
                    "rank": int(r["rank"]),
                    "close": r["close"],
                    "lot_size": lot_size_for_code(r["code"]),
                }
                for r in rows_sorted
                if float(r["target_weight"]) > 1e-6
            ]
        p_cnt = int(pool_count_by_date[dt_str]) if (pool_count_by_date and dt_str in pool_count_by_date) else len(rows_sorted)
        e_cnt = int(eligible_count_by_date[dt_str]) if (eligible_count_by_date and dt_str in eligible_count_by_date) else len(rows_sorted)
        if p_cnt < e_cnt:
            p_cnt = e_cnt
        regime_day_obj: dict[str, Any] = {
            "code": reg_code,
            "regime": reg_code,
            "label": reg_label,
            "regime_label": reg_label,
            "target_exposure": sc_e if not is_macro_etf else df_e,
            "stock_exposure": sc_e,
            "def_exposure": df_e,
            "def_target_exposure": df_e,
            "csi300_rot_exposure": 0.0,
            "defensive_mode": spec["defensive_mode"],
        }
        if day_extra_regime_by_date and dt_str in day_extra_regime_by_date:
            regime_day_obj.update(day_extra_regime_by_date[dt_str])
        meta_day: dict[str, Any] = {
            "strategy_key": strategy_key,
            "date": dt_str,
            "signal_schema_version": 2 if is_pure_signal else 1,
            "signal_mode": signal_mode,
            "pool_count": p_cnt,
            "eligible_count": e_cnt,
            "regime": regime_day_obj,
            "n_target_holdings": len(active_holdings),
            "sum_target_weight": round(sum(x["target_weight"] for x in active_holdings), 6),
            "target_holdings": active_holdings,
        }
        if defensive_etfs_by_date is not None and dt_str in defensive_etfs_by_date:
            meta_day["defensive_etfs"] = defensive_etfs_by_date[dt_str]
        hub_io.save_json_atomic(out_dir / f"picks_{dt_str}.meta.json", meta_day)

    if trades_payload is not None:
        hub_io.save_json_atomic(out_dir / "trades.json", trades_payload)
    trade_count_val = 0
    if trades_payload is not None:
        trade_count_val = int(trades_payload.get("total", len(trades_payload.get("trades") or [])))
    elif (out_dir / "trades.json").is_file():
        try:
            _ex_t = json.loads((out_dir / "trades.json").read_text(encoding="utf-8"))
            if isinstance(_ex_t, dict):
                trade_count_val = int(_ex_t.get("total", len(_ex_t.get("trades") or [])))
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            trade_count_val = 0

    avail_files = sorted(
        [p.name[6:-4] for p in out_dir.glob("picks_????-??-??.csv")],
        reverse=True,
    )
    latest_dt = avail_files[0]
    latest_meta_day = json.loads((out_dir / f"picks_{latest_dt}.meta.json").read_text(encoding="utf-8"))
    latest_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "strategy_key": strategy_key,
        "spec": spec,
        "signal_schema_version": int(latest_meta_day.get("signal_schema_version", 1)),
        "signal_mode": str(latest_meta_day.get("signal_mode") or "target_weight"),
        "latest_date": latest_dt,
        "available_dates": avail_files,
        "pool_count": int(latest_meta_day.get("pool_count", latest_meta_day["n_target_holdings"])),
        "eligible_count": int(latest_meta_day.get("eligible_count", latest_meta_day["n_target_holdings"])),
        "regime": latest_meta_day["regime"],
        "n_target_holdings": latest_meta_day["n_target_holdings"],
        "sum_target_weight": latest_meta_day["sum_target_weight"],
        "target_holdings": latest_meta_day["target_holdings"],
        "defensive_etfs": latest_meta_day.get("defensive_etfs") or [],
        "trade_count": trade_count_val,
        "model_meta": model_meta or {},
        "picks_csv_path": str(out_dir / f"picks_{latest_dt}.csv"),
        "trades_path": str(out_dir / "trades.json"),
        "backtest_summary_path": str(out_dir / "backtest_summary.json"),
    }
    if isinstance(model_meta, dict) and "micro_5m_fallback" in model_meta:
        latest_payload["micro_5m_fallback"] = bool(model_meta["micro_5m_fallback"])
        latest_payload["micro_5m_latest_coverage"] = model_meta.get("micro_5m_latest_coverage")
        latest_payload["micro_5m_max_date"] = model_meta.get("micro_5m_max_date")
    if isinstance(model_meta, dict) and model_meta.get("degraded"):
        latest_payload["degraded"] = True
        latest_payload["degraded_reasons"] = list(model_meta.get("degraded_reasons") or [])
    hub_io.save_json_atomic(out_dir / "latest.json", latest_payload)
    if backtest_payload is not None:
        hub_io.save_json_atomic(out_dir / "backtest_summary.json", backtest_payload)
    return latest_payload
