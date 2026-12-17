"""通用信号健康统计核心（横截面 ML / 事件日内腿 / 纯规则净值三模板）。

设计原则：
1. 严格因果：历史每一天的红黄绿灯仅基于截至当日的扩展历史分位与绝对底线判定，不偷看未来；
2. 高速向量化：横截面 Spearman Rank IC 用分组秩相关向量化计算，百万行可在亚秒级完成；
3. JSON 安全：所有浮点输出均剔除 NaN / Inf，历史曲线对远期自动降采样以保持文件轻盈。
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

MIN_HISTORY_FOR_PERCENTILE = 120
MAX_TRANSITIONS = 30
RECENT_FULL_RES_DAYS = 250
EARLY_DOWNSAMPLE_STEP = 5
BRANCH_RECENT_DAYS = 120
BRANCH_RECENT_STEP = 2
BRANCH_EARLY_STEP = 10


def _clean_float(val: Any, digits: int = 4) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return round(f, digits)


def _fmt_signed(val: float | None, *, pct: bool = False, digits: int = 3) -> str:
    if val is None:
        return "—"
    if pct:
        return f"{val * 100:+.1f}%"
    return f"{val:+.{digits}f}"


def _downsample_records(
    records: list[dict[str, Any]],
    *,
    recent_days: int = RECENT_FULL_RES_DAYS,
    recent_step: int = 1,
    early_step: int = EARLY_DOWNSAMPLE_STEP,
) -> list[dict[str, Any]]:
    """保留最近 `recent_days` 精简高精度；更早期按 `early_step` 降采样（始终保留变灯拐点与首尾点）。"""
    n = len(records)
    if n == 0:
        return records
    split = max(0, n - recent_days)
    early = records[:split]
    recent = records[split:]
    kept: list[dict[str, Any]] = []
    prev_status: str | None = None
    for idx, rec in enumerate(early):
        st = rec.get("status")
        if idx == 0 or idx % early_step == 0 or (prev_status is not None and st != prev_status):
            kept.append(rec)
        prev_status = st
    for idx, rec in enumerate(recent):
        st = rec.get("status")
        is_last = idx == len(recent) - 1
        if recent_step <= 1 or is_last or idx % recent_step == 0 or (prev_status is not None and st != prev_status):
            kept.append(rec)
        prev_status = st
    return kept


def _causal_expanding_quantile(series: pd.Series, q: float, min_periods: int = MIN_HISTORY_FOR_PERCENTILE) -> pd.Series:
    return series.expanding(min_periods=min_periods).quantile(q)


def _causal_percentile_rank(series: pd.Series, min_periods: int = 30) -> float | None:
    valid = series.dropna()
    if len(valid) < min_periods:
        return None
    last = float(valid.iloc[-1])
    arr = valid.to_numpy(dtype=float)
    pct = float(np.mean(arr <= last) * 100.0)
    return _clean_float(pct, digits=1)


def _extract_transitions(
    dates: list[str],
    statuses: list[str],
    reasons: list[str],
    max_items: int = MAX_TRANSITIONS,
) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    prev: str | None = None
    for dt, st, reason in zip(dates, statuses, reasons):
        if st == "unknown":
            continue
        if prev is not None and st != prev:
            events.append({"date": dt, "from": prev, "to": st, "reason": reason})
        prev = st
    if len(events) > max_items:
        events = events[-max_items:]
    events.reverse()
    return events


def compute_daily_rank_ic_and_topk(
    df: pd.DataFrame,
    *,
    score_col: str,
    ret_col: str,
    top_k: int = 20,
    min_cross_section: int = 20,
    invert_score: bool = False,
) -> pd.DataFrame:
    """向量化计算每日全截面 Spearman Rank IC 与 Top-K 等权相对全截面等权的日超额。"""
    sub = df[["date", score_col, ret_col]].dropna().copy()
    if sub.empty:
        return pd.DataFrame(columns=["date", "ic", "topk_excess", "n_stocks"])
    sub = sub[np.isfinite(sub[score_col].astype(float)) & np.isfinite(sub[ret_col].astype(float))]
    if sub.empty:
        return pd.DataFrame(columns=["date", "ic", "topk_excess", "n_stocks"])

    if invert_score:
        sub[score_col] = -sub[score_col].astype(float)

    counts = sub.groupby("date")[score_col].transform("size")
    sub = sub[counts >= min_cross_section]
    if sub.empty:
        return pd.DataFrame(columns=["date", "ic", "topk_excess", "n_stocks"])

    # 向量化 Spearman Rank IC：对每个截面先取平均秩，再算 Pearson 相关
    sub["_rx"] = sub.groupby("date")[score_col].rank(method="average")
    sub["_ry"] = sub.groupby("date")[ret_col].rank(method="average")
    sub["_dx"] = sub["_rx"] - sub.groupby("date")["_rx"].transform("mean")
    sub["_dy"] = sub["_ry"] - sub.groupby("date")["_ry"].transform("mean")
    sub["_xy"] = sub["_dx"] * sub["_dy"]
    sub["_xx"] = sub["_dx"] * sub["_dx"]
    sub["_yy"] = sub["_dy"] * sub["_dy"]

    agg = sub.groupby("date", sort=True).agg(
        s_xy=("_xy", "sum"),
        s_xx=("_xx", "sum"),
        s_yy=("_yy", "sum"),
        ew_ret=(ret_col, "mean"),
        n_stocks=(score_col, "size"),
    )
    denom = np.sqrt(agg["s_xx"] * agg["s_yy"])
    ic = np.where(denom > 1e-12, agg["s_xy"] / denom, np.nan)

    # Top-K 日超额（按 score 降序取前 top_k）
    sub["_desc_rank"] = sub.groupby("date")[score_col].rank(ascending=False, method="first")
    topk_ret = sub[sub["_desc_rank"] <= top_k].groupby("date")[ret_col].mean()

    out = pd.DataFrame(
        {
            "date": agg.index,
            "ic": ic,
            "topk_excess": topk_ret.reindex(agg.index) - agg["ew_ret"],
            "n_stocks": agg["n_stocks"].astype(int).to_numpy(),
        }
    ).reset_index(drop=True)
    out["date"] = pd.to_datetime(out["date"]).dt.normalize()
    return out


def _classify_ic_series(
    ic_20: pd.Series,
    ic_60: pd.Series,
    *,
    yellow_ic_20: float = 0.0,
    red_ic_60: float = 0.0,
    yellow_pct: float = 0.20,
    red_pct: float = 0.10,
) -> tuple[list[str], list[str], pd.Series, pd.Series]:
    p10 = _causal_expanding_quantile(ic_60, red_pct)
    p20 = _causal_expanding_quantile(ic_60, yellow_pct)

    statuses: list[str] = []
    reasons: list[str] = []
    for v20, v60, q10, q20 in zip(ic_20, ic_60, p10, p20):
        if pd.isna(v60):
            statuses.append("unknown")
            reasons.append("评估样本不足 60 个交易日")
            continue
        f20 = float(v20) if not pd.isna(v20) else float(v60)
        f60 = float(v60)
        if f60 <= red_ic_60:
            statuses.append("red")
            reasons.append(f"60日滚动IC跌破{red_ic_60:.2f} ({f60:+.3f})")
        elif not pd.isna(q10) and f60 < float(q10) and f20 <= yellow_ic_20:
            statuses.append("red")
            reasons.append(f"60日IC跌入历史后{int(red_pct * 100)}%分位且20日IC转负 ({f60:+.3f} / {f20:+.3f})")
        elif f20 < yellow_ic_20:
            statuses.append("yellow")
            reasons.append(f"20日滚动IC跌破{yellow_ic_20:.2f} ({f20:+.3f})")
        elif not pd.isna(q20) and f60 < float(q20):
            statuses.append("yellow")
            reasons.append(f"60日滚动IC跌入历史后{int(yellow_pct * 100)}%分位 ({f60:+.3f} < {float(q20):+.3f})")
        else:
            statuses.append("green")
            reasons.append(f"60日滚动IC健康 ({f60:+.3f}，20日 {f20:+.3f})")
    return statuses, reasons, p10, p20


def evaluate_cross_section_signal(
    df: pd.DataFrame,
    *,
    score_col: str,
    ret_col: str,
    horizon_days: int = 1,
    top_k: int = 20,
    min_cross_section: int = 20,
    sub_branches: list[tuple[str, str, str]] | None = None,
    latest_signal_date: str | None = None,
) -> dict[str, Any]:
    """模板 A：横截面打分 ML 策略体检。

    Args:
        sub_branches: 可选子模型列表 `[(branch_id, display_name, col_name), ...]`。
    """
    daily = compute_daily_rank_ic_and_topk(
        df,
        score_col=score_col,
        ret_col=ret_col,
        top_k=top_k,
        min_cross_section=min_cross_section,
    )
    if daily.empty:
        return {
            "status": "unknown",
            "status_reason": "暂无可评估的历史信号与收益对齐数据",
            "latest_eval_date": None,
            "latest_signal_date": latest_signal_date,
            "headline": {
                "primary_label": "60日滚动IC",
                "primary_value": None,
                "primary_display": "—",
                "secondary_label": "20日滚动IC",
                "secondary_value": None,
                "secondary_display": "—",
                "tertiary_label": f"60日Top{top_k}超额",
                "tertiary_value": None,
                "tertiary_display": "—",
                "hist_percentile": None,
                "horizon_days": horizon_days,
                "top_k": top_k,
            },
            "thresholds": {},
            "history": [],
            "sub_branches": [],
            "transitions": [],
        }

    daily["ic_20"] = daily["ic"].rolling(20, min_periods=10).mean()
    daily["ic_60"] = daily["ic"].rolling(60, min_periods=25).mean()
    daily["ic_120"] = daily["ic"].rolling(120, min_periods=60).mean()
    # 多日持仓标签若逐日累加会重复计算 horizon 倍，按 1/horizon 归一成等效 60 日累计超额
    scale = 1.0 / max(int(horizon_days), 1)
    daily["topk_excess_60"] = daily["topk_excess"].rolling(60, min_periods=20).sum() * scale

    statuses, reasons, p10, p20 = _classify_ic_series(daily["ic_20"], daily["ic_60"])
    dates_str = daily["date"].dt.strftime("%Y-%m-%d").tolist()

    history_full: list[dict[str, Any]] = []
    for idx, dt in enumerate(dates_str):
        if statuses[idx] == "unknown":
            continue
        history_full.append(
            {
                "date": dt,
                "metric_20": _clean_float(daily["ic_20"].iloc[idx], 4),
                "metric_60": _clean_float(daily["ic_60"].iloc[idx], 4),
                "metric_120": _clean_float(daily["ic_120"].iloc[idx], 4),
                "topk_excess_60": _clean_float(daily["topk_excess_60"].iloc[idx], 4),
                "status": statuses[idx],
            }
        )

    transitions = _extract_transitions(dates_str, statuses, reasons)
    last_idx = len(daily) - 1
    last_status = statuses[last_idx]
    last_reason = reasons[last_idx]
    last_ic60 = _clean_float(daily["ic_60"].iloc[last_idx], 4)
    last_ic20 = _clean_float(daily["ic_20"].iloc[last_idx], 4)
    last_topk60 = _clean_float(daily["topk_excess_60"].iloc[last_idx], 4)
    hist_pct = _causal_percentile_rank(daily["ic_60"])
    if last_status == "green" and hist_pct is not None and last_ic60 is not None:
        last_reason = f"60日滚动IC {last_ic60:+.3f}，处于历史第 {hist_pct:.0f} 分位"

    valid_60 = daily["ic_60"].dropna()
    thresholds = {
        "yellow_line": 0.0,
        "red_line": 0.0,
        "hist_p10": _clean_float(p10.iloc[last_idx], 4),
        "hist_p20": _clean_float(p20.iloc[last_idx], 4),
        "hist_median": _clean_float(valid_60.median(), 4) if len(valid_60) else None,
        "unit": "ic",
    }

    # 子模型分支拆解
    branch_results: list[dict[str, Any]] = []
    for b_id, b_name, b_col in sub_branches or []:
        if b_col not in df.columns:
            continue
        b_daily = compute_daily_rank_ic_and_topk(
            df,
            score_col=b_col,
            ret_col=ret_col,
            top_k=top_k,
            min_cross_section=min_cross_section,
        )
        if b_daily.empty:
            continue
        b_daily["ic_20"] = b_daily["ic"].rolling(20, min_periods=10).mean()
        b_daily["ic_60"] = b_daily["ic"].rolling(60, min_periods=25).mean()
        b_daily["ic_120"] = b_daily["ic"].rolling(120, min_periods=60).mean()
        b_statuses, _, _, _ = _classify_ic_series(b_daily["ic_20"], b_daily["ic_60"])
        b_dates = b_daily["date"].dt.strftime("%Y-%m-%d").tolist()
        b_series = [
            {
                "date": dt,
                "metric_60": _clean_float(b_daily["ic_60"].iloc[i], 4),
                "status": b_statuses[i],
            }
            for i, dt in enumerate(b_dates)
            if b_statuses[i] != "unknown"
        ]
        bi = len(b_daily) - 1
        branch_results.append(
            {
                "id": b_id,
                "name": b_name,
                "status": b_statuses[bi],
                "metric_20": _clean_float(b_daily["ic_20"].iloc[bi], 4),
                "metric_60": _clean_float(b_daily["ic_60"].iloc[bi], 4),
                "metric_120": _clean_float(b_daily["ic_120"].iloc[bi], 4),
                "hist_percentile": _causal_percentile_rank(b_daily["ic_60"]),
                "series": _downsample_records(
                    b_series,
                    recent_days=BRANCH_RECENT_DAYS,
                    recent_step=BRANCH_RECENT_STEP,
                    early_step=BRANCH_EARLY_STEP,
                ),
            }
        )

    return {
        "status": last_status,
        "status_reason": last_reason,
        "latest_eval_date": dates_str[last_idx],
        "latest_signal_date": latest_signal_date or dates_str[last_idx],
        "headline": {
            "primary_label": "60日滚动IC",
            "primary_value": last_ic60,
            "primary_display": _fmt_signed(last_ic60, digits=3),
            "secondary_label": "20日滚动IC",
            "secondary_value": last_ic20,
            "secondary_display": _fmt_signed(last_ic20, digits=3),
            "tertiary_label": f"60日Top{top_k}超额",
            "tertiary_value": last_topk60,
            "tertiary_display": _fmt_signed(last_topk60, pct=True),
            "hist_percentile": hist_pct,
            "horizon_days": horizon_days,
            "top_k": top_k,
        },
        "thresholds": thresholds,
        "history": _downsample_records(history_full),
        "sub_branches": branch_results,
        "transitions": transitions,
    }


def evaluate_event_intraday_signal(
    df: pd.DataFrame,
    *,
    date_col: str = "date",
    ret_col: str = "ret_exec",
    leg_col: str | None = "leg_tag",
    slip_buffer: float = 0.0015,
    latest_signal_date: str | None = None,
) -> dict[str, Any]:
    """模板 B：事件触发 / 日内短腿体检（按笔滚动单笔净收益与胜率）。"""
    cols = [date_col, ret_col] + ([leg_col] if leg_col and leg_col in df.columns else [])
    sub = df[cols].dropna(subset=[date_col, ret_col]).copy()
    if not sub.empty:
        sub = sub[np.isfinite(sub[ret_col].astype(float))]
    if sub.empty:
        return {
            "status": "unknown",
            "status_reason": "暂无可评估的事件触发记录",
            "latest_eval_date": None,
            "latest_signal_date": latest_signal_date,
            "headline": {
                "primary_label": "60笔单笔均收益",
                "primary_value": None,
                "primary_display": "—",
                "secondary_label": "20笔单笔均收益",
                "secondary_value": None,
                "secondary_display": "—",
                "tertiary_label": "60笔胜率",
                "tertiary_value": None,
                "tertiary_display": "—",
                "hist_percentile": None,
            },
            "thresholds": {},
            "history": [],
            "sub_branches": [],
            "transitions": [],
        }

    sub["_dt"] = pd.to_datetime(sub[date_col]).dt.normalize()
    sub = sub.sort_values("_dt", kind="mergesort").reset_index(drop=True)
    ret = sub[ret_col].astype(float)
    r20 = ret.rolling(20, min_periods=10).mean()
    r60 = ret.rolling(60, min_periods=20).mean()
    r120 = ret.rolling(120, min_periods=40).mean()
    win60 = (ret > 0).astype(float).rolling(60, min_periods=20).mean()

    p10 = _causal_expanding_quantile(r60, 0.10, min_periods=80)
    p20 = _causal_expanding_quantile(r60, 0.20, min_periods=80)

    statuses: list[str] = []
    reasons: list[str] = []
    for v20, v60, q10, q20 in zip(r20, r60, p10, p20):
        if pd.isna(v60):
            statuses.append("unknown")
            reasons.append("触发笔数不足 20 笔")
            continue
        f20 = float(v20) if not pd.isna(v20) else float(v60)
        f60 = float(v60)
        if f60 <= 0.0:
            statuses.append("red")
            reasons.append(f"近60笔单笔均收益转负 ({f60 * 100:+.2f}%)")
        elif f60 < slip_buffer and (not pd.isna(q10) and f60 < float(q10)):
            statuses.append("red")
            reasons.append(f"近60笔单笔收益 ({f60 * 100:+.2f}%) 低于滑点保护线且落入历史后10%")
        elif f60 < slip_buffer:
            statuses.append("yellow")
            reasons.append(f"近60笔单笔边际偏薄 ({f60 * 100:+.2f}% < {slip_buffer * 100:.2f}%)")
        elif f20 < 0.0:
            statuses.append("yellow")
            reasons.append(f"近20笔单笔均收益转负 ({f20 * 100:+.2f}%)")
        elif not pd.isna(q20) and f60 < float(q20):
            statuses.append("yellow")
            reasons.append(f"近60笔单笔收益落入历史后20%分位 ({f60 * 100:+.2f}%)")
        else:
            statuses.append("green")
            reasons.append(f"近60笔单笔均收益健康 ({f60 * 100:+.2f}%)")

    # 同一天多笔事件合并取当日最后一笔滚动状态，保持日期单调唯一
    sub["_dt_str"] = sub["_dt"].dt.strftime("%Y-%m-%d")
    sub["_r20"] = r20
    sub["_r60"] = r60
    sub["_r120"] = r120
    sub["_win60"] = win60
    sub["_status"] = statuses
    sub["_reason"] = reasons
    day_view = sub.groupby("_dt_str", sort=True).tail(1).reset_index(drop=True)

    d_dates = day_view["_dt_str"].tolist()
    d_statuses = day_view["_status"].tolist()
    d_reasons = day_view["_reason"].tolist()
    history_full = [
        {
            "date": d_dates[i],
            "metric_20": _clean_float(day_view["_r20"].iloc[i], 5),
            "metric_60": _clean_float(day_view["_r60"].iloc[i], 5),
            "metric_120": _clean_float(day_view["_r120"].iloc[i], 5),
            "win_rate_60": _clean_float(day_view["_win60"].iloc[i], 4),
            "status": d_statuses[i],
        }
        for i in range(len(day_view))
        if d_statuses[i] != "unknown"
    ]
    transitions = _extract_transitions(d_dates, d_statuses, d_reasons)

    li = len(day_view) - 1
    last_r60 = _clean_float(day_view["_r60"].iloc[li], 5)
    last_r20 = _clean_float(day_view["_r20"].iloc[li], 5)
    last_win = _clean_float(day_view["_win60"].iloc[li], 4)
    hist_pct = _causal_percentile_rank(r60)

    # 按 leg_tag 拆分子分支
    branch_results: list[dict[str, Any]] = []
    if leg_col and leg_col in sub.columns:
        for leg_name, grp in sub.groupby(leg_col, sort=True):
            if len(grp) < 15:
                continue
            gr = grp[ret_col].astype(float).reset_index(drop=True)
            g20 = gr.rolling(20, min_periods=8).mean()
            g60 = gr.rolling(60, min_periods=15).mean()
            g120 = gr.rolling(120, min_periods=30).mean()
            v60 = _clean_float(g60.iloc[-1], 5)
            v20 = _clean_float(g20.iloc[-1], 5)
            if v60 is None:
                bst = "unknown"
            elif v60 <= 0.0:
                bst = "red"
            elif v60 < slip_buffer or (v20 is not None and v20 < 0.0):
                bst = "yellow"
            else:
                bst = "green"
            g_dates = grp["_dt"].dt.strftime("%Y-%m-%d").tolist()
            b_ser = [
                {"date": g_dates[k], "metric_60": _clean_float(g60.iloc[k], 5), "status": bst}
                for k in range(len(grp))
                if not pd.isna(g60.iloc[k])
            ]
            branch_results.append(
                {
                    "id": str(leg_name),
                    "name": f"{leg_name} ({len(grp)}笔)",
                    "status": bst,
                    "metric_20": v20,
                    "metric_60": v60,
                    "metric_120": _clean_float(g120.iloc[-1], 5),
                    "hist_percentile": _causal_percentile_rank(g60, min_periods=15),
                    "series": _downsample_records(
                        b_ser,
                        recent_days=BRANCH_RECENT_DAYS,
                        recent_step=BRANCH_RECENT_STEP,
                        early_step=BRANCH_EARLY_STEP,
                    ),
                }
            )

    valid_r60 = r60.dropna()
    return {
        "status": d_statuses[li],
        "status_reason": d_reasons[li],
        "latest_eval_date": d_dates[li],
        "latest_signal_date": latest_signal_date or d_dates[li],
        "headline": {
            "primary_label": "60笔单笔均收益",
            "primary_value": last_r60,
            "primary_display": f"{last_r60 * 100:+.2f}%" if last_r60 is not None else "—",
            "secondary_label": "20笔单笔均收益",
            "secondary_value": last_r20,
            "secondary_display": f"{last_r20 * 100:+.2f}%" if last_r20 is not None else "—",
            "tertiary_label": "60笔胜率",
            "tertiary_value": last_win,
            "tertiary_display": f"{last_win * 100:.1f}%" if last_win is not None else "—",
            "hist_percentile": hist_pct,
            "total_trades": int(len(sub)),
        },
        "thresholds": {
            "yellow_line": slip_buffer,
            "red_line": 0.0,
            "hist_p10": _clean_float(p10.iloc[-1], 5),
            "hist_p20": _clean_float(p20.iloc[-1], 5),
            "hist_median": _clean_float(valid_r60.median(), 5) if len(valid_r60) else None,
            "unit": "pct",
        },
        "history": _downsample_records(history_full),
        "sub_branches": branch_results,
        "transitions": transitions,
    }


def evaluate_rule_nav_series(
    df: pd.DataFrame,
    *,
    date_col: str = "date",
    nav_col: str = "nav",
    bench_col: str | None = "bench_nav",
    latest_signal_date: str | None = None,
) -> dict[str, Any]:
    """模板 C：纯规则 / 组合净值策略体检（滚动 60 日超额 + 回撤历史分位）。"""
    cols = [date_col, nav_col] + ([bench_col] if bench_col and bench_col in df.columns else [])
    sub = df[cols].dropna(subset=[date_col, nav_col]).copy()
    if len(sub) < 25:
        return {
            "status": "unknown",
            "status_reason": "净值样本不足 25 个交易日",
            "latest_eval_date": None,
            "latest_signal_date": latest_signal_date,
            "headline": {
                "primary_label": "当前回撤",
                "primary_value": None,
                "primary_display": "—",
                "secondary_label": "60日滚动收益",
                "secondary_value": None,
                "secondary_display": "—",
                "tertiary_label": "60日滚动超额",
                "tertiary_value": None,
                "tertiary_display": "—",
                "hist_percentile": None,
            },
            "thresholds": {},
            "history": [],
            "sub_branches": [],
            "transitions": [],
        }

    sub["_dt"] = pd.to_datetime(sub[date_col]).dt.normalize()
    sub = sub.sort_values("_dt").drop_duplicates("_dt", keep="last").reset_index(drop=True)
    nav = sub[nav_col].astype(float)
    nav = nav.where(nav > 0)
    peak = nav.cummax()
    dd = nav / peak - 1.0  # <= 0
    ret20 = nav / nav.shift(20) - 1.0
    ret60 = nav / nav.shift(60) - 1.0
    ret120 = nav / nav.shift(120) - 1.0

    has_bench = bool(bench_col and bench_col in sub.columns and sub[bench_col].notna().sum() >= 65)
    if has_bench and bench_col:
        bnav = sub[bench_col].astype(float).where(sub[bench_col].astype(float) > 0)
        ex60 = ret60 - (bnav / bnav.shift(60) - 1.0)
    else:
        ex60 = pd.Series(np.nan, index=sub.index)

    # 回撤越深（越负），分位越低；p05 / p15 对应历史最深 5% / 15% 回撤
    dd_p05 = _causal_expanding_quantile(dd, 0.05, min_periods=MIN_HISTORY_FOR_PERCENTILE)
    dd_p15 = _causal_expanding_quantile(dd, 0.15, min_periods=MIN_HISTORY_FOR_PERCENTILE)
    ex_p05 = _causal_expanding_quantile(ex60, 0.05, min_periods=MIN_HISTORY_FOR_PERCENTILE) if has_bench else pd.Series(np.nan, index=sub.index)

    statuses: list[str] = []
    reasons: list[str] = []
    for i in range(len(sub)):
        d_val = dd.iloc[i]
        r60 = ret60.iloc[i]
        e60 = ex60.iloc[i]
        q05 = dd_p05.iloc[i]
        q15 = dd_p15.iloc[i]
        eq05 = ex_p05.iloc[i]
        if pd.isna(d_val) or i < 20:
            statuses.append("unknown")
            reasons.append("净值观察期不足")
            continue
        fd = float(d_val)
        fr60 = float(r60) if not pd.isna(r60) else 0.0
        fe60 = float(e60) if not pd.isna(e60) else None
        if fd <= -0.15 or (not pd.isna(q05) and fd < float(q05) and fd <= -0.08):
            statuses.append("red")
            reasons.append(f"当前回撤 {fd * 100:.1f}% 触及历史极端深回撤区")
        elif fe60 is not None and not pd.isna(eq05) and fe60 < float(eq05) and fr60 < -0.08:
            statuses.append("red")
            reasons.append(f"60日超额 {fe60 * 100:+.1f}% 跌入历史后5%且绝对亏损 {fr60 * 100:+.1f}%")
        elif (not pd.isna(q15) and fd < float(q15) and fd <= -0.05) or fd <= -0.10:
            statuses.append("yellow")
            reasons.append(f"当前回撤 {fd * 100:.1f}% 进入历史偏深区间")
        elif fe60 is not None and fe60 <= -0.06 and fr60 < 0.0:
            statuses.append("yellow")
            reasons.append(f"近60日跑输基准 {fe60 * 100:+.1f}%，处于逆风期")
        else:
            statuses.append("green")
            if fe60 is not None:
                reasons.append(f"回撤 {fd * 100:.1f}% 处于正常波动区间，60日超额 {fe60 * 100:+.1f}%")
            else:
                reasons.append(f"回撤 {fd * 100:.1f}% 处于历史正常波动区间")

    dates_str = sub["_dt"].dt.strftime("%Y-%m-%d").tolist()
    history_full = [
        {
            "date": dates_str[i],
            "metric_20": _clean_float(ret20.iloc[i], 4),
            "metric_60": _clean_float(ex60.iloc[i] if has_bench else ret60.iloc[i], 4),
            "metric_120": _clean_float(ret120.iloc[i], 4),
            "drawdown": _clean_float(dd.iloc[i], 4),
            "status": statuses[i],
        }
        for i in range(len(sub))
        if statuses[i] != "unknown"
    ]
    transitions = _extract_transitions(dates_str, statuses, reasons)

    li = len(sub) - 1
    last_dd = _clean_float(dd.iloc[li], 4)
    last_r60 = _clean_float(ret60.iloc[li], 4)
    last_ex60 = _clean_float(ex60.iloc[li], 4) if has_bench else None
    # 回撤健康分位（越高越健康，100 = 创新高 0 回撤）
    dd_health_pct = _causal_percentile_rank(dd)

    # 与主曲线（metric_60 = ex60 或 ret60）保持同轴语义，不混放回撤分位到超额 Y 轴
    primary_series = ex60 if has_bench else ret60
    prim_p10 = _causal_expanding_quantile(primary_series, 0.10, min_periods=MIN_HISTORY_FOR_PERCENTILE)
    prim_p20 = _causal_expanding_quantile(primary_series, 0.20, min_periods=MIN_HISTORY_FOR_PERCENTILE)
    valid_prim = primary_series.dropna()

    return {
        "status": statuses[li],
        "status_reason": reasons[li],
        "latest_eval_date": dates_str[li],
        "latest_signal_date": latest_signal_date or dates_str[li],
        "headline": {
            "primary_label": "60日滚动超额" if has_bench else "60日滚动收益",
            "primary_value": last_ex60 if has_bench else last_r60,
            "primary_display": _fmt_signed(last_ex60 if has_bench else last_r60, pct=True),
            "secondary_label": "当前回撤",
            "secondary_value": last_dd,
            "secondary_display": f"{last_dd * 100:.1f}%" if last_dd is not None else "—",
            "tertiary_label": "60日绝对收益" if has_bench else "120日收益",
            "tertiary_value": last_r60 if has_bench else _clean_float(ret120.iloc[li], 4),
            "tertiary_display": _fmt_signed(
                last_r60 if has_bench else _clean_float(ret120.iloc[li], 4),
                pct=True,
            ),
            "hist_percentile": dd_health_pct,
        },
        "thresholds": {
            "yellow_line": -0.06 if has_bench else -0.08,
            "red_line": None,
            "hist_p10": _clean_float(prim_p10.iloc[li], 4),
            "hist_p20": _clean_float(prim_p20.iloc[li], 4),
            "hist_median": _clean_float(valid_prim.median(), 4) if len(valid_prim) else None,
            "dd_p05": _clean_float(dd_p05.iloc[li], 4),
            "dd_p15": _clean_float(dd_p15.iloc[li], 4),
            "unit": "pct",
        },
        "history": _downsample_records(history_full),
        "sub_branches": [],
        "transitions": transitions,
    }
