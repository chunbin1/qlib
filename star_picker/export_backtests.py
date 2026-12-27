"""[DEPRECATED — Legacy Reference] Official STAR Market rolling backtest exporter.

NOTE: STAR Market backtesting has been unified natively into `cb-quant`:
  - Batch summary & trade log export: `cbq-star-backtest` or `POST /api/qlib-star/backtests/run`
  - Unified CLI / backtest engine: `uv run cbq backtest run qlib_star` (see `cb_quant/strategies/qlib_star.py`)

This script is kept intact solely as a legacy Qlib parity reference.

Re-runs the 5 core STAR Market strategies on strict leakage-free 8-fold OOS predictions
(2023-01-01 ~ 2026-11-26, 621 STAR stocks incl. delisted, ±20% price limit, adjusted returns,
natural drift matching Qlib TopkDropoutStrategy, causal T-1 MA20/60 exposure state machine)
and exports:
  - `outputs/star_picks/backtest_summary.json` (NAV/excess/exposure curves, metrics, annual breakdown, slippage tests)
  - `outputs/star_picks/trades_<strategy_key>.json` (full chronological trade logs with Chinese stock names & reasons)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import qlib
from qlib.constant import REG_CN
from qlib.contrib.evaluate import risk_analysis
from qlib.data import D

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))
from cn_data_hub.v2.silver import build_pit_st_panel_from_namechanges  # noqa: E402
QLIB_DATA_DIR = Path("~/.qlib/qlib_data/cn_data_full").expanduser()
V2_DIR = Path("~/.qlib/models/rolling_star_v2").expanduser()
BASE_DIR = Path("~/.qlib/models/rolling_star_2023_2026").expanduser()
DEFAULT_OUT_DIR = REPO_ROOT / "outputs" / "star_picks"
SH000688_CSV = REPO_ROOT / "outputs" / "star_market" / "sh000688.csv"
NAMES_JSON = QLIB_DATA_DIR / "star_stock_names.json"

OOS_START = "2023-01-01"
OPEN_COST = 0.00011
CLOSE_COST = 0.00061
LIMIT_THRESHOLD = 0.195


def build_annual_windows(start_date: str, end_date: str) -> list[tuple[str, str, str]]:
    start_year = int(start_date[:4])
    end_year = int(end_date[:4])
    windows: list[tuple[str, str, str]] = []
    for yr in range(start_year, end_year + 1):
        s_dt = start_date if yr == start_year else f"{yr}-01-01"
        e_dt = end_date if yr == end_year else f"{yr}-12-31"
        windows.append((str(yr), s_dt, e_dt))
    return windows

STAR_STRATEGY_SPECS: list[dict[str, Any]] = [
    {
        "key": "star_dual5d_liq30_t20",
        "name": "科创大票 · 双5d排雷+60d动量 (Top20·周频)",
        "short_label": "双5d排雷+动量(主推)",
        "tagline": "冠军主推",
        "recommended": True,
        "description": "成交额前30%高流动科创大票，双5d异构模型(LGB+Transformer)剔除35%雷区，按60日夏普动量周频选Top20(跌出前50卖出)，叠加复权科创等权MA20/60仓位风控(95%/50%/0%)",
        "pool_label": "成交额前30%(~180只)",
        "mode": "buffer",
        "topk": 20,
        "buffer_rank": 50,
        "hold_thresh": 5,
        "rebalance_freq": 5,
        "liq_quantile": 0.70,
        "mine_drop_pct": 0.35,
        "signal_kind": "mom60",
        "mine_kind": "dual_5d",
        "use_regime": True,
    },
    {
        "key": "star_dual5d_liq50_t30",
        "name": "科创中大票 · 双5d排雷+60d动量 (Top30·周频)",
        "short_label": "中大票Top30(低回撤)",
        "tagline": "低回撤分散",
        "recommended": True,
        "description": "成交额前50%科创中大票，双5d异构排雷剔除35%，按60日夏普动量周频选Top30(跌出前80卖出)，叠加MA20/60仓位风控",
        "pool_label": "成交额前50%(~300只)",
        "mode": "buffer",
        "topk": 30,
        "buffer_rank": 80,
        "hold_thresh": 5,
        "rebalance_freq": 5,
        "liq_quantile": 0.50,
        "mine_drop_pct": 0.35,
        "signal_kind": "mom60",
        "mine_kind": "dual_5d",
        "use_regime": True,
    },
    {
        "key": "star_lgb5d_liq30_t20",
        "name": "科创大票 · 单CPU排雷+60d动量 (Top20·周频)",
        "short_label": "单CPU排雷+动量",
        "tagline": "轻量免GPU",
        "recommended": False,
        "description": "仅用单模型 lgb_dual20_pure_5d（纯CPU约2分钟重训）剔除35%雷区，其余规则与主推完全一致",
        "pool_label": "成交额前30%(~180只)",
        "mode": "buffer",
        "topk": 20,
        "buffer_rank": 50,
        "hold_thresh": 5,
        "rebalance_freq": 5,
        "liq_quantile": 0.70,
        "mine_drop_pct": 0.35,
        "signal_kind": "mom60",
        "mine_kind": "lgb_pure_5d",
        "use_regime": True,
    },
    {
        "key": "star_dual5d_liq30_full",
        "name": "科创大票 · 双5d排雷+60d动量 (满仓对照)",
        "short_label": "双5d排雷(满仓对照)",
        "tagline": "无择时对照",
        "recommended": False,
        "description": "与主推完全相同的双5d排雷+60d动量选股，但始终保持95%满仓（用于隔离观察纯选股Alpha与择时风控贡献）",
        "pool_label": "成交额前30%(~180只)",
        "mode": "buffer",
        "topk": 20,
        "buffer_rank": 50,
        "hold_thresh": 5,
        "rebalance_freq": 5,
        "liq_quantile": 0.70,
        "mine_drop_pct": 0.35,
        "signal_kind": "mom60",
        "mine_kind": "dual_5d",
        "use_regime": False,
    },
    {
        "key": "star_plus5d_all_t20",
        "name": "科创全池 · 增强5d直选 (Top20·持5天+择时)",
        "short_label": "全池增强5d直选",
        "tagline": "中小票弹性",
        "recommended": False,
        "description": "全科创板池按科创原生增强5d模型(lgb_star_plus_5d)直选Top20/Drop2/持5天，叠加MA20/60趋势控仓",
        "pool_label": "科创全池(~600只)",
        "mode": "topk_dropout",
        "topk": 20,
        "n_drop": 2,
        "hold_thresh": 5,
        "rebalance_freq": 1,
        "liq_quantile": 0.0,
        "mine_drop_pct": 0.0,
        "signal_kind": "star_plus_5d",
        "mine_kind": "none",
        "use_regime": True,
    },
]


def cs_rank(s: pd.Series) -> pd.Series:
    return s.groupby(level=0, group_keys=False).rank(pct=True)


def load_names() -> dict[str, str]:
    if NAMES_JSON.is_file():
        return json.loads(NAMES_JSON.read_text(encoding="utf-8"))
    return {}


def load_market_data() -> dict[str, Any]:
    raw = D.features(
        D.instruments("star_market"),
        ["$close", "$factor", "$amount", "$volume"],
        start_time="2022-09-01",
        end_time="2026-11-30",
    ).swaplevel().sort_index()
    raw.columns = ["close", "factor", "amount", "volume"]

    close_mat = raw["close"].unstack("instrument").sort_index()
    factor_mat = raw["factor"].unstack("instrument").sort_index()
    amt_mat = raw["amount"].unstack("instrument").sort_index()
    vol_mat = raw["volume"].unstack("instrument").sort_index()

    # Raw (unadjusted) close price for human-readable trade prices: $close / $factor
    raw_price_mat = close_mat / factor_mat.replace(0.0, np.nan)
    # Adjusted daily return strictly from $close (never raw $change!)
    daily_ret = close_mat.pct_change(fill_method=None)

    ew_ret = daily_ret.mean(axis=1).fillna(0.0)
    ew_nav = (1.0 + ew_ret).cumprod()
    ew_ma20 = ew_nav.rolling(20).mean()
    ew_ma60 = ew_nav.rolling(60).mean()

    # Official STAR 50
    s50_csv = SH000688_CSV
    if not s50_csv.is_file():
        # fallback copy in main repo if running from elsewhere
        alt = Path("~/code/qlib/outputs/star_market/sh000688.csv").expanduser()
        if alt.is_file():
            s50_csv = alt
    s50_df = pd.read_csv(s50_csv)
    s50_df["date"] = pd.to_datetime(s50_df["date"])
    s50_df = s50_df.sort_values("date").set_index("date")
    s50_ret = s50_df["close"].pct_change().fillna(0.0)

    # Load PIT is_st panel for STAR Market (SH68* *ST & delisting consolidation)
    st_dir = QLIB_DATA_DIR / "small_cap_cache" / "st_snapshots"
    st_sources = [p for p in (st_dir / "namechange.parquet", st_dir / "sh_change_name.parquet") if p.is_file()]
    if st_sources:
        is_st_mat = build_pit_st_panel_from_namechanges(
            close_mat.index,
            list(close_mat.columns),
            st_sources,
            enable_price_fallback=False,
        )
    else:
        st_panel_path = QLIB_DATA_DIR / "small_cap_cache" / "panels" / "is_st.parquet"
        if st_panel_path.is_file():
            raw_st = pd.read_parquet(st_panel_path)
            raw_st.index = pd.to_datetime(raw_st.index).tz_localize(None)
            is_st_mat = raw_st.reindex(index=close_mat.index, columns=close_mat.columns).fillna(False).astype(bool)
        else:
            is_st_mat = pd.DataFrame(False, index=close_mat.index, columns=close_mat.columns, dtype=bool)

    return {
        "close": close_mat,
        "raw_price": raw_price_mat,
        "ret": daily_ret,
        "amt": amt_mat,
        "volume": vol_mat,
        "is_st": is_st_mat,
        "ew_ret": ew_ret,
        "ew_nav": ew_nav,
        "ew_ma20": ew_ma20,
        "ew_ma60": ew_ma60,
        "s50_ret": s50_ret,
    }


def simulate_with_trades(
    spec: dict[str, Any],
    signal: pd.Series,
    mine_signal: pd.Series | None,
    mkt: dict[str, Any],
    names: dict[str, str],
    *,
    oos_end: str | None = None,
    slippage_one_way: float = 0.0,
    record_trades: bool = True,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    sig_mat = signal.unstack("instrument").sort_index()
    eff_end = oos_end or min(sig_mat.index.max(), mkt["ret"].index.max()).strftime("%Y-%m-%d")
    dates = sig_mat.loc[OOS_START:eff_end].index

    ret_mat = mkt["ret"].reindex(dates)
    vol_mat = mkt["volume"].reindex(dates)
    raw_px_mat = mkt["raw_price"].reindex(dates)
    amt20_prev = mkt["amt"].rolling(20, min_periods=5).mean().shift(1).reindex(dates)

    # Strictly causal T-1 signal executed at T close
    sig_prev = sig_mat.shift(1).reindex(dates)
    mine_prev = (
        mine_signal.unstack("instrument").sort_index().shift(1).reindex(dates)
        if mine_signal is not None
        else None
    )
    is_st_mat = mkt.get("is_st")
    is_st_prev = (
        is_st_mat.shift(1).reindex(index=dates, columns=ret_mat.columns).fillna(False).astype(bool)
        if is_st_mat is not None
        else pd.DataFrame(False, index=dates, columns=ret_mat.columns, dtype=bool)
    )

    # Strictly causal T-1 MA20/MA60 exposure state machine
    ew_nav_s = mkt["ew_nav"].shift(1).reindex(dates)
    ew_ma20_s = mkt["ew_ma20"].shift(1).reindex(dates)
    ew_ma60_s = mkt["ew_ma60"].shift(1).reindex(dates)

    eff_open = OPEN_COST + slippage_one_way
    eff_close = CLOSE_COST + slippage_one_way

    holdings: dict[str, float] = {}
    hold_days: dict[str, int] = {}
    trades: list[dict[str, Any]] = []

    rows = []
    first_valid = True
    mode = spec["mode"]
    topk = int(spec["topk"])
    n_drop = int(spec.get("n_drop", 2))
    buffer_rank = int(spec.get("buffer_rank", 50))
    hold_thresh = int(spec.get("hold_thresh", 5))
    rebal_freq = int(spec.get("rebalance_freq", 5))
    liq_q = float(spec.get("liq_quantile", 0.0))
    mine_drop = float(spec.get("mine_drop_pct", 0.0))
    use_regime = bool(spec.get("use_regime", True))

    for i, dt in enumerate(dates):
        dt_str = dt.strftime("%Y-%m-%d")
        r_row = ret_mat.loc[dt]
        gross_r = 0.0
        new_vals: dict[str, float] = {}
        cash = max(0.0, 1.0 - sum(holdings.values()))
        for sym, w in holdings.items():
            sr = r_row.get(sym, np.nan)
            if pd.isna(sr):
                sr = 0.0
            gross_r += w * sr
            new_vals[sym] = w * (1.0 + sr)
        nav = max(1e-9, cash + sum(new_vals.values()))
        cur_w = {s: v / nav for s, v in new_vals.items()}
        cur_cash = cash / nav
        for s in list(hold_days.keys()):
            hold_days[s] += 1

        # Regime state (causal T-1)
        if use_regime:
            a20 = bool(ew_nav_s.loc[dt] > ew_ma20_s.loc[dt]) if pd.notna(ew_ma20_s.loc[dt]) else True
            a60 = bool(ew_nav_s.loc[dt] > ew_ma60_s.loc[dt]) if pd.notna(ew_ma60_s.loc[dt]) else True
            if a20 and a60:
                regime, target_exp = "bull", 0.95
            elif a20 or a60:
                regime, target_exp = "neutral", 0.50
            else:
                regime, target_exp = "bear", 0.0
        else:
            regime, target_exp = "bull", 0.95

        # Tradability & hard ~is_st buy prohibition (strictly causal T-1 ST status)
        v_row = vol_mat.loc[dt]
        st_prev_row = is_st_prev.loc[dt]
        can_buy, can_sell = set(), set()
        for sym in r_row.index:
            sr, vv = r_row.get(sym, np.nan), v_row.get(sym, np.nan)
            if pd.isna(sr) or pd.isna(vv) or vv <= 0:
                continue
            if sr < LIMIT_THRESHOLD and not bool(st_prev_row.get(sym, False)):
                can_buy.add(sym)
            if sr > -LIMIT_THRESHOLD:
                can_sell.add(sym)

        sig_row = sig_prev.loc[dt].dropna()
        cost_today = 0.0
        turn_today = 0.0
        is_rebal = first_valid or (i % rebal_freq == 0)

        def _rec(
            sym: str,
            action: str,
            dw: float,
            reason: str,
            _dt: pd.Timestamp = dt,
            _dt_str: str = dt_str,
            _regime: str = regime,
        ) -> None:
            if not record_trades:
                return
            px = raw_px_mat.loc[_dt].get(sym, np.nan)
            trades.append(
                {
                    "date": _dt_str,
                    "code": sym,
                    "name": names.get(sym, ""),
                    "action": action,
                    "price": round(float(px), 2) if pd.notna(px) else None,
                    "weight_pct": round(float(abs(dw)) * 100.0, 2),
                    "reason": reason,
                    "regime": _regime,
                }
            )

        if not sig_row.empty and is_rebal:
            first_valid = False
            # Hard ~is_st filter on candidate universe
            non_st_idx = st_prev_row.index[~st_prev_row.astype(bool)]
            cand = sig_row.loc[sig_row.index.intersection(non_st_idx)].copy()
            if liq_q > 0.0:
                a_row = amt20_prev.loc[dt].reindex(cand.index).dropna()
                if len(a_row) > max(topk, 20):
                    cand = cand.loc[cand.index.intersection(a_row[a_row >= a_row.quantile(liq_q)].index)]
            safe_set: set[str] | None = None
            if mine_prev is not None and mine_drop > 0.0:
                m_row = mine_prev.loc[dt].reindex(cand.index).dropna()
                if len(m_row) > max(topk, 20):
                    safe_idx = m_row[m_row >= m_row.quantile(mine_drop)].index
                    safe_set = set(safe_idx)
                    cand = cand.loc[cand.index.intersection(safe_idx)]

            ranked = cand.sort_values(ascending=False)
            rank_map = {s: idx + 1 for idx, s in enumerate(ranked.index)}
            buy_vol = 0.0
            sell_vol = 0.0
            next_w = dict(cur_w)
            cur_held = list(cur_w.keys())

            if target_exp <= 1e-6:
                for s in list(next_w.keys()):
                    if s in can_sell:
                        w_s = next_w.pop(s)
                        sell_vol += w_s
                        hold_days.pop(s, None)
                        _rec(s, "SELL", w_s, "双均线破位防守清仓(0%)")
            else:
                if mode == "buffer":
                    to_sell = []
                    sell_reasons: dict[str, str] = {}
                    for s in cur_held:
                        if s not in can_sell:
                            continue
                        is_st_held = bool(st_prev_row.get(s, False))
                        if not is_st_held and hold_days.get(s, 0) < hold_thresh:
                            continue
                        pos = rank_map.get(s, 999999)
                        if is_st_held or pos > buffer_rank:
                            to_sell.append(s)
                            if is_st_held:
                                sell_reasons[s] = "触发ST/*ST硬过滤强制调出"
                            elif safe_set is not None and s not in safe_set:
                                sell_reasons[s] = "触发排雷/流动性过滤调出"
                            else:
                                sell_reasons[s] = f"动量跌出前{buffer_rank}缓冲带"
                    need = max(0, topk - (len(cur_held) - len(to_sell)))
                    to_buy = [s for s in ranked.index if s not in cur_w and s in can_buy][:need]
                else:
                    last_sorted = sig_row.reindex(cur_held).sort_values(ascending=False).index.tolist()
                    unheld = [s for s in ranked.index if s not in cur_w]
                    today_cands = unheld[: max(0, n_drop + topk - len(last_sorted))]
                    comb_sorted = sig_row.reindex(list(dict.fromkeys(last_sorted + today_cands))).sort_values(ascending=False).index.tolist()
                    bottom_set = set(comb_sorted[-n_drop:]) if n_drop > 0 else set()
                    sell_cands = [s for s in last_sorted if (s in bottom_set) or (s not in cand.index)]
                    to_sell = [
                        s
                        for s in sell_cands
                        if s in can_sell and (bool(st_prev_row.get(s, False)) or hold_days.get(s, 0) >= hold_thresh)
                    ]
                    sell_reasons = {
                        s: ("触发ST/*ST硬过滤强制调出" if bool(st_prev_row.get(s, False)) else f"Top{topk}/Drop{n_drop}调出")
                        for s in to_sell
                    }
                    to_buy = [s for s in today_cands[: max(0, len(to_sell) + topk - len(last_sorted))] if s in can_buy]

                freed_cash = cur_cash
                for s in to_sell:
                    w_s = next_w.pop(s, 0.0)
                    sell_vol += w_s
                    freed_cash += w_s * (1.0 - eff_close)
                    hold_days.pop(s, None)
                    _rec(s, "SELL", w_s, sell_reasons.get(s, "策略调出"))

                rem_exp = sum(next_w.values())
                if rem_exp > target_exp + 0.05:
                    scale = target_exp / rem_exp
                    for s in list(next_w.keys()):
                        if s in can_sell:
                            cut = next_w[s] * (1.0 - scale)
                            next_w[s] -= cut
                            sell_vol += cut
                            freed_cash += cut * (1.0 - eff_close)
                            _rec(s, "TRIM", cut, f"仓位状态降为{int(target_exp*100)}%按比例减仓")

                rem_exp = sum(next_w.values())
                buy_budget = max(0.0, min(freed_cash, target_exp - rem_exp))
                if to_buy and buy_budget > 1e-4:
                    alloc = buy_budget / len(to_buy)
                    for s in to_buy:
                        next_w[s] = alloc
                        buy_vol += alloc
                        hold_days[s] = 0
                        _rec(s, "BUY", alloc, f"安全池动量 Rank #{rank_map.get(s, '-')}")
                elif (not to_buy) and (target_exp - rem_exp > 0.08) and next_w:
                    tradable_held = [s for s in next_w if s in can_buy]
                    if tradable_held:
                        add_each = buy_budget / len(tradable_held)
                        for s in tradable_held:
                            next_w[s] += add_each
                            buy_vol += add_each
                            _rec(s, "BUY", add_each, f"仓位回升至{int(target_exp*100)}%顺势加仓")

            tot_w = sum(next_w.values())
            if tot_w > 1.0:
                next_w = {s: w / tot_w for s, w in next_w.items()}
            cost_today = buy_vol * eff_open + sell_vol * eff_close
            turn_today = buy_vol + sell_vol
            holdings = next_w
        else:
            # Non-rebalance day: immediate defensive cut if regime breaks down!
            if use_regime and holdings:
                rem_exp = sum(cur_w.values())
                if rem_exp > target_exp + 0.10:
                    scale = target_exp / rem_exp
                    sell_vol = 0.0
                    next_w = dict(cur_w)
                    for s in list(next_w.keys()):
                        if s in can_sell:
                            cut = next_w[s] * (1.0 - scale)
                            next_w[s] -= cut
                            sell_vol += cut
                            if next_w[s] <= 1e-6:
                                next_w.pop(s, None)
                                hold_days.pop(s, None)
                                _rec(s, "SELL", cut, "盘后双均线破位触发清仓(0%)")
                            else:
                                _rec(s, "TRIM", cut, f"盘后仓位降为{int(target_exp*100)}%防守减仓")
                    cost_today = sell_vol * eff_close
                    turn_today = sell_vol
                    holdings = next_w
                else:
                    holdings = cur_w
            else:
                holdings = cur_w

        rows.append(
            {
                "date": dt,
                "return": gross_r,
                "cost": cost_today,
                "turnover": turn_today,
                "exposure": sum(holdings.values()),
                "n_pos": len(holdings),
                "regime": regime,
            }
        )

    rep = pd.DataFrame(rows).set_index("date")
    return rep, trades


def summarize_report(rep: pd.DataFrame, ew_ret: pd.Series, s50_ret: pd.Series) -> dict[str, Any]:
    dates = rep.index
    net = (rep["return"] - rep["cost"]).fillna(0.0)
    eb = ew_ret.reindex(dates).fillna(0.0)
    sb = s50_ret.reindex(dates).fillna(0.0)

    def _calc(sl_net: pd.Series, sl_eb: pd.Series, sl_sb: pd.Series, sl_rep: pd.DataFrame) -> dict[str, float]:
        nav = (1.0 + sl_net).cumprod()
        mdd = float((nav / nav.cummax() - 1.0).min())
        ra = risk_analysis(sl_net, freq="day")
        ann = float(ra.loc["annualized_return", "risk"])
        sh = float(ra.loc["information_ratio", "risk"])
        cal = float(ann / abs(mdd)) if abs(mdd) > 1e-6 else 0.0
        ra_ew = risk_analysis(sl_net - sl_eb, freq="day")
        ra_s50 = risk_analysis(sl_net - sl_sb, freq="day")
        return {
            "trading_days": int(len(sl_net)),
            "total_return": round(float(nav.iloc[-1] - 1.0), 6),
            "annualized_return": round(ann, 6),
            "sharpe": round(sh, 4),
            "max_drawdown": round(mdd, 6),
            "calmar": round(cal, 4),
            "ew_bench_return": round(float((1.0 + sl_eb).prod() - 1.0), 6),
            "ann_excess_ew": round(float(ra_ew.loc["annualized_return", "risk"]), 6),
            "ir_ew": round(float(ra_ew.loc["information_ratio", "risk"]), 4),
            "star50_bench_return": round(float((1.0 + sl_sb).prod() - 1.0), 6),
            "ann_excess_star50": round(float(ra_s50.loc["annualized_return", "risk"]), 6),
            "ir_star50": round(float(ra_s50.loc["information_ratio", "risk"]), 4),
            "avg_exposure": round(float(sl_rep["exposure"].mean()), 4),
            "avg_positions": round(float(sl_rep["n_pos"].mean()), 2),
            "daily_turnover": round(float(sl_rep["turnover"].mean()), 4),
        }

    overall = _calc(net, eb, sb, rep)
    eff_end = dates.max().strftime("%Y-%m-%d")
    annual_windows = build_annual_windows(OOS_START, eff_end)
    annual = {}
    for yr, s_dt, e_dt in annual_windows:
        sl_net = net.loc[s_dt:e_dt]
        if len(sl_net) > 0:
            annual[yr] = _calc(sl_net, eb.loc[s_dt:e_dt], sb.loc[s_dt:e_dt], rep.loc[s_dt:e_dt])

    nav_s = (1.0 + net).cumprod()
    ew_nav_s = (1.0 + eb).cumprod()
    s50_nav_s = (1.0 + sb).cumprod()
    series = [
        {
            "date": dt.strftime("%Y-%m-%d"),
            "nav": round(float(nav_s.loc[dt]), 4),
            "ew_nav": round(float(ew_nav_s.loc[dt]), 4),
            "star50_nav": round(float(s50_nav_s.loc[dt]), 4),
            "excess_ew": round(float(nav_s.loc[dt] / ew_nav_s.loc[dt] - 1.0), 4),
            "excess_star50": round(float(nav_s.loc[dt] / s50_nav_s.loc[dt] - 1.0), 4),
            "exposure": round(float(rep.loc[dt, "exposure"]), 3),
            "n_pos": int(rep.loc[dt, "n_pos"]),
            "regime": str(rep.loc[dt, "regime"]),
        }
        for dt in dates
    ]
    return {"metrics": overall, "annual": annual, "series": series}


def export_all(out_dir: Path, mirror_dir: Path | None = None, end_date: str | None = None) -> Path:
    qlib.init(provider_uri=str(QLIB_DATA_DIR), region=REG_CN, kernels=1)
    mkt = load_market_data()
    names = load_names()

    p_pure5 = pd.read_pickle(V2_DIR / "pred_lgb_dual20_pure_5d.pkl").squeeze().sort_index()
    p_tr5 = pd.read_pickle(V2_DIR / "pred_tr_5d.pkl").squeeze().sort_index()
    p_star_plus5 = pd.read_pickle(V2_DIR / "pred_lgb_star_plus_5d.pkl").squeeze().sort_index()

    common_idx = p_pure5.index.intersection(p_tr5.index).intersection(p_star_plus5.index)
    max_sig_ts = common_idx.get_level_values(0).max()
    max_mkt_ts = mkt["ret"].index.max()
    eff_end_ts = min(max_sig_ts, max_mkt_ts)
    if end_date is not None:
        eff_end_ts = min(eff_end_ts, pd.Timestamp(end_date))
    oos_end = eff_end_ts.strftime("%Y-%m-%d")
    annual_windows = build_annual_windows(OOS_START, oos_end)
    window_key = f"{OOS_START[:4]}-{oos_end[:4]}"
    r_pure5 = cs_rank(p_pure5.loc[common_idx])
    r_tr5 = cs_rank(p_tr5.loc[common_idx])
    r_dual5 = 0.5 * r_pure5 + 0.5 * r_tr5
    s_star_plus5 = p_star_plus5.loc[common_idx]

    c_mat, r_mat = mkt["close"], mkt["ret"]
    mom60 = (c_mat / c_mat.shift(60) - 1.0) / (r_mat.rolling(60, min_periods=30).std() * np.sqrt(252) + 0.05)
    mom60_s = mom60.stack().reindex(common_idx).fillna(0.0)
    mom60_s.index.names = ["datetime", "instrument"]
    r_mom60 = cs_rank(mom60_s)

    signal_map = {"mom60": r_mom60, "star_plus_5d": s_star_plus5}
    mine_map = {"dual_5d": r_dual5, "lgb_pure_5d": r_pure5, "none": None}

    out_dir.mkdir(parents=True, exist_ok=True)
    strategies_payload: dict[str, Any] = {}

    for spec in STAR_STRATEGY_SPECS:
        key = spec["key"]
        sig = signal_map[spec["signal_kind"]]
        ms = mine_map[spec["mine_kind"]]
        print(f"[STAR Export] Running {key} ({spec['name']})...", flush=True)
        rep, trades = simulate_with_trades(spec, sig, ms, mkt, names, oos_end=oos_end, slippage_one_way=0.0, record_trades=True)
        summary = summarize_report(rep, mkt["ew_ret"], mkt["s50_ret"])

        # Slippage stress tests (round-trip 20bps & 40bps)
        rep_s20, _ = simulate_with_trades(spec, sig, ms, mkt, names, oos_end=oos_end, slippage_one_way=0.0010, record_trades=False)
        rep_s40, _ = simulate_with_trades(spec, sig, ms, mkt, names, oos_end=oos_end, slippage_one_way=0.0020, record_trades=False)
        m20 = summarize_report(rep_s20, mkt["ew_ret"], mkt["s50_ret"])["metrics"]
        m40 = summarize_report(rep_s40, mkt["ew_ret"], mkt["s50_ret"])["metrics"]

        strategies_payload[key] = {
            "meta": {k: v for k, v in spec.items() if k not in ("signal_kind", "mine_kind")},
            "metrics": summary["metrics"],
            "annual": summary["annual"],
            "slippage_stress": {
                "rt_20bps": {
                    "total_return": m20["total_return"],
                    "annualized_return": m20["annualized_return"],
                    "sharpe": m20["sharpe"],
                    "max_drawdown": m20["max_drawdown"],
                    "calmar": m20["calmar"],
                },
                "rt_40bps": {
                    "total_return": m40["total_return"],
                    "annualized_return": m40["annualized_return"],
                    "sharpe": m40["sharpe"],
                    "max_drawdown": m40["max_drawdown"],
                    "calmar": m40["calmar"],
                },
            },
            "trade_count": len(trades),
            "series": summary["series"],
        }

        trades_path = out_dir / f"trades_{key}.json"
        trades_payload = {
            "strategy": key,
            "name": spec["name"],
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "oos_range": [OOS_START, oos_end],
            "total": len(trades),
            "items": trades,
        }
        trades_path.write_text(json.dumps(trades_payload, ensure_ascii=False), encoding="utf-8")
        m = summary["metrics"]
        print(
            f"  -> Tot={m['total_return']*100:+6.2f}% | Ann={m['annualized_return']*100:+6.2f}% "
            f"| Sh={m['sharpe']:.2f} | MDD={m['max_drawdown']*100:6.2f}% | Calm={m['calmar']:.2f} "
            f"| Trades={len(trades)}",
            flush=True,
        )

    # Benchmark summary (STAR EW & STAR 50)
    dates_oos = mkt["ret"].loc[OOS_START:oos_end].index
    ew_oos = mkt["ew_ret"].reindex(dates_oos).fillna(0.0)
    s50_oos = mkt["s50_ret"].reindex(dates_oos).fillna(0.0)

    def _bench_stats(r: pd.Series) -> dict[str, Any]:
        nav = (1.0 + r).cumprod()
        ra = risk_analysis(r, freq="day")
        mdd = float((nav / nav.cummax() - 1.0).min())
        ann = float(ra.loc["annualized_return", "risk"])
        annual = {}
        for yr, s_dt, e_dt in annual_windows:
            sl = r.loc[s_dt:e_dt]
            if len(sl) > 0:
                sn = (1.0 + sl).cumprod()
                annual[yr] = {
                    "total_return": round(float(sn.iloc[-1] - 1.0), 6),
                    "max_drawdown": round(float((sn / sn.cummax() - 1.0).min()), 6),
                }
        return {
            "total_return": round(float(nav.iloc[-1] - 1.0), 6),
            "annualized_return": round(ann, 6),
            "sharpe": round(float(ra.loc["information_ratio", "risk"]), 4),
            "max_drawdown": round(mdd, 6),
            "calmar": round(float(ann / abs(mdd)) if abs(mdd) > 1e-6 else 0.0, 4),
            "annual": annual,
        }

    summary_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "universe": "star_market (621 SH688* incl. delisted, skip IPO 5d)",
        "oos_range": [OOS_START, oos_end],
        "fee_model": {"open_cost": OPEN_COST, "close_cost": CLOSE_COST, "limit_threshold": LIMIT_THRESHOLD},
        "default_strategy": "star_dual5d_liq30_t20",
        "default_window": window_key,
        "windows": {
            window_key: {
                "label": f"{OOS_START[:4]}–{oos_end[:4]}（8折半年度滚动·严格无泄露）",
                "start_date": OOS_START,
                "end_date": oos_end,
                "benchmarks": {
                    "star_ew": {"name": "科创板全市场等权（复权）", **_bench_stats(ew_oos)},
                    "star50": {"name": "科创50指数 (SH000688)", **_bench_stats(s50_oos)},
                },
                "strategies": strategies_payload,
            }
        },
    }

    summary_path = out_dir / "backtest_summary.json"
    summary_path.write_text(json.dumps(summary_payload, ensure_ascii=False), encoding="utf-8")
    print(f"[STAR Export] Wrote {summary_path}", flush=True)

    if mirror_dir is not None and mirror_dir.resolve() != out_dir.resolve():
        mirror_dir.mkdir(parents=True, exist_ok=True)
        for f in out_dir.glob("*.json"):
            (mirror_dir / f.name).write_bytes(f.read_bytes())
        print(f"[STAR Export] Mirrored JSONs to {mirror_dir}", flush=True)

    return summary_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--end-date", default=None, help="Optional OOS end date YYYY-MM-DD (default: latest common date)")
    parser.add_argument("--mirror-main", action="store_true", help="Also sync exported JSONs to ~/code/qlib/outputs/star_picks")
    args = parser.parse_args()
    mirror = Path("~/code/qlib/outputs/star_picks").expanduser() if args.mirror_main else None
    export_all(args.out_dir, mirror_dir=mirror, end_date=args.end_date)


if __name__ == "__main__":
    main()
