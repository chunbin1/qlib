"""Systematic comparison of 5 rebalancing rule families for small-cap Top20 & Top10 portfolios.

Uses the 14-fold strictly leakage-free semi-annual rolling predictions (2020-01-02 ~ 2026-11-26)
from `~/.qlib/models/rolling_2020_2026/` and Qlib's native backtest engine with identical fee settings
(`open_cost=0.00011, close_cost=0.00061, min_cost=0, deal_price='close', limit_threshold=0.095`).

Rule families evaluated across 2020-2026 (7y full cycle) and 2023-2026 (4y recent):
1. Baseline daily TopkDropout (`Top20/Drop2`, `Top10/Drop1`)
2. Minimum holding period (`hold_thresh=5`, `hold_thresh=10`)
3. Buffer Zone / Hysteresis (`Top20 buy / sell > Top60 or Top80`; `Top10 buy / sell > Top40 or Top60`)
4. Periodic Rebalance (`every 5d` / `every 10d`, both full-to-TopK and capped-drop variant)
5. Delta Score Threshold (`min_score_diff > 0.5` / `> 0.8` on `ZScore 70/30`)
"""
from __future__ import annotations

import copy
import json
import os
import time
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
from qlib.backtest import backtest, executor
from qlib.backtest.decision import Order, OrderDir, TradeDecisionWO
from qlib.backtest.position import Position
from qlib.constant import REG_CN
from qlib.contrib.evaluate import risk_analysis
from qlib.contrib.strategy.signal_strategy import BaseSignalStrategy, TopkDropoutStrategy

QLIB_DATA_DIR = Path("~/.qlib/qlib_data/cn_data_csi300").expanduser()
ROLLING_2020_2026_DIR = Path("~/.qlib/models/rolling_2020_2026").expanduser()
SUMMARY_JSON = Path("/Users/lee/code/qlib/outputs/daily_picks/small_cap_rules_summary.json")

EXCHANGE_KWARGS = {
    "limit_threshold": 0.095,
    "deal_price": "close",
    "open_cost": 0.00011,
    "close_cost": 0.00061,
    "min_cost": 0,
}


def cs_zscore(s: pd.Series) -> pd.Series:
    def _z(x: pd.Series) -> pd.Series:
        std = x.std()
        if pd.isna(std) or std == 0:
            return x * 0.0
        return ((x - x.mean()) / std).clip(-3.0, 3.0)

    return s.groupby(level=0, group_keys=False).apply(_z)


def cs_rank_pct(s: pd.Series) -> pd.Series:
    return s.groupby(level=0, group_keys=False).rank(pct=True)


def _execute_orders_like_topk(
    strategy: BaseSignalStrategy,
    sell_codes: list[str],
    buy_candidates: list[str],
    topk: int,
    trade_start_time,
    trade_end_time,
    forbid_all_trade_at_limit: bool = True,
    hold_thresh: int = 1,
) -> TradeDecisionWO:
    """Shared Qlib-exact order generation matching TopkDropoutStrategy's cash/tradable/limit handling."""
    current_temp: Position = copy.deepcopy(strategy.trade_position)
    sell_order_list: list[Order] = []
    buy_order_list: list[Order] = []
    cash = current_temp.get_cash()
    current_stock_list = current_temp.get_stock_list()
    sell_set = set(sell_codes)
    time_per_step = strategy.trade_calendar.get_freq()

    for code in current_stock_list:
        if code not in sell_set:
            continue
        if not strategy.trade_exchange.is_stock_tradable(
            stock_id=code,
            start_time=trade_start_time,
            end_time=trade_end_time,
            direction=None if forbid_all_trade_at_limit else OrderDir.SELL,
        ):
            continue
        if hold_thresh > 1 and current_temp.get_stock_count(code, bar=time_per_step) < hold_thresh:
            continue
        sell_amount = current_temp.get_stock_amount(code=code)
        sell_order = Order(
            stock_id=code,
            amount=sell_amount,
            start_time=trade_start_time,
            end_time=trade_end_time,
            direction=Order.SELL,
        )
        if strategy.trade_exchange.check_order(sell_order):
            sell_order_list.append(sell_order)
            trade_val, trade_cost, _ = strategy.trade_exchange.deal_order(sell_order, position=current_temp)
            cash += trade_val - trade_cost

    remaining_held = current_temp.get_stock_list()
    buy_slots = max(0, topk - len(remaining_held))
    buy = buy_candidates[:buy_slots]
    value = cash * strategy.risk_degree / len(buy) if len(buy) > 0 else 0.0

    for code in buy:
        if not strategy.trade_exchange.is_stock_tradable(
            stock_id=code,
            start_time=trade_start_time,
            end_time=trade_end_time,
            direction=None if forbid_all_trade_at_limit else OrderDir.BUY,
        ):
            continue
        buy_price = strategy.trade_exchange.get_deal_price(
            stock_id=code, start_time=trade_start_time, end_time=trade_end_time, direction=OrderDir.BUY
        )
        if buy_price is None or buy_price <= 0:
            continue
        buy_amount = value / buy_price
        factor = strategy.trade_exchange.get_factor(
            stock_id=code, start_time=trade_start_time, end_time=trade_end_time
        )
        buy_amount = strategy.trade_exchange.round_amount_by_trade_unit(buy_amount, factor)
        if buy_amount <= 0:
            continue
        buy_order = Order(
            stock_id=code,
            amount=buy_amount,
            start_time=trade_start_time,
            end_time=trade_end_time,
            direction=Order.BUY,
        )
        buy_order_list.append(buy_order)

    return TradeDecisionWO(sell_order_list + buy_order_list, strategy)


class BufferZoneStrategy(BaseSignalStrategy):
    """Wide-entry, strict-exit hysteresis: buy top unheld up to `topk`, sell only when rank > `sell_buffer_rank`."""

    def __init__(self, *, topk: int, sell_buffer_rank: int, forbid_all_trade_at_limit: bool = True, **kwargs):
        super().__init__(**kwargs)
        self.topk = topk
        self.sell_buffer_rank = sell_buffer_rank
        self.forbid_all_trade_at_limit = forbid_all_trade_at_limit

    def generate_trade_decision(self, execute_result=None):
        trade_step = self.trade_calendar.get_trade_step()
        trade_start_time, trade_end_time = self.trade_calendar.get_step_time(trade_step)
        pred_start_time, pred_end_time = self.trade_calendar.get_step_time(trade_step, shift=1)
        pred_score = self.signal.get_signal(start_time=pred_start_time, end_time=pred_end_time)
        if isinstance(pred_score, pd.DataFrame):
            pred_score = pred_score.iloc[:, 0]
        if pred_score is None or len(pred_score) == 0:
            return TradeDecisionWO([], self)

        ranked = pred_score.sort_values(ascending=False)
        keep_zone = set(ranked.index[: self.sell_buffer_rank])
        current_stock_list = self.trade_position.get_stock_list()
        current_set = set(current_stock_list)

        sell_codes = [c for c in current_stock_list if c not in keep_zone]
        buy_candidates = [c for c in ranked.index if c not in current_set]
        return _execute_orders_like_topk(
            self,
            sell_codes=sell_codes,
            buy_candidates=buy_candidates,
            topk=self.topk,
            trade_start_time=trade_start_time,
            trade_end_time=trade_end_time,
            forbid_all_trade_at_limit=self.forbid_all_trade_at_limit,
        )


class PeriodicRebalanceStrategy(BaseSignalStrategy):
    """Rebalance only every `rebalance_every` trading days (full-to-TopK if n_drop is None, else capped at n_drop)."""

    def __init__(
        self,
        *,
        topk: int,
        rebalance_every: int,
        n_drop: int | None = None,
        forbid_all_trade_at_limit: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.topk = topk
        self.rebalance_every = rebalance_every
        self.n_drop = n_drop
        self.forbid_all_trade_at_limit = forbid_all_trade_at_limit

    def generate_trade_decision(self, execute_result=None):
        trade_step = self.trade_calendar.get_trade_step()
        if trade_step % self.rebalance_every != 0:
            return TradeDecisionWO([], self)

        trade_start_time, trade_end_time = self.trade_calendar.get_step_time(trade_step)
        pred_start_time, pred_end_time = self.trade_calendar.get_step_time(trade_step, shift=1)
        pred_score = self.signal.get_signal(start_time=pred_start_time, end_time=pred_end_time)
        if isinstance(pred_score, pd.DataFrame):
            pred_score = pred_score.iloc[:, 0]
        if pred_score is None or len(pred_score) == 0:
            return TradeDecisionWO([], self)

        ranked = pred_score.sort_values(ascending=False)
        current_stock_list = self.trade_position.get_stock_list()
        current_set = set(current_stock_list)
        unheld = [c for c in ranked.index if c not in current_set]

        if self.n_drop is None:
            # Full rebalance directly to TopK
            top_zone = set(ranked.index[: self.topk])
            sell_codes = [c for c in current_stock_list if c not in top_zone]
        else:
            # Mirror TopkDropoutStrategy(topk, n_drop) on rebalance days only
            last = pred_score.reindex(current_stock_list).sort_values(ascending=False).index
            today = unheld[: max(0, self.n_drop + self.topk - len(last))]
            comb = pred_score.reindex(last.union(pd.Index(today))).sort_values(ascending=False).index
            drop_zone = set(comb[-self.n_drop :]) if self.n_drop > 0 else set()
            sell_codes = [c for c in last if c in drop_zone]

        return _execute_orders_like_topk(
            self,
            sell_codes=sell_codes,
            buy_candidates=unheld,
            topk=self.topk,
            trade_start_time=trade_start_time,
            trade_end_time=trade_end_time,
            forbid_all_trade_at_limit=self.forbid_all_trade_at_limit,
        )


class DeltaScoreDropoutStrategy(BaseSignalStrategy):
    """Only replace a held stock with an unheld candidate if score(buy) - score(sell) > `min_score_diff`."""

    def __init__(
        self,
        *,
        topk: int,
        n_drop: int,
        min_score_diff: float,
        forbid_all_trade_at_limit: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.topk = topk
        self.n_drop = n_drop
        self.min_score_diff = min_score_diff
        self.forbid_all_trade_at_limit = forbid_all_trade_at_limit

    def generate_trade_decision(self, execute_result=None):
        trade_step = self.trade_calendar.get_trade_step()
        trade_start_time, trade_end_time = self.trade_calendar.get_step_time(trade_step)
        pred_start_time, pred_end_time = self.trade_calendar.get_step_time(trade_step, shift=1)
        pred_score = self.signal.get_signal(start_time=pred_start_time, end_time=pred_end_time)
        if isinstance(pred_score, pd.DataFrame):
            pred_score = pred_score.iloc[:, 0]
        if pred_score is None or len(pred_score) == 0:
            return TradeDecisionWO([], self)

        ranked = pred_score.sort_values(ascending=False)
        current_stock_list = self.trade_position.get_stock_list()
        current_set = set(current_stock_list)
        unheld = [c for c in ranked.index if c not in current_set]

        # 1. Delisted / missing from universe sold unconditionally
        delisted = [c for c in current_stock_list if c not in pred_score.index]
        held_valid_asc = sorted(
            [c for c in current_stock_list if c in pred_score.index],
            key=lambda c: float(pred_score.loc[c]),
        )

        # 2. Pair worst held with best unheld; swap only if score diff > min_score_diff
        sell_codes = list(delisted)
        swap_cap = max(0, self.n_drop - len(delisted))
        # Empty slots (if len(held) < topk) will consume the top unheld candidates first
        empty_slots = max(0, self.topk - len(current_stock_list) + len(delisted))
        swap_cands = unheld[empty_slots:]

        for h_code, u_code in zip(held_valid_asc[:swap_cap], swap_cands[:swap_cap]):
            if float(pred_score.loc[u_code]) - float(pred_score.loc[h_code]) > self.min_score_diff:
                sell_codes.append(h_code)

        return _execute_orders_like_topk(
            self,
            sell_codes=sell_codes,
            buy_candidates=unheld,
            topk=self.topk,
            trade_start_time=trade_start_time,
            trade_end_time=trade_end_time,
            forbid_all_trade_at_limit=self.forbid_all_trade_at_limit,
        )


def run_strategy_bt(strategy_obj: BaseSignalStrategy, start_time: str, end_time: str) -> dict[str, Any]:
    exec_obj = executor.SimulatorExecutor(time_per_step="day", generate_portfolio_metrics=True)
    portfolio_metric_dict, _ = backtest(
        start_time=start_time,
        end_time=end_time,
        strategy=strategy_obj,
        executor=exec_obj,
        benchmark="SH000300",
        account=100_000_000,
        exchange_kwargs=EXCHANGE_KWARGS,
    )
    report, _ = portfolio_metric_dict["1day"]
    net_ret = (report["return"] - report["cost"]).fillna(0.0)
    bench_ret = report["bench"].fillna(0.0)
    excess_ret = net_ret - bench_ret

    strat_nav = (1.0 + net_ret).cumprod()
    bench_nav = (1.0 + bench_ret).cumprod()
    mdd = float((strat_nav / strat_nav.cummax() - 1.0).min())

    ra = risk_analysis(excess_ret, freq="day")
    return {
        "trading_days": int(len(report)),
        "tot_ret": float(strat_nav.iloc[-1] - 1.0),
        "bench_ret": float(bench_nav.iloc[-1] - 1.0),
        "ann_excess": float(ra.loc["annualized_return", "risk"]),
        "ir": float(ra.loc["information_ratio", "risk"]),
        "mdd": mdd,
        "ex_mdd": float(ra.loc["max_drawdown", "risk"]),
        "turnover": float(report["turnover"].mean()),
    }


def build_rule_specs(sig_name: str, signal: pd.Series, include_delta_score: bool) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []

    for topk, n_drop, buf1, buf2, cap5 in (
        (20, 2, 60, 80, 4),
        (10, 1, 40, 60, 2),
    ):
        # 1. Baseline daily
        specs.append(
            {
                "signal": sig_name,
                "bucket": f"Top{topk}",
                "family": "1_基准日频",
                "label": f"Top{topk}/Drop{n_drop}（日频基准）",
                "factory": lambda s=signal, k=topk, d=n_drop: TopkDropoutStrategy(
                    signal=s, topk=k, n_drop=d, hold_thresh=1
                ),
            }
        )
        # 2. Minimum holding period
        for ht in (5, 10):
            specs.append(
                {
                    "signal": sig_name,
                    "bucket": f"Top{topk}",
                    "family": "2_最短持有期",
                    "label": f"Top{topk}/Drop{n_drop} · 最短持{ht}天",
                    "factory": lambda s=signal, k=topk, d=n_drop, h=ht: TopkDropoutStrategy(
                        signal=s, topk=k, n_drop=d, hold_thresh=h
                    ),
                }
            )
        # 3. Buffer zone
        for buf in (buf1, buf2):
            specs.append(
                {
                    "signal": sig_name,
                    "bucket": f"Top{topk}",
                    "family": "3_宽进严出缓冲带",
                    "label": f"Top{topk}买 / 跌破Top{buf}才卖",
                    "factory": lambda s=signal, k=topk, b=buf: BufferZoneStrategy(
                        signal=s, topk=k, sell_buffer_rank=b
                    ),
                }
            )
        # 4. Periodic rebalance (full-to-TopK + weekly capped variant for Top20)
        specs.append(
            {
                "signal": sig_name,
                "bucket": f"Top{topk}",
                "family": "4_固定周期调仓",
                "label": f"Top{topk} · 每5日调至Top{topk}（周频）",
                "factory": lambda s=signal, k=topk: PeriodicRebalanceStrategy(
                    signal=s, topk=k, rebalance_every=5, n_drop=None
                ),
            }
        )
        specs.append(
            {
                "signal": sig_name,
                "bucket": f"Top{topk}",
                "family": "4_固定周期调仓",
                "label": f"Top{topk} · 每5日最多换{cap5}只（周频限换）",
                "factory": lambda s=signal, k=topk, c=cap5: PeriodicRebalanceStrategy(
                    signal=s, topk=k, rebalance_every=5, n_drop=c
                ),
            }
        )
        specs.append(
            {
                "signal": sig_name,
                "bucket": f"Top{topk}",
                "family": "4_固定周期调仓",
                "label": f"Top{topk} · 每10日调至Top{topk}（双周频）",
                "factory": lambda s=signal, k=topk: PeriodicRebalanceStrategy(
                    signal=s, topk=k, rebalance_every=10, n_drop=None
                ),
            }
        )
        # 5. Delta score threshold (ZScore 70/30 only)
        if include_delta_score:
            for diff in (0.5, 0.8):
                specs.append(
                    {
                        "signal": sig_name,
                        "bucket": f"Top{topk}",
                        "family": "5_换仓分数门槛",
                        "label": f"Top{topk}/Drop{n_drop} · 分差>{diff}才换",
                        "factory": lambda s=signal, k=topk, d=n_drop, th=diff: DeltaScoreDropoutStrategy(
                            signal=s, topk=k, n_drop=d, min_score_diff=th
                        ),
                    }
                )

    return specs


def main() -> None:
    t0 = time.time()
    qlib.init(provider_uri=str(QLIB_DATA_DIR), region=REG_CN)

    tr = pd.read_pickle(ROLLING_2020_2026_DIR / "pred_transformer.pkl").squeeze().sort_index()
    lgb = pd.read_pickle(ROLLING_2020_2026_DIR / "pred_lightgbm.pkl").squeeze().sort_index()
    assert tr.index.equals(lgb.index), "14-fold Transformer and LightGBM indices must match"

    zscore70 = 0.7 * cs_zscore(tr) + 0.3 * cs_zscore(lgb)
    rank50 = 0.5 * cs_rank_pct(tr) + 0.5 * cs_rank_pct(lgb)

    specs = build_rule_specs("ZScore 70/30", zscore70, include_delta_score=True) + build_rule_specs(
        "Rank 50/50", rank50, include_delta_score=False
    )

    rows: list[dict[str, Any]] = []
    for i, sp in enumerate(specs, start=1):
        print(f"[{i}/{len(specs)}] {sp['signal']} | {sp['label']} ...", flush=True)
        m7 = run_strategy_bt(sp["factory"](), "2020-01-01", "2026-11-26")
        m4 = run_strategy_bt(sp["factory"](), "2023-01-01", "2026-11-26")
        rows.append(
            {
                "signal": sp["signal"],
                "bucket": sp["bucket"],
                "family": sp["family"],
                "label": sp["label"],
                "w_2020_2026": m7,
                "w_2023_2026": m4,
            }
        )

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.time() - t0, 2),
        "prediction_source": str(ROLLING_2020_2026_DIR),
        "exchange_kwargs": EXCHANGE_KWARGS,
        "results": rows,
    }
    SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved {len(rows)} rule results to {SUMMARY_JSON} in {time.time() - t0:.1f}s\n")

    for sig_name in ("ZScore 70/30", "Rank 50/50"):
        for bucket in ("Top20", "Top10"):
            print(f"=== {sig_name} | {bucket} ===")
            print(
                f"{'调仓规则':<34} | {'7年总收益':>8} | {'7年年化超额':>8} | {'7年IR':>6} | "
                f"{'7年MDD':>8} | {'7年日换手':>7} | {'4年总收益':>8} | {'4年年化超额':>8} | {'4年MDD':>8}"
            )
            print("-" * 116)
            sub = [r for r in rows if r["signal"] == sig_name and r["bucket"] == bucket]
            for r in sub:
                a, b = r["w_2020_2026"], r["w_2023_2026"]
                print(
                    f"{r['label']:<34} | {a['tot_ret']*100:+7.2f}% | {a['ann_excess']*100:+7.2f}% | "
                    f"{a['ir']:6.2f} | {a['mdd']*100:+7.2f}% | {a['turnover']*100:6.1f}% | "
                    f"{b['tot_ret']*100:+7.2f}% | {b['ann_excess']*100:+7.2f}% | {b['mdd']*100:+7.2f}%"
                )
            print()


if __name__ == "__main__":
    main()
