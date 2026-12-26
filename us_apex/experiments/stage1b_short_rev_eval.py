"""Stage 1B 正式可复现终审脚本：`us_short_rev`（无新闻暴雷 + 5m 微结构 3~5 天短周期超跌均值回归独立子引擎）。

严格遵循 `multi_engine_alpha_roadmap.md` 与阶段 1 任务规范：
1. 严格 D-1 因果（信号仅用 <= t 日收盘数据与 <16:00 ET Qwen 打分，次日开盘 open[t+1] 及延迟收盘 close[t+1] 执行）。
2. 所有超参与结构仅在 IS (2018-01-02 ~ 2022-12-30) 选定并冻结，绝不偷看 2023-2026 OOS 调参。
3. 使用 `cb-quant` 官方 `DailyEventRunner` + `DailySimBroker` 真实整股 (`lot_mode=1`) + IB `tiered` 佣金 + 融券费 (`0.85%/yr`) + 保证金利率 (`5.5%`)，在 `6bp (1x)` 与 `12bp (2x)` 滑点下同时测试两种形态：
   - 形态 ①（Dollar & Beta Neutral）：Top-20 Long + Bot-20 Short（等权/逆波加权 + 残余 SPY Beta 对冲）；
   - 形态 ②（IB 日线实盘兼容型）：Top-20 Long + 动态 Beta 匹配 `IWM`/`SPY` 空头对冲（满足 RiskGate 禁个股隔夜裸空约束）。
4. 严格检验三大硬门槛：
   - 门槛 1：9 年 `12bp` 双倍滑点下 `CAGR > 0` 且 `Sharpe >= 0.70`；
   - 门槛 2：与 `US Apex` 日收益相关性 `|ρ| <= 0.25`，且危机期（`2020-03`、`2022` 全年、`2025-Q1`）趋近 0 或为负；
   - 门槛 3：与 `US Apex` 按动态风险平价（60日倒数波动率）与固定比例（80/20、70/30）组合后，Sharpe、Calmar、MaxDD 三项同时优于纯 `US Apex`。
"""
from __future__ import annotations

import inspect
import json
import os
import sys
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

for _cand in (
    Path(os.getenv("CBQ_ROOT", str(Path.home() / "code" / "cb-quant"))).expanduser() / "src",
    Path(os.environ.get("CBQ_ROOT", str(Path.home() / "code" / "cb-quant"))).expanduser() / "src",
):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import numpy as np
import pandas as pd

from cb_quant.engine.daily import (
    DailyContext,
    DailyEventRunner,
    DailySimBroker,
    TargetPlan,
    build_us_matrix_view,
    make_us_costs,
    make_us_execution_policy,
)
from cb_quant.engine.panel_sim import compute_us_yearly_returns, summarize_us_equity_curve
from cb_quant.us_apex_data import UsApexBundle, load_us_apex_bundle

CACHE_DIR = Path("~/.qlib/us_apex_cache").expanduser()
QWEN_PATH = Path("~/.qlib/us_apex_exp/exp_b/qwen_scored_full.parquet").expanduser()
OUT_DIR = Path("~/.qlib/us_opt_roadmap/stage1").expanduser()


def _next_ymd(ymd: str) -> str:
    d = date(int(ymd[:4]), int(ymd[4:6]), int(ymd[6:8])) + timedelta(days=1)
    return d.strftime("%Y%m%d")


def _cs_rank_z(mat: np.ndarray) -> np.ndarray:
    rk = pd.DataFrame(mat).rank(axis=1, pct=True).to_numpy(dtype=np.float64)
    return (rk - 0.5) * 3.464101615


class UsShortRevDailyStrategy:
    """Short-term 3-5d mean-reversion strategy for DailyEventRunner (whole-share IB simulation)."""

    def __init__(
        self,
        *,
        dates: list[str],
        exec_dates: list[str],
        syms: list[str],
        scores: np.ndarray,
        beta: np.ndarray,
        vol20: np.ndarray,
        long_allow: np.ndarray,
        short_allow: np.ndarray,
        mode: str,  # "ls_neutral" or "long_etf_hedge"
        hedge_etf: str,  # "SPY" or "IWM"
        k: int = 20,
        rebal_freq: int = 5,
        buffer: int = 15,
        inv_vol_w: bool = False,
        gross_scale: float = 0.80,  # 0.80L + 0.80S for ls_neutral (safe IB margin), 1.0L for long_etf_hedge
    ) -> None:
        self._dates = list(dates)
        self._exec_to_step = {d: i for i, d in enumerate(exec_dates)}
        self._syms = list(syms)
        self._scores = scores
        self._beta = beta
        self._vol20 = vol20
        self._long_allow = long_allow
        self._short_allow = short_allow
        self._mode = mode
        self._hedge_etf = hedge_etf
        self._k = int(k)
        self._rf = max(1, int(rebal_freq))
        self._buf = int(buffer)
        self._inv_vol_w = bool(inv_vol_w)
        self._gross_scale = float(gross_scale)
        self._all_syms = set(syms) | {hedge_etf}

        self._held_l: set[int] = set()
        self._held_s: set[int] = set()
        self._cur_weights: dict[str, float] = {}
        self._cur_sleeves: dict[str, str] = {}
        self._cur_shorts: set[str] = set()

    def _pick(self, row: np.ndarray, allow: np.ndarray, held: set[int], desc: bool) -> set[int]:
        valid = np.where(np.isfinite(row) & allow)[0]
        if len(valid) < self._k:
            return set()
        order = valid[np.argsort(-row[valid] if desc else row[valid])]
        rk = {int(i): r for r, i in enumerate(order)}
        nl = [i for i in held if i in rk and rk[i] < (self._k + self._buf)]
        for i in order:
            if len(nl) >= self._k:
                break
            if int(i) not in nl:
                nl.append(int(i))
        return set(nl[: self._k])

    def _side_weights(self, idxs: np.ndarray, vrow: np.ndarray) -> np.ndarray:
        if self._inv_vol_w:
            iv = 1.0 / np.clip(vrow[idxs], 0.10, 1.50)
            return iv / np.sum(iv)
        return np.full(len(idxs), 1.0 / len(idxs), dtype=np.float64)

    def on_pre_open(self, ctx: DailyContext) -> TargetPlan | None:
        step = self._exec_to_step.get(ctx.trade_date)
        if step is None:
            return None
        if float(ctx.account.equity) <= 1e-6:
            return None

        if step % self._rf != 0:
            return TargetPlan(
                signal_date=self._dates[step],
                mode="weights",
                weights={},
                sleeves={},
                park_symbol="BIL",
                short_symbols=frozenset(self._cur_shorts),
                max_single_weight=1.0,
                max_etf_weight=1.5,
                max_long_gross=1.50,
                max_short_gross=1.50,
                regime="Hold",
                metadata={"skip_symbols": self._all_syms | {"BIL"}, "park_cap_ratio": 1.0},
            )

        row = self._scores[step]
        self._held_l = self._pick(row, self._long_allow[step], self._held_l, True)
        weights: dict[str, float] = {}
        sleeves: dict[str, str] = {}
        shorts: set[str] = set()
        long_gross = 0.0

        if self._held_l:
            li = np.array(sorted(self._held_l), dtype=np.int64)
            wl = self._side_weights(li, self._vol20[step]) * self._gross_scale
            beta_l = float(np.clip(np.sum(wl * self._beta[step, li]), 0.4 * self._gross_scale, 2.0 * self._gross_scale))
            for idx, w in zip(li, wl):
                sym = self._syms[int(idx)]
                weights[sym] = float(w)
                sleeves[sym] = "equity"
                long_gross += float(w)

            if self._mode == "ls_neutral":
                # Disjoint short leg (exclude longs)
                s_allow = self._short_allow[step].copy()
                s_allow[li] = False
                self._held_s = self._pick(row, s_allow, self._held_s, False)
                if self._held_s:
                    si = np.array(sorted(self._held_s), dtype=np.int64)
                    ws = self._side_weights(si, self._vol20[step]) * self._gross_scale
                    beta_s = float(np.clip(np.sum(ws * self._beta[step, si]), 0.4 * self._gross_scale, 2.0 * self._gross_scale))
                    for idx, w in zip(si, ws):
                        sym = self._syms[int(idx)]
                        weights[sym] = -float(w)
                        sleeves[sym] = "equity_short"
                        shorts.add(sym)
                    # Residual beta hedge with SPY if |beta_l - beta_s| > 0.05
                    res_beta = beta_l - beta_s
                    if abs(res_beta) >= 0.05:
                        etf_w = float(np.clip(-res_beta, -0.50, 0.50))
                        weights[self._hedge_etf] = etf_w
                        sleeves[self._hedge_etf] = "hedge_short" if etf_w < 0 else "hedge_long"
                        if etf_w < 0:
                            shorts.add(self._hedge_etf)
                        else:
                            long_gross += etf_w
            else:
                # IB daily-compatible: Top-20 Long + dynamic IWM/SPY short hedge
                etf_w = -float(np.clip(beta_l, 0.40, 1.35))
                weights[self._hedge_etf] = etf_w
                sleeves[self._hedge_etf] = "hedge_short"
                shorts.add(self._hedge_etf)

        # Idle cash parked in BIL (leaving 5% buffer)
        bil_w = max(0.0, 0.95 - long_gross)
        if bil_w > 0.02:
            weights["BIL"] = bil_w
            sleeves["BIL"] = "cash_park"

        self._cur_weights = weights
        self._cur_sleeves = sleeves
        self._cur_shorts = shorts

        return TargetPlan(
            signal_date=self._dates[step],
            mode="weights",
            weights=weights,
            sleeves=sleeves,
            park_symbol="BIL",
            short_symbols=frozenset(shorts),
            max_single_weight=1.0,
            max_etf_weight=1.50,
            max_long_gross=1.50,
            max_short_gross=1.50,
            regime=self._mode,
            metadata={"skip_symbols": set(), "park_cap_ratio": 1.0},
        )

    def on_day_end(self, ctx: DailyContext, close_equity: float) -> None:
        pass


def execute_short_rev_whole_share(
    bundle: UsApexBundle,
    scores: np.ndarray,
    vol20: np.ndarray,
    long_allow: np.ndarray,
    short_allow: np.ndarray,
    *,
    mode: str,
    hedge_etf: str,
    k: int = 20,
    rebal_freq: int = 5,
    buffer: int = 15,
    inv_vol_w: bool = False,
    gross_scale: float = 0.80,
    start_date: str = "20180102",
    end_date: str = "20261211",
    slippage_bps: float = 12.0,
    deal_price: str = "open",
    cash: float = 100_000.0,
    short_drag_ann: float = 0.0085,
    exec_valid: np.ndarray | None = None,
    max_consec_halted_days: int = 45,
    prolonged_halt_haircut: float = 0.30,
) -> dict[str, Any]:
    all_dates = bundle.dates
    i0 = all_dates.index(start_date)
    i1 = all_dates.index(end_date) + 1
    sl = slice(i0, i1)
    dates = all_dates[sl]
    T = len(dates)
    syms = bundle.symbols
    N = len(syms)

    use_close = deal_price == "close"
    R1 = (bundle.ret1_close if use_close else bundle.ret1_open)[sl]
    P_EXEC = (bundle.exec_close if use_close else bundle.exec_open)[sl]
    etf_r_map = bundle.etf_close_r if use_close else bundle.etf_open_r
    etf_px_map = bundle.etf_exec_close if use_close else bundle.etf_exec_open

    etf_syms = sorted({hedge_etf, "BIL"})
    exec_dates: list[str] = []
    for k_i in range(T):
        orig_idx = i0 + k_i
        cand = all_dates[orig_idx + 1] if (orig_idx + 1 < len(all_dates)) else _next_ymd(dates[k_i])
        if exec_dates and cand <= exec_dates[-1]:
            cand = _next_ymd(exec_dates[-1])
        if cand <= dates[k_i]:
            cand = _next_ymd(dates[k_i])
        exec_dates.append(cand)
    view_dates = [*exec_dates, _next_ymd(exec_dates[-1])]
    view_syms = [*syms, *etf_syms]
    n_total = len(view_syms)
    exec_mat = np.zeros((T + 1, n_total), dtype=np.float64)
    suspended_mat = np.zeros((T + 1, n_total), dtype=bool)
    if exec_valid is not None:
        ext_valid = np.asarray(exec_valid[sl], dtype=bool)
    else:
        b_valid = getattr(bundle, "exec_close_valid" if use_close else "exec_open_valid", None)
        if b_valid is None:
            b_valid = getattr(bundle, "exec_valid", None)
        if b_valid is not None:
            ext_valid = np.asarray(b_valid[sl], dtype=bool)
        else:
            bundle_susp = getattr(bundle, "suspended", None)
            ext_valid = ~np.asarray(bundle_susp[sl], dtype=bool) if bundle_susp is not None else None

    last_px = np.full(N, 100.0, dtype=np.float64)
    for k_i in range(T):
        v = np.isfinite(P_EXEC[k_i]) & (P_EXEC[k_i] > 0.0)
        if ext_valid is not None:
            v = v & ext_valid[k_i]
        suspended_mat[k_i, :N] = ~v
        last_px = np.where(v, P_EXEC[k_i], last_px)
        exec_mat[k_i, :N] = last_px
    exec_mat[T, :N] = exec_mat[T - 1, :N] * (1.0 + R1[T - 1])
    suspended_mat[T, :N] = suspended_mat[T - 1, :N]

    for j, etf in enumerate(etf_syms):
        col = N + j
        last_e = 100.0
        arr_e = etf_px_map[etf][sl]
        for k_i in range(T):
            val = float(arr_e[k_i])
            if np.isfinite(val) and val > 0.0:
                last_e = val
            else:
                suspended_mat[k_i, col] = True
            exec_mat[k_i, col] = last_e
        exec_mat[T, col] = exec_mat[T - 1, col] * (1.0 + float(etf_r_map[etf][sl][T - 1]))
        suspended_mat[T, col] = suspended_mat[T - 1, col]

    asset_types = {s: "stock" for s in syms}
    for etf in etf_syms:
        asset_types[etf] = "cash_park" if etf == "BIL" else "etf"

    view = build_us_matrix_view(
        dates=view_dates,
        symbols=view_syms,
        open_px=exec_mat,
        close_px=exec_mat,
        suspended=suspended_mat,
        deal_price="open",
        asset_types=asset_types,
    )
    stock_costs = make_us_costs(slippage_bps=float(slippage_bps), commission_plan="tiered", continuous_rate=None)
    etf_costs = make_us_costs(
        slippage_bps=max(0.0, float(slippage_bps) * 0.4 - 1.0),
        commission_plan="tiered",
        continuous_rate=None,
    )
    policy = make_us_execution_policy(lot_mode=1, price_basis="raw_spot", deduct_buy_comm_in_budget=False)
    broker = DailySimBroker(
        "us",
        float(cash),
        stock_costs,
        mark_mode="next_open",
        margin_rate_ann=0.055,
        short_drag_ann=float(short_drag_ann),
        short_offsets_margin=True,
        sleeve_costs={
            "equity": stock_costs,
            "equity_short": stock_costs,
            "hedge_short": etf_costs,
            "hedge_long": etf_costs,
            "cash_park": etf_costs,
        },
    )
    daily_strat = UsShortRevDailyStrategy(
        dates=dates,
        exec_dates=exec_dates,
        syms=syms,
        scores=scores[sl],
        beta=bundle.beta[sl],
        vol20=vol20[sl],
        long_allow=long_allow[sl],
        short_allow=short_allow[sl],
        mode=mode,
        hedge_etf=hedge_etf,
        k=k,
        rebal_freq=rebal_freq,
        buffer=buffer,
        inv_vol_w=inv_vol_w,
        gross_scale=gross_scale,
    )
    runner_kwargs: dict[str, Any] = {
        "policy": policy,
        "trade_days": frozenset(exec_dates),
        "max_consec_halted_days": int(max_consec_halted_days),
    }
    if "prolonged_halt_haircut" in inspect.signature(DailyEventRunner.__init__).parameters:
        runner_kwargs["prolonged_halt_haircut"] = float(prolonged_halt_haircut)
    run_res = DailyEventRunner(
        daily_strat,
        view,
        broker,
        **runner_kwargs,
    ).run()

    eq_all = np.asarray(run_res.equity, dtype=np.float64)
    eq_arr = eq_all[1 : T + 1]
    prev_eq = eq_all[0:T]
    safe_prev = np.where(prev_eq > 0.0, prev_eq, 1.0)
    net_ret = np.where(prev_eq > 0.0, eq_arr / safe_prev - 1.0, 0.0)
    summary = summarize_us_equity_curve(eq_arr, cash=cash, prepend_cash=True, net_ret=net_ret, include_calmar=True)
    yr = compute_us_yearly_returns(dates, net_ret)
    return {
        "dates": dates,
        "equity": eq_arr,
        "net_ret": pd.Series(net_ret, index=pd.to_datetime(dates, format="%Y%m%d")),
        "metrics": summary,
        "yearly_returns": yr,
        "ib_fees": float(broker.total_commission),
        "n_trades": len(run_res.trades),
        "trades": run_res.trades,
    }


def _combo_metrics(r_a: pd.Series, r_b: pd.Series, mode: str = "rp60", w_b: float = 0.25) -> dict[str, float]:
    df = pd.DataFrame({"a": r_a, "b": r_b}).dropna()
    if mode == "fixed":
        comb = (1.0 - w_b) * df["a"] + w_b * df["b"]
    else:
        # Strictly causal 60d inverse-volatility parity (shifted by 2 days to exclude t and t-1;
        # no .bfill() lookahead: warm-up dates before min_periods use equal 50/50 prior weights)
        va = df["a"].rolling(60, min_periods=20).std().shift(2).clip(lower=1e-4)
        vb = df["b"].rolling(60, min_periods=20).std().shift(2).clip(lower=1e-4)
        both_valid = va.notna() & vb.notna()
        raw_wa = (1.0 / va) / (1.0 / va + 1.0 / vb)
        wa = raw_wa.where(both_valid, 0.5)
        wb = 1.0 - wa
        comb = wa * df["a"] + wb * df["b"]
    eq = (1.0 + comb).cumprod()
    cagr = float(eq.iloc[-1] ** (252.0 / len(comb)) - 1.0)
    sh = float((comb.mean() * 252.0) / (comb.std() * np.sqrt(252.0) + 1e-12))
    dd = float((eq / eq.cummax() - 1.0).min())
    cal = float(cagr / max(abs(dd), 1e-9))
    return {"cagr": cagr, "sharpe": sh, "max_dd": dd, "calmar": cal}


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bundle = load_us_apex_bundle()
    end_idx = bundle.dates.index("20261211") + 1
    dates_all = pd.to_datetime(bundle.dates[:end_idx], format="%Y%m%d")
    syms = bundle.symbols
    T, N = len(dates_all), len(syms)
    T_full = len(bundle.dates)

    # Load US Apex flagship daily returns from Stage 1A
    s1a_ret_path = OUT_DIR / "stage1a_flagship_returns.parquet"
    apex_df = pd.read_parquet(s1a_ret_path)
    apex_ret = apex_df["2_A1_5seed_(rf10,b15)"] if "2_A1_5seed_(rf10,b15)" in apex_df.columns else apex_df.iloc[:, 0]

    # Build strictly D-1 causal short-term mean reversion features over full 2018-2026
    wo = pd.read_parquet(CACHE_DIR / "wide_open.parquet")
    wo.index = pd.to_datetime(wo.index)
    wc = pd.read_parquet(CACHE_DIR / "wide_close.parquet")
    wc.index = pd.to_datetime(wc.index)
    wo_next = wo.shift(-1).reindex(index=dates_all, columns=syms).to_numpy(dtype=np.float64)
    wc_next = wc.shift(-1).reindex(index=dates_all, columns=syms).to_numpy(dtype=np.float64)
    exec_open_valid_s = np.isfinite(wo_next) & (wo_next > 0.0)
    exec_close_valid_s = np.isfinite(wc_next) & (wc_next > 0.0)

    panel = pd.read_parquet(
        CACHE_DIR / "us_apex_panel.parquet",
        columns=["date", "symbol", "ret_1d", "mom_5d", "intraday_ret_1d", "vol_20d", "pca5_s_5"],
    )
    panel["date"] = pd.to_datetime(panel["date"])
    panel = panel[(panel["date"] >= "2018-01-01") & (panel["date"] <= "2026-12-11")]

    m5 = pd.read_parquet(
        CACHE_DIR / "micro_5m.parquet",
        columns=["date", "symbol", "m5_close_vwap_5d", "m5_smart_money_5d", "m5_rsj_5d"],
    )
    m5["date"] = pd.to_datetime(m5["date"])
    m5 = m5[(m5["date"] >= "2018-01-01") & (m5["date"] <= "2026-12-11")]
    panel = panel.merge(m5, on=["date", "symbol"], how="left")

    def _piv(df: pd.DataFrame, col: str) -> np.ndarray:
        return df.pivot(index="date", columns="symbol", values=col).reindex(index=dates_all, columns=syms).to_numpy(dtype=np.float64)

    ret_1d = _piv(panel, "ret_1d")
    mom_5d = _piv(panel, "mom_5d")
    intra_1d = _piv(panel, "intraday_ret_1d")
    vol20_s = np.nan_to_num(_piv(panel, "vol_20d"), nan=0.30)
    vwap5 = _piv(panel, "m5_close_vwap_5d")
    sm5 = _piv(panel, "m5_smart_money_5d")
    valid_u = np.isfinite(ret_1d)
    ret_3d = np.where(valid_u, (wc / wc.shift(3) - 1.0).reindex(index=dates_all, columns=syms).to_numpy(dtype=np.float64), np.nan)

    # Strictly causal Qwen filters
    qw_df = pd.read_parquet(QWEN_PATH)
    qw_df["trade_date"] = pd.to_datetime(qw_df["trade_date"])
    cal = pd.DatetimeIndex(wc.index[(wc.index >= "2017-06-01") & (wc.index <= "2026-12-11")])
    d2i = {d: i for i, d in enumerate(cal)}
    s2i = {s: i for i, s in enumerate(syms)}
    q_min = np.full((len(cal), N), np.nan, dtype=np.float64)
    q_max = np.full((len(cal), N), np.nan, dtype=np.float64)
    e_min = np.full((len(cal), N), np.nan, dtype=np.float64)
    for td, ss, is_e, qr in zip(qw_df["trade_date"], qw_df["symbols"], qw_df["is_earnings"], qw_df["qwen_raw"]):
        ti = d2i.get(td)
        if ti is None:
            continue
        sc = float(qr)
        for s in str(ss).split("|"):
            si = s2i.get(s)
            if si is None:
                continue
            if np.isnan(q_min[ti, si]) or sc < q_min[ti, si]:
                q_min[ti, si] = sc
            if np.isnan(q_max[ti, si]) or sc > q_max[ti, si]:
                q_max[ti, si] = sc
            if is_e and (np.isnan(e_min[ti, si]) or sc < e_min[ti, si]):
                e_min[ti, si] = sc
    cidx = cal.get_indexer(dates_all)
    qw_min5 = pd.DataFrame(q_min, index=cal).rolling(5, min_periods=1).min().to_numpy()[cidx]
    qw_max5 = pd.DataFrame(q_max, index=cal).rolling(5, min_periods=1).max().to_numpy()[cidx]
    qw_emin5 = pd.DataFrame(e_min, index=cal).rolling(5, min_periods=1).min().to_numpy()[cidx]

    f_qw_ok = np.isnan(qw_min5) | (qw_min5 >= -0.30)
    f_short_ok = np.isnan(qw_max5) | (qw_max5 <= 0.30)
    f_earn_ok = np.isnan(qw_emin5) | (qw_emin5 >= -0.30)
    all_true = np.ones((T, N), dtype=bool)

    z_r3 = _cs_rank_z(-ret_3d)
    z_r5 = _cs_rank_z(-mom_5d)
    z_intra = _cs_rank_z(-intra_1d)
    z_vwap5 = np.where(valid_u, np.nan_to_num(_cs_rank_z(-vwap5), nan=0.0), np.nan)
    z_sm5 = np.where(valid_u, np.nan_to_num(_cs_rank_z(-sm5), nan=0.0), np.nan)

    sig_s1 = 0.50 * z_r3 + 0.50 * z_r5
    sig_s3 = 0.30 * z_r3 + 0.30 * z_r5 + 0.15 * z_intra + 0.10 * z_vwap5 + 0.15 * z_sm5

    def _pad(m: np.ndarray, fill_val: Any = np.nan) -> np.ndarray:
        out = np.full((T_full, N), fill_val, dtype=m.dtype)
        out[:end_idx] = m
        return out

    vol20_full = _pad(vol20_s, 0.30)
    exec_open_valid_full = _pad(exec_open_valid_s, False)
    exec_close_valid_full = _pad(exec_close_valid_s, False)

    # Frozen IS-selected candidates for Morph 1 and Morph 2
    specs = [
        # (name, scores, l_allow, s_allow, mode, hedge_etf, k, rf, buf, inv_vol, gross_scale)
        ("M1_LS_Rev35_QwSym", sig_s1, f_qw_ok, f_short_ok, "ls_neutral", "SPY", 20, 5, 15, False, 0.75),
        ("M1_LS_RevM5_QwEarn", sig_s3, f_earn_ok, all_true, "ls_neutral", "SPY", 20, 5, 15, False, 0.75),
        ("M2_IWM_Rev35_iv_QwE", sig_s1, f_earn_ok, all_true, "long_etf_hedge", "IWM", 20, 5, 25, True, 1.00),
        ("M2_IWM_RevM5_QwE", sig_s3, f_earn_ok, all_true, "long_etf_hedge", "IWM", 20, 5, 15, False, 1.00),
        ("M2_SPY_Rev35_iv_QwE", sig_s1, f_earn_ok, all_true, "long_etf_hedge", "SPY", 20, 5, 25, True, 1.00),
    ]

    windows = [
        ("IS_2018_2022", "20180102", "20221230"),
        ("OOS_2023_2026", "20230103", "20261211"),
        ("POST_2025_2026", "20250102", "20261211"),
        ("FULL_9Y_2018_2026", "20180102", "20261211"),
    ]

    records = []
    full_ret_12bp: dict[str, pd.Series] = {}
    full_ret_6bp: dict[str, pd.Series] = {}

    for wname, s_d, e_d in windows:
        print(f"\n================ STAGE 1B WHOLE-SHARE IB ENGINE: {wname} ({s_d}~{e_d}) ================")
        print(
            f"{'Candidate':<22} | {'Deal':<5} | {'Slip':>4} | {'CAGR':>7} | {'Total':>8} | {'Sharpe':>6} | {'MaxDD':>7} | {'Calmar':>6} | {'IB_Fees':>8} | {'2020':>7} | {'2022':>7} | {'2025':>7}"
        )
        print("-" * 124)
        for name, sm, la, sa, md, hetf, k, rf, buf, iv, gs in specs:
            deals = [("open", 6.0), ("open", 12.0)]
            if wname == "FULL_9Y_2018_2026":
                deals.append(("close", 12.0))
            for dp, slip in deals:
                res = execute_short_rev_whole_share(
                    bundle, _pad(sm, np.nan), vol20_full, _pad(la, False), _pad(sa, False),
                    mode=md, hedge_etf=hetf, k=k, rebal_freq=rf, buffer=buf, inv_vol_w=iv,
                    gross_scale=gs, start_date=s_d, end_date=e_d, slippage_bps=slip, deal_price=dp,
                    exec_valid=(exec_close_valid_full if dp == "close" else exec_open_valid_full),
                )
                m = res["metrics"]
                yr = res["yearly_returns"]
                print(
                    f"{name:<22} | {dp:<5} | {slip:3.0f}bp | {m['cagr']*100:+6.2f}% | {m['total_return']*100:+7.1f}% | "
                    f"{m['sharpe']:+6.2f} | {-m['max_drawdown']*100:+6.2f}% | {m['calmar']:6.2f} | "
                    f"${res['ib_fees']:>7,.0f} | {yr.get('2020',0)*100:+6.1f}% | {yr.get('2022',0)*100:+6.1f}% | {yr.get('2025',0)*100:+6.1f}%"
                )
                records.append({
                    "window": wname, "candidate": name, "mode": md, "deal_price": dp, "slippage_bps": slip,
                    "cagr": m["cagr"], "total_return": m["total_return"], "sharpe": m["sharpe"],
                    "max_drawdown": m["max_drawdown"], "calmar": m["calmar"], "ib_fees": res["ib_fees"],
                    "n_trades": res["n_trades"], "yearly_returns": yr,
                })
                if wname == "FULL_9Y_2018_2026" and dp == "open":
                    if slip == 12.0:
                        full_ret_12bp[name] = res["net_ret"]
                    elif slip == 6.0:
                        full_ret_6bp[name] = res["net_ret"]

    # --- GATE 2 & GATE 3 AUDIT: Correlation & Portfolio Combination with US Apex ---
    print("\n================ GATE 2 & 3 AUDIT: CORRELATION & PORTFOLIO COMBO vs US APEX (FULL 9Y, 12bp) ================")
    apex_pure = _combo_metrics(apex_ret, apex_ret, mode="fixed", w_b=0.0)
    print(f"Pure US Apex (A1_5seed 5bp): CAGR={apex_pure['cagr']*100:+.2f}%, Sharpe={apex_pure['sharpe']:+.2f}, MaxDD={apex_pure['max_dd']*100:+.2f}%, Calmar={apex_pure['calmar']:.2f}")
    print(f"{'Candidate (12bp)':<22} | {'rho_9Y':>6} | {'2020-03':>7} | {'2022':>6} | {'2025Q1':>6} | {'RP60 CAGR/Sh/DD/Cal':>28} | {'80/20 CAGR/Sh/DD/Cal':>28}")
    print("-" * 116)
    gate_summary = {}
    for name, sr in full_ret_12bp.items():
        df_c = pd.DataFrame({"apex": apex_ret, "sr": sr}).dropna()
        rho_all = float(df_c["apex"].corr(df_c["sr"]))
        rho_2003 = float(df_c.loc["2020-03-01":"2020-03-31", "apex"].corr(df_c.loc["2020-03-01":"2020-03-31", "sr"]))
        rho_2022 = float(df_c.loc["2022-01-01":"2022-12-31", "apex"].corr(df_c.loc["2022-01-01":"2022-12-31", "sr"]))
        rho_25q1 = float(df_c.loc["2025-01-01":"2025-03-31", "apex"].corr(df_c.loc["2025-01-01":"2025-03-31", "sr"]))
        rp = _combo_metrics(apex_ret, sr, mode="rp60")
        fx = _combo_metrics(apex_ret, sr, mode="fixed", w_b=0.20)
        print(
            f"{name:<22} | {rho_all:+6.3f} | {rho_2003:+7.3f} | {rho_2022:+6.3f} | {rho_25q1:+6.3f} | "
            f"{rp['cagr']*100:+5.2f}%/{rp['sharpe']:+.2f}/{rp['max_dd']*100:+5.1f}%/{rp['calmar']:.2f} | "
            f"{fx['cagr']*100:+5.2f}%/{fx['sharpe']:+.2f}/{fx['max_dd']*100:+5.1f}%/{fx['calmar']:.2f}"
        )
        gate_summary[name] = {
            "rho_9y": rho_all, "rho_2020_03": rho_2003, "rho_2022": rho_2022, "rho_2025_q1": rho_25q1,
            "rp60": rp, "fixed_80_20": fx,
        }

    # Also print Gate 2 & 3 at 6bp (1x slippage) for transparency
    print("\n================ GATE 2 & 3 REFERENCE AT 6bp (1x SLIPPAGE) ================")
    for name, sr in full_ret_6bp.items():
        df_c = pd.DataFrame({"apex": apex_ret, "sr": sr}).dropna()
        rho_all = float(df_c["apex"].corr(df_c["sr"]))
        rp = _combo_metrics(apex_ret, sr, mode="rp60")
        fx = _combo_metrics(apex_ret, sr, mode="fixed", w_b=0.20)
        print(
            f"{name:<22} | rho={rho_all:+.3f} | RP60: {rp['cagr']*100:+5.2f}%/{rp['sharpe']:+.2f}/{rp['max_dd']*100:+5.1f}%/{rp['calmar']:.2f} | "
            f"80/20: {fx['cagr']*100:+5.2f}%/{fx['sharpe']:+.2f}/{fx['max_dd']*100:+5.1f}%/{fx['calmar']:.2f}"
        )

    pd.DataFrame(full_ret_12bp).to_parquet(OUT_DIR / "stage1b_short_rev_returns_12bp.parquet")
    pd.DataFrame(full_ret_6bp).to_parquet(OUT_DIR / "stage1b_short_rev_returns_6bp.parquet")
    (OUT_DIR / "stage1b_eval_results.json").write_text(
        json.dumps({"backtests": records, "gates_12bp": gate_summary, "apex_pure": apex_pure}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\n[Stage 1B DONE] in {time.time()-t0:.1f}s -> saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
