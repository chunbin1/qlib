"""Backtest Transformer + LightGBM ensemble scoring on dynamic CSI300 across 2023-2026 and 2020-2022."""
from __future__ import annotations

import os
import warnings
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import qlib
from qlib.backtest import backtest, executor
from qlib.constant import REG_CN
from qlib.contrib.evaluate import risk_analysis
from qlib.contrib.strategy import TopkDropoutStrategy
from qlib.data import D


def cs_zscore(s: pd.Series) -> pd.Series:
    def _z(x: pd.Series) -> pd.Series:
        std = x.std()
        if pd.isna(std) or std == 0:
            return x * 0.0
        return ((x - x.mean()) / std).clip(-3.0, 3.0)

    return s.groupby(level=0, group_keys=False).apply(_z)


def cs_rank_pct(s: pd.Series) -> pd.Series:
    return s.groupby(level=0, group_keys=False).rank(pct=True)


def run_one_bt(
    signal: pd.Series,
    start_time: str,
    end_time: str,
    topk: int = 50,
    n_drop: int = 5,
    hold_thresh: int = 1,
) -> dict:
    strategy = TopkDropoutStrategy(
        signal=signal,
        topk=topk,
        n_drop=n_drop,
        hold_thresh=hold_thresh,
    )
    exec_obj = executor.SimulatorExecutor(time_per_step="day", generate_portfolio_metrics=True)
    portfolio_metric_dict, _ = backtest(
        start_time=start_time,
        end_time=end_time,
        strategy=strategy,
        executor=exec_obj,
        benchmark="SH000300",
        account=100_000_000,
        exchange_kwargs={
            "limit_threshold": 0.095,
            "deal_price": "close",
            "open_cost": 0.00011,
            "close_cost": 0.00061,
            "min_cost": 0,
        },
    )
    report, _ = portfolio_metric_dict["1day"]
    net_ret = (report["return"] - report["cost"]).fillna(0.0)
    bench_ret = report["bench"].fillna(0.0)
    excess_ret = net_ret - bench_ret

    strat_nav = (1.0 + net_ret).cumprod()
    bench_nav = (1.0 + bench_ret).cumprod()
    mdd = float((strat_nav / strat_nav.cummax() - 1.0).min())

    ra = risk_analysis(excess_ret, freq="day")
    ann_excess = float(ra.loc["annualized_return", "risk"])
    ir = float(ra.loc["information_ratio", "risk"])
    ex_mdd = float(ra.loc["max_drawdown", "risk"])

    return {
        "tot_ret": float(strat_nav.iloc[-1] - 1.0),
        "bench_ret": float(bench_nav.iloc[-1] - 1.0),
        "ann_excess": ann_excess,
        "ir": ir,
        "mdd": mdd,
        "ex_mdd": ex_mdd,
        "turnover": float(report["turnover"].mean()),
    }


def calc_rank_ic(signal: pd.Series, label: pd.Series) -> float:
    df = pd.concat([signal.rename("s"), label.rename("y")], axis=1).dropna()
    ics = df.groupby(level=0).apply(lambda g: g["s"].corr(g["y"], method="spearman"))
    return float(ics.mean())


def main() -> None:
    qlib_dir = Path("~/.qlib/qlib_data/cn_data_csi300").expanduser()
    qlib.init(provider_uri=str(qlib_dir), region=REG_CN)

    # Dynamic CSI300 stats
    inst_lines = (qlib_dir / "instruments" / "csi300.txt").read_text(encoding="utf-8").strip().splitlines()
    codes = {l.split("\t")[0] for l in inst_lines if l.strip()}
    active_today = [l.split("\t")[0] for l in inst_lines if l.strip().endswith("2026-12-01")]
    print(f"Dynamic CSI300 pool: total unique historical stocks={len(codes)}, total intervals={len(inst_lines)}, active on 2026-12-01={len(active_today)}\n")

    windows = [
        (
            "2023-2026",
            "2023-01-01",
            "2026-11-26",
            Path("~/.qlib/models/csi300_transformer/ref_pred.pkl").expanduser(),
            Path("~/.qlib/models/csi300_lightgbm/ref_pred.pkl").expanduser(),
            Path("~/code/qlib/mlruns/800841511939606181/1e06e7f599e04a088081c7bc2cce8296/artifacts/label.pkl").expanduser(),
        ),
        (
            "2020-2022",
            "2020-01-01",
            "2022-12-30",
            Path("~/.qlib/models/csi300_transformer/ref_pred_2020_2022.pkl").expanduser(),
            Path("~/code/qlib/mlruns/800841511939606181/1821d81788f84e6db64cb021823ff0ac/artifacts/pred.pkl").expanduser(),
            Path("~/code/qlib/mlruns/800841511939606181/1821d81788f84e6db64cb021823ff0ac/artifacts/label.pkl").expanduser(),
        ),
    ]

    for win_name, s_dt, e_dt, tr_p, lgb_p, lbl_p in windows:
        tr = pd.read_pickle(tr_p).squeeze().dropna()
        lgb = pd.read_pickle(lgb_p).squeeze().dropna()
        lbl = pd.read_pickle(lbl_p).squeeze().dropna()

        common_idx = tr.index.intersection(lgb.index)
        tr = tr.loc[common_idx]
        lgb = lgb.loc[common_idx]

        tr_z, lgb_z = cs_zscore(tr), cs_zscore(lgb)
        tr_r, lgb_r = cs_rank_pct(tr), cs_rank_pct(lgb)

        signals = [
            ("Transformer (单模型)", tr, 50, 5, 1),
            ("LightGBM (单模型)", lgb, 50, 5, 1),
            ("双模型 Rank 50/50", 0.5 * tr_r + 0.5 * lgb_r, 50, 5, 1),
            ("双模型 ZScore 50/50", 0.5 * tr_z + 0.5 * lgb_z, 50, 5, 1),
            ("双模型 Rank 70/30 (偏TR)", 0.7 * tr_r + 0.3 * lgb_r, 50, 5, 1),
            ("双模型 ZScore 70/30 (偏TR)", 0.7 * tr_z + 0.3 * lgb_z, 50, 5, 1),
            ("双模型 ZScore 50/50 (最短持5天)", 0.5 * tr_z + 0.5 * lgb_z, 50, 5, 5),
            ("双模型 Rank 50/50 (Top20, Drop2)", 0.5 * tr_r + 0.5 * lgb_r, 20, 2, 1),
            ("双模型 ZScore 50/50 (Top20, Drop2)", 0.5 * tr_z + 0.5 * lgb_z, 20, 2, 1),
            ("双模型 ZScore 50/50 (Top10, Drop1)", 0.5 * tr_z + 0.5 * lgb_z, 10, 1, 1),
        ]

        print(f"=== Window: {win_name} ({s_dt} ~ {e_dt}, common rows={len(common_idx)}) ===")
        print(f"{'策略':<34} | {'总收益':>8} | {'基准':>7} | {'年化超额':>8} | {'IR':>6} | {'最大回撤':>8} | {'日均换手':>7} | {'RankIC':>7}")
        print("-" * 108)
        for name, sig, topk, ndrop, hth in signals:
            ic = calc_rank_ic(sig, lbl)
            res = run_one_bt(sig, s_dt, e_dt, topk=topk, n_drop=ndrop, hold_thresh=hth)
            print(
                f"{name:<34} | {res['tot_ret']*100:+7.2f}% | {res['bench_ret']*100:+6.2f}% | "
                f"{res['ann_excess']*100:+7.2f}% | {res['ir']:6.2f} | {res['mdd']*100:+7.2f}% | "
                f"{res['turnover']*100:6.1f}% | {ic:7.4f}"
            )
        print()


if __name__ == "__main__":
    main()
