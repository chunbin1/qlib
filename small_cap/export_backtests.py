"""[DEPRECATED — Legacy Reference] Export UI-ready micro-cap backtest_summary.json, trades_<key>.json, and rotation_summary.json.

NOTE: Small/Micro-Cap backtesting & 3-strategy rotation export have been unified natively into `cb-quant`:
  - Batch summary, trade logs & rotation export: `cbq-micro-backtest` or `POST /api/qlib-micro/backtests/run`
  - Unified CLI / backtest engine: `uv run cbq backtest run qlib_micro` (see `cb_quant/strategies/qlib_micro.py`)

This script is kept intact solely as a legacy Qlib parity reference.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from small_cap.engine import compute_metrics, load_panels, run_backtest
from small_cap.micro_recommend import load_stock_names, mirror_output_files
from small_cap.research_v1_baseline import build_buffer_weights
from small_cap.research_v2_factors import cs_rank_pct
from small_cap.research_v3_timing_and_final import build_timed_weights, load_other_strategies_2023_2026
from small_cap.research_v4_safe_k50_opt import exp_slow_trend, sim_portfolio_allocator

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "outputs" / "micro_picks"
MAIN_OUT_DIR = Path("~/code/qlib/outputs/micro_picks").expanduser()
MODEL_DIR = Path("~/.qlib/models/rolling_small_cap").expanduser()
CSI300_SUMMARY = Path("~/code/qlib/outputs/daily_picks/backtest_summary.json").expanduser()


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp, np.datetime64)):
        return str(pd.Timestamp(obj).date())
    return str(obj)


def _extract_trades(
    w_df: pd.DataFrame,
    raw_close: pd.DataFrame,
    names_map: dict[str, str],
    regime_s: pd.Series,
    start_date: str = "2020-01-02",
    end_date: str = "2026-11-26",
) -> list[dict[str, Any]]:
    exec_w = w_df.shift(1).loc[start_date:end_date].fillna(0.0)
    dw = exec_w.diff().fillna(exec_w.iloc[0])
    rc = raw_close.reindex(index=exec_w.index, columns=exec_w.columns)
    reg = regime_s.reindex(exec_w.index).ffill().fillna("bull")

    trades: list[dict[str, Any]] = []
    # Find non-zero weight changes
    nz_r, nz_c = np.where(np.abs(dw.values) > 1e-4)
    dates = exec_w.index
    cols = exec_w.columns
    for r_i, c_i in zip(nz_r, nz_c):
        val = float(dw.iat[r_i, c_i])
        dt = dates[r_i]
        code = str(cols[c_i])
        px = rc.iat[r_i, c_i]
        action = "BUY" if val > 0 else "SELL"
        rg = str(reg.iat[r_i])
        reason = "再平衡调入/加仓" if val > 0 else ("风控降仓" if rg != "bull" else "掉出缓冲/排雷卖出")
        trades.append({
            "date": dt.strftime("%Y-%m-%d"),
            "code": code,
            "name": names_map.get(code, code),
            "action": action,
            "weight_change_pct": round(abs(val) * 100.0, 2),
            "price": round(float(px), 2) if pd.notna(px) and np.isfinite(px) else None,
            "regime": rg,
            "reason": reason,
        })
    trades.sort(key=lambda x: (x["date"], 0 if x["action"] == "SELL" else 1, x["code"]), reverse=True)
    return trades


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser()
    parser.add_argument("--mirror-main", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    panels = load_panels()
    cal = panels.cal
    codes = panels.codes
    names_map = load_stock_names()

    pred_5d = pd.read_parquet(MODEL_DIR / "pred_lgb_5d.parquet")
    pred_10d = pd.read_parquet(MODEL_DIR / "pred_lgb_10d.parquet")

    trad = (panels.amount_yuan > 0) & panels.circ_mv.notna() & panels.adj_close.notna() & (~panels.is_st)
    amt_med20 = panels.amount_yuan.rolling(20, min_periods=5).median()
    elig_safe = trad & (panels.listed_days >= 1095) & (panels.raw_close >= 2.0) & (amt_med20 >= 2e7) & (~panels.pit_fin_risk)

    mc_cols = [c for c in codes if c.startswith(("SH60", "SZ00", "SZ30"))]
    mc_mask = pd.DataFrame(False, index=cal, columns=codes)
    mc_mask[mc_cols] = True
    elig_safe_mc = elig_safe & mc_mask

    mv_rk = panels.circ_mv.where(elig_safe).rank(axis=1, ascending=True, method="first")
    pool400 = elig_safe & (mv_rk <= 400)

    turn20 = panels.turn_pct.rolling(20, min_periods=5).mean()
    turn_rk_400 = cs_rank_pct(-turn20, pool400)
    ml_blend_400 = 0.5 * cs_rank_pct(pred_5d, pool400).fillna(0.5) + 0.5 * cs_rank_pct(pred_10d, pool400).fillna(0.5)
    ml_rk_400 = cs_rank_pct(ml_blend_400, pool400)

    ew_ret = panels.adj_ret.where(pool400.shift(1)).mean(axis=1).fillna(0.0)
    micro_ew = (1.0 + ew_ret).cumprod()
    ma60 = micro_ew.rolling(60, min_periods=60).mean()
    ma120 = micro_ew.rolling(120, min_periods=120).mean()
    regime_s = pd.Series("neutral", index=cal)
    regime_s[micro_ew > ma60] = "bull"
    regime_s[micro_ew <= ma120] = "bear"

    exp_slow = exp_slow_trend(micro_ew, ma_fast=60, ma_slow=120, rebal_freq=5)
    csi300_px = panels.benchmarks["SH000300"].reindex(cal).ffill()
    csi300_ret = csi300_px.pct_change().fillna(0.0)
    csi300_bull = csi300_px > csi300_px.rolling(60, min_periods=30).mean()
    def_w_csi = ((1.0 - exp_slow).clip(lower=0.0)).where(csi300_bull, 0.0)

    specs = [
        {
            "key": "micro_ml25_k50_slowrot",
            "name": "微盘ML排雷25% · Top50 · 慢均线轮动沪深300",
            "score": -panels.circ_mv,
            "elig": pool400 & (ml_rk_400 > 0.25),
            "topk": 50,
            "buf": 150,
            "freq": 5,
            "use_regime": True,
        },
        {
            "key": "micro_ml25_k30_slowrot",
            "name": "微盘ML排雷25% · Top30 · 慢均线轮动(中小资金)",
            "score": -panels.circ_mv,
            "elig": pool400 & (ml_rk_400 > 0.25),
            "topk": 30,
            "buf": 100,
            "freq": 5,
            "use_regime": True,
        },
        {
            "key": "micro_lowturn20_k50_slowrot",
            "name": "微盘低换手排雷20% · Top50 · 慢均线轮动(纯规则免ML)",
            "score": -panels.circ_mv,
            "elig": pool400 & (turn_rk_400 > 0.20),
            "topk": 50,
            "buf": 150,
            "freq": 5,
            "use_regime": True,
        },
        {
            "key": "micro_ml25_k50_full",
            "name": "微盘ML排雷25% · Top50 (满仓对照)",
            "score": -panels.circ_mv,
            "elig": pool400 & (ml_rk_400 > 0.25),
            "topk": 50,
            "buf": 150,
            "freq": 5,
            "use_regime": False,
        },
        {
            "key": "micro_safe_k20_mc",
            "name": "微盘5道硬排雷 · 主板+创业板 Top20 (50万极简)",
            "score": -panels.circ_mv,
            "elig": elig_safe_mc,
            "topk": 20,
            "buf": 70,
            "freq": 5,
            "use_regime": False,
        },
    ]

    end_dt_str = cal[-1].strftime("%Y-%m-%d")
    end_yr = end_dt_str[:4]
    w_full = f"2020-{end_yr}"
    w_oos = f"2023-{end_yr}"
    windows_cfg = {
        w_full: ("2020-01-02", end_dt_str, f"2020–{end_yr}（完整周期）"),
        "2020-2025": ("2020-01-02", "2025-12-31", "2020–2025（6年微盘牛熊）"),
        w_oos: ("2023-01-03", end_dt_str, f"2023–{end_yr}（纯样本外OOS）"),
    }

    summary: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "default_strategy": "micro_ml25_k50_slowrot",
        "default_window": w_full,
        "default_oos_window": w_oos,
        "fee_model": "买万1.1 / 卖万6.1 / 默认双边滑点30bps / 真实涨跌停停牌锁仓",
        "windows": {wk: {"label": lbl, "start_date": sd, "end_date": ed, "strategies": {}} for wk, (sd, ed, lbl) in windows_cfg.items()},
    }

    champion_bt_nav = None
    exported_files: list[Path] = []

    for sp in specs:
        key = sp["key"]
        print(f"[export] Running {key}...")
        if sp["use_regime"]:
            w_df = build_timed_weights(sp["score"], sp["elig"], exp_slow, sp["topk"], sp["buf"], sp["freq"])
            def_w = def_w_csi
            exp_micro_s = exp_slow
            exp_rot_s = def_w_csi
        else:
            w_df = build_buffer_weights(sp["score"], sp["elig"], sp["topk"], sp["buf"], sp["freq"])
            def_w = None
            exp_micro_s = pd.Series(1.0, index=cal)
            exp_rot_s = pd.Series(0.0, index=cal)

        bt30 = run_backtest(panels, w_df, slip_rt_bps=30.0, defensive_weights=def_w, defensive_ret=csi300_ret if def_w is not None else None)
        if key == "micro_ml25_k50_slowrot":
            champion_bt_nav = bt30["nav"]

        slip_stress = {}
        for sbps in [0, 20, 30, 50]:
            bt_s = bt30 if sbps == 30 else run_backtest(
                panels, w_df, slip_rt_bps=float(sbps), defensive_weights=def_w, defensive_ret=csi300_ret if def_w is not None else None
            )
            slip_stress[f"{sbps}bps"] = {
                w_full: compute_metrics(bt_s["nav"], bt_s["turnover"], bt_s["exposure"], start="2020-01-02", end=end_dt_str),
                "2020-2025": compute_metrics(bt_s["nav"], bt_s["turnover"], bt_s["exposure"], start="2020-01-02", end="2025-12-31"),
            }

        for wk, (sd, ed, _) in windows_cfg.items():
            nav_sub = bt30["nav"].loc[sd:ed]
            nav_sub = nav_sub / nav_sub.iloc[0]
            ew_sub = micro_ew.loc[sd:ed]
            ew_sub = ew_sub / ew_sub.iloc[0]
            b300 = panels.benchmarks["SH000300"].reindex(nav_sub.index).ffill()
            b300 = b300 / b300.iloc[0]
            b1000 = panels.benchmarks["SH000852"].reindex(nav_sub.index).ffill()
            b1000 = b1000 / b1000.iloc[0]
            b2000 = panels.benchmarks["SZ399303"].reindex(nav_sub.index).ffill()
            b2000 = b2000 / b2000.iloc[0]
            dd = nav_sub / nav_sub.cummax() - 1.0

            m_win = compute_metrics(bt30["nav"], bt30["turnover"], bt30["exposure"], start=sd, end=ed)
            series_list = []
            for dt in nav_sub.index:
                series_list.append({
                    "date": dt.strftime("%Y-%m-%d"),
                    "nav": round(float(nav_sub.loc[dt]), 4),
                    "micro_ew_nav": round(float(ew_sub.loc[dt]), 4),
                    "csi300_nav": round(float(b300.loc[dt]), 4),
                    "csi1000_nav": round(float(b1000.loc[dt]), 4),
                    "gz2000_nav": round(float(b2000.loc[dt]), 4),
                    "drawdown": round(float(dd.loc[dt]) * 100.0, 2),
                    "exposure": round(float(exp_micro_s.loc[dt]), 2),
                    "csi300_rot_exp": round(float(exp_rot_s.loc[dt]), 2),
                    "regime": str(regime_s.loc[dt]),
                })

            summary["windows"][wk]["strategies"][key] = {
                "meta": {"key": key, "name": sp["name"], "topk": sp["topk"], "buffer": sp["buf"], "use_regime": sp["use_regime"]},
                "metrics": m_win,
                "slippage_stress": slip_stress,
                "series": series_list,
            }

        trades_list = _extract_trades(w_df, panels.raw_close, names_map, regime_s)
        t_path = OUT_DIR / f"trades_{key}.json"
        t_path.write_text(json.dumps({"strategy": key, "count": len(trades_list), "trades": trades_list}, ensure_ascii=False, default=_json_default), encoding="utf-8")
        exported_files.append(t_path)

    summary["windows"]["full_from_2020"] = summary["windows"][w_full]
    summary["windows"]["oos_from_2023"] = summary["windows"][w_oos]
    sum_path = OUT_DIR / "backtest_summary.json"
    sum_path.write_text(json.dumps(summary, ensure_ascii=False, default=_json_default), encoding="utf-8")
    exported_files.append(sum_path)

    # --- Build rotation_summary.json (3-strategy OOS & 2-strategy full) ---
    print("[export] Building rotation_summary.json...")
    from cn_limit_lab._live_signals_common import resolve_summary_window

    csi_4y, star_4y = load_other_strategies_2023_2026()
    d_csi = json.loads(CSI300_SUMMARY.read_text(encoding="utf-8"))
    _, win_csi_7y = resolve_summary_window(d_csi, prefer="full")
    s_csi_7y = win_csi_7y["series"]
    csi_7y = pd.Series(s_csi_7y["strategies"]["rank50_top20"]["nav"], index=pd.to_datetime(s_csi_7y["dates"]), name="CSI300")

    def run_rot_window(nav_df: pd.DataFrame, is_3way: bool) -> dict[str, Any]:
        ret_df = nav_df.pct_change().fillna(0.0)
        idx = nav_df.index
        cols = list(nav_df.columns)
        n_s = len(cols)

        w_ew = pd.DataFrame(1.0 / n_s, index=idx, columns=cols)
        if is_3way:
            w_50w = pd.DataFrame({"CSI300": 0.40, "STAR": 0.30, "MicroCap": 0.30}, index=idx)
        else:
            w_50w = pd.DataFrame({"CSI300": 0.50, "MicroCap": 0.50}, index=idx)

        # Strictly causal trailing volatility (no .bfill() future lookahead; warm-up defaults to equal weight)
        rvol = ret_df.rolling(60, min_periods=20).std().shift(1).clip(lower=1e-4)
        inv_v = 1.0 / rvol
        w_rp_raw = inv_v.div(inv_v.sum(axis=1), axis=0)
        w_rp = pd.DataFrame(np.nan, index=idx, columns=cols)
        w_rp.iloc[::10] = w_rp_raw.iloc[::10]
        w_rp = w_rp.ffill().fillna(1.0 / n_s)

        mom40 = nav_df / nav_df.shift(40) - 1.0
        vol40 = ret_df.rolling(40, min_periods=15).std().clip(lower=1e-4)
        sh40 = mom40 / vol40
        w_core_rot = pd.DataFrame(np.nan, index=idx, columns=cols)
        for i in range(0, len(idx), 10):
            row_w = np.full(n_s, 0.5 / n_s)
            sc = sh40.iloc[i].values
            rm = mom40.iloc[i].values
            if np.all(np.isfinite(sc)):
                bj = int(np.argmax(sc))
                if rm[bj] > 0:
                    row_w[bj] += 0.5
            w_core_rot.iloc[i] = row_w
        w_core_rot = w_core_rot.ffill().fillna(1.0 / n_s)

        allocators = [
            ("core50_rot50_mom40", "50%底仓 + 50% 40日动量轮动（主推）", w_core_rot),
            ("risk_parity_vol60", "逆波动风险平价（低回撤）", w_rp),
            ("static_ew", "静态等权组合" if is_3way else "静态 50/50 组合", w_ew),
        ]
        if is_3way:
            allocators.append(("static_50w_40_30_30", "50万稳健静态 (40/30/30)", w_50w))

        alloc_res = {}
        nav_curves = {}
        for akey, aname, w_df_a in allocators:
            sim = sim_portfolio_allocator(ret_df, w_df_a, switch_cost_oneway=0.0015)
            alloc_res[akey] = {
                "key": akey,
                "name": aname,
                "metrics": sim["metrics"],
                "latest_weights": {c: round(float(w_df_a[c].iloc[-1]), 4) for c in cols},
            }
            nav_curves[akey] = sim["nav"]

        single_res = {}
        for c in cols:
            single_res[c] = compute_metrics(nav_df[c])

        series_out = []
        for dt in idx:
            pt = {"date": dt.strftime("%Y-%m-%d")}
            for akey, n_s_curve in nav_curves.items():
                pt[akey] = round(float(n_s_curve.loc[dt]), 4)
            for c in cols:
                pt[c] = round(float(nav_df.loc[dt, c]), 4)
            series_out.append(pt)

        # Latest signal diagnostics
        ma60_nav = nav_df.rolling(60, min_periods=30).mean()
        vol60_ann = ret_df.rolling(60, min_periods=20).std() * np.sqrt(252.0)
        vol40_ann = ret_df.rolling(40, min_periods=15).std() * np.sqrt(252.0)
        signals = {}
        for c in cols:
            signals[c] = {
                "mom40_pct": round(float(mom40[c].iloc[-1]) * 100.0, 2) if pd.notna(mom40[c].iloc[-1]) else 0.0,
                "vol40_ann_pct": round(float(vol40_ann[c].iloc[-1]) * 100.0, 2) if pd.notna(vol40_ann[c].iloc[-1]) else 0.0,
                "sharpe_mom40": round(float(sh40[c].iloc[-1]), 2) if pd.notna(sh40[c].iloc[-1]) else 0.0,
                "vol60_ann_pct": round(float(vol60_ann[c].iloc[-1]) * 100.0, 2) if pd.notna(vol60_ann[c].iloc[-1]) else 0.0,
                "above_ma60": bool(nav_df[c].iloc[-1] > ma60_nav[c].iloc[-1]),
            }

        return {
            "as_of_date": idx[-1].strftime("%Y-%m-%d"),
            "start_date": idx[0].strftime("%Y-%m-%d"),
            "end_date": idx[-1].strftime("%Y-%m-%d"),
            "strategies_included": cols,
            "correlation": ret_df.corr().round(3).to_dict(),
            "allocators": alloc_res,
            "single_strategies": single_res,
            "latest_signals": signals,
            "series": series_out,
        }

    m_4y = champion_bt_nav.reindex(csi_4y.index).ffill()
    nav_3way = pd.DataFrame({
        "CSI300": csi_4y / csi_4y.iloc[0],
        "STAR": star_4y / star_4y.iloc[0],
        "MicroCap": m_4y / m_4y.iloc[0],
    }).dropna()

    idx_2way = csi_7y.index.intersection(champion_bt_nav.index)
    nav_2way = pd.DataFrame({
        "CSI300": csi_7y.loc[idx_2way] / csi_7y.loc[idx_2way].iloc[0],
        "MicroCap": champion_bt_nav.loc[idx_2way] / champion_bt_nav.loc[idx_2way].iloc[0],
    }).dropna()

    rot_payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "switch_cost_bps_oneway": 15,
        "windows": {
            "2023-2026": run_rot_window(nav_3way, is_3way=True),
            "2020-2026": run_rot_window(nav_2way, is_3way=False),
        },
    }
    rot_path = OUT_DIR / "rotation_summary.json"
    rot_path.write_text(json.dumps(rot_payload, ensure_ascii=False, default=_json_default), encoding="utf-8")
    exported_files.append(rot_path)

    if args.mirror_main:
        copied = mirror_output_files(exported_files, MAIN_OUT_DIR)
        if copied:
            print(f"[export] Mirrored {len(copied)} files to {MAIN_OUT_DIR}")
        elif OUT_DIR.expanduser().resolve() == MAIN_OUT_DIR.expanduser().resolve():
            print(f"[export] Skipped mirroring (same directory: {MAIN_OUT_DIR})")

    print(f"[export] Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
