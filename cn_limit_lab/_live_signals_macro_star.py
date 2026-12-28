"""Macro Core5 T+0 ETF and STAR C3 K6 Catalyst signal builders and exporters."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import pickle
import sys
import tempfile
from typing import Any, Callable

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.append(str(_REPO_ROOT))

from cn_data_hub.v2.contract import SILVER_ETF_5M_DAILY_RELPATH, read_year_shards_dedup_pandas
from cn_data_hub.v2.legacy_views import project_star_picker_view
from cn_data_hub.v2.query import HubStore
from cn_limit_lab._live_signals_common import (
    DEFAULT_HUB_ROOT,
    DEFAULT_OUT_ROOT,
    DEFAULT_STAR_MODELS_DIR,
    DEFAULT_STAR_OOF_DIR,
    ETF_CN_NAMES,
    STRATEGY_SPECS,
    _compute_raw_bar_returns_np,
    infer_cn_board_label,
    latest_hub_equity_date,
    load_security_names,
    lot_size_for_code,
    resolve_first_valid_live_score_date,
    to_qlib_code,
    to_qmt_code,
)
from cn_limit_lab._live_signals_io import (
    _build_daily_series_payload,
    _format_dual_metrics,
    _resolve_trades_payload_for_write,
    _write_strategy_outputs,
    build_trades_from_daily_targets,
)


def build_pure_ranked_daily_signals_star(
    *,
    cal: pd.DatetimeIndex,
    star_cols: list[str],
    v4_cat_sig: pd.DataFrame,
    buy_elig: pd.DataFrame,
    hold_ok: pd.DataFrame,
    rc_df: pd.DataFrame,
    ind_df: pd.DataFrame,
    exp_therm: pd.Series,
    etf_choice: pd.Series,
    etfs: dict[str, pd.DataFrame],
    export_dates: list[str],
    names_map: dict[str, str] | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    """Build account-independent daily ranked signals for C3 STAR (ranked against hold_safe, full pool)."""
    dt_to_idx = {d.strftime("%Y-%m-%d"): idx for idx, d in enumerate(cal)}
    names_lookup = names_map or {}
    out_by_date: dict[str, list[dict[str, Any]]] = {}
    def_etfs_by_date: dict[str, list[dict[str, Any]]] = {}

    for dt_str in export_dates:
        t = dt_to_idx.get(dt_str)
        if t is None:
            continue
        ts = cal[t]
        sig_row = v4_cat_sig.iloc[t]
        el_row = buy_elig.iloc[t]
        hok_row = hold_ok.iloc[t]
        rc_row = rc_df.iloc[t]
        ind_row = ind_df.iloc[t]

        sc_exp = float(np.clip(exp_therm.iloc[t], 0.0, 1.0))
        def_exp = round(max(0.0, 1.0 - sc_exp), 6)
        etf_ch = str(etf_choice.iloc[t])

        # Rank against all hold_safe stocks with finite score (1:1 parity with C3 planner_cn rank_against_hold_eligible)
        ranked_hold = [
            c
            for c in star_cols
            if bool(hok_row[c]) and np.isfinite(sig_row[c]) and np.isfinite(rc_row[c]) and float(rc_row[c]) > 0
        ]
        ranked_hold.sort(key=lambda c: (-float(sig_row[c]), to_qlib_code(c)))
        rk_map = {c: i + 1 for i, c in enumerate(ranked_hold)}

        included = [
            c
            for c in star_cols
            if (bool(el_row[c]) or bool(hok_row[c])) and np.isfinite(rc_row[c]) and float(rc_row[c]) > 0
        ]
        included.sort(
            key=lambda c: (
                0 if c in rk_map else 1,
                rk_map.get(c, 10**9),
                -float(sig_row[c]) if np.isfinite(sig_row[c]) else 0.0,
                to_qlib_code(c),
            )
        )

        rows_t: list[dict[str, Any]] = []
        for c in included:
            qc = to_qlib_code(c)
            iid = int(ind_row[c]) if np.isfinite(ind_row[c]) else -1
            sc_val = round(float(sig_row[c]), 6) if np.isfinite(sig_row[c]) else None
            rows_t.append(
                {
                    "code": qc,
                    "asset_type": "stock",
                    "sleeve": "star_equity",
                    "target_weight": 0.0,
                    "score": sc_val,
                    "rank": int(rk_map.get(c, 0)),
                    "close": round(float(rc_row[c]), 2),
                    "board": infer_cn_board_label(qc, "stock"),
                    "in_open_pool": bool(el_row[c]),
                    "buy_eligible": bool(el_row[c]),
                    "hold_safe": bool(hok_row[c]),
                    "industry_id": iid,
                    "def_etf_weight": 0.0,
                }
            )

        def_list: list[dict[str, Any]] = []
        if etf_ch != "CASH" and etf_ch in etfs:
            eqc = to_qlib_code(etf_ch)
            _etf_ser = etfs[etf_ch]["raw_close"]
            _etf_hist = _etf_ser[_etf_ser.index <= ts].dropna()
            _etf_hist = _etf_hist[_etf_hist > 0]
            epx = float(_etf_hist.iloc[-1]) if (len(_etf_hist) > 0 and np.isfinite(float(_etf_hist.iloc[-1]))) else 0.0
            w_port = def_exp if def_exp > 1e-6 else 0.0
            def_list.append(
                {
                    "code": eqc,
                    "name": names_lookup.get(eqc, ETF_CN_NAMES.get(eqc, eqc)),
                    "weight_rel": 1.0,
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
                    "score": 1.0,
                    "rank": 1,
                    "close": round(epx, 3),
                    "board": "ETF",
                    "buy_eligible": True,
                    "hold_safe": True,
                    "industry_id": -1,
                    "def_etf_weight": 1.0,
                }
            )

        out_by_date[dt_str] = rows_t
        def_etfs_by_date[dt_str] = def_list

    return out_by_date, def_etfs_by_date


def export_macro_core5_t0_etf(
    *,
    hub_root: Path = DEFAULT_HUB_ROOT,
    out_root: Path = DEFAULT_OUT_ROOT,
    target_date: str | None = None,
    history_days: int = 20,
    skip_backtest: bool = False,
    names_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    from cn_limit_lab.t0_multi.run_pillar_t2_etf import (
        EtfLotSimConfig,
        ThreeFactorParams,
        build_three_factor_target_weights,
        compute_etf_raw_factors,
        run_etf_lot_backtest,
    )

    strategy_key = "macro_core5_t0_etf"
    spec = STRATEGY_SPECS[strategy_key]
    names = names_map or load_security_names(hub_root)

    hs = HubStore(hub_root)
    pool_qlib = ["SH518880", "SH513100", "SH513500", "SH513180", "SH511260"]
    pool_qmt = [to_qmt_code(c) for c in pool_qlib]

    eq_cal_tbl = hs.load_bars("equities", columns=["raw_close"], start="2019-01-02", end=target_date, as_arrow=True)
    eq_cal = pd.DatetimeIndex(sorted(pd.to_datetime(eq_cal_tbl.column("date").to_pandas()).dt.tz_localize(None).unique()))
    eff_end = target_date or eq_cal[-1].strftime("%Y-%m-%d")
    eq_cal = eq_cal[eq_cal <= pd.Timestamp(eff_end)]

    edf = hs.load_bars("etfs", codes=pool_qlib + ["SH510300"], start="2019-01-02", end=eff_end)
    assert isinstance(edf, pd.DataFrame)
    edf["date"] = pd.to_datetime(edf["date"]).dt.tz_localize(None)
    edf["qmt_code"] = edf["code"].map(to_qmt_code)
    all_qmt_codes = sorted(edf["qmt_code"].unique().tolist())

    panel_dict: dict[str, pd.DataFrame] = {}
    raw_macro_adj_df: pd.DataFrame | None = None
    raw_macro_amt_df: pd.DataFrame | None = None
    for col in ("raw_open", "raw_high", "raw_low", "raw_close", "adj_open", "adj_high", "adj_low", "adj_close", "amount_yuan", "limit_up_open", "limit_down_open"):
        piv = edf.pivot(index="date", columns="qmt_code", values=col).reindex(index=eq_cal, columns=all_qmt_codes)
        if col == "adj_close":
            raw_macro_adj_df = piv[pool_qmt].astype(np.float64)
        elif col == "amount_yuan":
            raw_macro_amt_df = piv[pool_qmt].astype(np.float64)
        if col in ("limit_up_open", "limit_down_open"):
            panel_dict[col] = piv.where(piv.notna(), False).astype(bool)
        elif col in ("amount_yuan", "raw_open", "adj_open"):
            # NEVER forward-fill ETF amount_yuan, raw_open, or adj_open (halted ETFs must retain NaN/0 turnover!)
            panel_dict[col] = piv.astype(np.float64)
        else:
            panel_dict[col] = piv.ffill().astype(np.float64)
    is_t0_map = dict.fromkeys(all_qmt_codes, True)

    etf_5m_dir = Path(hub_root).expanduser() / "silver" / SILVER_ETF_5M_DAILY_RELPATH
    if etf_5m_dir.is_dir():
        e5_df = read_year_shards_dedup_pandas(
            etf_5m_dir,
            columns=["date", "code", "causal_nav_prem_pct", "morning_halted", "m5_c_0935", "m5_amt_0935"],
            start="2019-01-02",
            end=eff_end,
        )
        if not e5_df.empty:
            e5_df["qmt_code"] = e5_df["code"].map(to_qmt_code)
            e5_df = e5_df[e5_df["qmt_code"].isin(set(all_qmt_codes))]
            if not e5_df.empty:
                panel_dict["causal_nav_prem_pct"] = (
                    e5_df.pivot(index="date", columns="qmt_code", values="causal_nav_prem_pct")
                    .reindex(index=eq_cal, columns=all_qmt_codes)
                    .astype(np.float64)
                )
                panel_dict["morning_halted"] = (
                    e5_df.pivot(index="date", columns="qmt_code", values="morning_halted")
                    .reindex(index=eq_cal, columns=all_qmt_codes)
                    .where(lambda d: d.notna(), False)
                    .astype(bool)
                )
                panel_dict["m5_c_0935"] = (
                    e5_df.pivot(index="date", columns="qmt_code", values="m5_c_0935")
                    .reindex(index=eq_cal, columns=all_qmt_codes)
                    .astype(np.float64)
                )
                panel_dict["m5_amt_0935"] = (
                    e5_df.pivot(index="date", columns="qmt_code", values="m5_amt_0935")
                    .reindex(index=eq_cal, columns=all_qmt_codes)
                    .astype(np.float64)
                )

    params = ThreeFactorParams(
        bias_n=20, momentum_day=25, slope_n=40, eff_n=20, switch_val=0.30, top_k=2, abs_filter=True, bond_floor_code=None
    )
    w_df = build_three_factor_target_weights(
        panel_dict["adj_open"], panel_dict["adj_high"], panel_dict["adj_low"], panel_dict["adj_close"],
        pool_qmt, params, use_cache=False, causal_nav_prem_pct=panel_dict.get("causal_nav_prem_pct"),
    )
    bias_df, slope_df, eff_df, _ = compute_etf_raw_factors(
        panel_dict["adj_open"][pool_qmt], panel_dict["adj_high"][pool_qmt],
        panel_dict["adj_low"][pool_qmt], panel_dict["adj_close"][pool_qmt], params,
    )

    picks_by_date: dict[str, list[dict[str, Any]]] = {}
    sc_exp_map: dict[str, float] = {}
    def_exp_map: dict[str, float] = {}
    pool_count_map: dict[str, int] = {}
    eligible_count_map: dict[str, int] = {}

    assert raw_macro_adj_df is not None and raw_macro_amt_df is not None
    _m_ret1_np, _m_roc5_np = _compute_raw_bar_returns_np(raw_macro_adj_df.to_numpy(dtype=np.float64))
    macro_ret1_df = pd.DataFrame(_m_ret1_np * 100.0, index=eq_cal, columns=pool_qmt)
    macro_roc5_df = pd.DataFrame(_m_roc5_np * 100.0, index=eq_cal, columns=pool_qmt)
    macro_amt20_df = raw_macro_amt_df.where(lambda d: d >= 0.0).rolling(20, min_periods=5).median() / 1e4

    sim_dates = [d for d in eq_cal if d >= pd.Timestamp("2020-01-02")]
    for ts in sim_dates:
        dt_str = ts.strftime("%Y-%m-%d")
        elig = [
            c for c in pool_qmt
            if np.isfinite(bias_df.at[ts, c]) and np.isfinite(slope_df.at[ts, c]) and np.isfinite(eff_df.at[ts, c])
        ]
        scores_t: dict[str, float] = {}
        if len(elig) > 1:
            for d_f, wt in [(bias_df, 0.3), (slope_df, 0.3), (eff_df, 0.4)]:
                vals = np.array([float(d_f.at[ts, c]) for c in elig], dtype=np.float64)
                mu, sd = float(vals.mean()), float(vals.std(ddof=0))
                for idx_c, c in enumerate(elig):
                    z = (vals[idx_c] - mu) / sd if sd > 1e-12 else 0.0
                    scores_t[c] = scores_t.get(c, 0.0) + wt * z
        else:
            for c in elig:
                scores_t[c] = 0.0

        ranked = sorted(pool_qmt, key=lambda c: (-scores_t.get(c, -99.0), c))
        rk_map = {c: i + 1 for i, c in enumerate(ranked)}
        rows_t: list[dict[str, Any]] = []
        tot_def = 0.0
        for c in ranked:
            qc = to_qlib_code(c)
            tw = round(float(w_df.at[ts, c]) if c in w_df.columns else 0.0, 6)
            tot_def += tw
            px = float(panel_dict["raw_close"].at[ts, c]) if np.isfinite(panel_dict["raw_close"].at[ts, c]) else 0.0
            r1 = float(macro_ret1_df.at[ts, c]) if c in macro_ret1_df.columns else float("nan")
            r5 = float(macro_roc5_df.at[ts, c]) if c in macro_roc5_df.columns else float("nan")
            a20 = float(macro_amt20_df.at[ts, c]) if c in macro_amt20_df.columns else float("nan")
            rows_t.append(
                {
                    "code": qc,
                    "asset_type": "etf",
                    "sleeve": "macro_etf",
                    "target_weight": tw,
                    "score": round(float(scores_t.get(c, -99.0)), 6),
                    "rank": rk_map[c],
                    "close": round(px, 3),
                    "ret_1d": round(r1, 2) if math.isfinite(r1) else None,
                    "ret_5d": round(r5, 2) if math.isfinite(r5) else None,
                    "amt_med20_wan": round(a20, 1) if math.isfinite(a20) else None,
                }
            )
        picks_by_date[dt_str] = rows_t
        sc_exp_map[dt_str] = 0.0
        def_exp_map[dt_str] = round(min(1.0, tot_def), 6)
        pool_count_map[dt_str] = len(pool_qmt)
        eligible_count_map[dt_str] = len(elig)

    if target_date is not None:
        export_dates = [target_date] if target_date in picks_by_date else [sim_dates[-1].strftime("%Y-%m-%d")]
    else:
        export_dates = [d.strftime("%Y-%m-%d") for d in sim_dates[-max(1, history_days) :]]

    out_dir = out_root / strategy_key
    macro_dates_all = sorted(picks_by_date.keys())
    open_df_m = panel_dict["raw_open"]
    m_open_np = open_df_m.to_numpy(dtype=np.float64)
    m_amt_np = panel_dict["amount_yuan"].to_numpy(dtype=np.float64)
    m_halt_np = panel_dict["morning_halted"].to_numpy(dtype=bool) if "morning_halted" in panel_dict else None
    m_m5_c_np = panel_dict["m5_c_0935"].to_numpy(dtype=np.float64) if "m5_c_0935" in panel_dict else None
    m_m5_a_np = panel_dict["m5_amt_0935"].to_numpy(dtype=np.float64) if "m5_amt_0935" in panel_dict else None
    m_dt_row = {d.strftime("%Y-%m-%d"): idx for idx, d in enumerate(open_df_m.index)}
    m_code_col = {to_qlib_code(c): j for j, c in enumerate(open_df_m.columns)}

    def _macro_open_px(exec_dt: str, code: str) -> float | None:
        ri = m_dt_row.get(exec_dt)
        cj = m_code_col.get(code)
        if ri is None or cj is None:
            return None
        if not (math.isfinite(float(m_amt_np[ri, cj])) and float(m_amt_np[ri, cj]) > 0.0):
            return None
        if m_halt_np is not None and bool(m_halt_np[ri, cj]):
            return None
        if m_m5_a_np is not None and math.isfinite(float(m_m5_a_np[ri, cj])) and float(m_m5_a_np[ri, cj]) <= 0.0:
            return None
        if m_m5_c_np is not None and math.isfinite(float(m_m5_c_np[ri, cj])) and float(m_m5_c_np[ri, cj]) > 0.0:
            return round(float(m_m5_c_np[ri, cj]), 3)
        v = float(m_open_np[ri, cj])
        return v if math.isfinite(v) and v > 0.0 else None

    fresh_trades = build_trades_from_daily_targets(
        strategy_key, spec, macro_dates_all, picks_by_date, sc_exp_map, def_exp_map,
        _macro_open_px, names, min_weight_delta=0.01, is_macro_etf=True,
    )
    trades_to_write = _resolve_trades_payload_for_write(out_dir, fresh_trades, skip_backtest=skip_backtest)

    bt_payload: dict[str, Any] | None = None
    if not skip_backtest or not (out_dir / "backtest_summary.json").is_file():
        bt_1x = run_etf_lot_backtest(
            panel_dict, w_df, is_t0_map,
            EtfLotSimConfig(capital=spec["default_capital"], end_date=eff_end, slip_rt_bps=10.0, min_comm=spec["min_comm"], etf_exec_time="09:36"),
        )
        bt_2x = run_etf_lot_backtest(
            panel_dict, w_df, is_t0_map,
            EtfLotSimConfig(capital=spec["default_capital"], end_date=eff_end, slip_rt_bps=20.0, min_comm=spec["min_comm"], etf_exec_time="09:36"),
        )
        csi_s = panel_dict["adj_close"]["510300.SH"] if "510300.SH" in panel_dict["adj_close"].columns else pd.Series(1.0, index=eq_cal)
        ew_macro = (1.0 + panel_dict["adj_close"][pool_qmt].pct_change().mean(axis=1).fillna(0.0)).cumprod()
        zero_sc = pd.Series(0.0, index=bt_1x["nav"].index)

        end_yr = eff_end[:4]
        w_key_full = f"2020-{end_yr}"
        w_key_oos = f"2023-{end_yr}"
        windows_out: dict[str, Any] = {}
        for w_key, w_alias, w_lbl, w_s in [
            (w_key_full, "full_from_2020", f"2020–{end_yr}（完整周期·T+0跨资产ETF整手回测）", "2020-01-02"),
            (w_key_oos, "oos_from_2023", f"2023–{end_yr}（纯样本外OOS·T+0跨资产ETF整手回测）", "2023-01-03"),
        ]:
            m1, ann1 = _format_dual_metrics(bt_1x["nav"], bt_1x["turnover"], bt_1x["exposure"], w_s, eff_end)
            m2, _ = _format_dual_metrics(bt_2x["nav"], bt_2x["turnover"], bt_2x["exposure"], w_s, eff_end)
            ser = _build_daily_series_payload(bt_1x["nav"], zero_sc, bt_1x["exposure"], csi_s, ew_macro, w_s, eff_end, is_macro_etf=True)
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
                            "10bps": {w_key: m1},
                            "20bps": {w_key: m2},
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
            "engine": "cn_data_hub_v2_etf_lot_sim",
            "default_strategy": strategy_key,
            "default_window": w_key_full,
            "default_oos_window": w_key_oos,
            "fee_model": "ETF免印花税 / 买万1.1·卖万1.1 / 默认双边滑点10bps(2x=20bps) / 100份整手",
            "windows": windows_out,
        }

    return _write_strategy_outputs(
        strategy_key, spec, export_dates, picks_by_date, sc_exp_map, def_exp_map, names, out_dir,
        model_meta={"mode": "zero_ml_three_factor_macro", "pool": pool_qlib},
        backtest_payload=bt_payload, trades_payload=trades_to_write,
        pool_count_by_date=pool_count_map, eligible_count_by_date=eligible_count_map, is_macro_etf=True,
    )


STAR_CUSTOM_FEATURES: tuple[tuple[str, str], ...] = (
    ("($open / (Ref($close, 1) + 1e-12) - 1)", "GAP_1D"),
    ("Mean($open / (Ref($close, 1) + 1e-12) - 1, 5)", "GAP_5D"),
    ("Mean($open / (Ref($close, 1) + 1e-12) - 1, 20)", "GAP_20D"),
    ("($close / ($open + 1e-12) - 1)", "INTRA_1D"),
    ("Mean($close / ($open + 1e-12) - 1, 5)", "INTRA_5D"),
    ("Mean($close / ($open + 1e-12) - 1, 20)", "INTRA_20D"),
    ("Mean(($open / (Ref($close, 1) + 1e-12) - 1) - ($close / ($open + 1e-12) - 1), 10)", "GAP_MINUS_INTRA_10D"),
    ("($close / (Ref($close, 5) + 1e-12) - 1) / (Std($close / (Ref($close, 1) + 1e-12) - 1, 5) + 1e-4)", "SHARPE_MOM_5D"),
    ("($close / (Ref($close, 20) + 1e-12) - 1) / (Std($close / (Ref($close, 1) + 1e-12) - 1, 20) + 1e-4)", "SHARPE_MOM_20D"),
    ("($close / (Ref($close, 60) + 1e-12) - 1) / (Std($close / (Ref($close, 1) + 1e-12) - 1, 60) + 1e-4)", "SHARPE_MOM_60D"),
    ("Std($close / (Ref($close, 1) + 1e-12) - 1, 5) / (Std($close / (Ref($close, 1) + 1e-12) - 1, 20) + 1e-4)", "VOL_RATIO_5_20"),
    ("Std($close / (Ref($close, 1) + 1e-12) - 1, 20) / (Std($close / (Ref($close, 1) + 1e-12) - 1, 60) + 1e-4)", "VOL_RATIO_20_60"),
    ("Log($amount + 1)", "LOG_AMT_1D"),
    ("Mean(Log($amount + 1), 20)", "LOG_AMT_20D"),
    ("$amount / (Mean($amount, 20) + 1e-12)", "AMT_SURGE_20D"),
    ("Mean($amount, 5) / (Mean($amount, 20) + 1e-12)", "AMT_TREND_5_20"),
    ("Mean($amount, 20) / (Mean($amount, 60) + 1e-12)", "AMT_TREND_20_60"),
    ("Std(Log($amount + 1), 20)", "AMT_STD_20D"),
    ("Mean(Abs($close / (Ref($close, 1) + 1e-12) - 1) / ($amount + 1.0), 10)", "AMIHUD_10D"),
    ("Mean(Abs($close / (Ref($close, 1) + 1e-12) - 1) / ($amount + 1.0), 20)", "AMIHUD_20D"),
    ("Mean(($close - $low) / ($high - $low + 1e-12), 5)", "CLV_5D"),
    ("Mean(($close - $low) / ($high - $low + 1e-12), 20)", "CLV_20D"),
    ("Mean(($high - $low) / (Ref($close, 1) + 1e-12), 5)", "AMP_5D"),
    ("Mean(($high - $low) / (Ref($close, 1) + 1e-12), 20)", "AMP_20D"),
    ("($close / ($vwap + 1e-12) - 1)", "VWAP_BIAS_1D"),
    ("Mean($close / ($vwap + 1e-12) - 1, 5)", "VWAP_BIAS_5D"),
    ("Mean($close / ($vwap + 1e-12) - 1, 20)", "VWAP_BIAS_20D"),
    ("Max($close / (Ref($close, 1) + 1e-12) - 1, 20)", "MAX_RET_20D"),
    ("Min($close / (Ref($close, 1) + 1e-12) - 1, 20)", "MIN_RET_20D"),
    ("Max($close / (Ref($close, 1) + 1e-12) - 1, 20) + Min($close / (Ref($close, 1) + 1e-12) - 1, 20)", "RET_ASYM_20D"),
)


def _score_live_star_boosters_from_hub(
    live_dates: list[pd.Timestamp],
    star_codes: list[str],
    hub_root: Path = DEFAULT_HUB_ROOT,
    star_models_dir: Path = DEFAULT_STAR_MODELS_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score `lgb_star_plus_5d.txt` & `lgb_dual20_pure_5d.txt` directly from `HubStore` via sandbox Qlib view."""
    import contextlib
    import io
    import lightgbm as lgb

    d_max = max(live_dates)
    d_start = (min(live_dates) - pd.Timedelta(days=240)).strftime("%Y-%m-%d")
    d_end = d_max.strftime("%Y-%m-%d")

    with tempfile.TemporaryDirectory(prefix="hub_v2_star_sb_") as tmp_sb:
        proj = project_star_picker_view(hub_root, start=d_start, end=d_end, out_dir=Path(tmp_sb))
        qlib_sb_dir = proj["written"]["qlib_sandbox_dir"]

        old_cwd = os.getcwd()
        old_sys_path = list(sys.path)
        try:
            # Ensure compiled `.venv` qlib (`rolling*.so`) is imported even when invoked inside an uncompiled git worktree
            clean_sp: list[str] = []
            for sp in old_sys_path:
                cand_root = Path(sp if sp else old_cwd)
                if (cand_root / "qlib" / "data" / "ops.py").is_file() and not any(
                    (cand_root / "qlib" / "data" / "_libs").glob("rolling*.so")
                ):
                    continue
                clean_sp.append(sp)
            sys.path[:] = clean_sp
            os.chdir(tmp_sb)
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                import qlib
                from qlib.constant import REG_CN
                from qlib.contrib.data.loader import Alpha158DL
                from qlib.data import D

                qlib.init(provider_uri=str(qlib_sb_dir), region=REG_CN, kernels=1)
                fields_base, names_base = Alpha158DL.get_feature_config()
                fields = list(fields_base) + [expr for expr, _ in STAR_CUSTOM_FEATURES]
                names = list(names_base) + [nm for _, nm in STAR_CUSTOM_FEATURES]
                raw_df = D.features(D.instruments("star_market"), fields, start_time=d_start, end_time=d_end)
        finally:
            os.chdir(old_cwd)
            sys.path[:] = old_sys_path

    raw_df.columns = names
    panel_df = raw_df.swaplevel().sort_index()
    panel_df.index.names = ["datetime", "instrument"]
    panel_df = panel_df.astype(np.float32)
    for col in ("ROC5", "ROC20", "AMT_SURGE_20D", "LOG_AMT_20D", "SHARPE_MOM_20D", "GAP_5D", "INTRA_5D"):
        if col in panel_df.columns:
            panel_df[f"CS_RANK_{col}"] = panel_df[col].groupby(level=0).rank(pct=True).astype(np.float32)

    pure_cols = json.loads((star_models_dir / "lgb_dual20_pure_5d_features.json").read_text(encoding="utf-8"))
    plus_cols = json.loads((star_models_dir / "lgb_star_plus_5d_features.json").read_text(encoding="utf-8"))
    bst_pure = lgb.Booster(model_file=str(star_models_dir / "lgb_dual20_pure_5d.txt"))
    bst_plus = lgb.Booster(model_file=str(star_models_dir / "lgb_star_plus_5d.txt"))

    tset = set(pd.DatetimeIndex(live_dates))
    sub = panel_df.loc[panel_df.index.get_level_values(0).isin(tset)]
    s_pure = pd.Series(bst_pure.predict(sub[pure_cols]), index=sub.index)
    s_plus = pd.Series(bst_plus.predict(sub[plus_cols]), index=sub.index)

    idx_dt = pd.DatetimeIndex(sorted(tset))
    p_pure = s_pure.unstack("instrument").reindex(index=idx_dt, columns=star_codes).astype("float32")
    p_plus = s_plus.unstack("instrument").reindex(index=idx_dt, columns=star_codes).astype("float32")
    return p_plus, p_pure


def _score_live_star_boosters_3way_from_hub(
    live_dates: list[pd.Timestamp],
    star_codes: list[str],
    hub_root: Path = DEFAULT_HUB_ROOT,
    star_models_dir: Path = DEFAULT_STAR_MODELS_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    """Score 5d boosters AND authentic `lgb_dual20_plus_20d.txt` when installed."""
    import contextlib
    import io
    import lightgbm as lgb

    d20_model_path = star_models_dir / "lgb_dual20_plus_20d.txt"
    d20_feat_path = star_models_dir / "lgb_dual20_plus_20d_features.json"
    if not (d20_model_path.is_file() and d20_feat_path.is_file()):
        p_plus, p_pure = _score_live_star_boosters_from_hub(
            live_dates, star_codes, hub_root=hub_root, star_models_dir=star_models_dir
        )
        return p_plus, p_pure, None

    d_max = max(live_dates)
    d_start = (min(live_dates) - pd.Timedelta(days=240)).strftime("%Y-%m-%d")
    d_end = d_max.strftime("%Y-%m-%d")
    with tempfile.TemporaryDirectory(prefix="hub_v2_star_sb_") as tmp_sb:
        proj = project_star_picker_view(hub_root, start=d_start, end=d_end, out_dir=Path(tmp_sb))
        qlib_sb_dir = proj["written"]["qlib_sandbox_dir"]
        old_cwd = os.getcwd()
        old_sys_path = list(sys.path)
        try:
            clean_sp: list[str] = []
            for sp in old_sys_path:
                cand_root = Path(sp if sp else old_cwd)
                if (cand_root / "qlib" / "data" / "ops.py").is_file() and not any(
                    (cand_root / "qlib" / "data" / "_libs").glob("rolling*.so")
                ):
                    continue
                clean_sp.append(sp)
            sys.path[:] = clean_sp
            os.chdir(tmp_sb)
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                import qlib
                from qlib.constant import REG_CN
                from qlib.contrib.data.loader import Alpha158DL
                from qlib.data import D

                qlib.init(provider_uri=str(qlib_sb_dir), region=REG_CN, kernels=1)
                fields_base, names_base = Alpha158DL.get_feature_config()
                fields = list(fields_base) + [expr for expr, _ in STAR_CUSTOM_FEATURES]
                names = list(names_base) + [nm for _, nm in STAR_CUSTOM_FEATURES]
                raw_df = D.features(D.instruments("star_market"), fields, start_time=d_start, end_time=d_end)
        finally:
            os.chdir(old_cwd)
            sys.path[:] = old_sys_path

    raw_df.columns = names
    panel_df = raw_df.swaplevel().sort_index()
    panel_df.index.names = ["datetime", "instrument"]
    panel_df = panel_df.astype(np.float32)
    for col in ("ROC5", "ROC20", "AMT_SURGE_20D", "LOG_AMT_20D", "SHARPE_MOM_20D", "GAP_5D", "INTRA_5D"):
        if col in panel_df.columns:
            panel_df[f"CS_RANK_{col}"] = panel_df[col].groupby(level=0).rank(pct=True).astype(np.float32)

    pure_cols = json.loads((star_models_dir / "lgb_dual20_pure_5d_features.json").read_text(encoding="utf-8"))
    plus_cols = json.loads((star_models_dir / "lgb_star_plus_5d_features.json").read_text(encoding="utf-8"))
    d20_cols = json.loads(d20_feat_path.read_text(encoding="utf-8"))
    bst_pure = lgb.Booster(model_file=str(star_models_dir / "lgb_dual20_pure_5d.txt"))
    bst_plus = lgb.Booster(model_file=str(star_models_dir / "lgb_star_plus_5d.txt"))
    bst_d20 = lgb.Booster(model_file=str(d20_model_path))

    tset = set(pd.DatetimeIndex(live_dates))
    sub = panel_df.loc[panel_df.index.get_level_values(0).isin(tset)]
    idx_dt = pd.DatetimeIndex(sorted(tset))
    p_pure = pd.Series(bst_pure.predict(sub[pure_cols]), index=sub.index).unstack("instrument").reindex(index=idx_dt, columns=star_codes).astype("float32")
    p_plus = pd.Series(bst_plus.predict(sub[plus_cols]), index=sub.index).unstack("instrument").reindex(index=idx_dt, columns=star_codes).astype("float32")
    p_d20 = pd.Series(bst_d20.predict(sub[d20_cols]), index=sub.index).unstack("instrument").reindex(index=idx_dt, columns=star_codes).astype("float32")
    return p_plus, p_pure, p_d20


def _persist_live_star_c3_preds(
    pred_df: pd.DataFrame,
    *,
    hub_root: Path,
    allow_overwrite: bool = False,
) -> Path | None:
    """Atomically persist STAR C3 live branch predictions in Append-Only mode (keep='first')."""
    if pred_df is None or pred_df.empty:
        return None
    cols = ["date", "code", "star_plus_5d", "dual20_pure_5d", "dual20_plus_20d"]
    work = pred_df.copy()
    for c in cols[2:]:
        if c not in work.columns:
            work[c] = np.nan
    work = work[cols].copy()
    work["date"] = pd.to_datetime(work["date"]).dt.tz_localize(None)
    work["code"] = work["code"].astype(str)
    for c in cols[2:]:
        work[c] = pd.to_numeric(work[c], errors="coerce").astype(np.float32)
    has_any = work[cols[2:]].notna().any(axis=1)
    work = work[has_any].copy()
    if work.empty:
        return None

    import threading
    from cn_data_hub.io import StoreLock

    out_dir = Path(hub_root).expanduser() / "models" / "star_c3_live"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "live_star_c3_preds.parquet"
    with StoreLock(out_dir, name=".live_star_c3_preds.lock", timeout_sec=60):
        if out_path.is_file():
            old_df = pd.read_parquet(out_path)
            old_df["date"] = pd.to_datetime(old_df["date"]).dt.tz_localize(None)
            old_df["code"] = old_df["code"].astype(str)
            for c in cols[2:]:
                if c not in old_df.columns:
                    old_df[c] = np.nan
                old_df[c] = pd.to_numeric(old_df[c], errors="coerce").astype(np.float32)
            if allow_overwrite:
                merged = pd.concat([old_df[cols], work], ignore_index=True).drop_duplicates(
                    subset=["date", "code"], keep="last"
                )
            else:
                # Preserve frozen per-branch values (combine_first keeps existing non-nulls, fills only missing)
                idx_old = old_df[cols].drop_duplicates(subset=["date", "code"], keep="first").set_index(["date", "code"])
                idx_new = work.drop_duplicates(subset=["date", "code"], keep="first").set_index(["date", "code"])
                merged = idx_old.combine_first(idx_new).reset_index()[cols]
        else:
            merged = work.drop_duplicates(subset=["date", "code"], keep="first")

        merged = merged.sort_values(["date", "code"], kind="mergesort").reset_index(drop=True)
        tmp_path = out_dir / f".live_star_c3_preds.{os.getpid()}.{threading.get_ident()}.tmp.parquet"
        try:
            merged.to_parquet(tmp_path, index=False, compression="zstd")
            os.replace(tmp_path, out_path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
    return out_path


def _fill_star_oof_missing_dates(
    cal: pd.DatetimeIndex,
    star_cols: list[str],
    oof_plus: pd.DataFrame,
    oof_pure: pd.DataFrame,
    oof_d20: pd.DataFrame,
    mom60_sh_all: pd.DataFrame,
    score_live_fn: Callable[[list[pd.Timestamp], list[str]], tuple[pd.DataFrame, ...]],
    *,
    eval_start: str = "2023-01-03",
    allow_d20_mom60_fallback: bool = True,
    d20_model_available: bool = False,
    diag_out: dict[str, Any] | None = None,
    first_valid_live_score_date: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Independently detect and backfill all-NaN dates for each STAR OOF branch without altering existing OOF values.

    - Whenever `d20_model_available=True` (or `allow_d20_mom60_fallback=False`), `missing_d20` is ALWAYS
      passed to `score_live_fn` even when 5d branches are already current, ensuring newly installed
      `lgb_dual20_plus_20d.txt` is invoked.
    - When `lgb_dual20_plus_20d` is absent and `missing_d20` is non-empty:
      - If `allow_d20_mom60_fallback=False`, raises `FileNotFoundError` (strict Fail-Closed).
      - If `allow_d20_mom60_fallback=True`, emits an explicit stderr `[WARN][DEGRADED]` and records
        `diag_out["degraded"] = True`, `diag_out["degraded_reasons"]`, and `diag_out["d20_fallback_dates"]`
        (and callers MUST keep those fallback dates as `NaN` in the persistent model ledger!).
    - Enforces `first_valid_live_score_date` anti-backfill hard guard when supplied.
    """
    eval_cal = cal[cal >= pd.Timestamp(eval_start)]
    if len(eval_cal) == 0 or not star_cols:
        return oof_plus, oof_pure, oof_d20

    missing_plus = list(eval_cal[~oof_plus.loc[eval_cal, star_cols].notna().any(axis=1)])
    missing_pure = list(eval_cal[~oof_pure.loc[eval_cal, star_cols].notna().any(axis=1)])
    missing_d20 = list(eval_cal[~oof_d20.loc[eval_cal, star_cols].notna().any(axis=1)])

    d20_pre_live_fallback: list[pd.Timestamp] = []
    d20_live_targets = list(missing_d20)
    if first_valid_live_score_date is not None:
        core_req_live = sorted(set(missing_plus) | set(missing_pure))
        if d20_model_available and allow_d20_mom60_fallback:
            # 20d live model has a 22-td purge window: dates < first_valid_live_score_date must NEVER
            # be back-scored by the 20d model (falling back in-memory to causal mom60_sh), while
            # >= first_valid_live_score_date uses the authentic 20d live booster.
            d20_pre_live_fallback = [d for d in missing_d20 if d < first_valid_live_score_date]
            d20_live_targets = [d for d in missing_d20 if d >= first_valid_live_score_date]
            viol = [d for d in core_req_live if d < first_valid_live_score_date]
        else:
            all_req_live = sorted(set(core_req_live) | set(missing_d20))
            viol = [d for d in all_req_live if d < first_valid_live_score_date]
        if viol:
            raise ValueError(
                f"Anti-backfill gate blocked STAR C3 live scoring for {[d.strftime('%Y-%m-%d') for d in viol[:5]]}: "
                f"earlier than first_valid_live_score_date={first_valid_live_score_date.strftime('%Y-%m-%d')}"
            )

    live_booster_dates = sorted(
        set(missing_plus)
        | set(missing_pure)
        | (set(d20_live_targets) if (d20_model_available or not allow_d20_mom60_fallback) else set())
    )

    live_d20: pd.DataFrame | None = None
    if live_booster_dates:
        res_scored = score_live_fn(live_booster_dates, star_cols)
        if len(res_scored) >= 3:
            live_plus, live_pure, live_d20 = res_scored[0], res_scored[1], res_scored[2]
        else:
            live_plus, live_pure = res_scored[0], res_scored[1]
        if missing_plus:
            idx_plus = pd.DatetimeIndex(missing_plus).intersection(live_plus.index)
            if len(idx_plus):
                oof_plus.loc[idx_plus, star_cols] = live_plus.loc[idx_plus, star_cols].astype("float32")
        if missing_pure:
            idx_pure = pd.DatetimeIndex(missing_pure).intersection(live_pure.index)
            if len(idx_pure):
                oof_pure.loc[idx_pure, star_cols] = live_pure.loc[idx_pure, star_cols].astype("float32")

    if missing_d20:
        fallback_d20_dates: list[pd.Timestamp] = list(d20_pre_live_fallback)
        if d20_live_targets:
            if live_d20 is not None and not live_d20.empty:
                idx_d20 = pd.DatetimeIndex(d20_live_targets).intersection(live_d20.index)
                if len(idx_d20):
                    oof_d20.loc[idx_d20, star_cols] = live_d20.loc[idx_d20, star_cols].astype("float32")
                unfilled_live = [d for d in d20_live_targets if d not in set(idx_d20)]
                fallback_d20_dates.extend(unfilled_live)
            else:
                fallback_d20_dates.extend(d20_live_targets)

        if fallback_d20_dates:
            if not allow_d20_mom60_fallback:
                raise FileNotFoundError(
                    "STAR C3 missing authentic lgb_dual20_plus_20d live predictions for "
                    f"{len(fallback_d20_dates)} date(s) (first={fallback_d20_dates[0].strftime('%Y-%m-%d')}); "
                    "refusing silent mom60_sh substitution."
                )
            fallback_d20_dates = sorted(set(fallback_d20_dates))
            d20_strs = [d.strftime("%Y-%m-%d") for d in fallback_d20_dates]
            print(
                f"[STAR C3][WARN][DEGRADED] lgb_dual20_plus_20d live model missing/pre-purge for {len(fallback_d20_dates)} date(s) "
                f"({d20_strs[0]}..{d20_strs[-1]}); degrading 20d branch to causal mom60_sh.",
                file=sys.stderr,
                flush=True,
            )
            if diag_out is not None:
                if eval_cal[-1] in set(fallback_d20_dates):
                    diag_out["degraded"] = True
                    reasons = list(diag_out.get("degraded_reasons") or [])
                    reasons.append("missing_lgb_dual20_plus_20d_model:fallback_to_mom60_sh")
                    diag_out["degraded_reasons"] = reasons
                diag_out["d20_fallback_dates"] = d20_strs
            idx_d20 = pd.DatetimeIndex(fallback_d20_dates).intersection(mom60_sh_all.index)
            if len(idx_d20):
                oof_d20.loc[idx_d20, star_cols] = mom60_sh_all.loc[idx_d20, star_cols].astype("float32")

    return oof_plus, oof_pure, oof_d20


def _resolve_star_c3_oof_with_ledger(
    *,
    cal: pd.DatetimeIndex,
    codes: list[str],
    star_cols: list[str],
    oof_plus: pd.DataFrame,
    oof_pure: pd.DataFrame,
    oof_d20: pd.DataFrame,
    mom60_sh_all: pd.DataFrame,
    score_live_fn: Callable[[list[pd.Timestamp], list[str]], tuple[pd.DataFrame, ...]],
    hub_root: Path,
    d20_model_available: bool,
    eval_start: str = "2023-01-03",
    allow_d20_mom60_fallback: bool = True,
    first_valid_live_score_date: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Overlay frozen Append-Only ledger, score missing dates, and persist ONLY authentic model scores.

    Critically: when `d20` degrades to `mom60_sh` (no authentic `lgb_dual20_plus_20d` model),
    `dual20_plus_20d` is written as `NaN` in `live_star_c3_preds.parquet` so:
      1. Subsequent runs still detect missing 20d model scores and keep `degraded=True`.
      2. Once `lgb_dual20_plus_20d.txt` is installed, authentic 20d scores fill those `NaN` slots
         via `combine_first` without ever overwriting already-frozen 5d scores.
    """
    frozen_c3_path = Path(hub_root).expanduser() / "models" / "star_c3_live" / "live_star_c3_preds.parquet"
    if frozen_c3_path.is_file():
        f_df = pd.read_parquet(frozen_c3_path)
        f_df["date"] = pd.to_datetime(f_df["date"]).dt.tz_localize(None)
        for col_name, target_df in (
            ("star_plus_5d", oof_plus),
            ("dual20_pure_5d", oof_pure),
            ("dual20_plus_20d", oof_d20),
        ):
            if col_name in f_df.columns:
                piv = (
                    f_df.pivot_table(index="date", columns="code", values=col_name, aggfunc="first")
                    .reindex(index=cal, columns=codes)
                    .astype("float32")
                )
                target_df.update(piv, overwrite=False)

    eval_cal_star = cal[cal >= pd.Timestamp(eval_start)]
    miss_plus_set = set(eval_cal_star[~oof_plus.loc[eval_cal_star, star_cols].notna().any(axis=1)])
    miss_pure_set = set(eval_cal_star[~oof_pure.loc[eval_cal_star, star_cols].notna().any(axis=1)])
    miss_d20_set = set(eval_cal_star[~oof_d20.loc[eval_cal_star, star_cols].notna().any(axis=1)])
    pre_missing_dates = sorted(miss_plus_set | miss_pure_set | miss_d20_set)

    diag: dict[str, Any] = {}
    oof_plus, oof_pure, oof_d20 = _fill_star_oof_missing_dates(
        cal,
        star_cols,
        oof_plus,
        oof_pure,
        oof_d20,
        mom60_sh_all,
        score_live_fn,
        eval_start=eval_start,
        allow_d20_mom60_fallback=allow_d20_mom60_fallback,
        d20_model_available=d20_model_available,
        diag_out=diag,
        first_valid_live_score_date=first_valid_live_score_date,
    )

    d20_fallback_set = set(diag.get("d20_fallback_dates") or [])
    if pre_missing_dates:
        new_rows: list[pd.DataFrame] = []
        for dt_ts in pre_missing_dates:
            dt_str = dt_ts.strftime("%Y-%m-%d")
            plus_vals = (
                oof_plus.loc[dt_ts, star_cols].to_numpy(dtype=np.float32)
                if dt_ts in miss_plus_set
                else np.full(len(star_cols), np.nan, dtype=np.float32)
            )
            pure_vals = (
                oof_pure.loc[dt_ts, star_cols].to_numpy(dtype=np.float32)
                if dt_ts in miss_pure_set
                else np.full(len(star_cols), np.nan, dtype=np.float32)
            )
            # NEVER freeze rule-proxy mom60_sh scores into the model ledger!
            d20_vals = (
                oof_d20.loc[dt_ts, star_cols].to_numpy(dtype=np.float32)
                if (dt_ts in miss_d20_set and dt_str not in d20_fallback_set)
                else np.full(len(star_cols), np.nan, dtype=np.float32)
            )
            df_d = pd.DataFrame(
                {
                    "date": dt_ts,
                    "code": star_cols,
                    "star_plus_5d": plus_vals,
                    "dual20_pure_5d": pure_vals,
                    "dual20_plus_20d": d20_vals,
                }
            )
            if df_d[["star_plus_5d", "dual20_pure_5d", "dual20_plus_20d"]].notna().any().any():
                new_rows.append(df_d)
        if new_rows:
            _persist_live_star_c3_preds(pd.concat(new_rows, ignore_index=True), hub_root=hub_root, allow_overwrite=False)

    return oof_plus, oof_pure, oof_d20, diag


def export_star_c3_k6_catalyst_etf(
    *,
    hub_root: Path = DEFAULT_HUB_ROOT,
    out_root: Path = DEFAULT_OUT_ROOT,
    target_date: str | None = None,
    history_days: int = 20,
    skip_backtest: bool = False,
    names_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    from cn_limit_lab.catalyst.hub_v2_loader import (
        build_feature_workspace_from_hub,
        load_catalyst_store_from_hub,
    )
    from cn_limit_lab.catalyst.catalyst_engine import (
        AccountSimConfig as CatAccountConfig,
        PortfolioConfig as CatPortfolioConfig,
        build_causal_defensive_etf_choice,
        build_sentiment_thermometer_exposure,
        cs_rank_pct,
        is_star_code,
        run_catalyst_lot_backtest,
    )

    strategy_key = "star_c3_k6_catalyst_etf"
    spec = STRATEGY_SPECS[strategy_key]
    names = names_map or load_security_names(hub_root)

    hs = HubStore(hub_root)
    max_hub_dt = latest_hub_equity_date(hs)
    eff_end = target_date or max_hub_dt

    c_store = load_catalyst_store_from_hub(
        truncate_end_date=eff_end, hub_root=hub_root, legacy_end_date=eff_end
    )
    # Only forward-fill ETF close prices; NEVER ffill ETF amount, raw_open, adj_open, or morning_halted!
    for ec_k, edf_v in c_store.etfs.items():
        edf_re = edf_v.reindex(c_store.cal).copy()
        for c_close in ("raw_close", "adj_close"):
            if c_close in edf_re.columns:
                edf_re[c_close] = edf_re[c_close].ffill()
        if "morning_halted" in edf_re.columns:
            edf_re["morning_halted"] = pd.Series(edf_re["morning_halted"], index=c_store.cal, dtype="boolean").fillna(False).astype(bool)
        c_store.etfs[ec_k] = edf_re

    fw = build_feature_workspace_from_hub(c_store, hub_root=hub_root, use_hub_gold_micro=False)
    cal, codes = c_store.cal, c_store.codes
    star_cols = [c for c in codes if is_star_code(c)]
    star_mask_base = pd.DataFrame(False, index=cal, columns=codes)
    star_mask_base[star_cols] = True
    star_liq30 = (
        star_mask_base
        & c_store.amount_yuan.gt(0)
        & (~c_store.is_st)
        & (c_store.listed_days >= 120)
        & (fw["amt_med20"] >= 3e7)
        & (~c_store.exact_pit_fin_risk)
    ).fillna(False)

    class _NumpyCompatUnpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str) -> Any:
            if module == "numpy._core" or module.startswith("numpy._core."):
                try:
                    return super().find_class(module, name)
                except ModuleNotFoundError:
                    mapped = "numpy.core" + module[len("numpy._core") :]
                    return super().find_class(mapped, name)
            return super().find_class(module, name)

    def _load_oof_pkl(fname: str) -> pd.DataFrame:
        fp = DEFAULT_STAR_OOF_DIR / fname
        try:
            raw_obj = pd.read_pickle(fp)
        except ModuleNotFoundError as exc:
            if "numpy._core" not in str(exc):
                raise
            with fp.open("rb") as fh:
                raw_obj = _NumpyCompatUnpickler(fh).load()
        s = raw_obj.squeeze()
        df_s = s.reset_index()
        df_s.columns = ["date", "code", "val"]
        df_s["date"] = pd.to_datetime(df_s["date"]).dt.tz_localize(None)
        piv = df_s.pivot_table(index="date", columns="code", values="val", aggfunc="last")
        return piv.reindex(index=cal, columns=codes).astype("float32")

    oof_plus = _load_oof_pkl("pred_lgb_star_plus_5d.pkl")
    oof_d20 = _load_oof_pkl("pred_lgb_dual20_plus_20d.pkl")
    oof_pure = _load_oof_pkl("pred_lgb_dual20_pure_5d.pkl")

    s_meta: dict[str, Any] = {}
    if (DEFAULT_STAR_MODELS_DIR / "model_meta.json").is_file():
        s_meta = json.loads((DEFAULT_STAR_MODELS_DIR / "model_meta.json").read_text(encoding="utf-8"))
    min_safe_star_dt = resolve_first_valid_live_score_date(s_meta)
    d20_installed = (
        (DEFAULT_STAR_MODELS_DIR / "lgb_dual20_plus_20d.txt").is_file()
        and (DEFAULT_STAR_MODELS_DIR / "lgb_dual20_plus_20d_features.json").is_file()
    )

    mom60_sh_all = (fw["roc_60"] / (fw["vol20"] * math.sqrt(252.0) + 0.05)).astype("float32")
    oof_plus, oof_pure, oof_d20, star_live_diag = _resolve_star_c3_oof_with_ledger(
        cal=cal,
        codes=codes,
        star_cols=star_cols,
        oof_plus=oof_plus,
        oof_pure=oof_pure,
        oof_d20=oof_d20,
        mom60_sh_all=mom60_sh_all,
        score_live_fn=lambda dts, cols: _score_live_star_boosters_3way_from_hub(dts, cols, hub_root=hub_root),
        hub_root=hub_root,
        d20_model_available=d20_installed,
        eval_start="2023-01-03",
        allow_d20_mom60_fallback=True,
        first_valid_live_score_date=min_safe_star_dt,
    )

    hold_ok = ((c_store.amount_yuan > 0) & (~c_store.is_st) & (~c_store.exact_pit_fin_risk)).fillna(False)
    star_hold_mask = (star_liq30 | hold_ok).fillna(False)

    p1 = cs_rank_pct(oof_plus, star_hold_mask)
    p2 = cs_rank_pct(oof_d20, star_hold_mask)
    p3 = cs_rank_pct(oof_pure, star_hold_mask)
    v4_sig = (0.55 * p1 + 0.25 * p2 + 0.20 * p3).astype("float32")

    pf = c_store.pit_feats
    cat_b = (
        0.35 * cs_rank_pct(pf["pit_roe_chg"], star_hold_mask).fillna(0.5)
        + 0.35 * cs_rank_pct(pf["pit_ocf_to_np"], star_hold_mask).fillna(0.5)
        + 0.30 * cs_rank_pct(pf["pit_np_accel"], star_hold_mask).fillna(0.5)
    ).astype("float32")
    v4_cat_sig = (0.80 * v4_sig + 0.20 * cat_b).where(v4_sig.notna()).astype("float32")
    # 顺手将最近 5 个交易日的科创板 C3 同源三模型集成 v4_sig 及 3 个子分支追加至信号健康目录
    if (
        os.environ.get("CBQ_ENV", "").lower() != "test"
        and Path(hub_root).resolve() == DEFAULT_HUB_ROOT.resolve()
        and Path(out_root).resolve() == DEFAULT_OUT_ROOT.resolve()
    ):
        try:
            from signal_health.live_scores import append_live_scores

            for dt_ts in cal[-5:]:
                row_s = v4_sig.loc[dt_ts].dropna()
                if len(row_s) >= 30:
                    day_frame = pd.DataFrame(
                        {
                            "code": row_s.index.astype(str),
                            "score": row_s.values,
                            "star_plus_5d": oof_plus.loc[dt_ts].reindex(row_s.index).values if dt_ts in oof_plus.index else np.nan,
                            "dual20_plus_20d": oof_d20.loc[dt_ts].reindex(row_s.index).values if dt_ts in oof_d20.index else np.nan,
                            "dual20_pure_5d": oof_pure.loc[dt_ts].reindex(row_s.index).values if dt_ts in oof_pure.index else np.nan,
                        }
                    )
                    append_live_scores(
                        "cn_star_c3",
                        dt_ts,
                        day_frame,
                        symbol_col="code",
                        score_col="score",
                        sub_cols=["star_plus_5d", "dual20_plus_20d", "dual20_pure_5d"],
                    )
        except Exception as exc:
            print(f"[WARN] Failed appending signal health scores for cn_star_c3: {exc}", file=sys.stderr, flush=True)
    buy_elig = (star_liq30 & v4_cat_sig.notna()).fillna(False)

    exp_therm = build_sentiment_thermometer_exposure(fw["sentiment"], mode="thermometer_weekly_panic")
    # Unified 5-day ETF anchor (2019-01-02) + <=3.0% causal NAV premium buy gate & daily safety cap
    etf_choice = build_causal_defensive_etf_choice(c_store)

    # Stateful daily target portfolio tracking (`K=6, hold_buffer=15, fixed 5d anchor matching catalyst_engine.py:1550`)
    sim_start_i = int(cal.searchsorted(pd.Timestamp("2023-01-03")))
    held_codes: list[str] = []
    picks_by_date: dict[str, list[dict[str, Any]]] = {}
    sc_exp_map: dict[str, float] = {}
    def_exp_map: dict[str, float] = {}
    pool_count_map: dict[str, int] = {}
    eligible_count_map: dict[str, int] = {}

    ind_df = c_store.industry_map
    rc_df = c_store.raw_close

    for t in range(sim_start_i, len(cal)):
        ts = cal[t]
        dt_str = ts.strftime("%Y-%m-%d")
        sig_row = v4_cat_sig.iloc[t]
        el_row = buy_elig.iloc[t]
        hok_row = hold_ok.iloc[t]
        rc_row = rc_df.iloc[t]
        ind_row = ind_df.iloc[t]

        cands = [c for c in star_cols if bool(el_row[c]) and np.isfinite(sig_row[c]) and np.isfinite(rc_row[c]) and float(rc_row[c]) > 0]
        cands.sort(key=lambda c: (-float(sig_row[c]), c))
        hold_cands = [
            c for c in star_cols
            if (bool(el_row[c]) or bool(hok_row[c])) and np.isfinite(sig_row[c]) and np.isfinite(rc_row[c]) and float(rc_row[c]) > 0
        ]
        hold_cands.sort(key=lambda c: (-float(sig_row[c]), c))
        rk_map = {c: i + 1 for i, c in enumerate(hold_cands)}

        sc_exp = float(np.clip(exp_therm.iloc[t], 0.0, 1.0))
        rem_exp = round(max(0.0, 1.0 - sc_exp), 6)
        etf_ch = str(etf_choice.iloc[t])

        if sc_exp <= 1e-6:
            held_codes = []
        elif cands:
            # Fixed trading-day anchor `(t - sim_start_i) % 5 == 0` matching catalyst_engine.py:1550
            # (eliminates rebalance phase drift after sc_exp==0 empty-exposure days!)
            do_reb = ((t - sim_start_i) % 5 == 0) or (len(held_codes) == 0)
            if do_reb:
                kept: list[str] = []
                ind_cnt: dict[int, int] = {}
                for c in held_codes:
                    if rk_map.get(c, 10**9) <= 15 and bool(hok_row[c]):
                        iid = int(ind_row[c]) if np.isfinite(ind_row[c]) else -1
                        if iid < 0 or ind_cnt.get(iid, 0) < 2:
                            kept.append(c)
                            if iid >= 0:
                                ind_cnt[iid] = ind_cnt.get(iid, 0) + 1
                kept_set = set(kept)
                for c in cands:
                    if len(kept) >= 6:
                        break
                    if c in kept_set:
                        continue
                    iid = int(ind_row[c]) if np.isfinite(ind_row[c]) else -1
                    if iid >= 0 and ind_cnt.get(iid, 0) >= 2:
                        continue
                    kept.append(c)
                    kept_set.add(c)
                    if iid >= 0:
                        ind_cnt[iid] = ind_cnt.get(iid, 0) + 1
                held_codes = kept[:6]

        rows_t: list[dict[str, Any]] = []
        slot_w = (sc_exp / float(len(held_codes))) if (sc_exp > 1e-6 and len(held_codes) > 0) else 0.0
        held_sorted = sorted(held_codes, key=lambda c: (rk_map.get(c, 9999), -float(sig_row[c]) if np.isfinite(sig_row[c]) else 0.0))
        for c in held_sorted:
            rows_t.append(
                {
                    "code": c,
                    "asset_type": "stock",
                    "sleeve": "star_equity",
                    "target_weight": round(slot_w, 6),
                    "score": round(float(sig_row[c]) if np.isfinite(sig_row[c]) else 0.0, 6),
                    "rank": int(rk_map.get(c, 999)),
                    "close": round(float(rc_row[c]), 2),
                }
            )
        held_set = set(held_codes)
        for c in cands:
            if c in held_set:
                continue
            if len(rows_t) >= 25:
                break
            rows_t.append(
                {
                    "code": c,
                    "asset_type": "stock",
                    "sleeve": "star_equity",
                    "target_weight": 0.0,
                    "score": round(float(sig_row[c]), 6),
                    "rank": int(rk_map[c]),
                    "close": round(float(rc_row[c]), 2),
                }
            )

        actual_def = 0.0
        if rem_exp > 1e-6 and etf_ch != "CASH" and etf_ch in c_store.etfs:
            epx = float(c_store.etfs[etf_ch]["raw_close"].reindex([ts]).ffill().iloc[0])
            rows_t.append(
                {
                    "code": to_qlib_code(etf_ch),
                    "asset_type": "etf",
                    "sleeve": "etf_def",
                    "target_weight": rem_exp,
                    "score": 1.0,
                    "rank": 1,
                    "close": round(epx, 3),
                }
            )
            actual_def = rem_exp

        picks_by_date[dt_str] = rows_t
        sc_exp_map[dt_str] = round(sum(float(x["target_weight"]) for x in rows_t if x["asset_type"] == "stock"), 6)
        def_exp_map[dt_str] = round(actual_def, 6)
        p_c = int(star_liq30.iloc[t].sum())
        e_c = int(buy_elig.iloc[t].sum())
        pool_count_map[dt_str] = max(p_c, e_c)
        eligible_count_map[dt_str] = e_c

    all_star_dts = sorted(picks_by_date.keys())
    if target_date is not None:
        export_dates = [target_date] if target_date in picks_by_date else [all_star_dts[-1]]
    else:
        export_dates = all_star_dts[-max(1, history_days) :]

    out_dir = out_root / strategy_key
    c_open_np = c_store.raw_open.to_numpy(dtype=np.float64)
    c_amt_np = c_store.amount_yuan.to_numpy(dtype=np.float64)
    c_m5_c_np = c_store.m5_c_0935.to_numpy(dtype=np.float64) if c_store.m5_c_0935 is not None else None
    c_m5_a_np = c_store.m5_amt_0935.to_numpy(dtype=np.float64) if c_store.m5_amt_0935 is not None else None
    c_dt_row = {d.strftime("%Y-%m-%d"): idx for idx, d in enumerate(c_store.cal)}
    c_code_col = {to_qlib_code(c): j for j, c in enumerate(c_store.raw_open.columns)}
    c_etf_open_map: dict[str, np.ndarray] = {}
    c_etf_amt_map: dict[str, np.ndarray] = {}
    c_etf_halt_map: dict[str, np.ndarray] = {}
    c_etf_m5_c_map: dict[str, np.ndarray] = {}
    c_etf_m5_a_map: dict[str, np.ndarray] = {}
    for ec_k, edf_v in c_store.etfs.items():
        q_ec = to_qlib_code(ec_k)
        if "raw_open" in edf_v.columns:
            c_etf_open_map[q_ec] = edf_v["raw_open"].to_numpy(dtype=np.float64)
        if "amount" in edf_v.columns:
            c_etf_amt_map[q_ec] = pd.to_numeric(edf_v["amount"], errors="coerce").to_numpy(dtype=np.float64)
        if "morning_halted" in edf_v.columns:
            c_etf_halt_map[q_ec] = pd.Series(edf_v["morning_halted"], dtype="boolean").fillna(False).to_numpy(dtype=bool)
        if "m5_c_0935" in edf_v.columns:
            c_etf_m5_c_map[q_ec] = pd.to_numeric(edf_v["m5_c_0935"], errors="coerce").to_numpy(dtype=np.float64)
        if "m5_amt_0935" in edf_v.columns:
            c_etf_m5_a_map[q_ec] = pd.to_numeric(edf_v["m5_amt_0935"], errors="coerce").to_numpy(dtype=np.float64)

    def _star_open_px(exec_dt: str, code: str) -> float | None:
        ri = c_dt_row.get(exec_dt)
        if ri is None:
            return None
        cj = c_code_col.get(code)
        if cj is not None:
            if not (math.isfinite(float(c_amt_np[ri, cj])) and float(c_amt_np[ri, cj]) > 0.0):
                return None
            if c_m5_a_np is not None and math.isfinite(float(c_m5_a_np[ri, cj])) and float(c_m5_a_np[ri, cj]) <= 0.0:
                return None
            if c_m5_c_np is not None and math.isfinite(float(c_m5_c_np[ri, cj])) and float(c_m5_c_np[ri, cj]) > 0.0:
                return round(float(c_m5_c_np[ri, cj]), 2)
            v = float(c_open_np[ri, cj])
            return v if math.isfinite(v) and v > 0.0 else None
        earr = c_etf_open_map.get(code)
        if earr is not None and ri < len(earr):
            eamt = c_etf_amt_map.get(code)
            if eamt is not None and not (math.isfinite(float(eamt[ri])) and float(eamt[ri]) > 0.0):
                return None
            ehalt = c_etf_halt_map.get(code)
            if ehalt is not None and bool(ehalt[ri]):
                return None
            em5a = c_etf_m5_a_map.get(code)
            if em5a is not None and math.isfinite(float(em5a[ri])) and float(em5a[ri]) <= 0.0:
                return None
            em5c = c_etf_m5_c_map.get(code)
            if em5c is not None and math.isfinite(float(em5c[ri])) and float(em5c[ri]) > 0.0:
                return round(float(em5c[ri]), 3)
            v = float(earr[ri])
            return v if math.isfinite(v) and v > 0.0 else None
        return None

    fresh_trades = build_trades_from_daily_targets(
        strategy_key, spec, all_star_dts, picks_by_date, sc_exp_map, def_exp_map,
        _star_open_px, names, min_weight_delta=0.01, is_macro_etf=False,
    )
    trades_to_write = _resolve_trades_payload_for_write(out_dir, fresh_trades, skip_backtest=skip_backtest)

    bt_payload: dict[str, Any] | None = None
    if not skip_backtest or not (out_dir / "backtest_summary.json").is_file():
        pcfg = CatPortfolioConfig(top_k=6, n_drop=2, hold_thresh=5, rebal_freq=5, max_per_ind=2, hold_buffer=15, ew_harvest_band=0.25)
        bt_1x = run_catalyst_lot_backtest(
            c_store, v4_cat_sig, buy_elig, hold_ok, pcfg,
            CatAccountConfig(
                capital=spec["default_capital"], start_date="2023-01-03", end_date=eff_end,
                slip_rt_bps=30.0, min_comm=spec["min_comm"], stock_exec_time="09:38", etf_exec_time="09:38",
            ),
            exp_therm, etf_choice,
        )
        bt_2x = run_catalyst_lot_backtest(
            c_store, v4_cat_sig, buy_elig, hold_ok, pcfg,
            CatAccountConfig(
                capital=spec["default_capital"], start_date="2023-01-03", end_date=eff_end,
                slip_rt_bps=60.0, min_comm=spec["min_comm"], stock_exec_time="09:38", etf_exec_time="09:38",
            ),
            exp_therm, etf_choice,
        )
        d1 = bt_1x["daily"]
        d2 = bt_2x["daily"]
        star_ew_ret = c_store.adj_close[star_cols].pct_change(fill_method=None).mean(axis=1).fillna(0.0)
        star_ew_nav = (1.0 + star_ew_ret).cumprod()
        csi_s = c_store.benchmarks["SH000300"] if "SH000300" in c_store.benchmarks.columns else star_ew_nav

        m1, ann1 = _format_dual_metrics(d1["nav"], d1["turnover"], d1["exposure"], "2023-01-03", eff_end)
        m2, _ = _format_dual_metrics(d2["nav"], d2["turnover"], d2["exposure"], "2023-01-03", eff_end)
        ser = _build_daily_series_payload(d1["nav"], d1["stock_exposure"], d1["def_exposure"], csi_s, star_ew_nav, "2023-01-03", eff_end)

        end_yr = eff_end[:4]
        w_key_2023 = f"2023-{end_yr}"
        w_key_2020 = f"2020-{end_yr}"
        win_obj = {
            "label": f"2023–{end_yr}（8折严格无泄露OOS+实盘延伸·200+1股整手回测）",
            "start_date": "2023-01-03",
            "end_date": eff_end,
            "strategies": {
                strategy_key: {
                    "meta": spec,
                    "metrics": m1,
                    "annual": ann1,
                    "slippage_stress": {
                        "rt_30bps": m1,
                        "rt_60bps": m2,
                        "30bps": {w_key_2023: m1, w_key_2020: m1},
                        "60bps": {w_key_2023: m2, w_key_2020: m2},
                        "1x": m1,
                        "2x": m2,
                    },
                    "trade_count": int(fresh_trades["total"]),
                    "series": ser,
                }
            },
        }
        bt_payload = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "engine": "cn_data_hub_v2_star_lot_sim",
            "universe": "star_market (SH688* 200+1sh exact lots, ADV>=30M)",
            "oos_range": ["2023-01-03", eff_end],
            "default_strategy": strategy_key,
            "default_window": w_key_2023,
            "default_oos_window": w_key_2023,
            "fee_model": "买万1.1(最低5元) / 股票卖万6.1 / ETF免印花税 / 股票30bps·ETF10bps双边滑点 / 科创板200+1股整手",
            "windows": {
                w_key_2023: win_obj,
                w_key_2020: win_obj,
                "oos_from_2023": win_obj,
                "full_from_2020": win_obj,
            },
        }

    pure_star_picks_by_date, pure_star_def_etfs_by_date = build_pure_ranked_daily_signals_star(
        cal=cal,
        star_cols=star_cols,
        v4_cat_sig=v4_cat_sig,
        buy_elig=buy_elig,
        hold_ok=hold_ok,
        rc_df=rc_df,
        ind_df=ind_df,
        exp_therm=exp_therm,
        etf_choice=etf_choice,
        etfs=c_store.etfs,
        export_dates=export_dates,
        names_map=names,
    )
    pure_star_sc_exp_map = {
        dt_s: round(float(np.clip(exp_therm.iloc[c_dt_row[dt_s]], 0.0, 1.0)), 6)
        for dt_s in export_dates
        if dt_s in c_dt_row
    }
    pure_star_def_exp_map = {
        dt_s: round(
            sum(float(x.get("target_weight", 0.0)) for x in pure_star_def_etfs_by_date.get(dt_s, [])),
            6,
        )
        for dt_s in export_dates
    }

    if star_live_diag:
        s_meta = {**s_meta, **star_live_diag}
    return _write_strategy_outputs(
        strategy_key, spec, export_dates, pure_star_picks_by_date, pure_star_sc_exp_map, pure_star_def_exp_map, names, out_dir,
        model_meta=s_meta, backtest_payload=bt_payload, trades_payload=trades_to_write,
        pool_count_by_date=pool_count_map, eligible_count_by_date=eligible_count_map, is_macro_etf=False,
        signal_mode="pure_ranked_signal",
        defensive_etfs_by_date=pure_star_def_etfs_by_date,
    )


from cn_limit_lab._live_signals_stage6 import (  # noqa: E402
    DEFAULT_C4_DUAL20_CFG,
    build_c4_dual20_signal_matrices,
    build_dual20_3y_context,
    build_pure_ranked_daily_signals_dual20_c4,
    compute_blowoff_reversal_cn_mask,
    export_dual20_c4_k12_supercat_etf,
)

__all__ = [
    "DEFAULT_C4_DUAL20_CFG",
    "STAR_CUSTOM_FEATURES",
    "_fill_star_oof_missing_dates",
    "_persist_live_star_c3_preds",
    "_score_live_star_boosters_3way_from_hub",
    "_score_live_star_boosters_from_hub",
    "build_c4_dual20_signal_matrices",
    "build_dual20_3y_context",
    "build_pure_ranked_daily_signals_dual20_c4",
    "build_pure_ranked_daily_signals_star",
    "compute_blowoff_reversal_cn_mask",
    "export_dual20_c4_k12_supercat_etf",
    "export_macro_core5_t0_etf",
    "export_star_c3_k6_catalyst_etf",
]
