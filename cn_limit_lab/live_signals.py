"""Unified Production Signal & Backtest Export Engine for Hub-v2 Flagship Strategies (`cn_limit_lab.live_signals`).

CLI:
  `python -m cn_limit_lab.live_signals --strategy <key|all> [--date YYYY-MM-DD] [--history-days 20] [--skip-backtest] [--json]`

Supported Flagship Strategies (reading 100% of market/ETF/regime/PIT inputs from `/Users/lee/.qlib/hub_v2` via `HubStore`):
  1. `micro_m1_focal_k6_etf`:
     Colab Focal `Full106` Two-Stage Left-Tail MineSweep 45% + `Bot400 20M` Pure `-circ_mv` `K=6` (`PerBuf K6 B18 R5 Harv20`)
     + Two-Stage PanicBrake / V-Bottom Re-entry (`C4`) + `SH518880 / SH513100 / SH511260` Crisis-Alpha ETF sleeve.
     Uses 14-fold OOF `pred_focal_full105_oof.parquet` for `<= 2026-12-14` history and live production fold weights
     in `/Users/lee/.qlib/hub_v2/models/micro_m1_focal_live/` (`train <= 2026-11-20`, `16-td` strict purge gap) for `>= 2026-12-15`!
  2. `micro_r1_rule_k6_etf`:
     100% Zero-ML Kong Low-Attention Clean Zone (`Bot400 10M` + `HubStore` bitemporal PIT `rk_pit >= 0.20`)
     + Pure `-circ_mv` `Casc K6 D1 H5 Buf18` + `C3_PanicBrake_VBottom` + `SH518880 / SH513100 / SH511260` ETF sleeve.
  3. `macro_core5_t0_etf`:
     100% Zero-ML `CoreMacro_5__K2_S40_E20_SW30_Cash` global cross-asset T+0 ETF rotation across
     `SH518880` (Gold), `SH513100` (Nasdaq 100), `SH513500` (S&P 500), `SH513180` (Hang Seng Tech), `SH511260` (10Y CGB).
  4. `star_c3_k6_catalyst_etf`:
     STAR Market `SH688*` `K=6` (`200+1sh`, `Buf15 R5 Harv25 MaxInd2`) combining `rolling_star_v2` OOF (`<= 2026-11-26`)
     + live `/Users/lee/.qlib/models/star_picker/` boosters (`>= 2026-11-27` projected from `HubStore` via `project_star_picker_view`)
     + `HubStore` bitemporal PIT Earnings/Cash-Flow Catalyst + `SH518880 / SH513100 / SH511010` Sentiment Thermometer sleeve.

Exports per strategy to `/Users/lee/.qlib/hub_v2/live_picks/<strategy_key>/`:
  - `picks_YYYY-MM-DD.csv` (`code,name,asset_type,sleeve,target_weight,score,rank,close,lot_size,regime,stock_exposure,def_exposure`)
  - `picks_YYYY-MM-DD.meta.json`
  - `latest.json`
  - `backtest_summary.json` (`2020-2026` & `2023-2026` windows, `1x` & `2x` slippage stress, yearly breakdown, daily NAV series)
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Callable
import warnings

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
MICRO_DIR = REPO_ROOT / "cn_limit_lab" / "micro_limit"
CATALYST_DIR = REPO_ROOT / "cn_limit_lab" / "catalyst"
T0_DIR = REPO_ROOT / "cn_limit_lab" / "t0_multi"
for _p in (T0_DIR, CATALYST_DIR, MICRO_DIR, REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from cn_data_hub import io as hub_io
from cn_data_hub.v2.legacy_views import project_star_picker_view
from cn_data_hub.v2.micro_5m import MICRO_5M_CORE8_COLS
from cn_data_hub.v2.query import HubStore

DEFAULT_HUB_ROOT = Path("/Users/lee/.qlib/hub_v2")
DEFAULT_OUT_ROOT = DEFAULT_HUB_ROOT / "live_picks"
DEFAULT_M1_MODEL_DIR = DEFAULT_HUB_ROOT / "models" / "micro_m1_focal_live"
DEFAULT_M1_OOF_PQ = Path("/Users/lee/.qlib/cn_limit_lab_cache/micro_limit/pred_focal_full105_oof.parquet")
DEFAULT_STAR_MODELS_DIR = Path("/Users/lee/.qlib/models/star_picker")
DEFAULT_STAR_OOF_DIR = Path("/Users/lee/.qlib/models/rolling_star_v2")

PICKS_CSV_COLUMNS: tuple[str, ...] = (
    "code",
    "name",
    "asset_type",
    "sleeve",
    "target_weight",
    "score",
    "rank",
    "close",
    "lot_size",
    "regime",
    "stock_exposure",
    "def_exposure",
    "board",
    "buy_eligible",
    "hold_safe",
    "industry_id",
    "def_etf_weight",
    "circ_mv_yi",
    "ret_1d",
    "ret_5d",
    "amt_med20_wan",
    "turn_20d",
    "mine_rank_pct",
)

ETF_CN_NAMES: dict[str, str] = {
    "SH518880": "华安黄金ETF",
    "SH513100": "国泰纳指100ETF",
    "SH513500": "博时标普500ETF",
    "SH513180": "华泰柏瑞恒生科技ETF",
    "SH511260": "国泰上证10年期国债ETF",
    "SH511010": "国泰上证5年期国债ETF",
    "SH510300": "华泰柏瑞沪深300ETF",
    "SH510500": "南方中证500ETF",
    "SH510880": "华泰柏瑞红利ETF",
    "SH512480": "国联安半导体ETF",
    "SH512880": "国泰证券ETF",
    "SH588000": "华夏科创50ETF",
    "SZ159915": "易方达创业板ETF",
    "SZ159941": "广发纳指100ETF",
    "SZ159740": "大成恒生科技ETF",
}

STRATEGY_SPECS: dict[str, dict[str, Any]] = {
    "micro_m1_focal_k6_etf": {
        "key": "micro_m1_focal_k6_etf",
        "version": "hub_v2",
        "name": "★ 旗舰主推 · M1 A100两阶段排雷45% · K6整手 · 急刹+跨资产ETF",
        "short_label": "M1两阶段排雷45%·K6(旗舰)",
        "tagline": "旗舰主推",
        "recommended": True,
        "trainable": True,
        "default_capital": 250_000.0,
        "min_comm": 5.0,
        "topk": 6,
        "buffer_rank": 18,
        "rebalance_period": 5,
        "execution_timing": "next_open",
        "rebalance_time": "09:35",
        "defensive_mode": "etf_gold_nasdaq_bond",
        "pool_label": "真总市值安全底400(上市≥3年·ADV≥2000万)",
        "description": "Colab Full106 Focal两阶段左尾排雷剔除最差45%，在Bot400(ADV≥2000万)纯小市值选K=6(缓冲18·周度20%再平衡收割)，叠加急刹+恐慌衰竭V反状态机与黄金/纳指/十年国债ETF防守袖口。",
    },
    "micro_m2_microsoft_k6_etf": {
        "key": "micro_m2_microsoft_k6_etf",
        "version": "hub_v2",
        "name": "★ 5m排雷旗舰 · M2 MicroSoft · K6整手 · 急刹+跨资产ETF",
        "short_label": "M2 MicroSoft·5m排雷K6",
        "tagline": "5m排雷旗舰",
        "recommended": True,
        "trainable": True,
        "default_capital": 250_000.0,
        "min_comm": 5.0,
        "topk": 6,
        "buffer_rank": 18,
        "rebalance_period": 5,
        "execution_timing": "next_open",
        "rebalance_time": "09:35",
        "defensive_mode": "etf_gold_nasdaq_bond",
        "pool_label": "真总市值安全底400(上市≥3年·ADV≥2000万·5m微观排雷)",
        "description": "85% Full106 Focal日线排雷 + 15% 零ML 8因子5m微观左尾排雷塔(尾盘偷袭/爆量HHI/僵死bar/偏度/VWAP透支)，在Bot400(ADV≥2000万)剔除最差45%后选K=6(缓冲18·周度20%再平衡收割)，叠加C4急刹V反+黄金/纳指/十年国债ETF防守；当日5m覆盖<80%自动回退100% FocalMS。",
    },
    "micro_r1_rule_k6_etf": {
        "key": "micro_r1_rule_k6_etf",
        "version": "hub_v2",
        "name": "★ 零ML主推 · R1 低关注度纯规则 · K6整手 · 急刹+跨资产ETF",
        "short_label": "R1零ML低关注度·K6",
        "tagline": "零ML主推",
        "recommended": True,
        "trainable": False,
        "default_capital": 250_000.0,
        "min_comm": 5.0,
        "topk": 6,
        "buffer_rank": 18,
        "rebalance_period": 1,
        "execution_timing": "next_open",
        "rebalance_time": "09:35",
        "defensive_mode": "etf_gold_nasdaq_bond",
        "pool_label": "真总市值安全底400(上市≥3年·ADV≥1000万)",
        "description": "100%零机器学习透明规则：在Bot400过滤低换手/低波动/HubStore双时态PIT财务安全区，按最小流通市值选K=6(缓冲18)，叠加两阶段急刹+V反状态机与黄金/纳指/十年国债ETF防守袖口。",
    },
    "macro_core5_t0_etf": {
        "key": "macro_core5_t0_etf",
        "version": "hub_v2",
        "name": "★ 宏观护盾 · T2 CoreMacro5 全球跨资产 T+0 ETF 轮动",
        "short_label": "T2全球跨资产T+0轮动",
        "tagline": "宏观护盾",
        "recommended": True,
        "trainable": False,
        "default_capital": 500_000.0,
        "min_comm": 0.0,
        "topk": 2,
        "buffer_rank": 2,
        "rebalance_period": 1,
        "execution_timing": "next_open",
        "rebalance_time": "09:36",
        "defensive_mode": "macro_etf_abs_filter",
        "pool_label": "全球5大T+0跨资产ETF(黄金/纳指/标普/恒科/10Y国债·0印花税)",
        "description": "零印花税T+0全球宏观跨资产轮动(518880黄金/513100纳指/513500标普/513180恒科/511260十年国债)，三因子(乖离斜率+R²斜率+Kaufman效率)选Top2(切换迟滞0.30+绝对动量过滤)。",
    },
    "star_c3_k6_catalyst_etf": {
        "key": "star_c3_k6_catalyst_etf",
        "version": "hub_v2",
        "name": "★ 旗舰主推 · C3 科创K6整手 · PIT催化+黄金纳指防守",
        "short_label": "C3科创K6·PIT催化+ETF",
        "tagline": "旗舰主推",
        "recommended": True,
        "trainable": True,
        "default_capital": 500_000.0,
        "min_comm": 5.0,
        "topk": 6,
        "buffer_rank": 15,
        "rebalance_period": 5,
        "execution_timing": "next_open",
        "rebalance_time": "09:38",
        "defensive_mode": "etf_gold_nasdaq_thermometer",
        "pool_label": "科创板高流动池(SH688*·ADV≥3000万·200+1股整手)",
        "description": "科创板SH688*(200+1股整手)双5d异构模型融合HubStore双时态PIT盈利/现金流催化(ΔROE+OCF/NP+利润加速)，周频缓冲选K=6(单行业≤2只·缓冲15)，叠加情绪温度计与黄金/纳指/国债ETF防守。",
    },
}

ALL_STRATEGY_KEYS: tuple[str, ...] = tuple(STRATEGY_SPECS.keys())


def to_qlib_code(code: str) -> str:
    s = str(code).strip().upper()
    if "." in s:
        num, mkt = s.split(".", 1)
        return f"{mkt}{num}"
    return s


def to_qmt_code(code: str) -> str:
    s = to_qlib_code(code)
    if len(s) == 8 and s[:2] in ("SH", "SZ", "BJ"):
        return f"{s[2:]}.{s[:2]}"
    return s


def lot_size_for_code(code: str) -> int:
    q = to_qlib_code(code)
    return 200 if q.startswith(("SH688", "SH689")) else 100


def infer_cn_board_label(code: str, asset_type: str = "stock") -> str:
    """Infer standardized CN market board label from canonical or QMT security code."""
    if str(asset_type or "").strip().lower() == "etf":
        return "ETF"
    q = to_qlib_code(code)
    if q.startswith(("SH51", "SH56", "SH58", "SZ15", "SZ16")):
        return "ETF"
    if q.startswith(("SH688", "SH689")):
        return "科创板"
    if q.startswith("SZ30"):
        return "创业板"
    if q.startswith("BJ") or (len(q) == 8 and q[2:4] in ("43", "83", "87", "92")):
        return "北交所"
    if q.startswith(("SH60", "SZ00")):
        return "主板"
    return "A股"


def load_security_names(hub_root: Path = DEFAULT_HUB_ROOT) -> dict[str, str]:
    """Load Chinese names for all A-shares & ETFs (read-only)."""
    names: dict[str, str] = dict(ETF_CN_NAMES)
    for jp in (
        Path("~/.qlib/qlib_data/cn_data_full/cn_stock_names.json").expanduser(),
        Path("~/.qlib/qlib_data/cn_data_full/star_stock_names.json").expanduser(),
    ):
        if jp.is_file():
            try:
                raw = json.loads(jp.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    for k, v in raw.items():
                        qc = to_qlib_code(k)
                        if qc and v:
                            names[qc] = str(v).strip()
            except (OSError, ValueError) as exc:
                print(f"[WARN] Failed loading security names from {jp.name}: {exc}", file=sys.stderr, flush=True)
    try:
        hs = HubStore(hub_root)
        edf = hs.load_bars("etfs", columns=["name"], start="2026-01-01")
        if isinstance(edf, pd.DataFrame) and not edf.empty and "name" in edf.columns:
            for r in edf.drop_duplicates("code").itertuples(index=False):
                qc = to_qlib_code(getattr(r, "code", ""))
                nm = str(getattr(r, "name", "") or "").strip()
                if qc and nm:
                    names.setdefault(qc, nm)
    except Exception as exc:
        print(f"[WARN] Failed loading ETF names from HubStore: {exc}", file=sys.stderr, flush=True)
    return names


def classify_regime_code(stock_exp: float, def_exp: float, is_macro_etf: bool = False) -> tuple[str, str]:
    if is_macro_etf:
        if def_exp >= 0.85:
            return "bull", f"跨资产满仓进攻 ({int(round(def_exp * 100))}%)"
        if def_exp >= 0.35:
            return "neutral", f"半仓趋势防守 ({int(round(def_exp * 100))}%)"
        return "bear", "绝对动量空仓避险 (0%)"
    if stock_exp >= 0.85:
        return "bull", f"多头满仓进攻 ({int(round(stock_exp * 100))}%)"
    if stock_exp >= 0.20:
        return "neutral", f"半仓控险+ETF防守 ({int(round(stock_exp * 100))}%股 / {int(round(def_exp * 100))}%ETF)"
    if def_exp >= 0.20:
        return "bear", f"急刹避险·跨资产ETF防守 (0%股 / {int(round(def_exp * 100))}%ETF)"
    return "bear", "急刹空仓防守 (0%)"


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
    csi_w = bench_csi300.reindex(idx).ffill().bfill().astype(float)
    csi_w = csi_w / float(csi_w.iloc[0]) if len(csi_w) and float(csi_w.iloc[0]) > 0 else pd.Series(1.0, index=idx)
    mew_w = micro_ew_s.reindex(idx).ffill().bfill().astype(float)
    mew_w = mew_w / float(mew_w.iloc[0]) if len(mew_w) and float(mew_w.iloc[0]) > 0 else pd.Series(1.0, index=idx)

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


# ---------------------------------------------------------------------------
# Live Production M1 Inference (`>= 2026-12-15`) + Historical OOF Stitching
# ---------------------------------------------------------------------------


def score_live_m1_dates_from_hub(
    target_dates: list[pd.Timestamp],
    hub_root: Path = DEFAULT_HUB_ROOT,
    model_dir: Path = DEFAULT_M1_MODEL_DIR,
) -> pd.DataFrame:
    """Score `focal_minesweep_blend` on `target_dates` (`>= 2026-12-15`) in `< 1s` using live fold weights."""
    import lightgbm as lgb
    from catboost import CatBoostRegressor
    from export_live_m1_on_colab import quantize_domain_features_u8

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

    for t in range(start_i, len(cal)):
        dt_str = cal[t].strftime("%Y-%m-%d")
        sig = sc_score_np[t]
        elig = sc_elig_np[t]
        h_safe = sc_hold_np[t]
        rc = raw_close_np[t]

        cand = np.flatnonzero(elig & np.isfinite(sig) & np.isfinite(rc) & (rc > 0.0))
        ord_full = cand[np.lexsort((cand, -sig[cand]))] if len(cand) > 0 else np.empty(0, dtype=np.int64)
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


def _opt_finite_round(arr: np.ndarray | None, t: int, j: int, *, scale: float = 1.0, digits: int = 2) -> float | None:
    if arr is None:
        return None
    v = float(arr[t, j])
    if not math.isfinite(v):
        return None
    return round(v * scale, digits)


def _compute_raw_bar_returns_np(raw_adj: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute (ret1, roc5) strictly on real positive bars without forward-filling missing days."""
    arr = np.asarray(raw_adj, dtype=np.float64)
    ret1 = np.full(arr.shape, np.nan, dtype=np.float64)
    roc5 = np.full(arr.shape, np.nan, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return ret1, roc5
    for j in range(arr.shape[1]):
        col = arr[:, j]
        valid_idx = np.flatnonzero(np.isfinite(col) & (col > 0.0))
        if len(valid_idx) >= 2:
            v = col[valid_idx]
            ret1[valid_idx[1:], j] = v[1:] / v[:-1] - 1.0
        if len(valid_idx) >= 6:
            v = col[valid_idx]
            roc5[valid_idx[5:], j] = v[5:] / v[:-5] - 1.0
    return ret1, roc5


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

        buy_idx = np.flatnonzero(elig & np.isfinite(sig) & np.isfinite(rc) & (rc > 0))
        buy_order = sorted(
            (int(j) for j in buy_idx),
            key=lambda j: (-float(sig[j]), to_qlib_code(codes[j])),
        )
        buy_set = set(buy_order)

        rej_idx = np.flatnonzero(pmask & (~elig) & np.isfinite(rc) & (rc > 0))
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


# ---------------------------------------------------------------------------
# Causal Trade Ledger Extractor (`trades.json`) & `--skip-backtest` Preserver
# ---------------------------------------------------------------------------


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
            # Pure ranked signal: buy_eligible stocks by rank asc -> rejected stocks -> defensive ETFs
            rows_sorted = sorted(
                rows_raw,
                key=lambda r: (
                    0 if r["asset_type"] == "stock" else 1,
                    0 if r.get("buy_eligible", True) else 1,
                    int(r["rank"]) if int(r.get("rank") or 0) > 0 else 10**9,
                    to_qlib_code(r["code"]),
                ),
            )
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

        csv_path = out_dir / f"picks_{dt_str}.csv"
        tmp_csv = out_dir / f".picks_{dt_str}.csv.tmp"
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
                    f = float(val)
                    return f"{f:.{digits}f}" if math.isfinite(f) else ""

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
                    }
                )
        os.replace(tmp_csv, csv_path)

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
    hub_io.save_json_atomic(out_dir / "latest.json", latest_payload)
    if backtest_payload is not None:
        hub_io.save_json_atomic(out_dir / "backtest_summary.json", backtest_payload)
    return latest_payload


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
    from micro_limit_engine import cs_rank_pct_np
    from run_axis_b_hybrid import pivot_pred_col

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
    from micro_limit_engine import cs_zscore_np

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


def _persist_live_focal_preds(live_pred_df: pd.DataFrame, *, hub_root: Path) -> Path | None:
    """Atomically upsert post-OOF live FocalMS predictions for zero-ML consumers (cb-quant native backtests)."""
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

    out_dir = Path(hub_root).expanduser() / "models" / "micro_m1_focal_live"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "live_focal_preds.parquet"

    if out_path.is_file():
        try:
            old_df = pd.read_parquet(out_path, columns=req)
            old_df["date"] = pd.to_datetime(old_df["date"]).dt.tz_localize(None)
            old_df["code"] = old_df["code"].astype(str)
            old_df["focal_minesweep_blend"] = old_df["focal_minesweep_blend"].astype(np.float32)
            merged = pd.concat([old_df, clean], ignore_index=True)
        except Exception:
            merged = clean
    else:
        merged = clean

    merged = (
        merged.sort_values(["date", "code"], kind="mergesort")
        .drop_duplicates(subset=["date", "code"], keep="last")
        .reset_index(drop=True)
    )
    tmp_path = out_dir / f".live_focal_preds.{os.getpid()}.tmp.parquet"
    merged.to_parquet(tmp_path, index=False, compression="zstd")
    os.replace(tmp_path, out_path)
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
    from micro_limit_engine import (
        AccountSimConfig,
        PortfolioSpec,
        build_causal_micro_regime,
        build_eligibility_and_pools,
        build_pure_panel_factors,
        cs_rank_pct_np,
        precompute_daily_orders,
        run_account_lot_sim,
    )
    from run_axis_a_rules import build_rule_family_signals
    from run_axis_b_hybrid import pivot_pred_col
    from run_axis_c_asymmetry import build_causal_etf_sleeve_weights, overlay_twostage_panic_vbottom

    spec = STRATEGY_SPECS[strategy_key]
    names = names_map or load_security_names(hub_root)

    hs = HubStore(hub_root)
    eq_dates_tbl = hs.load_bars("equities", columns=["raw_close"], start="2026-11-01", as_arrow=True)
    max_hub_dt = pd.to_datetime(eq_dates_tbl.column("date").to_pandas()).max().strftime("%Y-%m-%d")
    eff_end = target_date or max_hub_dt

    store = shared_store if (shared_store is not None and shared_store.cal[-1].strftime("%Y-%m-%d") == eff_end) else load_fast_market_store_from_hub(
        truncate_end_date=eff_end, hub_root=hub_root, legacy_end_date=eff_end
    )
    # Forward-fill any trailing 1-day ETF close gap if ETFs haven't appended today's bar yet.
    # Cache raw (un-ffilled) adj_close & amount_yuan once before mutating so shared_store stays unpolluted
    # across M1/M2/R1 and missing-bar ETFs don't emit fake 0.00% daily returns.
    if store.etfs is not None:
        if not hasattr(store.etfs, "_raw_adj_close"):
            setattr(store.etfs, "_raw_adj_close", np.array(store.etfs.adj_close, dtype=np.float64, copy=True))
        if not hasattr(store.etfs, "_raw_amount_yuan"):
            setattr(store.etfs, "_raw_amount_yuan", np.array(store.etfs.amount_yuan, dtype=np.float64, copy=True))
        for attr in ("raw_open", "raw_close", "adj_open", "adj_close", "amount_yuan"):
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
        oof_df = pd.read_parquet(DEFAULT_M1_OOF_PQ, columns=["date", "code", "focal_minesweep_blend"])
        oof_df["date"] = pd.to_datetime(oof_df["date"]).dt.tz_localize(None)
        oof_valid_df = oof_df[np.isfinite(oof_df["focal_minesweep_blend"].to_numpy(dtype=np.float64, na_value=np.nan))]
        max_oof_dt = oof_valid_df["date"].max() if len(oof_valid_df) else pd.Timestamp("2020-01-01")
        live_dates = [d for d in store.cal if d > max_oof_dt]
        if live_dates:
            live_pred_df = score_live_m1_dates_from_hub(live_dates, hub_root=hub_root, model_dir=DEFAULT_M1_MODEL_DIR)
            _persist_live_focal_preds(live_pred_df, hub_root=hub_root)
            pred_all = pd.concat([oof_valid_df, live_pred_df], ignore_index=True)
        else:
            pred_all = oof_valid_df
        if (DEFAULT_M1_MODEL_DIR / "live_meta.json").is_file():
            model_meta = json.loads((DEFAULT_M1_MODEL_DIR / "live_meta.json").read_text(encoding="utf-8"))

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
                print(
                    f"[M2 MicroSoft][WARN] Failed loading fg_micro_5m ({exc}); falling back to 100% FocalMS.",
                    file=sys.stderr,
                    flush=True,
                )
            score_5m = build_m2_zero_ml_5m_composite(fg_5m_df, store.cal, store.codes, pools_20m["bot400"])
            sig_for_sweep, diag_5m = blend_m2_microsoft_signal(
                fms, score_5m, pools_20m["bot400"], w_daily=0.85, w_5m=0.15, min_coverage=0.80
            )
            last_idx = len(store.cal) - 1
            last_cal_str = store.cal[last_idx].strftime("%Y-%m-%d") if last_idx >= 0 else eff_end
            latest_fb = bool(diag_5m["fallback_mask"][last_idx]) if last_idx >= 0 else True
            latest_cov = float(diag_5m["coverage_by_day"][last_idx]) if last_idx >= 0 else 0.0
            recent_start = max(0, len(store.cal) - max(1, history_days))
            recent_fb_dates = [
                store.cal[i].strftime("%Y-%m-%d")
                for i in range(recent_start, len(store.cal))
                if bool(diag_5m["fallback_mask"][i])
            ]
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
        sc_np = np.where(el_np, facs["neg_mv"], np.nan).astype(np.float32)
        mine_rank_pct_np: np.ndarray | None = np.where(pm, rk_fms_raw, np.nan).astype(np.float32)
        hm_np = pools_20m["hold_safe"]
        pspec = PortfolioSpec(mode="buffer", top_k=6, hold_buffer=18, rebal_freq=5, rebal_harvest_band=0.20, rebal_harvest_freq=5)
        exp_s = overlay_twostage_panic_vbottom(
            regime_df, brake_exp=0.0, dd10_trig=-0.075, limdn_trig=0.045, breadth_trig=0.22, v_bounce_trig=0.045,
            use_rel_strength_bleed=True, bleed_exp=0.0,
        )
    else:
        sc_np, el_np = build_rule_family_signals(store, facs, pools_10m["bot400"])["R4b_KongZone_PureSize"]
        mine_rank_pct_np = None
        hm_np = pools_10m["hold_safe"]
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
            v = float(store.raw_open[ri, cj])
            return v if math.isfinite(v) and v > 0.0 else None
        ej = etf_col_map.get(code)
        if ej is not None:
            v = float(store.etfs.raw_open[ri, ej])
            return v if math.isfinite(v) and v > 0.0 else None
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
            ),
            exposure_s=exp_s, etf_target_weights_np=etf_w_np, def_stock_share_of_def=0.0, sc_pre_ord=ord_pre,
        )
        bt_2x = run_account_lot_sim(
            store=store, sc_score_np=sc_np, sc_buy_elig_np=el_np, sc_hold_elig_np=hm_np, pspec=pspec,
            cfg=AccountSimConfig(
                capital=spec["default_capital"], end_date=eff_end, min_comm=spec["min_comm"],
                sc_slip_rt_bps=60.0, def_stock_slip_rt_bps=20.0, etf_slip_rt_bps=20.0, def_mode="etf_lot",
            ),
            exposure_s=exp_s, etf_target_weights_np=etf_w_np, def_stock_share_of_def=0.0, sc_pre_ord=ord_pre,
        )
        csi_s = store.benchmarks["SH000300"] if "SH000300" in store.benchmarks.columns else pd.Series(1.0, index=store.cal)
        mew_s = regime_df["micro_ew"]

        end_yr = eff_end[:4]
        windows_out: dict[str, Any] = {}
        for w_key, w_lbl, w_s in [
            (f"2020-{end_yr}", f"2020–{end_yr}（7年完整周期·整手精确回测）", "2020-01-02"),
            (f"2023-{end_yr}", f"2023–{end_yr}（纯样本外OOS·整手精确回测）", "2023-01-03"),
        ]:
            m1, ann1 = _format_dual_metrics(bt_1x["nav"], bt_1x["turnover"], bt_1x["exposure"], w_s, eff_end)
            m2, _ = _format_dual_metrics(bt_2x["nav"], bt_2x["turnover"], bt_2x["exposure"], w_s, eff_end)
            ser = _build_daily_series_payload(bt_1x["nav"], bt_1x["sc_exposure"], bt_1x["def_exposure"], csi_s, mew_s, w_s, eff_end)
            w_trade_cnt = sum(1 for tr in fresh_trades["trades"] if w_s <= tr["date"] <= eff_end)
            windows_out[w_key] = {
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
        bt_payload = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "engine": "cn_data_hub_v2_lot_sim",
            "default_strategy": strategy_key,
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


def export_macro_core5_t0_etf(
    *,
    hub_root: Path = DEFAULT_HUB_ROOT,
    out_root: Path = DEFAULT_OUT_ROOT,
    target_date: str | None = None,
    history_days: int = 20,
    skip_backtest: bool = False,
    names_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    from run_pillar_t2_etf import (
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
            panel_dict[col] = piv.fillna(False).astype(bool)
        else:
            panel_dict[col] = piv.ffill().astype(np.float64)
    is_t0_map = dict.fromkeys(all_qmt_codes, True)

    params = ThreeFactorParams(
        bias_n=20, momentum_day=25, slope_n=40, eff_n=20, switch_val=0.30, top_k=2, abs_filter=True, bond_floor_code=None
    )
    w_df = build_three_factor_target_weights(
        panel_dict["adj_open"], panel_dict["adj_high"], panel_dict["adj_low"], panel_dict["adj_close"],
        pool_qmt, params, use_cache=False,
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
    m_dt_row = {d.strftime("%Y-%m-%d"): idx for idx, d in enumerate(open_df_m.index)}
    m_code_col = {to_qlib_code(c): j for j, c in enumerate(open_df_m.columns)}

    def _macro_open_px(exec_dt: str, code: str) -> float | None:
        ri = m_dt_row.get(exec_dt)
        cj = m_code_col.get(code)
        if ri is None or cj is None:
            return None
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
            EtfLotSimConfig(capital=spec["default_capital"], end_date=eff_end, slip_rt_bps=10.0, min_comm=spec["min_comm"]),
        )
        bt_2x = run_etf_lot_backtest(
            panel_dict, w_df, is_t0_map,
            EtfLotSimConfig(capital=spec["default_capital"], end_date=eff_end, slip_rt_bps=20.0, min_comm=spec["min_comm"]),
        )
        csi_s = panel_dict["adj_close"]["510300.SH"] if "510300.SH" in panel_dict["adj_close"].columns else pd.Series(1.0, index=eq_cal)
        ew_macro = (1.0 + panel_dict["adj_close"][pool_qmt].pct_change().mean(axis=1).fillna(0.0)).cumprod()
        zero_sc = pd.Series(0.0, index=bt_1x["nav"].index)

        end_yr = eff_end[:4]
        windows_out: dict[str, Any] = {}
        for w_key, w_lbl, w_s in [
            (f"2020-{end_yr}", f"2020–{end_yr}（7年完整周期·T+0跨资产ETF整手回测）", "2020-01-02"),
            (f"2023-{end_yr}", f"2023–{end_yr}（纯样本外OOS·T+0跨资产ETF整手回测）", "2023-01-03"),
        ]:
            m1, ann1 = _format_dual_metrics(bt_1x["nav"], bt_1x["turnover"], bt_1x["exposure"], w_s, eff_end)
            m2, _ = _format_dual_metrics(bt_2x["nav"], bt_2x["turnover"], bt_2x["exposure"], w_s, eff_end)
            ser = _build_daily_series_payload(bt_1x["nav"], zero_sc, bt_1x["exposure"], csi_s, ew_macro, w_s, eff_end, is_macro_etf=True)
            w_trade_cnt = sum(1 for tr in fresh_trades["trades"] if w_s <= tr["date"] <= eff_end)
            windows_out[w_key] = {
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
        bt_payload = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "engine": "cn_data_hub_v2_etf_lot_sim",
            "default_strategy": strategy_key,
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


def _fill_star_oof_missing_dates(
    cal: pd.DatetimeIndex,
    star_cols: list[str],
    oof_plus: pd.DataFrame,
    oof_pure: pd.DataFrame,
    oof_d20: pd.DataFrame,
    mom60_sh_all: pd.DataFrame,
    score_live_fn: Callable[[list[pd.Timestamp], list[str]], tuple[pd.DataFrame, pd.DataFrame]],
    *,
    eval_start: str = "2023-01-03",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Independently detect and backfill all-NaN dates for each STAR OOF branch without altering existing OOF values."""
    eval_cal = cal[cal >= pd.Timestamp(eval_start)]
    if len(eval_cal) == 0 or not star_cols:
        return oof_plus, oof_pure, oof_d20

    missing_plus = list(eval_cal[~oof_plus.loc[eval_cal, star_cols].notna().any(axis=1)])
    missing_pure = list(eval_cal[~oof_pure.loc[eval_cal, star_cols].notna().any(axis=1)])
    missing_d20 = list(eval_cal[~oof_d20.loc[eval_cal, star_cols].notna().any(axis=1)])

    live_booster_dates = sorted(set(missing_plus) | set(missing_pure))
    if live_booster_dates:
        live_plus, live_pure = score_live_fn(live_booster_dates, star_cols)
        if missing_plus:
            idx_plus = pd.DatetimeIndex(missing_plus).intersection(live_plus.index)
            if len(idx_plus):
                oof_plus.loc[idx_plus, star_cols] = live_plus.loc[idx_plus, star_cols].astype("float32")
        if missing_pure:
            idx_pure = pd.DatetimeIndex(missing_pure).intersection(live_pure.index)
            if len(idx_pure):
                oof_pure.loc[idx_pure, star_cols] = live_pure.loc[idx_pure, star_cols].astype("float32")

    if missing_d20:
        idx_d20 = pd.DatetimeIndex(missing_d20).intersection(mom60_sh_all.index)
        if len(idx_d20):
            oof_d20.loc[idx_d20, star_cols] = mom60_sh_all.loc[idx_d20, star_cols].astype("float32")

    return oof_plus, oof_pure, oof_d20


def export_star_c3_k6_catalyst_etf(
    *,
    hub_root: Path = DEFAULT_HUB_ROOT,
    out_root: Path = DEFAULT_OUT_ROOT,
    target_date: str | None = None,
    history_days: int = 20,
    skip_backtest: bool = False,
    names_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    import importlib.util

    # Import `cn_limit_lab/catalyst/hub_v2_loader.py` cleanly without shadowing `micro_limit/hub_v2_loader.py`
    cat_spec = importlib.util.spec_from_file_location("catalyst_hub_v2_loader", CATALYST_DIR / "hub_v2_loader.py")
    assert cat_spec is not None and cat_spec.loader is not None
    cat_hub_mod = importlib.util.module_from_spec(cat_spec)
    cat_spec.loader.exec_module(cat_hub_mod)

    from catalyst_engine import (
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
    eq_dates_tbl = hs.load_bars("equities", columns=["raw_close"], start="2026-11-01", as_arrow=True)
    max_hub_dt = pd.to_datetime(eq_dates_tbl.column("date").to_pandas()).max().strftime("%Y-%m-%d")
    eff_end = target_date or max_hub_dt

    c_store = cat_hub_mod.load_catalyst_store_from_hub(
        truncate_end_date=eff_end, hub_root=hub_root, legacy_end_date=eff_end
    )
    # Forward-fill any trailing 1-day ETF bar gap seamlessly
    for ec_k, edf_v in c_store.etfs.items():
        c_store.etfs[ec_k] = edf_v.reindex(c_store.cal).ffill()

    fw = cat_hub_mod.build_feature_workspace_from_hub(c_store, hub_root=hub_root, use_hub_gold_micro=False)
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

    def _load_oof_pkl(fname: str) -> pd.DataFrame:
        s = pd.read_pickle(DEFAULT_STAR_OOF_DIR / fname).squeeze()
        df_s = s.reset_index()
        df_s.columns = ["date", "code", "val"]
        df_s["date"] = pd.to_datetime(df_s["date"]).dt.tz_localize(None)
        piv = df_s.pivot_table(index="date", columns="code", values="val", aggfunc="last")
        return piv.reindex(index=cal, columns=codes).astype("float32")

    oof_plus = _load_oof_pkl("pred_lgb_star_plus_5d.pkl")
    oof_d20 = _load_oof_pkl("pred_lgb_dual20_plus_20d.pkl")
    oof_pure = _load_oof_pkl("pred_lgb_dual20_pure_5d.pkl")

    # Independently backfill missing dates per branch (`oof_plus`/`oof_pure` via live boosters; `oof_d20` via causal `mom60_sh`)
    mom60_sh_all = (fw["roc_60"] / (fw["vol20"] * math.sqrt(252.0) + 0.05)).astype("float32")
    oof_plus, oof_pure, oof_d20 = _fill_star_oof_missing_dates(
        cal,
        star_cols,
        oof_plus,
        oof_pure,
        oof_d20,
        mom60_sh_all,
        lambda dts, cols: _score_live_star_boosters_from_hub(dts, cols, hub_root=hub_root),
        eval_start="2023-01-03",
    )

    p1 = cs_rank_pct(oof_plus, star_liq30)
    p2 = cs_rank_pct(oof_d20, star_liq30)
    p3 = cs_rank_pct(oof_pure, star_liq30)
    v4_sig = (0.55 * p1 + 0.25 * p2 + 0.20 * p3).astype("float32")

    pf = c_store.pit_feats
    cat_b = (
        0.35 * cs_rank_pct(pf["pit_roe_chg"], star_liq30).fillna(0.5)
        + 0.35 * cs_rank_pct(pf["pit_ocf_to_np"], star_liq30).fillna(0.5)
        + 0.30 * cs_rank_pct(pf["pit_np_accel"], star_liq30).fillna(0.5)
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
    hold_ok = ((c_store.amount_yuan > 0) & (~c_store.is_st) & (~c_store.exact_pit_fin_risk)).fillna(False)

    exp_therm = build_sentiment_thermometer_exposure(fw["sentiment"], mode="thermometer_weekly_panic")
    etf_raw = build_causal_defensive_etf_choice(c_store)
    is_reb_etf = pd.Series((np.arange(len(c_store.cal)) % 5) == 0, index=c_store.cal)
    etf_choice = etf_raw.where(is_reb_etf).ffill().fillna("CASH")

    # Stateful daily target portfolio tracking (`K=6, hold_buffer=15, rebal_freq=5, max_per_ind=2`)
    sim_start_i = int(cal.searchsorted(pd.Timestamp("2023-01-03")))
    held_codes: list[str] = []
    reb_step = 0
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
        rk_map = {c: i + 1 for i, c in enumerate(cands)}

        sc_exp = float(np.clip(exp_therm.iloc[t], 0.0, 1.0))
        rem_exp = round(max(0.0, 1.0 - sc_exp), 6)
        etf_ch = str(etf_choice.iloc[t])

        if sc_exp <= 1e-6:
            held_codes = []
        elif cands:
            do_reb = (reb_step % 5 == 0) or (len(held_codes) == 0)
            reb_step += 1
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
    c_dt_row = {d.strftime("%Y-%m-%d"): idx for idx, d in enumerate(c_store.cal)}
    c_code_col = {to_qlib_code(c): j for j, c in enumerate(c_store.raw_open.columns)}
    c_etf_open_map: dict[str, np.ndarray] = {}
    for ec_k, edf_v in c_store.etfs.items():
        if "raw_open" in edf_v.columns:
            c_etf_open_map[to_qlib_code(ec_k)] = edf_v["raw_open"].to_numpy(dtype=np.float64)

    def _star_open_px(exec_dt: str, code: str) -> float | None:
        ri = c_dt_row.get(exec_dt)
        if ri is None:
            return None
        cj = c_code_col.get(code)
        if cj is not None:
            v = float(c_open_np[ri, cj])
            return v if math.isfinite(v) and v > 0.0 else None
        earr = c_etf_open_map.get(code)
        if earr is not None and ri < len(earr):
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
            CatAccountConfig(capital=spec["default_capital"], start_date="2023-01-03", end_date=eff_end, slip_rt_bps=30.0, min_comm=spec["min_comm"]),
            exp_therm, etf_choice,
        )
        bt_2x = run_catalyst_lot_backtest(
            c_store, v4_cat_sig, buy_elig, hold_ok, pcfg,
            CatAccountConfig(capital=spec["default_capital"], start_date="2023-01-03", end_date=eff_end, slip_rt_bps=60.0, min_comm=spec["min_comm"]),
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
            "fee_model": "买万1.1(最低5元) / 股票卖万6.1 / ETF免印花税 / 股票30bps·ETF10bps双边滑点 / 科创板200+1股整手",
            "windows": {
                w_key_2023: win_obj,
                w_key_2020: win_obj,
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

    s_meta = {}
    if (DEFAULT_STAR_MODELS_DIR / "model_meta.json").is_file():
        s_meta = json.loads((DEFAULT_STAR_MODELS_DIR / "model_meta.json").read_text(encoding="utf-8"))
    return _write_strategy_outputs(
        strategy_key, spec, export_dates, pure_star_picks_by_date, pure_star_sc_exp_map, pure_star_def_exp_map, names, out_dir,
        model_meta=s_meta, backtest_payload=bt_payload, trades_payload=trades_to_write,
        pool_count_by_date=pool_count_map, eligible_count_by_date=eligible_count_map, is_macro_etf=False,
        signal_mode="pure_ranked_signal",
        defensive_etfs_by_date=pure_star_def_etfs_by_date,
    )


def export_strategy_signals(
    strategy: str = "all",
    *,
    target_date: str | None = None,
    hub_root: Path | str = DEFAULT_HUB_ROOT,
    out_root: Path | str = DEFAULT_OUT_ROOT,
    history_days: int = 20,
    skip_backtest: bool = False,
) -> dict[str, Any]:
    """Unified Python entrypoint to export picks CSVs, `latest.json`, and `backtest_summary.json`."""
    t0 = time.time()
    h_root = Path(hub_root).expanduser()
    o_root = Path(out_root).expanduser()
    o_root.mkdir(parents=True, exist_ok=True)

    key_req = strategy.strip().lower()
    if key_req == "all":
        keys = list(ALL_STRATEGY_KEYS)
    elif key_req in STRATEGY_SPECS:
        keys = [key_req]
    else:
        raise ValueError(f"Unknown strategy {strategy!r}; expected 'all' or one of {ALL_STRATEGY_KEYS}")

    names_map = load_security_names(h_root)
    shared_micro_store = None
    _micro_shared_keys = ("micro_m1_focal_k6_etf", "micro_m2_microsoft_k6_etf", "micro_r1_rule_k6_etf")
    if sum(1 for k in keys if k in _micro_shared_keys) >= 2:
        from cn_limit_lab.micro_limit.hub_v2_loader import load_fast_market_store_from_hub

        hs = HubStore(h_root)
        eq_dates_tbl = hs.load_bars("equities", columns=["raw_close"], start="2026-11-01", as_arrow=True)
        max_dt = pd.to_datetime(eq_dates_tbl.column("date").to_pandas()).max().strftime("%Y-%m-%d")
        eff_end = target_date or max_dt
        shared_micro_store = load_fast_market_store_from_hub(
            truncate_end_date=eff_end, hub_root=h_root, legacy_end_date=eff_end
        )

    results: dict[str, Any] = {}
    for k in keys:
        tk0 = time.time()
        if k in _micro_shared_keys:
            res = export_micro_m1_or_r1(
                k, hub_root=h_root, out_root=o_root, target_date=target_date,
                history_days=history_days, skip_backtest=skip_backtest,
                shared_store=shared_micro_store, names_map=names_map,
            )
        elif k == "macro_core5_t0_etf":
            res = export_macro_core5_t0_etf(
                hub_root=h_root, out_root=o_root, target_date=target_date,
                history_days=history_days, skip_backtest=skip_backtest, names_map=names_map,
            )
        elif k == "star_c3_k6_catalyst_etf":
            res = export_star_c3_k6_catalyst_etf(
                hub_root=h_root, out_root=o_root, target_date=target_date,
                history_days=history_days, skip_backtest=skip_backtest, names_map=names_map,
            )
        else:
            raise ValueError(k)
        results[k] = {
            "latest_date": res["latest_date"],
            "pool_count": res.get("pool_count"),
            "eligible_count": res.get("eligible_count"),
            "regime": res["regime"]["code"],
            "stock_exposure": res["regime"]["stock_exposure"],
            "def_exposure": res["regime"]["def_exposure"],
            "n_target_holdings": res["n_target_holdings"],
            "sum_target_weight": res["sum_target_weight"],
            "trade_count": res.get("trade_count", 0),
            "picks_csv_path": res["picks_csv_path"],
            "trades_path": res.get("trades_path"),
            "backtest_summary_path": res["backtest_summary_path"],
            "elapsed_sec": round(time.time() - tk0, 2),
        }

    return {
        "ok": True,
        "hub_root": str(h_root),
        "out_root": str(o_root),
        "strategies": results,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Export Hub-v2 flagship live picks & backtest summaries.")
    ap.add_argument("--strategy", default="all", help=f"'all' or one of {list(ALL_STRATEGY_KEYS)}")
    ap.add_argument("--date", default=None, help="Optional target date YYYY-MM-DD (defaults to latest HubStore date)")
    ap.add_argument("--hub-root", default=str(DEFAULT_HUB_ROOT))
    ap.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    ap.add_argument("--history-days", type=int, default=20)
    ap.add_argument("--skip-backtest", action="store_true", help="Skip regenerating backtest_summary.json if present")
    ap.add_argument("--skip-health", action="store_true", help="Skip refreshing ~/.qlib/signal_health.json")
    ap.add_argument("--json", action="store_true", help="Print structured JSON output")
    args = ap.parse_args(argv)

    summary = export_strategy_signals(
        strategy=args.strategy,
        target_date=args.date,
        hub_root=args.hub_root,
        out_root=args.out_root,
        history_days=args.history_days,
        skip_backtest=args.skip_backtest,
    )
    if (
        not args.skip_health
        and args.strategy == "all"
        and os.environ.get("CBQ_ENV", "").lower() != "test"
        and Path(args.hub_root).resolve() == DEFAULT_HUB_ROOT.resolve()
        and Path(args.out_root).resolve() == DEFAULT_OUT_ROOT.resolve()
    ):
        try:
            from signal_health.runner import build_signal_health_report

            build_signal_health_report()
        except Exception as exc:
            print(f"[WARN] Signal health report refresh failed (non-blocking): {exc}", file=sys.stderr, flush=True)
    if args.json:
        print(json.dumps(summary, ensure_ascii=False))
    else:
        print(f"[live_signals] Exported {len(summary['strategies'])} strategies in {summary['elapsed_sec']:.2f}s:")
        for k, v in summary["strategies"].items():
            print(
                f"  - {k}: date={v['latest_date']}, regime={v['regime']} "
                f"(stock={v['stock_exposure']:.2f}, def={v['def_exposure']:.2f}), "
                f"n_holdings={v['n_target_holdings']}, sum_w={v['sum_target_weight']:.4f} ({v['elapsed_sec']:.2f}s)"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
