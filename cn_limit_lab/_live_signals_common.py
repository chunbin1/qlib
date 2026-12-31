"""Shared constants, strategy specs, and security helpers for `cn_limit_lab.live_signals`."""
from __future__ import annotations

from datetime import datetime
import json
import math
import os
from pathlib import Path
import sys
from typing import Any
from zoneinfo import ZoneInfo

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

CN_TZ = ZoneInfo("Asia/Shanghai")
REPO_ROOT = Path(__file__).resolve().parents[1]
MICRO_DIR = REPO_ROOT / "cn_limit_lab" / "micro_limit"
CATALYST_DIR = REPO_ROOT / "cn_limit_lab" / "catalyst"
T0_DIR = REPO_ROOT / "cn_limit_lab" / "t0_multi"
# When running inside an uncompiled git worktree, pre-import compiled `qlib` Cython extensions
# from `.venv`'s editable finder before `REPO_ROOT` on `sys.path` can shadow `qlib.data._libs.rolling`.
import importlib.machinery

if "qlib" not in sys.modules and not any(
    (REPO_ROOT / "qlib" / "data" / "_libs" / f"rolling{ext}").is_file()
    for ext in importlib.machinery.EXTENSION_SUFFIXES
):
    _wt_resolved = str(REPO_ROOT.resolve())
    _saved_sys_path = list(sys.path)
    try:
        sys.path[:] = [
            p for p in sys.path if p not in ("", ".") and str(Path(p).resolve()) != _wt_resolved
        ]
        import qlib as _preloaded_qlib  # noqa: F401
        import qlib.data._libs.rolling as _preloaded_rolling  # noqa: F401
    except ImportError:
        pass
    finally:
        sys.path[:] = _saved_sys_path
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from cn_data_hub.v2.query import HubStore

DEFAULT_HUB_ROOT = Path("~/.qlib/hub_v2").expanduser()
DEFAULT_OUT_ROOT = DEFAULT_HUB_ROOT / "live_picks"
DEFAULT_M1_MODEL_DIR = DEFAULT_HUB_ROOT / "models" / "micro_m1_focal_live"
DEFAULT_M1_OOF_PQ = Path("~/.qlib/cn_limit_lab_cache/micro_limit/pred_focal_full105_oof.parquet").expanduser()
DEFAULT_STAR_MODELS_DIR = Path("~/.qlib/models/star_picker").expanduser()
DEFAULT_STAR_OOF_DIR = Path("~/.qlib/models/rolling_star_v2").expanduser()
DEFAULT_STAGE6_EXP_DIR = Path("~/.qlib/cn_opt_roadmap/stage6_experiments").expanduser()
DEFAULT_STAGE6_AP_DIR = Path("~/.qlib/cn_opt_roadmap/stage6_alphapilot").expanduser()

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
    "is_financial_broad",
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
    "dual20_c4_k12_supercat_etf": {
        "key": "dual20_c4_k12_supercat_etf",
        "version": "hub_v2_stage6",
        "name": "★ Stage6 冠军 · C4 双创 K12 整手 · CleanFlow+5m微观+炸板否决+温度计ETF",
        "short_label": "C4双创Stage6·K12",
        "tagline": "Stage6 盲测冠军",
        "recommended": True,
        "trainable": True,
        "default_capital": 500_000.0,
        "min_comm": 0.0,
        "topk": 12,
        "buffer_rank": 72,
        "rebalance_period": 5,
        "execution_timing": "next_open",
        "rebalance_time": "09:38",
        "defensive_mode": "etf_gold_nasdaq_thermometer",
        "pool_label": "双创上市≥3年池(SZ300*+SH688*·ADV≥2000万·炸板否决)",
        "description": "Stage 6 盲测冠军 C4_Dual20_SuperCat：双创 SZ300*+SH688*(上市≥3年·ADV≥2000万)，CleanFlow+5m微观+外科手术炸板否决(is_blowoff_reversal_cn)+单行业≤2只(K=12·缓冲72)，叠加双创情绪温度计与黄金/纳指/10Y国债ETF防守。",
    },
    "a1_div": {
        "key": "a1_div",
        "version": "hub_v2",
        "name": "★ 红利底仓 · A1 低波红利与注销回购 · K15大金融限4",
        "short_label": "A1低波红利回购·K15",
        "tagline": "零ML长线底仓",
        "recommended": True,
        "trainable": False,
        "default_capital": 500_000.0,
        "min_comm": 0.0,
        "topk": 15,
        "buffer_rank": 35,
        "rebalance_period": 22,
        "execution_timing": "next_open",
        "rebalance_time": "09:37",
        "defensive_mode": "none",
        "pool_label": "全A现金牛池(股息>=2.5%·真注销/护盘回购·FCF排雷·大金融<=4)",
        "description": "零ML纯落袋事实底仓 A1：100%基于已实施分红(TTM>=2.5%)、已买完注销/护盘回购、财报真实缩股与FCF/OCF排雷，Top-15等权、申万二级<=2只且广义大金融<=4只，22交易日月度缓冲换仓。",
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
    from cn_data_hub.codes import min_buy_lot_size

    q = to_qlib_code(code)
    try:
        return min_buy_lot_size(q)
    except ValueError:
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
        etf_start = f"{datetime.now(CN_TZ).year - 1}-01-01"
        edf = hs.load_bars("etfs", columns=["name"], start=etf_start)
        if not isinstance(edf, pd.DataFrame) or edf.empty:
            edf = hs.load_bars("etfs", columns=["name"])
        if isinstance(edf, pd.DataFrame) and not edf.empty and "name" in edf.columns:
            for r in edf.drop_duplicates("code").itertuples(index=False):
                qc = to_qlib_code(getattr(r, "code", ""))
                nm = str(getattr(r, "name", "") or "").strip()
                if qc and nm:
                    names.setdefault(qc, nm)
    except Exception as exc:
        print(f"[WARN] Failed loading ETF names from HubStore: {exc}", file=sys.stderr, flush=True)
    return names


def latest_hub_equity_date(hs: HubStore, *, lookback_days: int = 90) -> str:
    """Return latest trading date in Hub-v2 equities using a relative lookback window (no hardcoded year)."""
    rel_start = (
        pd.Timestamp.now(tz=CN_TZ).tz_localize(None).normalize() - pd.Timedelta(days=int(lookback_days))
    ).strftime("%Y-%m-%d")
    tbl = hs.load_bars("equities", columns=["raw_close"], start=rel_start, as_arrow=True)
    if tbl.num_rows == 0:
        tbl = hs.load_bars("equities", columns=["raw_close"], as_arrow=True)
    if tbl.num_rows == 0:
        raise RuntimeError(f"HubStore equities at {hs.hub_root} contains no bar dates")
    return pd.to_datetime(tbl.column("date").to_pandas()).max().strftime("%Y-%m-%d")


def resolve_first_valid_live_score_date(
    meta: dict[str, Any] | None,
    *,
    default_purge_calendar_days: int = 10,
) -> pd.Timestamp | None:
    """Resolve earliest causal OOS live scoring date (strictly after valid_end + purge) from model metadata."""
    if not isinstance(meta, dict):
        return None
    for key in ("first_valid_live_score_date", "live_start"):
        val = meta.get(key)
        if val:
            ts = pd.to_datetime(val, errors="coerce")
            if pd.notna(ts):
                return pd.Timestamp(ts).tz_localize(None)
    splits = meta.get("splits")
    if isinstance(splits, dict):
        for key in ("first_valid_live_score_date", "live_start"):
            val = splits.get(key)
            if val:
                ts = pd.to_datetime(val, errors="coerce")
                if pd.notna(ts):
                    return pd.Timestamp(ts).tz_localize(None)
    candidates: list[pd.Timestamp] = []
    valid_end = meta.get("valid_end") or (splits.get("valid_end") if isinstance(splits, dict) else None)
    if valid_end:
        ve_ts = pd.to_datetime(valid_end, errors="coerce")
        if pd.notna(ve_ts):
            if meta.get("purge_trading_days") is not None:
                ptd = int(meta["purge_trading_days"])
                cal_pad = max(1, int(math.ceil(ptd * 7.0 / 5.0)))
            else:
                cal_pad = max(1, int(meta.get("purge_days", default_purge_calendar_days) or default_purge_calendar_days))
            candidates.append(pd.Timestamp(ve_ts).tz_localize(None) + pd.Timedelta(days=cal_pad))
    valid_end_20d = meta.get("valid_end_20d") or (splits.get("valid_end_20d") if isinstance(splits, dict) else None)
    if valid_end_20d:
        ve20_ts = pd.to_datetime(valid_end_20d, errors="coerce")
        if pd.notna(ve20_ts):
            ptd20 = int(meta.get("purge_trading_days_20d", 22) or 22)
            cal_pad20 = max(1, int(math.ceil(ptd20 * 7.0 / 5.0)))
            candidates.append(pd.Timestamp(ve20_ts).tz_localize(None) + pd.Timedelta(days=cal_pad20))
    return max(candidates) if candidates else None


def resolve_summary_window(
    summary: dict[str, Any],
    *,
    prefer: str = "oos",
) -> tuple[str | None, dict[str, Any]]:
    """Resolve a backtest_summary.json window across calendar years without hardcoding '2026'.

    prefer='oos' checks: 'oos_from_2023' -> default_oos_window -> latest '2023-YYYY' -> fallback full.
    prefer='full' checks: 'full_from_2020' -> default_window -> latest '2020-YYYY' -> fallback oos.
    """
    import re

    wins = summary.get("windows") if isinstance(summary, dict) else None
    if not isinstance(wins, dict) or not wins:
        return None, {}
    if prefer == "oos":
        candidates = ["oos_from_2023", summary.get("default_oos_window")]
        pat = re.compile(r"^2023-(\d{4})$")
    else:
        candidates = ["full_from_2020", summary.get("default_window")]
        pat = re.compile(r"^2020-(\d{4})$")
    for k in candidates:
        if isinstance(k, str) and k in wins and isinstance(wins[k], dict):
            return k, wins[k]
    matched = sorted(
        ((int(m.group(1)), k) for k in wins if (m := pat.match(str(k))) is not None),
        reverse=True,
    )
    if matched:
        k = matched[0][1]
        return k, wins[k]
    first_k = next(iter(wins))
    return first_k, wins[first_k]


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
