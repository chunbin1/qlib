"""信号健康体检运行器：遍历注册表并原子产出 `~/.qlib/signal_health.json`。

可独立运行：
    python -m signal_health
亦可由每日盘后刷新脚本（cn_limit_lab/live_signals.py, us_apex/daily_refresh.py 等）末尾静默调用。
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from ._cn_hub_loaders import load_dual20_c4_supercat, load_micro_m2_microsoft
from .live_scores import DEFAULT_LIVE_SCORES_DIR, load_live_scores
from .metrics import (
    evaluate_cross_section_signal,
    evaluate_event_intraday_signal,
    evaluate_rule_nav_series,
)
from .registry import DEFAULT_REGISTRY, StrategyHealthSpec

CN_TZ = ZoneInfo("Asia/Shanghai")


class _NumpyCompatUnpickler(pickle.Unpickler):
    """Unpickler bridging NumPy 2.x `numpy._core.*` pickles into NumPy 1.x `numpy.core.*` runtimes."""

    def find_class(self, module: str, name: str) -> Any:
        if module == "numpy._core" or module.startswith("numpy._core."):
            try:
                return super().find_class(module, name)
            except ModuleNotFoundError:
                mapped = "numpy.core" + module[len("numpy._core") :]
                return super().find_class(mapped, name)
        return super().find_class(module, name)


def _load_pickle_compat(path: Path) -> Any:
    with path.open("rb") as fh:
        return _NumpyCompatUnpickler(fh).load()

QLIB_REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_PATH = Path(
    os.environ.get("QLIB_SIGNAL_HEALTH_PATH", str(Path.home() / ".qlib" / "signal_health.json"))
)
DEFAULT_CN_BARS_DIR = Path.home() / ".qlib" / "hub_v2" / "silver" / "bars_1d" / "equities"
DEFAULT_US_WIDE_OPEN = Path.home() / ".qlib" / "us_apex_cache" / "wide_open.parquet"
DEFAULT_US_WIDE_OPEN_FALLBACKS: tuple[Path, ...] = (
    Path.home() / ".qlib" / "us_hub_v1" / "views" / "us_apex_cache" / "wide_open.parquet",
    Path.home() / ".qlib" / "us_hub_v1" / "gold" / "us_apex" / "wide_open.parquet",
    Path.home() / ".qlib" / "us_hub_v1" / "silver" / "wide_open.parquet",
)
STALE_CALENDAR_DAYS = 5


def _expand(p: str | Path) -> Path:
    return Path(os.path.expanduser(str(p)))


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _parse_date_col(series: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        s_dt = series
        if getattr(s_dt.dt, "tz", None) is not None:
            s_dt = s_dt.dt.tz_localize(None)
        return s_dt.dt.normalize()
    s = series.astype(str).str.strip()
    if len(s) and s.iloc[0].isdigit() and len(s.iloc[0]) == 8:
        dt = pd.to_datetime(s, format="%Y%m%d", errors="coerce")
    else:
        dt = pd.to_datetime(s, errors="coerce")
    if getattr(dt.dt, "tz", None) is not None:
        dt = dt.dt.tz_localize(None)
    return dt.dt.normalize()


def _latest_json_date(
    path: Path, keys: tuple[str, ...] = ("as_of", "signal_date", "latest_date", "date"), *, require_ok_status: bool = False
) -> str | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or (require_ok_status and str(payload.get("status") or "").strip().lower() != "ok"):
            return None
        for k in keys:
            v = payload.get(k)
            s = str(v).strip() if isinstance(v, (str, int)) and not isinstance(v, bool) else ""
            if len(s) >= 8 and s[:4].isdigit():
                ts = pd.to_datetime(f"{s[:4]}-{s[4:6]}-{s[6:8]}" if len(s) == 8 and s.isdigit() else s, errors="coerce")
                if pd.notna(ts):
                    return ts.strftime("%Y-%m-%d")
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        print(f"[signal_health][WARN] failed parsing JSON date from {path}: {exc}", file=sys.stderr)
    return None


def _concat_non_empty(frames: list[pd.DataFrame]) -> pd.DataFrame:
    non_empty = [f.dropna(axis=1, how="all") for f in frames if f is not None and not f.empty]
    if not non_empty:
        return pd.DataFrame()
    return pd.concat(non_empty, ignore_index=True)


def _latest_picks_date(picks_dir: str | Path | None) -> str | None:
    if not picks_dir:
        return None
    d = _expand(picks_dir)
    if not d.exists():
        return None
    latest_json = d / "latest.json"
    if latest_json.exists():
        try:
            payload = json.loads(latest_json.read_text(encoding="utf-8"))
            if payload.get("latest_date"):
                return str(payload["latest_date"])[:10]
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            print(f"[signal_health][WARN] failed parsing latest.json in {d}: {exc}", file=sys.stderr)
    csvs = sorted(d.glob("picks_????-??-??.csv"))
    if csvs:
        return csvs[-1].name[6:-4]
    return None


def _build_freshness(
    latest_signal_date: str | None,
    latest_eval_date: str | None,
    *,
    now_dt: pd.Timestamp | None = None,
) -> dict[str, Any]:
    ref = (now_dt if now_dt is not None else pd.Timestamp.now(tz=CN_TZ).tz_localize(None)).normalize()
    lag_days: int | None = None
    stale = False
    if latest_signal_date:
        try:
            sig_ts = pd.Timestamp(latest_signal_date).normalize()
            lag_days = max(0, int((ref - sig_ts).days))
            stale = lag_days > STALE_CALENDAR_DAYS
        except (ValueError, TypeError, AttributeError) as exc:
            print(f"[signal_health][WARN] invalid latest_signal_date {latest_signal_date!r}: {exc}", file=sys.stderr)
            lag_days, stale = None, True
    else:
        stale = True
    return {
        "latest_signal_date": latest_signal_date,
        "latest_eval_date": latest_eval_date,
        "lag_days": lag_days,
        "stale": stale,
    }


def _zscore_by_date(df: pd.DataFrame, col: str) -> pd.Series:
    g = df.groupby("date")[col]
    mean = g.transform("mean")
    std = g.transform("std").replace(0.0, np.nan)
    return (df[col] - mean) / std


def _weighted_nanmean(weighted_series: list[tuple[float, pd.Series]]) -> pd.Series:
    """按权重对多路信号做非空加权平均（单分支缺失时不触发整行 NaN 传播）。"""
    if not weighted_series:
        return pd.Series(dtype=float)
    num: pd.Series | None = None
    den: pd.Series | None = None
    for w, s in weighted_series:
        valid = s.notna() & np.isfinite(s.astype(float))
        term = s.where(valid, 0.0) * float(w)
        w_ser = valid.astype(float) * float(w)
        num = term if num is None else (num + term)
        den = w_ser if den is None else (den + w_ser)
    assert num is not None and den is not None
    return (num / den.replace(0.0, np.nan)).astype("float32")


class _PriceCache:
    """共享 A 股与美股前向开盘收益缓存，避免重复读磁盘。"""

    def __init__(
        self,
        cn_bars_dir: Path = DEFAULT_CN_BARS_DIR,
        us_wide_open: Path = DEFAULT_US_WIDE_OPEN,
    ) -> None:
        self.cn_bars_dir = cn_bars_dir
        self.us_wide_open = us_wide_open
        self._cn_open_wide: pd.DataFrame | None = None
        self._cn_limit_up_open_wide: pd.DataFrame | None = None
        self._cn_fwd_cache: dict[int, pd.DataFrame] = {}
        self._us_open_wide: pd.DataFrame | None = None
        self._us_fwd_cache: dict[int, pd.DataFrame] = {}

    def _load_cn_open_wide(self) -> pd.DataFrame:
        if self._cn_open_wide is not None:
            return self._cn_open_wide
        import pyarrow.parquet as pq
        from cn_data_hub.v2.contract import list_shards_for_range, read_year_shards_dedup_pandas

        shards = list_shards_for_range(self.cn_bars_dir)
        want_cols = ["date", "code", "adj_open"]
        if shards:
            avail_names = set(pq.read_schema(shards[-1]).names)
            if "limit_up_open" in avail_names:
                want_cols.append("limit_up_open")
        raw = read_year_shards_dedup_pandas(
            self.cn_bars_dir,
            columns=want_cols,
        )
        if raw.empty:
            self._cn_open_wide = pd.DataFrame()
            self._cn_limit_up_open_wide = None
            return self._cn_open_wide
        raw["date"] = _parse_date_col(raw["date"])
        raw["adj_open"] = pd.to_numeric(raw["adj_open"], errors="coerce").astype("float32")
        wide = raw.pivot_table(index="date", columns="code", values="adj_open", aggfunc="last").sort_index()
        self._cn_open_wide = wide
        if "limit_up_open" in raw.columns:
            lu = raw.pivot_table(index="date", columns="code", values="limit_up_open", aggfunc="last").reindex(
                index=wide.index, columns=wide.columns
            )
            self._cn_limit_up_open_wide = lu.where(lu.notna(), False).astype(bool)
        else:
            self._cn_limit_up_open_wide = None
        return wide

    def cn_forward_open_returns(self, horizon_days: int) -> pd.DataFrame:
        """返回长表 `(date, symbol, fwd_ret)`：信号日 T 对应 `adj_open(T+1+h) / adj_open(T+1) - 1`（排除 T+1 一字涨停不可买股，保留退市/暴跌真实亏损）。"""
        h = int(horizon_days)
        if h in self._cn_fwd_cache:
            return self._cn_fwd_cache[h]
        wide = self._load_cn_open_wide()
        if wide.empty:
            out = pd.DataFrame(columns=["date", "symbol", "fwd_ret"])
            self._cn_fwd_cache[h] = out
            return out
        buy_open = wide.shift(-1)
        sell_open = wide.shift(-(1 + h))
        fwd = (sell_open / buy_open - 1.0).replace([np.inf, -np.inf], np.nan)
        # Filter out T+1 one-word limit-up unbuyable stocks so Signal Health IC/TopK reflects tradable fills
        if self._cn_limit_up_open_wide is not None:
            lu_next = self._cn_limit_up_open_wide.shift(-1, fill_value=False).astype(bool)
            fwd = fwd.mask(lu_next)
        # Clip extreme tails instead of dropping (preserves real delisting/crash losses <= -90%)
        fwd = fwd.clip(lower=-0.99, upper=5.0)
        long_df = fwd.stack(future_stack=True).dropna().rename("fwd_ret").reset_index()
        long_df.columns = ["date", "symbol", "fwd_ret"]
        long_df["date"] = _parse_date_col(long_df["date"])
        long_df["fwd_ret"] = long_df["fwd_ret"].astype("float32")
        self._cn_fwd_cache[h] = long_df
        return long_df

    def us_forward_open_returns(self, horizon_days: int) -> pd.DataFrame:
        h = int(horizon_days)
        if h in self._us_fwd_cache:
            return self._us_fwd_cache[h]
        if self._us_open_wide is None:
            resolved_open = self.us_wide_open
            if not resolved_open.exists() and self.us_wide_open == DEFAULT_US_WIDE_OPEN:
                for cand in DEFAULT_US_WIDE_OPEN_FALLBACKS:
                    if cand.exists():
                        resolved_open = cand
                        break
            if not resolved_open.exists():
                self._us_open_wide = pd.DataFrame()
            else:
                w = pd.read_parquet(resolved_open)
                w.index = pd.to_datetime(w.index).normalize()
                self._us_open_wide = w.sort_index()
        wide = self._us_open_wide
        if wide.empty:
            out = pd.DataFrame(columns=["date", "symbol", "fwd_ret"])
            self._us_fwd_cache[h] = out
            return out
        buy_open = wide.shift(-1)
        sell_open = wide.shift(-(1 + h))
        fwd = (sell_open / buy_open - 1.0).replace([np.inf, -np.inf], np.nan)
        # Clip extreme tails instead of dropping (preserves real delisting/bankruptcy losses <= -95%)
        fwd = fwd.clip(lower=-0.99, upper=5.0)
        long_df = fwd.stack(future_stack=True).dropna().rename("fwd_ret").reset_index()
        long_df.columns = ["date", "symbol", "fwd_ret"]
        long_df["date"] = _parse_date_col(long_df["date"])
        long_df["fwd_ret"] = long_df["fwd_ret"].astype("float32")
        self._us_fwd_cache[h] = long_df
        return long_df


def _load_csi300_v3v1(spec: StrategyHealthSpec, prices: _PriceCache) -> dict[str, Any]:
    """同源读取 `~/.qlib/csi300_v2_cache/v3_live_signals.parquet`（全区间统一公式）。"""
    sig_path = _expand(spec.params.get("signals_path", "~/.qlib/csi300_v2_cache/v3_live_signals.parquet"))
    if not sig_path.exists():
        return evaluate_cross_section_signal(
            pd.DataFrame(columns=["date", "score", "fwd_ret"]),
            score_col="score",
            ret_col="fwd_ret",
        )

    df = pd.read_parquet(sig_path).reset_index()
    df = df.rename(columns={"datetime": "date", "instrument": "symbol"})
    df["date"] = _parse_date_col(df["date"])
    df["symbol"] = df["symbol"].astype(str).str.strip()

    score_col = "v3_v1_open_50_50" if "v3_v1_open_50_50" in df.columns else "v3_zscore_open"
    valid_score_dates = df.loc[df[score_col].notna(), "date"]
    latest_signal_date = valid_score_dates.max().strftime("%Y-%m-%d") if not valid_score_dates.empty else None

    horizon = int(spec.params.get("horizon_days", 1))
    fwd = prices.cn_forward_open_returns(horizon)
    merged = df.merge(fwd, on=["date", "symbol"], how="inner")

    return evaluate_cross_section_signal(
        merged,
        score_col=score_col,
        ret_col="fwd_ret",
        horizon_days=horizon,
        top_k=int(spec.params.get("top_k", 20)),
        min_cross_section=int(spec.params.get("min_cross_section", 50)),
        sub_branches=[
            ("v3_open", "V3 Open 主引擎", "v3_zscore_open"),
            ("v3_lgb", "V3 LGB Open", "lgb_open_1d"),
            ("v3_master", "V3 MASTER Open", "master_v3_open"),
            ("v3_gru", "V3 GRU Open", "gru_v3_open"),
            ("v1_alpha158", "V1 Alpha158 分支", "v1_zscore70"),
        ],
        latest_signal_date=latest_signal_date,
    )


def _load_star_c3_v4(
    spec: StrategyHealthSpec,
    prices: _PriceCache,
    *,
    score_dir: Path = DEFAULT_LIVE_SCORES_DIR,
) -> dict[str, Any]:
    """同源加载科创板 C3 线上三模型集成 `v4_sig`（`rolling_star_v2` OOS + 实时 `append_live_scores`）。"""
    p = spec.params
    models_dir = _expand(p.get("models_dir", "~/.qlib/models/rolling_star_v2"))

    def _read_pkl_long(fname: str, col_name: str) -> pd.DataFrame:
        fp = models_dir / fname
        if not fp.exists():
            return pd.DataFrame(columns=["date", "symbol", col_name])
        obj = _load_pickle_compat(fp)
        if isinstance(obj, pd.Series):
            s = obj
        elif isinstance(obj, pd.DataFrame):
            s = obj.iloc[:, 0]
        else:
            return pd.DataFrame(columns=["date", "symbol", col_name])
        out = s.rename(col_name).reset_index()
        out.columns = ["date", "symbol", col_name]
        out["date"] = _parse_date_col(out["date"])
        out["symbol"] = out["symbol"].astype(str).str.strip().str.upper()
        out[col_name] = pd.to_numeric(out[col_name], errors="coerce").astype("float32")
        return out.dropna(subset=["date", "symbol", col_name]).drop_duplicates(subset=["date", "symbol"], keep="last")

    frames: list[pd.DataFrame] = []
    f_plus = _read_pkl_long("pred_lgb_star_plus_5d.pkl", "star_plus_5d")
    f_d20 = _read_pkl_long("pred_lgb_dual20_plus_20d.pkl", "dual20_plus_20d")
    f_pure = _read_pkl_long("pred_lgb_dual20_pure_5d.pkl", "dual20_pure_5d")
    if not f_plus.empty:
        base = f_plus.merge(f_d20, on=["date", "symbol"], how="outer").merge(f_pure, on=["date", "symbol"], how="outer")
        # 复刻线上 export_star_c3_k6_catalyst_etf：0.55 * rank_pct(plus) + 0.25 * rank_pct(d20) + 0.20 * rank_pct(pure)
        p1 = base.groupby("date")["star_plus_5d"].rank(pct=True)
        p2 = base.groupby("date")["dual20_plus_20d"].rank(pct=True)
        p3 = base.groupby("date")["dual20_pure_5d"].rank(pct=True)
        base["score"] = _weighted_nanmean([(0.55, p1), (0.25, p2), (0.20, p3)])
        frames.append(base[["date", "symbol", "score", "star_plus_5d", "dual20_plus_20d", "dual20_pure_5d"]])

    live_df = load_live_scores(spec.id, score_dir=score_dir)
    if not live_df.empty and {"date", "symbol", "score"}.issubset(live_df.columns):
        live_df = live_df.copy()
        live_df["date"] = _parse_date_col(live_df["date"])
        live_df["symbol"] = live_df["symbol"].astype(str).str.strip().str.upper()
        frames.append(live_df)

    if not frames:
        return evaluate_cross_section_signal(
            pd.DataFrame(columns=["date", "score", "fwd_ret"]),
            score_col="score",
            ret_col="fwd_ret",
        )

    all_scores = _concat_non_empty(frames).drop_duplicates(subset=["date", "symbol"], keep="last")
    valid_dates = all_scores.loc[all_scores["score"].notna(), "date"]
    latest_signal_date = valid_dates.max().strftime("%Y-%m-%d") if not valid_dates.empty else None
    picks_dt = _latest_picks_date(p.get("freshness_picks_dir"))
    if picks_dt and (latest_signal_date is None or picks_dt > latest_signal_date):
        latest_signal_date = picks_dt

    horizon = int(p.get("horizon_days", 5))
    fwd = prices.cn_forward_open_returns(horizon)
    merged = all_scores.merge(fwd, on=["date", "symbol"], how="inner")

    return evaluate_cross_section_signal(
        merged,
        score_col="score",
        ret_col="fwd_ret",
        horizon_days=horizon,
        top_k=int(p.get("top_k", 20)),
        min_cross_section=int(p.get("min_cross_section", 50)),
        sub_branches=[
            ("star_plus_5d", "Star Plus 5d (55%)", "star_plus_5d"),
            ("dual20_plus_20d", "Dual20 Plus 20d (25%)", "dual20_plus_20d"),
            ("dual20_pure_5d", "Dual20 Pure 5d (20%)", "dual20_pure_5d"),
        ],
        latest_signal_date=latest_signal_date,
    )


def _load_generic_cross_section(
    spec: StrategyHealthSpec,
    prices: _PriceCache,
    *,
    score_dir: Path = DEFAULT_LIVE_SCORES_DIR,
) -> dict[str, Any]:
    """通用横截面 ML 加载器（合并 OOS parquet + 每日 append_live_scores 增量）。"""
    p = spec.params
    oof_path = _expand(p["oof_path"]) if p.get("oof_path") else None
    date_col = str(p.get("date_col", "date"))
    sym_col = str(p.get("symbol_col", "symbol"))
    score_col = str(p.get("score_col", "score"))
    sub_specs: list[tuple[str, str, str]] = list(p.get("sub_branches") or [])
    sub_col_names = [c for _, _, c in sub_specs]

    frames: list[pd.DataFrame] = []
    if oof_path and oof_path.exists():
        raw = pd.read_parquet(oof_path)
        if date_col not in raw.columns or sym_col not in raw.columns:
            raw = raw.reset_index()
        keep = [date_col, sym_col, score_col] + [c for c in sub_col_names if c in raw.columns]
        if all(c in raw.columns for c in (date_col, sym_col, score_col)):
            df = raw[keep].copy()
            df = df.rename(columns={date_col: "date", sym_col: "symbol", score_col: "score"})
            df["date"] = _parse_date_col(df["date"])
            df["symbol"] = df["symbol"].astype(str).str.strip()
            frames.append(df)

    live_df = load_live_scores(spec.id, score_dir=score_dir)
    if not live_df.empty and {"date", "symbol", "score"}.issubset(live_df.columns):
        live_df = live_df.copy()
        live_df["date"] = _parse_date_col(live_df["date"])
        live_df["symbol"] = live_df["symbol"].astype(str).str.strip()
        frames.append(live_df)

    if not frames:
        return evaluate_cross_section_signal(
            pd.DataFrame(columns=["date", "score", "fwd_ret"]),
            score_col="score",
            ret_col="fwd_ret",
            latest_signal_date=_latest_picks_date(p.get("freshness_picks_dir")),
        )

    all_scores = _concat_non_empty(frames).drop_duplicates(subset=["date", "symbol"], keep="last")
    valid_dates = all_scores.loc[all_scores["score"].notna(), "date"]
    latest_signal_date = valid_dates.max().strftime("%Y-%m-%d") if not valid_dates.empty else None
    picks_dt = _latest_picks_date(p.get("freshness_picks_dir"))
    if picks_dt and (latest_signal_date is None or picks_dt > latest_signal_date):
        latest_signal_date = picks_dt

    horizon = int(p.get("horizon_days", 5))
    mkt = str(p.get("market_prices", spec.market))
    fwd = prices.cn_forward_open_returns(horizon) if mkt == "cn" else prices.us_forward_open_returns(horizon)
    merged = all_scores.merge(fwd, on=["date", "symbol"], how="inner")

    return evaluate_cross_section_signal(
        merged,
        score_col="score",
        ret_col="fwd_ret",
        horizon_days=horizon,
        top_k=int(p.get("top_k", 20)),
        min_cross_section=int(p.get("min_cross_section", 30)),
        sub_branches=sub_specs,
        latest_signal_date=latest_signal_date,
    )


def _load_us_apex_prod(spec: StrategyHealthSpec, prices: _PriceCache) -> dict[str, Any]:
    """线上生产 US Apex 选股引擎：`0.50*ZeroML + 0.25*MasterGate + 0.25*MonotoneTrees`。"""
    p = spec.params
    mono_path = _expand(p["monotone_path"])
    gate_path = _expand(p["gate_path"])
    panel_path = _expand(p["panel_path"])
    horizon = int(p.get("horizon_days", 20))

    if not mono_path.exists():
        return evaluate_cross_section_signal(
            pd.DataFrame(columns=["date", "score", "fwd_ret"]),
            score_col="score",
            ret_col="fwd_ret",
        )

    df = pd.read_parquet(mono_path, columns=["date", "symbol", "pred_lgb_mono", "pred_cat_mono"])
    df["date"] = _parse_date_col(df["date"])
    df["symbol"] = df["symbol"].astype(str).str.strip()

    if gate_path.exists():
        gate = pd.read_parquet(gate_path, columns=["date", "symbol", "pred_master_gate"])
        gate["date"] = _parse_date_col(gate["date"])
        gate["symbol"] = gate["symbol"].astype(str).str.strip()
        df = df.merge(gate, on=["date", "symbol"], how="left")

    # 复刻 us_apex_recommend.py 线上 5 因子 zero_ml_rule
    rule_cols = ["m5_amihud_20d_fill", "idio_mom_120d", "fip_cont_60d", "anal_fb_60d", "fb_sent_20d"]
    if panel_path.exists():
        panel = pd.read_parquet(panel_path, columns=["date", "symbol", *rule_cols])
        panel["date"] = _parse_date_col(panel["date"])
        panel["symbol"] = panel["symbol"].astype(str).str.strip()
        g = panel.groupby("date")
        rk_amihud = g["m5_amihud_20d_fill"].rank(pct=True).fillna(0.5)
        rk_idio = g["idio_mom_120d"].rank(pct=True).fillna(0.5)
        rk_fip = g["fip_cont_60d"].rank(pct=True).fillna(0.5)
        rk_anal = g["anal_fb_60d"].rank(pct=True).fillna(0.5)
        rk_fb = g["fb_sent_20d"].rank(pct=True).fillna(0.5)
        panel["zero_ml_rule"] = ((1.0 - rk_amihud) + rk_idio + rk_fip + 0.5 * rk_anal + 0.5 * rk_fb).astype("float32")
        df = df.merge(panel[["date", "symbol", "zero_ml_rule"]], on=["date", "symbol"], how="left")

    weighted: list[tuple[float, pd.Series]] = []
    if "zero_ml_rule" in df.columns:
        weighted.append((0.50, _zscore_by_date(df, "zero_ml_rule")))
    if "pred_master_gate" in df.columns:
        weighted.append((0.25, _zscore_by_date(df, "pred_master_gate")))
    if "pred_lgb_mono" in df.columns:
        weighted.append((0.125, _zscore_by_date(df, "pred_lgb_mono")))
    if "pred_cat_mono" in df.columns:
        weighted.append((0.125, _zscore_by_date(df, "pred_cat_mono")))
    df["apex_score"] = _weighted_nanmean(weighted)

    # 严格取底层有效信号的最新日期（不被外部推荐 JSON 掩盖停更）
    valid_dates = df.loc[df["apex_score"].notna(), "date"]
    latest_signal_date = valid_dates.max().strftime("%Y-%m-%d") if not valid_dates.empty else None

    fwd = prices.us_forward_open_returns(horizon)
    if fwd.empty:
        return evaluate_cross_section_signal(
            pd.DataFrame(columns=["date", "score", "fwd_ret"]),
            score_col="score",
            ret_col="fwd_ret",
            latest_signal_date=latest_signal_date,
        )
    merged = df.merge(fwd, on=["date", "symbol"], how="inner")

    return evaluate_cross_section_signal(
        merged,
        score_col="apex_score",
        ret_col="fwd_ret",
        horizon_days=horizon,
        top_k=int(p.get("top_k", 20)),
        min_cross_section=int(p.get("min_cross_section", 50)),
        sub_branches=[
            ("zero_ml_rule", "ZeroML 规则锚 (50%)", "zero_ml_rule"),
            ("master_gate", "MasterGate 深度 (25%)", "pred_master_gate"),
            ("lgb_mono", "LGB Monotone", "pred_lgb_mono"),
            ("cat_mono", "CatBoost Monotone", "pred_cat_mono"),
        ],
        latest_signal_date=latest_signal_date,
    )


def _load_us_centurion_ultra(spec: StrategyHealthSpec, prices: _PriceCache) -> dict[str, Any]:
    """线上生产 Centurion `s_ultra` 融合主引擎（全部采用持续增量更新列 + 非空加权平均）。"""
    p = spec.params
    pred_path = _expand(p["pred_path"])
    horizon = int(p.get("horizon_days", 10))
    if not pred_path.exists():
        return evaluate_cross_section_signal(
            pd.DataFrame(columns=["date", "score", "fwd_ret"]),
            score_col="score",
            ret_col="fwd_ret",
        )

    want_cols = [
        "date",
        "symbol",
        "zero_ml_rule",
        "pred_master_h40_5s",
        "pred_master_h10_5s",
        "pred_lgb_mono",
        "pred_cat_mono",
        "pred_lgb_h5",
        "pred_cat_h5",
    ]
    df = pd.read_parquet(pred_path)
    keep = [c for c in want_cols if c in df.columns]
    df = df[keep].copy()
    df["date"] = _parse_date_col(df["date"])
    df["symbol"] = df["symbol"].astype(str).str.strip()

    # 精确复刻 03_export_and_audit.py:161-167 的 s_ultra 公式，且单列缺值不引发 NaN 传播
    if {"pred_lgb_mono", "pred_cat_mono"}.issubset(df.columns):
        df["mono_blend"] = _weighted_nanmean(
            [(0.5, _zscore_by_date(df, "pred_lgb_mono")), (0.5, _zscore_by_date(df, "pred_cat_mono"))]
        )
    if {"pred_lgb_h5", "pred_cat_h5"}.issubset(df.columns):
        df["h5_blend"] = _weighted_nanmean(
            [(0.5, _zscore_by_date(df, "pred_lgb_h5")), (0.5, _zscore_by_date(df, "pred_cat_h5"))]
        )

    weighted: list[tuple[float, pd.Series]] = []
    for col, w in (
        ("zero_ml_rule", 0.35),
        ("pred_master_h40_5s", 0.25),
        ("pred_master_h10_5s", 0.15),
        ("mono_blend", 0.15),
        ("h5_blend", 0.10),
    ):
        if col in df.columns:
            weighted.append((w, _zscore_by_date(df, col)))
    df["s_ultra"] = _weighted_nanmean(weighted)

    # 严格取有效 s_ultra 非空行的最新日期
    valid_dates = df.loc[df["s_ultra"].notna(), "date"]
    latest_signal_date = valid_dates.max().strftime("%Y-%m-%d") if not valid_dates.empty else None

    fwd = prices.us_forward_open_returns(horizon)
    if fwd.empty:
        return evaluate_cross_section_signal(
            pd.DataFrame(columns=["date", "score", "fwd_ret"]),
            score_col="score",
            ret_col="fwd_ret",
            latest_signal_date=latest_signal_date,
        )
    merged = df.merge(fwd, on=["date", "symbol"], how="inner")

    return evaluate_cross_section_signal(
        merged,
        score_col="s_ultra",
        ret_col="fwd_ret",
        horizon_days=horizon,
        top_k=int(p.get("top_k", 20)),
        min_cross_section=int(p.get("min_cross_section", 50)),
        sub_branches=[
            ("zero_ml_rule", "ZeroML 规则锚 (35%)", "zero_ml_rule"),
            ("master_h40", "Master H40 (25%)", "pred_master_h40_5s"),
            ("master_h10", "Master H10 (15%)", "pred_master_h10_5s"),
            ("mono_trees", "Monotone 树 (15%)", "mono_blend"),
            ("h5_trees", "H5 短周期树 (10%)", "h5_blend"),
        ],
        latest_signal_date=latest_signal_date,
    )


def _load_us_centurion_intraday(spec: StrategyHealthSpec) -> dict[str, Any]:
    p = spec.params
    sig_path = _expand(p["signal_path"])
    ret_col = str(p.get("ret_col", "sh_0940_15"))
    if not sig_path.exists():
        return evaluate_event_intraday_signal(pd.DataFrame(columns=["date", "ret_exec"]))

    raw = pd.read_parquet(sig_path)
    mask = raw.get("c_s1", False) | raw.get("c_s2", False) | raw.get("c_s3", False)
    trig = raw[mask].copy()
    if trig.empty:
        return evaluate_event_intraday_signal(pd.DataFrame(columns=["date", "ret_exec"]))

    trig["date"] = _parse_date_col(trig["d"])
    trig["leg_tag"] = np.where(
        trig["c_s1"],
        "S1_BadNews",
        np.where(trig["c_s2"], "S2_Overheat", "S3_BreakoutFade"),
    )
    latest_date = _parse_date_col(raw["d"]).max().strftime("%Y-%m-%d")
    for status_name in ("live_morning_signals.json", "live_post_close_status.json"):
        sd = _latest_json_date(sig_path.parent / status_name)
        if sd and sd > latest_date:
            latest_date = sd
    return evaluate_event_intraday_signal(
        trig,
        date_col="date",
        ret_col=ret_col,
        leg_col="leg_tag",
        slip_buffer=float(p.get("slip_buffer", 0.0015)),
        latest_signal_date=latest_date,
    )


def _load_generic_event_intraday(spec: StrategyHealthSpec) -> dict[str, Any]:
    p = spec.params
    sig_path = _expand(p["signal_path"])
    if not sig_path.exists():
        return evaluate_event_intraday_signal(pd.DataFrame(columns=["date", "ret_exec"]))
    df = pd.read_parquet(sig_path)
    date_col = str(p.get("date_col", "d"))
    df["_parsed_date"] = _parse_date_col(df[date_col])
    latest_date = df["_parsed_date"].max().strftime("%Y-%m-%d") if not df.empty else None
    for status_name in ("live_morning_signals.json", "live_post_close_status.json"):
        sd = _latest_json_date(sig_path.parent / status_name)
        if sd and (latest_date is None or sd > latest_date):
            latest_date = sd
    return evaluate_event_intraday_signal(
        df,
        date_col="_parsed_date",
        ret_col=str(p.get("ret_col", "ret_exec")),
        leg_col=p.get("leg_col"),
        slip_buffer=float(p.get("slip_buffer", 0.0015)),
        latest_signal_date=latest_date,
    )


def _resolve_first_existing_path(params: dict[str, Any], key_list: str = "signal_paths", key_single: str = "signal_path") -> Path | None:
    raw_list = params.get(key_list)
    candidates: list[str | Path] = []
    if isinstance(raw_list, (list, tuple)):
        candidates.extend(raw_list)
    if params.get(key_single):
        candidates.append(params[key_single])
    for item in candidates:
        p = _expand(item)
        if p.exists():
            return p
    return None


def _load_us_supercore_overnight(spec: StrategyHealthSpec, prices: _PriceCache) -> dict[str, Any]:
    """第 4 代美股超核 100 隔夜多头（优先 Stage5 / 回退 Overnight 信号表 + us_hub_v1 宽表）。"""
    p = spec.params
    horizon = int(p.get("horizon_days", 20))
    top_k = int(p.get("top_k", 20))
    min_cs = int(p.get("min_cross_section", 50))
    sig_path = _resolve_first_existing_path(p)
    if sig_path is None:
        res = evaluate_cross_section_signal(
            pd.DataFrame(columns=["date", "score", "fwd_ret"]),
            score_col="score",
            ret_col="fwd_ret",
            horizon_days=horizon,
            top_k=top_k,
            min_cross_section=min_cs,
        )
        res["status_reason"] = "磁盘缓存缺失（unavailable）：未找到 us_supercore 隔夜信号文件"
        res["unavailable"] = True
        return res

    df = pd.read_parquet(sig_path)
    if "date" not in df.columns and "datetime" not in df.columns:
        df = df.reset_index()
    rename_map: dict[str, str] = {}
    if "datetime" in df.columns and "date" not in df.columns:
        rename_map["datetime"] = "date"
    if "code" in df.columns and "symbol" not in df.columns:
        rename_map["code"] = "symbol"
    if rename_map:
        df = df.rename(columns=rename_map)

    if not {"date", "symbol"}.issubset(df.columns):
        res = evaluate_cross_section_signal(
            pd.DataFrame(columns=["date", "score", "fwd_ret"]),
            score_col="score",
            ret_col="fwd_ret",
            horizon_days=horizon,
            top_k=top_k,
            min_cross_section=min_cs,
        )
        res["status_reason"] = f"信号文件缺少 date/symbol 列（unavailable）：{sig_path.name}"
        res["unavailable"] = True
        return res

    score_candidates = (
        "score_stage5",
        "score_supercore",
        "score_supercore_ov",
        "score_stage5_raw_pre_veto",
        "score_raw_pre_veto",
        "score",
    )
    score_col = next((c for c in score_candidates if c in df.columns), None)
    if score_col is None:
        res = evaluate_cross_section_signal(
            pd.DataFrame(columns=["date", "score", "fwd_ret"]),
            score_col="score",
            ret_col="fwd_ret",
            horizon_days=horizon,
            top_k=top_k,
            min_cross_section=min_cs,
        )
        res["status_reason"] = f"信号文件缺少有效打分列（unavailable）：{sig_path.name}"
        res["unavailable"] = True
        return res

    df = df.copy()
    df["date"] = _parse_date_col(df["date"])
    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
    df[score_col] = pd.to_numeric(df[score_col], errors="coerce")

    valid_dates = df.loc[df[score_col].notna(), "date"]
    latest_signal_date = valid_dates.max().strftime("%Y-%m-%d") if not valid_dates.empty else None

    fwd = prices.us_forward_open_returns(horizon)
    if fwd.empty:
        res = evaluate_cross_section_signal(
            pd.DataFrame(columns=["date", "score", "fwd_ret"]),
            score_col="score",
            ret_col="fwd_ret",
            horizon_days=horizon,
            top_k=top_k,
            min_cross_section=min_cs,
            latest_signal_date=latest_signal_date,
        )
        res["status_reason"] = "美股 wide_open 行情宽表缺失（unavailable），无法计算前向收益与滚动 IC"
        res["unavailable"] = True
        return res

    branch_catalog: tuple[tuple[str, str, str], ...] = (
        ("s4_base", "Stage4 隔夜锚", "z_s4_base"),
        ("s5_het_a", "Stage5 异构主干", "z_s5_het_a"),
        ("s5_rule", "Stage5 规则锚", "z_s5_rule"),
        ("s5_flow_mh", "资金流多头树", "z_s5_flow_mh"),
        ("s5_dynsh_mh", "动态簇多头树", "z_s5_dynsh_mh"),
        ("s5_mg20", "MasterGate 20d", "z_s5_mg20"),
        ("rule_35", "规则锚 (35%)", "z_rule_35"),
        ("tree_mh_35", "多头树 (35%)", "z_tree_mh_35"),
        ("mg20_ap_30", "MasterGate 20d (30%)", "z_mg20_ap_30"),
        ("base_35", "规则基础 (35%)", "z_base_35"),
        ("tree_orth", "正交树分支", "z_tree_orth"),
        ("mg_h40", "MasterGate H40", "z_mg_h40"),
        ("mg_h20", "MasterGate H20", "z_mg_h20"),
    )
    sub_branches = [(bid, bname, bcol) for bid, bname, bcol in branch_catalog if bcol in df.columns]
    merged = df.merge(fwd, on=["date", "symbol"], how="inner")
    return evaluate_cross_section_signal(
        merged,
        score_col=score_col,
        ret_col="fwd_ret",
        horizon_days=horizon,
        top_k=top_k,
        min_cross_section=min_cs,
        sub_branches=sub_branches,
        latest_signal_date=latest_signal_date,
    )


def _load_us_supercore_short(spec: StrategyHealthSpec) -> dict[str, Any]:
    """第 4 代美股超核 100 日内做空腿（supercore_intraday_be / supercore_v25_short）。"""
    p = spec.params
    sig_path = _resolve_first_existing_path(p)
    if sig_path is None:
        res = evaluate_event_intraday_signal(pd.DataFrame(columns=["date", "ret_exec"]))
        res["status_reason"] = "磁盘缓存缺失（unavailable）：未找到 us_supercore 日内做空信号文件"
        res["unavailable"] = True
        return res

    df = pd.read_parquet(sig_path)
    if df.empty:
        res = evaluate_event_intraday_signal(pd.DataFrame(columns=["date", "ret_exec"]))
        res["status_reason"] = f"超核日内做空信号文件为空（unavailable）：{sig_path.name}"
        res["unavailable"] = True
        return res

    date_col = "d" if "d" in df.columns else ("date" if "date" in df.columns else None)
    ret_candidates = tuple(p.get("ret_cols") or ("ret_exec", "ret_sh_ib_be_a50_f10", "ret_sh_exec"))
    ret_col = next((c for c in ret_candidates if c in df.columns), None)
    leg_candidates = tuple(p.get("leg_cols") or ("trigger", "leg_tag", "side"))
    leg_col = next((c for c in leg_candidates if c in df.columns), None)

    if date_col is None or ret_col is None:
        res = evaluate_event_intraday_signal(pd.DataFrame(columns=["date", "ret_exec"]))
        res["status_reason"] = f"超核日内做空信号缺少日期或收益列（unavailable）：{sig_path.name}"
        res["unavailable"] = True
        return res

    work = df.copy()
    work["_parsed_date"] = _parse_date_col(work[date_col])
    latest_date = work["_parsed_date"].max().strftime("%Y-%m-%d") if work["_parsed_date"].notna().any() else None
    _sc_keys = ("latest_intraday_date", "intraday_as_of", "as_of", "date")
    sd = _latest_json_date(sig_path.parent / "supercore_refresh_status.json", keys=_sc_keys, require_ok_status=True)
    if sd and latest_date and sd > latest_date:
        latest_date = sd

    return evaluate_event_intraday_signal(
        work,
        date_col="_parsed_date",
        ret_col=ret_col,
        leg_col=leg_col,
        slip_buffer=float(p.get("slip_buffer", 0.0015)),
        latest_signal_date=latest_date,
    )


def _load_hub_v2_nav(spec: StrategyHealthSpec) -> dict[str, Any]:
    p = spec.params
    summary_path = _expand(p["summary_path"])
    strategy_key = str(p["strategy_key"])
    bench_field = p.get("bench_field")
    latest_signal_date = _latest_picks_date(p.get("freshness_picks_dir"))

    if not summary_path.exists():
        res = evaluate_rule_nav_series(
            pd.DataFrame(columns=["date", "nav"]),
            latest_signal_date=latest_signal_date,
        )
        res["status_reason"] = f"回测净值摘要缺失（unavailable）：未找到 {summary_path.name}"
        res["unavailable"] = True
        return res

    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    windows = payload.get("windows") or {}
    best_series: list[dict[str, Any]] = []
    for win in windows.values():
        strat = (win.get("strategies") or {}).get(strategy_key) or {}
        ser = strat.get("series") or []
        if len(ser) > len(best_series):
            best_series = ser
    if not best_series:
        return evaluate_rule_nav_series(
            pd.DataFrame(columns=["date", "nav"]),
            latest_signal_date=latest_signal_date,
        )

    df = pd.DataFrame(best_series)
    bench_col = bench_field if bench_field and bench_field in df.columns else None
    return evaluate_rule_nav_series(
        df,
        date_col="date",
        nav_col="nav",
        bench_col=bench_col,
        latest_signal_date=latest_signal_date,
    )


def _summarize(strategies: list[dict[str, Any]]) -> dict[str, Any]:
    buckets: dict[str, dict[str, int]] = {
        "core": {"green": 0, "yellow": 0, "red": 0, "unknown": 0, "stale": 0, "total": 0},
        "watch": {"green": 0, "yellow": 0, "red": 0, "unknown": 0, "stale": 0, "total": 0},
    }
    for s in strategies:
        lvl = s.get("monitor_level", "core")
        b = buckets.setdefault(lvl, {"green": 0, "yellow": 0, "red": 0, "unknown": 0, "stale": 0, "total": 0})
        st = s.get("status", "unknown")
        b[st if st in ("green", "yellow", "red", "unknown") else "unknown"] += 1
        if (s.get("freshness") or {}).get("stale"):
            b["stale"] += 1
        b["total"] += 1

    core = buckets["core"]
    if core["red"] > 0:
        overall = "red"
    elif core["yellow"] > 0 or core["stale"] > 0:
        overall = "yellow"
    elif core["green"] > 0:
        overall = "green"
    else:
        overall = "unknown"
    return {"core": buckets["core"], "watch": buckets["watch"], "overall_status": overall}


def build_signal_health_report(
    *,
    registry: tuple[StrategyHealthSpec, ...] = DEFAULT_REGISTRY,
    output_path: Path | None = DEFAULT_OUTPUT_PATH,
    score_dir: Path = DEFAULT_LIVE_SCORES_DIR,
    cn_bars_dir: Path = DEFAULT_CN_BARS_DIR,
    us_wide_open: Path = DEFAULT_US_WIDE_OPEN,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    prices = _PriceCache(cn_bars_dir=cn_bars_dir, us_wide_open=us_wide_open)
    results: list[dict[str, Any]] = []

    loader_map = {
        "csi300_v3v1": lambda s: _load_csi300_v3v1(s, prices),
        "star_c3_v4": lambda s: _load_star_c3_v4(s, prices, score_dir=score_dir),
        "micro_m2_microsoft": lambda s: load_micro_m2_microsoft(s, prices, score_dir=score_dir),
        "dual20_c4_supercat": lambda s: load_dual20_c4_supercat(s, prices, score_dir=score_dir),
        "generic_cross_section": lambda s: _load_generic_cross_section(s, prices, score_dir=score_dir),
        "us_apex_prod": lambda s: _load_us_apex_prod(s, prices),
        "us_supercore_overnight": lambda s: _load_us_supercore_overnight(s, prices),
        "us_supercore_short": _load_us_supercore_short,
        "us_centurion_ultra": lambda s: _load_us_centurion_ultra(s, prices),
        "us_centurion_intraday": _load_us_centurion_intraday,
        "generic_event_intraday": _load_generic_event_intraday,
        "hub_v2_nav": _load_hub_v2_nav,
    }

    for spec in registry:
        if not spec.enabled:
            continue
        try:
            loader_fn = loader_map.get(spec.loader)
            if loader_fn is None:
                raise ValueError(f"Unknown health loader: {spec.loader}")
            ev = loader_fn(spec)

            freshness = _build_freshness(ev.get("latest_signal_date"), ev.get("latest_eval_date"))
            if ev.get("unavailable"):
                freshness["unavailable"] = True
                freshness["stale"] = True
            results.append(
                {
                    "id": spec.id,
                    "name": spec.name,
                    "market": spec.market,
                    "kind": spec.kind,
                    "monitor_level": spec.monitor_level,
                    "page_link": spec.page_link,
                    "description": spec.description,
                    "status": ev["status"],
                    "status_reason": ev["status_reason"],
                    "freshness": freshness,
                    "headline": ev["headline"],
                    "thresholds": ev["thresholds"],
                    "history": ev["history"],
                    "sub_branches": ev["sub_branches"],
                    "transitions": ev["transitions"],
                }
            )
        except Exception as exc:
            results.append(
                {
                    "id": spec.id,
                    "name": spec.name,
                    "market": spec.market,
                    "kind": spec.kind,
                    "monitor_level": spec.monitor_level,
                    "page_link": spec.page_link,
                    "description": spec.description,
                    "status": "unknown",
                    "status_reason": f"体检计算失败：{type(exc).__name__}: {exc}",
                    "freshness": _build_freshness(None, None),
                    "headline": {},
                    "thresholds": {},
                    "history": [],
                    "sub_branches": [],
                    "transitions": [],
                }
            )

    report = {
        "schema_version": 1,
        "generated_at": _now_iso(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "summary": _summarize(results),
        "strategies": results,
    }

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.parent / f".{out.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            tmp.write_text(json.dumps(report, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
            os.replace(tmp, out)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="生成跨策略信号健康体检报告 signal_health.json")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_PATH), help="输出 JSON 路径")
    args = parser.parse_args()
    rep = build_signal_health_report(output_path=Path(args.output))
    s = rep["summary"]
    print(
        f"[signal_health] generated {args.output} in {rep['elapsed_sec']}s | "
        f"core={s['core']} watch={s['watch']} overall={s['overall_status']}"
    )


if __name__ == "__main__":
    main()
