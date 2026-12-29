"""A 股 Hub-v2 融合信号横截面健康加载器（M2 MicroSoft & 双创 Stage 6 C4 SuperCat）。

设计目标：
1. 100% 同源复刻线上实盘打分公式（M2: `0.85*Z_bot400(FocalMS) + 0.15*Z_bot400(score_5m)` + `<80%` 覆盖回退；
   C4: `hold_safe` 池内 Stage 6 冻结专家权重多周期纯 ML Z-score 融合 `wA*mA + wB*mB + wC*mC`），
   消除误套低波 ETF `rule_nav` 模板导致的假红灯与标签错配，并保证 OOF 与实盘增量无缝同源；
2. 严格 Append-Only（`keep="first"`）衔接历史 OOF 与实盘增量预测表，绝不倒灌覆盖样本内历史分；
3. 诚实新鲜度与缺失缓存降级：信号缺失时标记 `unavailable=True`，冻结配置 SHA-256 校验 Fail-Closed，
   不静默吞错、不因 `universe_masks` 或行情滞后而静默丢日。
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .live_scores import DEFAULT_LIVE_SCORES_DIR, append_live_scores, load_live_scores
from .metrics import evaluate_cross_section_signal
from .registry import StrategyHealthSpec

_MICRO_5M_CORE8_FALLBACK: tuple[str, ...] = (
    "m5_amt_hhi_1d",
    "m5_tail30_ret_1d",
    "m5_skew_1d",
    "m5_close_vs_vwap_1d",
    "m5_zero_bar_ratio_1d",
    "m5_rsj_1d",
    "m5_tail30_amt_share_20d",
    "m5_max_bar_ret_5d",
)

_C4_EXP_COLS: tuple[str, ...] = (
    "c4_expA_10d",
    "c4_expA_5d",
    "c4_expB_10d",
    "c4_expB_5d",
    "c4_expC_mg10",
    "c4_expC_mg5",
)

_C4_HOLD_SAFE_EQ_COLS: tuple[str, ...] = (
    "date",
    "code",
    "raw_close",
    "adj_close",
    "amount_yuan",
    "circ_mv",
    "listed_days",
    "is_st",
    "exact_pit_fin_risk",
)


def _expand(p: str | Path) -> Path:
    return Path(os.path.expanduser(str(p)))


def _parse_dates(series: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        s_dt = series
        if getattr(s_dt.dt, "tz", None) is not None:
            s_dt = s_dt.dt.tz_localize(None)
        return s_dt.dt.normalize()
    dt = pd.to_datetime(series.astype(str).str.strip(), errors="coerce")
    if getattr(dt.dt, "tz", None) is not None:
        dt = dt.dt.tz_localize(None)
    return dt.dt.normalize()


def _cs_zscore_clip(series: pd.Series, dates: pd.Series, clip: float = 3.0) -> pd.Series:
    """按交易日计算样本标准差（ddof=1, cnt>=5）截尾 Z-score，与线上 `cs_zscore_np` 完全一致。"""
    vals = pd.to_numeric(series, errors="coerce")
    vals = vals.where(np.isfinite(vals), np.nan)
    g = vals.groupby(dates)
    cnt = g.transform("count")
    mu = g.transform("mean")
    sd = g.transform("std", ddof=1)
    valid_sd = (cnt >= 5) & np.isfinite(sd) & (sd > 1e-12)
    z = (vals - mu) / sd.where(valid_sd, np.nan)
    return z.clip(-float(clip), float(clip)).fillna(0.0).astype("float32")


def _unavailable_cs_result(
    reason: str,
    *,
    horizon_days: int,
    top_k: int,
    min_cs: int,
    latest_dt: str | None = None,
) -> dict[str, Any]:
    res = evaluate_cross_section_signal(
        pd.DataFrame(columns=["date", "score", "fwd_ret"]),
        score_col="score",
        ret_col="fwd_ret",
        horizon_days=horizon_days,
        top_k=top_k,
        min_cross_section=min_cs,
        latest_signal_date=latest_dt,
    )
    res["status_reason"] = reason
    res["unavailable"] = True
    return res


def _read_focal_oof_and_live(
    oof_path: Path | None,
    live_focal_path: Path | None,
    *,
    score_dir: Path,
) -> pd.DataFrame:
    """按 Append-Only (`keep='first'`) 拼接 M1/M2 共享 Focal 日线排雷底座（OOF + 实盘增量）。"""
    parts: list[pd.DataFrame] = []
    max_oof_dt: pd.Timestamp | None = None

    if oof_path is not None and oof_path.is_file():
        oof = pd.read_parquet(oof_path)
        sym_c = "code" if "code" in oof.columns else ("symbol" if "symbol" in oof.columns else None)
        sc_c = (
            "focal_minesweep_blend"
            if "focal_minesweep_blend" in oof.columns
            else ("score" if "score" in oof.columns else None)
        )
        if "date" in oof.columns and sym_c and sc_c:
            sub = pd.DataFrame(
                {
                    "date": _parse_dates(oof["date"]),
                    "code": oof[sym_c].astype(str).str.strip().str.upper(),
                    "focal_minesweep_blend": pd.to_numeric(oof[sc_c], errors="coerce").astype("float32"),
                }
            ).dropna(subset=["date", "code", "focal_minesweep_blend"])
            if not sub.empty:
                max_oof_dt = sub["date"].max()
                parts.append(sub)

    if live_focal_path is not None and live_focal_path.is_file():
        live = pd.read_parquet(live_focal_path)
        sym_c = "code" if "code" in live.columns else ("symbol" if "symbol" in live.columns else None)
        sc_c = (
            "focal_minesweep_blend"
            if "focal_minesweep_blend" in live.columns
            else ("score" if "score" in live.columns else None)
        )
        if "date" in live.columns and sym_c and sc_c:
            sub = pd.DataFrame(
                {
                    "date": _parse_dates(live["date"]),
                    "code": live[sym_c].astype(str).str.strip().str.upper(),
                    "focal_minesweep_blend": pd.to_numeric(live[sc_c], errors="coerce").astype("float32"),
                }
            ).dropna(subset=["date", "code", "focal_minesweep_blend"])
            if max_oof_dt is not None:
                sub = sub[sub["date"] > max_oof_dt]
            if not sub.empty:
                parts.append(sub)

    m1_live = load_live_scores("cn_micro_m1", score_dir=score_dir)
    if not m1_live.empty and {"date", "symbol", "score"}.issubset(m1_live.columns):
        covered_max = max((p["date"].max() for p in parts), default=None)
        sub = pd.DataFrame(
            {
                "date": _parse_dates(m1_live["date"]),
                "code": m1_live["symbol"].astype(str).str.strip().str.upper(),
                "focal_minesweep_blend": pd.to_numeric(m1_live["score"], errors="coerce").astype("float32"),
            }
        ).dropna(subset=["date", "code", "focal_minesweep_blend"])
        if covered_max is not None:
            sub = sub[sub["date"] > covered_max]
        if not sub.empty:
            parts.append(sub)

    if not parts:
        return pd.DataFrame(columns=["date", "code", "focal_minesweep_blend"])
    return pd.concat(parts, ignore_index=True).drop_duplicates(subset=["date", "code"], keep="first")


def _attach_hub_bot400_and_5m(
    fms_df: pd.DataFrame,
    *,
    hub_root: Path | None,
    w_daily: float,
    w_5m: float,
    min_coverage: float,
) -> pd.DataFrame:
    """在完整 Bot400 20M 池内同源计算 8 因子零 ML 5m 微观排雷塔并与日线 FocalMS 按 85/15 融合。"""
    from cn_data_hub.v2.contract import list_shards_for_range, read_year_shards_dedup_pandas

    try:
        from cn_data_hub.v2.micro_5m import MICRO_5M_CORE8_COLS

        core8_cols: tuple[str, ...] = tuple(MICRO_5M_CORE8_COLS)
    except ImportError:
        core8_cols = _MICRO_5M_CORE8_FALLBACK

    start_dt = fms_df["date"].min().strftime("%Y-%m-%d")
    panel = fms_df.copy()
    if hub_root is not None:
        um_dir = hub_root / "features" / "universe_masks"
        if um_dir.is_dir() and list_shards_for_range(um_dir, start=start_dt):
            um = read_year_shards_dedup_pandas(
                um_dir,
                start=start_dt,
                columns=["date", "code", "in_bot400"],
            )
            if not um.empty and "in_bot400" in um.columns:
                um["date"] = _parse_dates(um["date"])
                um["code"] = um["code"].astype(str).str.strip().str.upper()
                fms_dates = set(fms_df["date"].dropna().unique())
                um_dates = set(um["date"].dropna().unique())
                covered_dates = fms_dates & um_dates
                missing_um_dates = sorted(fms_dates - um_dates)
                if missing_um_dates:
                    miss_str = ", ".join(pd.Timestamp(d).strftime("%Y-%m-%d") for d in missing_um_dates[:5])
                    print(
                        f"[signal_health][WARN] universe_masks missing {len(missing_um_dates)} date(s) "
                        f"present in focal preds ({miss_str}); keeping unmasked dates without silent drop.",
                        file=sys.stderr,
                    )
                bot = um.loc[
                    um["in_bot400"].fillna(False).astype(bool) & um["date"].isin(covered_dates),
                    ["date", "code"],
                ].drop_duplicates(subset=["date", "code"])
                # 在完整 Bot400 池上左连 fms_df，保持 5m 排名与 <80% 覆盖率分母与线上完全一致
                merged_parts: list[pd.DataFrame] = []
                if not bot.empty:
                    merged_parts.append(bot.merge(fms_df, on=["date", "code"], how="left"))
                if missing_um_dates:
                    merged_parts.append(fms_df[fms_df["date"].isin(missing_um_dates)].copy())
                if merged_parts:
                    panel = pd.concat(merged_parts, ignore_index=True)

    has_5m = False
    if hub_root is not None:
        fg5_dir = hub_root / "features" / "fg_micro_5m"
        if fg5_dir.is_dir() and list_shards_for_range(fg5_dir, start=start_dt):
            fg5 = read_year_shards_dedup_pandas(
                fg5_dir,
                start=start_dt,
                columns=["date", "code", *core8_cols],
            )
            if not fg5.empty and all(c in fg5.columns for c in core8_cols):
                fg5["date"] = _parse_dates(fg5["date"])
                fg5["code"] = fg5["code"].astype(str).str.strip().str.upper()
                for col in core8_cols:
                    fg5[col] = pd.to_numeric(fg5[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
                panel = panel.merge(
                    fg5.drop_duplicates(subset=["date", "code"], keep="last"),
                    on=["date", "code"],
                    how="left",
                )
                has_5m = True

    if has_5m:
        rk_sum = np.zeros(len(panel), dtype=np.float64)
        rk_cnt = np.zeros(len(panel), dtype=np.float64)
        for col in core8_cols:
            neg_s = -pd.to_numeric(panel[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
            rk = neg_s.groupby(panel["date"]).rank(pct=True, method="average")
            fin = rk.notna().to_numpy()
            rk_sum[fin] += rk.to_numpy(dtype=np.float64)[fin]
            rk_cnt[fin] += 1.0
        panel["score_5m"] = np.where(rk_cnt >= 4.0, rk_sum / np.maximum(rk_cnt, 1.0), np.nan).astype("float32")
    else:
        panel["score_5m"] = np.float32(np.nan)

    panel["z_focal"] = _cs_zscore_clip(panel["focal_minesweep_blend"], panel["date"], clip=3.0)
    panel["z_5m"] = _cs_zscore_clip(panel["score_5m"], panel["date"], clip=3.0)

    pool_cnt = panel.groupby("date")["code"].transform("count")
    valid_5m = panel["score_5m"].notna().groupby(panel["date"]).transform("sum")
    cov = valid_5m / pool_cnt.clip(lower=1)
    fb = (pool_cnt == 0) | (cov < float(min_coverage))

    panel["score"] = np.where(
        fb,
        panel["z_focal"],
        float(w_daily) * panel["z_focal"] + float(w_5m) * panel["z_5m"],
    ).astype("float32")
    panel["score_5m_active"] = np.where((~fb) & panel["score_5m"].notna(), panel["score_5m"], np.nan).astype("float32")
    # 仅保留有日线 FocalMS 打分的有效标的（与线上 `pools_20m["bot400"] & np.isfinite(sig_for_sweep)` 同源）
    panel = panel[panel["focal_minesweep_blend"].notna()].copy()
    return panel.rename(columns={"code": "symbol"})[
        ["date", "symbol", "score", "focal_minesweep_blend", "score_5m_active"]
    ]


def load_micro_m2_microsoft(
    spec: StrategyHealthSpec,
    prices: Any,
    *,
    score_dir: Path = DEFAULT_LIVE_SCORES_DIR,
) -> dict[str, Any]:
    """线上生产 M2 MicroSoft 横截面排雷健康评估（85% Focal 日线底座 + 15% 零 ML 5m 微观排雷塔）。"""
    p = spec.params
    horizon = int(p.get("horizon_days", 5))
    top_k = int(p.get("top_k", 20))
    min_cs = int(p.get("min_cross_section", 50))

    oof_path = _expand(p["oof_path"]) if p.get("oof_path") else None
    live_focal_path = _expand(p["live_focal_path"]) if p.get("live_focal_path") else None
    hub_root = _expand(p["hub_root"]) if p.get("hub_root") else None

    fms_df = _read_focal_oof_and_live(oof_path, live_focal_path, score_dir=score_dir)
    frames: list[pd.DataFrame] = []
    if not fms_df.empty:
        frames.append(
            _attach_hub_bot400_and_5m(
                fms_df,
                hub_root=hub_root,
                w_daily=float(p.get("w_daily", 0.85)),
                w_5m=float(p.get("w_5m", 0.15)),
                min_coverage=float(p.get("min_coverage", 0.80)),
            )
        )

    m2_live = load_live_scores(spec.id, score_dir=score_dir)
    if not m2_live.empty and {"date", "symbol", "score"}.issubset(m2_live.columns):
        sub = m2_live.copy()
        sub["date"] = _parse_dates(sub["date"])
        sub["symbol"] = sub["symbol"].astype(str).str.strip().str.upper()
        covered_max = frames[0]["date"].max() if frames and not frames[0].empty else None
        if covered_max is not None:
            sub = sub[sub["date"] > covered_max]
        if not sub.empty:
            frames.append(sub)

    if not frames:
        return _unavailable_cs_result(
            "磁盘缓存缺失（unavailable）：未找到 M2 MicroSoft 排雷预测文件",
            horizon_days=horizon,
            top_k=top_k,
            min_cs=min_cs,
        )

    all_scores = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["date", "symbol"], keep="first")
    valid_dates = all_scores.loc[all_scores["score"].notna(), "date"]
    latest_signal_date = valid_dates.max().strftime("%Y-%m-%d") if not valid_dates.empty else None

    fwd = prices.cn_forward_open_returns(horizon)
    if fwd.empty:
        return _unavailable_cs_result(
            "A 股 Hub-v2 日线行情分片缺失（unavailable），无法计算前向收益与滚动 IC",
            horizon_days=horizon,
            top_k=top_k,
            min_cs=min_cs,
            latest_dt=latest_signal_date,
        )

    merged = all_scores.merge(fwd, on=["date", "symbol"], how="inner")
    return evaluate_cross_section_signal(
        merged,
        score_col="score",
        ret_col="fwd_ret",
        horizon_days=horizon,
        top_k=top_k,
        min_cross_section=min_cs,
        sub_branches=[
            ("focal_daily_85", "Focal 日线排雷底座 (85%)", "focal_minesweep_blend"),
            ("micro_5m_15", "零ML 5m 微观排雷塔 (15%)", "score_5m_active"),
        ],
        latest_signal_date=latest_signal_date,
    )


def _read_c4_weights(frozen_cfg_path: Path | None) -> tuple[float, float, float]:
    """Fail-Closed 读取并校验 C4 冻结配置（存在时必须通过 SHA-256 与权重合法性校验）。"""
    if frozen_cfg_path is None or not frozen_cfg_path.is_file():
        print(
            f"[signal_health][WARN] C4 frozen config missing ({frozen_cfg_path}); "
            "using default weights (1.0, 0.0, 0.0).",
            file=sys.stderr,
        )
        return 1.0, 0.0, 0.0

    from cn_limit_lab.stage6.evaluate import load_and_verify_frozen_is_config

    doc = load_and_verify_frozen_is_config(frozen_cfg_path)
    c4 = (doc.get("config_body") or {}).get("c4_dual20") if isinstance(doc, dict) else None
    if not isinstance(c4, dict):
        raise ValueError(f"C4 frozen config missing config_body.c4_dual20: {frozen_cfg_path}")
    w_a = float(c4.get("w_expA", 1.0))
    w_b = float(c4.get("w_expB", 0.0))
    w_c = float(c4.get("w_expC", 0.0))
    if not all(math.isfinite(w) and w >= 0.0 for w in (w_a, w_b, w_c)) or (w_a + w_b + w_c) <= 0.0:
        raise ValueError(f"Invalid C4 frozen weights ({w_a}, {w_b}, {w_c}) in {frozen_cfg_path}")
    return w_a, w_b, w_c


def _normalize_c4_parquet(src_p: Path) -> pd.DataFrame | None:
    if not src_p.is_file():
        return None
    df = pd.read_parquet(src_p)
    if "date" not in df.columns and "datetime" in df.columns:
        df = df.rename(columns={"datetime": "date"})
    if "symbol" not in df.columns and "code" in df.columns:
        df = df.rename(columns={"code": "symbol"})
    avail_exp = [c for c in _C4_EXP_COLS if c in df.columns]
    if not {"date", "symbol"}.issubset(df.columns) or not avail_exp:
        return None
    sub = df[["date", "symbol", *avail_exp]].copy()
    sub["date"] = _parse_dates(sub["date"])
    sub["symbol"] = sub["symbol"].astype(str).str.strip().str.upper()
    for c in avail_exp:
        sub[c] = pd.to_numeric(sub[c], errors="coerce").astype("float32")
    sub = sub.dropna(subset=avail_exp, how="all")
    return sub if not sub.empty else None


def _filter_c4_hold_safe(base: pd.DataFrame, hub_root: Path | None) -> pd.DataFrame:
    """按线上 `build_dual20_3y_context` 同源 `hold_safe` 条件过滤 C4 截面池。"""
    out = base[base["symbol"].str.startswith(("SZ30", "SH68"))].copy()
    if out.empty:
        return out
    if hub_root is None:
        print(
            "[signal_health][WARN] C4 hub_root not configured; skipping hold_safe filter (20cm prefix only).",
            file=sys.stderr,
        )
        return out

    from cn_data_hub.v2.contract import list_shards_for_range, read_year_shards_dedup_pandas
    import pyarrow.parquet as pq

    eq_dir = hub_root / "silver" / "bars_1d" / "equities"
    start_dt = out["date"].min().strftime("%Y-%m-%d")
    shards = list_shards_for_range(eq_dir, start=start_dt) if eq_dir.is_dir() else []
    if not shards:
        print(
            f"[signal_health][WARN] C4 equities shards missing at {eq_dir}; skipping hold_safe filter.",
            file=sys.stderr,
        )
        return out

    avail_schema_cols = set(pq.read_schema(shards[-1]).names)
    read_cols = [c for c in _C4_HOLD_SAFE_EQ_COLS if c in avail_schema_cols]
    if not {"date", "code"}.issubset(read_cols):
        return out

    eq = read_year_shards_dedup_pandas(eq_dir, start=start_dt, columns=read_cols)
    if eq.empty:
        return out
    eq["date"] = _parse_dates(eq["date"])
    eq["code"] = eq["code"].astype(str).str.strip().str.upper()

    base_dates = set(out["date"].dropna().unique())
    eq_dates = set(eq["date"].dropna().unique())
    covered_dates = base_dates & eq_dates
    missing_eq_dates = sorted(base_dates - eq_dates)
    if missing_eq_dates:
        miss_str = ", ".join(pd.Timestamp(d).strftime("%Y-%m-%d") for d in missing_eq_dates[:5])
        print(
            f"[signal_health][WARN] C4 equities shards missing {len(missing_eq_dates)} date(s) "
            f"({miss_str}); keeping unmasked dates without silent drop.",
            file=sys.stderr,
        )

    mask = eq["date"].isin(covered_dates) & eq["code"].str.startswith(("SZ30", "SH68"))
    if "amount_yuan" in eq.columns:
        amt = pd.to_numeric(eq["amount_yuan"], errors="coerce")
        mask &= np.isfinite(amt) & (amt > 0.0)
    if "circ_mv" in eq.columns:
        cmv = pd.to_numeric(eq["circ_mv"], errors="coerce")
        mask &= np.isfinite(cmv) & (cmv > 0.0)
    if "adj_close" in eq.columns:
        ac = pd.to_numeric(eq["adj_close"], errors="coerce")
        mask &= np.isfinite(ac) & (ac > 0.0)
    if "raw_close" in eq.columns:
        rc = pd.to_numeric(eq["raw_close"], errors="coerce")
        mask &= np.isfinite(rc) & (rc >= 2.0)
    if "is_st" in eq.columns:
        mask &= ~eq["is_st"].fillna(False).astype(bool)
    if "exact_pit_fin_risk" in eq.columns:
        mask &= ~eq["exact_pit_fin_risk"].fillna(False).astype(bool)
    if "listed_days" in eq.columns:
        ld = pd.to_numeric(eq["listed_days"], errors="coerce")
        mask &= np.isfinite(ld) & (ld >= 1095.0)

    safe_keys = eq.loc[mask, ["date", "code"]].drop_duplicates(subset=["date", "code"]).rename(columns={"code": "symbol"})
    parts: list[pd.DataFrame] = []
    if covered_dates:
        parts.append(out[out["date"].isin(covered_dates)].merge(safe_keys, on=["date", "symbol"], how="inner"))
    if missing_eq_dates:
        parts.append(out[out["date"].isin(missing_eq_dates)].copy())
    return pd.concat(parts, ignore_index=True) if parts else out.iloc[0:0].copy()


def _read_c4_expert_base(
    oof_path: Path | None,
    live_c4_path: Path | None,
    weights: tuple[float, float, float],
    *,
    hub_root: Path | None = None,
) -> pd.DataFrame:
    raw_parts: list[pd.DataFrame] = []
    max_oof_dt: pd.Timestamp | None = None
    if oof_path is not None:
        oof_sub = _normalize_c4_parquet(oof_path)
        if oof_sub is not None:
            max_oof_dt = oof_sub["date"].max()
            raw_parts.append(oof_sub)
    if live_c4_path is not None:
        live_sub = _normalize_c4_parquet(live_c4_path)
        if live_sub is not None:
            if max_oof_dt is not None:
                live_sub = live_sub[live_sub["date"] > max_oof_dt]
            if not live_sub.empty:
                raw_parts.append(live_sub)
    if not raw_parts:
        return pd.DataFrame()

    base = pd.concat(raw_parts, ignore_index=True).drop_duplicates(subset=["date", "symbol"], keep="first")
    base = _filter_c4_hold_safe(base, hub_root)
    if base.empty:
        return base
    for c in _C4_EXP_COLS:
        if c not in base.columns:
            base[c] = np.float32(np.nan)
    w_a, w_b, w_c = weights
    m_a = 0.6 * _cs_zscore_clip(base["c4_expA_10d"], base["date"]) + 0.4 * _cs_zscore_clip(base["c4_expA_5d"], base["date"])
    m_b = 0.6 * _cs_zscore_clip(base["c4_expB_10d"], base["date"]) + 0.4 * _cs_zscore_clip(base["c4_expB_5d"], base["date"])
    m_c = 0.6 * _cs_zscore_clip(base["c4_expC_mg10"], base["date"]) + 0.4 * _cs_zscore_clip(base["c4_expC_mg5"], base["date"])
    base["score"] = (w_a * m_a + w_b * m_b + w_c * m_c).astype("float32")
    return base


def _build_c4_branch_catalog(weights: tuple[float, float, float]) -> list[tuple[str, str, str]]:
    w_a, w_b, w_c = weights
    catalog: list[tuple[str, str, str]] = []
    if w_a > 0.0:
        catalog.extend(
            [
                ("c4_expA_10d", "CleanFlow+5m 专家A 10d (60%)", "c4_expA_10d"),
                ("c4_expA_5d", "CleanFlow+5m 专家A 5d (40%)", "c4_expA_5d"),
            ]
        )
    if w_b > 0.0:
        catalog.extend(
            [
                ("c4_expB_10d", "CleanFlow 专家B 10d (60%)", "c4_expB_10d"),
                ("c4_expB_5d", "CleanFlow 专家B 5d (40%)", "c4_expB_5d"),
            ]
        )
    if w_c > 0.0:
        catalog.extend(
            [
                ("c4_expC_mg10", "MASTER 专家C 10d (60%)", "c4_expC_mg10"),
                ("c4_expC_mg5", "MASTER 专家C 5d (40%)", "c4_expC_mg5"),
            ]
        )
    return catalog


def load_dual20_c4_supercat(
    spec: StrategyHealthSpec,
    prices: Any,
    *,
    score_dir: Path = DEFAULT_LIVE_SCORES_DIR,
) -> dict[str, Any]:
    """双创 Stage 6 冠军 C4 SuperCat 横截面专家模型健康评估（hold_safe 池内纯 ML 多周期 Z-score 融合）。"""
    p = spec.params
    horizon = int(p.get("horizon_days", 5))
    top_k = int(p.get("top_k", 20))
    min_cs = int(p.get("min_cross_section", 50))

    oof_path = _expand(p["oof_path"]) if p.get("oof_path") else None
    live_c4_path = _expand(p["live_c4_path"]) if p.get("live_c4_path") else None
    frozen_cfg_path = _expand(p["frozen_config_path"]) if p.get("frozen_config_path") else None
    hub_root = _expand(p["hub_root"]) if p.get("hub_root") else None

    weights = _read_c4_weights(frozen_cfg_path)
    frames: list[pd.DataFrame] = []
    base = _read_c4_expert_base(oof_path, live_c4_path, weights, hub_root=hub_root)
    if not base.empty:
        frames.append(base)

    c4_live = load_live_scores(spec.id, score_dir=score_dir)
    if not c4_live.empty and {"date", "symbol", "score"}.issubset(c4_live.columns):
        sub = c4_live.copy()
        sub["date"] = _parse_dates(sub["date"])
        sub["symbol"] = sub["symbol"].astype(str).str.strip().str.upper()
        covered_max = frames[0]["date"].max() if frames and not frames[0].empty else None
        if covered_max is not None:
            sub = sub[sub["date"] > covered_max]
        if not sub.empty:
            frames.append(sub)

    if not frames:
        return _unavailable_cs_result(
            "磁盘缓存缺失（unavailable）：未找到双创 C4 Stage6 预测文件",
            horizon_days=horizon,
            top_k=top_k,
            min_cs=min_cs,
        )

    all_scores = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["date", "symbol"], keep="first")
    valid_dates = all_scores.loc[all_scores["score"].notna(), "date"]
    latest_signal_date = valid_dates.max().strftime("%Y-%m-%d") if not valid_dates.empty else None

    fwd = prices.cn_forward_open_returns(horizon)
    if fwd.empty:
        return _unavailable_cs_result(
            "A 股 Hub-v2 日线行情分片缺失（unavailable），无法计算前向收益与滚动 IC",
            horizon_days=horizon,
            top_k=top_k,
            min_cs=min_cs,
            latest_dt=latest_signal_date,
        )

    branch_catalog = _build_c4_branch_catalog(weights)
    sub_branches = [
        (bid, bname, bcol)
        for bid, bname, bcol in branch_catalog
        if bcol in all_scores.columns and all_scores[bcol].notna().any()
    ]
    merged = all_scores.merge(fwd, on=["date", "symbol"], how="inner")
    return evaluate_cross_section_signal(
        merged,
        score_col="score",
        ret_col="fwd_ret",
        horizon_days=horizon,
        top_k=top_k,
        min_cross_section=min_cs,
        sub_branches=sub_branches,
        latest_signal_date=latest_signal_date,
    )


def maybe_append_m2_live_health_scores(
    *,
    cal: pd.DatetimeIndex,
    codes: list[str],
    pool_bot400: np.ndarray,
    sig_for_sweep: np.ndarray,
    fms: np.ndarray,
    score_5m: np.ndarray | None,
    fallback_mask: np.ndarray,
    export_dates: list[str],
    hub_root: Path,
    default_hub_root: Path,
    score_dir: Path = DEFAULT_LIVE_SCORES_DIR,
    bypass_env_check: bool = False,
) -> None:
    """盘后导出 M2 时，将最新导出日的 Bot400 全截面 M2 融合排雷分按 Append-Only 追加至健康账本。"""
    if not bypass_env_check and (
        os.environ.get("CBQ_ENV", "").lower() == "test"
        or Path(hub_root).resolve() != Path(default_hub_root).resolve()
    ):
        return
    if len(cal) == 0 or not export_dates:
        return
    try:
        dt_to_idx = {d.strftime("%Y-%m-%d"): i for i, d in enumerate(cal)}
        codes_arr = np.asarray(codes, dtype=object)
        for dt_s in export_dates[-5:]:
            ri = dt_to_idx.get(dt_s)
            if ri is None:
                continue
            mask = pool_bot400[ri] & np.isfinite(sig_for_sweep[ri])
            if not np.any(mask):
                continue
            is_fb = bool(fallback_mask[ri])
            s5_row = (
                np.where(np.isfinite(score_5m[ri]), score_5m[ri], np.nan)
                if (score_5m is not None and not is_fb)
                else np.full(len(codes), np.nan, dtype=np.float32)
            )
            df_day = pd.DataFrame(
                {
                    "code": codes_arr[mask],
                    "score": sig_for_sweep[ri, mask].astype(np.float32),
                    "focal_minesweep_blend": fms[ri, mask].astype(np.float32),
                    "score_5m_active": s5_row[mask].astype(np.float32),
                }
            )
            append_live_scores(
                "cn_micro_m2",
                dt_s,
                df_day,
                symbol_col="code",
                score_col="score",
                sub_cols=["focal_minesweep_blend", "score_5m_active"],
                score_dir=score_dir,
                allow_overwrite=False,
            )
    except Exception as exc:
        print(f"[WARN] Failed appending signal health scores for cn_micro_m2: {exc}", file=sys.stderr, flush=True)


def maybe_append_c4_live_health_scores(
    *,
    cal: pd.DatetimeIndex,
    codes: list[str],
    hold_safe: np.ndarray,
    expert_z_np: np.ndarray,
    c4_mats: dict[str, np.ndarray],
    export_dates: list[str],
    hub_root: Path,
    default_hub_root: Path,
    score_dir: Path = DEFAULT_LIVE_SCORES_DIR,
    bypass_env_check: bool = False,
) -> None:
    """盘后导出双创 C4 时，将最新导出日的 `hold_safe` 截面纯 ML 专家 Z-score 按 Append-Only 追加至健康账本。"""
    if not bypass_env_check and (
        os.environ.get("CBQ_ENV", "").lower() == "test"
        or Path(hub_root).resolve() != Path(default_hub_root).resolve()
    ):
        return
    if len(cal) == 0 or not export_dates:
        return
    try:
        dt_to_idx = {d.strftime("%Y-%m-%d"): i for i, d in enumerate(cal)}
        codes_arr = np.asarray(codes, dtype=object)
        for dt_s in export_dates[-5:]:
            ri = dt_to_idx.get(dt_s)
            if ri is None:
                continue
            mask = hold_safe[ri] & np.isfinite(expert_z_np[ri])
            if not np.any(mask):
                continue
            payload: dict[str, Any] = {
                "code": codes_arr[mask],
                "score": expert_z_np[ri, mask].astype(np.float32),
            }
            sub_cols: list[str] = []
            for col in _C4_EXP_COLS:
                arr = c4_mats.get(col)
                if arr is not None and np.isfinite(arr[ri, mask]).any():
                    payload[col] = arr[ri, mask].astype(np.float32)
                    sub_cols.append(col)
            append_live_scores(
                "cn_dual20_c4",
                dt_s,
                pd.DataFrame(payload),
                symbol_col="code",
                score_col="score",
                sub_cols=sub_cols,
                score_dir=score_dir,
                allow_overwrite=False,
            )
    except Exception as exc:
        print(f"[WARN] Failed appending signal health scores for cn_dual20_c4: {exc}", file=sys.stderr, flush=True)
