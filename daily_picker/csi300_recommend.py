#!/usr/bin/env python3
"""Daily CSI300 data updater & Qlib stock recommendation script.

Workflow:
1. Refresh current CSI300 constituent list & Chinese names via cn_data_hub (csindex primary,
   local fallback).
2. Incrementally update historical daily bars (post-adjusted OHLC + raw VWAP) via cn_data_hub
   (Hithink primary + Tencent newfqkline fallback), overwriting any previously patched dates
   once final bars arrive.
3. If target date (default: today) is a trading day whose final bars are not yet published
   (e.g. 15:00-15:35 right after market close), optionally patch today's bars from post-close
   snapshots with exact post-adjustment continuity and raw VWAP.
4. Rebuild Qlib bin data & extend active constituents' end_date in instruments/csi300.txt
   without altering historical dynamic intervals.
5. Run inference with the trained Transformer (20-factor 20-day sequence) and LightGBM
   (Alpha158) models, print actionable recommendations (Top-K, dual-model consensus,
   limit-up/liquidity flags, optional rebalance diff against current holdings), and save
   Markdown + CSV reports to outputs/daily_picks/.
"""
from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import os
import pickle
import sys
import warnings
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore", category=FutureWarning)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

import numpy as np
import pandas as pd
import torch

from cn_data_hub import codes as hub_codes
from cn_data_hub.chain import ProviderChain
from cn_data_hub.pipelines.csi300_csv import (
    load_local_active_constituents as _load_local_active_constituents,
    update_csi300_store,
)

TRANSFORMER_20_COLS = [
    "RESI5", "WVMA5", "RSQR5", "KLEN", "RSQR10", "CORR5", "CORD5", "CORR10",
    "ROC60", "RESI10", "VSTD5", "RSQR60", "CORR60", "WVMA60", "STD5",
    "RSQR20", "CORD60", "CORD10", "CORR20", "KLOW",
]


def qlib_to_tx_code(qcode: str) -> str:
    return hub_codes.to_tencent(qcode)


def fetch_tencent_quotes(
    qcodes: list[str],
    batch_size: int = 60,
    *,
    chain: ProviderChain | None = None,
) -> dict[str, dict]:
    """Fetch latest daily snapshots via cn_data_hub and return legacy quote dicts."""
    hub_chain = chain if chain is not None else ProviderChain.default()
    snaps = hub_chain.snapshots(qcodes)
    return {code: snap.to_legacy_quote() for code, snap in snaps.items()}


def update_csi300_data(
    target_date: str,
    csv_dir: Path,
    qlib_dir: Path,
    repo_root: Path,
    start_history: str = "2015-01-01",
    allow_tencent_patch: bool = True,
    *,
    chain: ProviderChain | None = None,
    run_dump: bool = True,
) -> dict:
    """Incrementally update CSI300 CSVs via cn_data_hub (+ snapshot patch if needed) and dump Qlib bin."""
    return update_csi300_store(
        target_date=target_date,
        csv_dir=csv_dir,
        qlib_dir=qlib_dir,
        repo_root=repo_root,
        chain=chain,
        start_history=start_history,
        allow_snapshot_patch=allow_tencent_patch,
        run_dump=run_dump,
    )


class CPUUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if module == "torch.storage" and name == "_load_from_bytes":
            return lambda b: torch.load(io.BytesIO(b), map_location="cpu", weights_only=False)
        return super().find_class(module, name)


def load_model_meta(models_dir: Path) -> dict:
    """Load model_meta.json (if present) for exact RobustZScoreNorm fit bounds and report metadata."""
    fallback = {
        "version": "static-2021",
        "trained_at": None,
        "data_latest_date": None,
        "train_start": "2015-01-01",
        "train_end": "2021-12-31",
        "valid_start": "2022-01-01",
        "valid_end": "2022-12-31",
        "fit_start_time": "2015-01-01",
        "fit_end_time": "2021-12-31",
        "device": "local",
        "is_fallback": True,
    }
    candidates = [
        models_dir / "model_meta.json",
        Path("~/.qlib/models/model_meta.json").expanduser(),
    ]
    for p in candidates:
        if p.exists():
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                merged = {**fallback, **raw, "is_fallback": False}
                merged["fit_start_time"] = str(merged.get("fit_start_time") or merged["train_start"])
                merged["fit_end_time"] = str(merged.get("fit_end_time") or merged["train_end"])
                return merged
            except Exception as exc:
                print(f"[警告] 读取 {p} 失败，回退默认静态拟合窗口：{exc}", file=sys.stderr)
    return fallback


def resolve_model_path(models_dir: Path, subdir: str) -> Path:
    candidates = [
        models_dir / subdir / "params.pkl",
        Path("~/.qlib/models").expanduser() / subdir / "params.pkl",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"Model params.pkl not found in {[str(c) for c in candidates]}")


def load_transformer_model(path: Path):
    with path.open("rb") as f:
        model = CPUUnpickler(f).load()
    model.device = torch.device("cpu")
    model.model = model.model.to("cpu")
    model.n_jobs = 0
    return model


def load_lightgbm_model(path: Path):
    with path.open("rb") as f:
        return pickle.load(f)


def run_models(
    qlib_dir: Path,
    eval_date: str,
    prev_date: str,
    models_root: Path,
    model_mode: str,
    model_meta: dict | None = None,
) -> dict[str, pd.Series]:
    import qlib
    from qlib.constant import REG_CN
    from qlib.utils import init_instance_by_config

    meta = model_meta if model_meta is not None else load_model_meta(models_root)
    fit_start_time = str(meta.get("fit_start_time") or "2015-01-01")
    fit_end_time = str(meta.get("fit_end_time") or "2021-12-31")
    handler_end_time = max(eval_date, fit_end_time)

    qlib.init(provider_uri=str(qlib_dir), region=REG_CN)
    preds: dict[str, pd.Series] = {}

    if model_mode in ("both", "transformer"):
        tr_path = resolve_model_path(models_root, "csi300_transformer")
        print(
            f"      Transformer 权重={tr_path} | 版本={meta.get('version')} | "
            f"RobustZScoreNorm 拟合区间={fit_start_time}~{fit_end_time}",
            file=sys.stderr,
        )
        tr_model = load_transformer_model(tr_path)
        tr_ds = init_instance_by_config(
            {
                "class": "TSDatasetH",
                "module_path": "qlib.data.dataset",
                "kwargs": {
                    "handler": {
                        "class": "Alpha158",
                        "module_path": "qlib.contrib.data.handler",
                        "kwargs": {
                            "start_time": fit_start_time,
                            "end_time": handler_end_time,
                            "fit_start_time": fit_start_time,
                            "fit_end_time": fit_end_time,
                            "instruments": "csi300",
                            "infer_processors": [
                                {
                                    "class": "FilterCol",
                                    "kwargs": {
                                        "fields_group": "feature",
                                        "col_list": TRANSFORMER_20_COLS,
                                    },
                                },
                                {
                                    "class": "RobustZScoreNorm",
                                    "kwargs": {"fields_group": "feature", "clip_outlier": True},
                                },
                                {
                                    "class": "Fillna",
                                    "kwargs": {"fields_group": "feature"},
                                },
                            ],
                            "learn_processors": [],
                            "label": ["Ref($close, -2) / Ref($close, -1) - 1"],
                        },
                    },
                    "segments": {"test": (prev_date, eval_date)},
                    "step_len": 20,
                },
            }
        )
        preds["transformer"] = tr_model.predict(tr_ds)

    if model_mode in ("both", "lightgbm"):
        lgb_path = resolve_model_path(models_root, "csi300_lightgbm")
        lgb_model = load_lightgbm_model(lgb_path)
        lookback_start = (dt.date.fromisoformat(eval_date) - dt.timedelta(days=180)).isoformat()
        lgb_ds = init_instance_by_config(
            {
                "class": "DatasetH",
                "module_path": "qlib.data.dataset",
                "kwargs": {
                    "handler": {
                        "class": "Alpha158",
                        "module_path": "qlib.contrib.data.handler",
                        "kwargs": {
                            "start_time": lookback_start,
                            "end_time": eval_date,
                            "fit_start_time": lookback_start,
                            "fit_end_time": eval_date,
                            "instruments": "csi300",
                        },
                    },
                    "segments": {"test": (prev_date, eval_date)},
                },
            }
        )
        preds["lightgbm"] = lgb_model.predict(lgb_ds, segment="test")

    return preds


def compute_market_stats(csv_dir: Path, qcodes: list[str], eval_date: str, latest_quotes: dict[str, dict]) -> dict[str, dict]:
    """Compute unadjusted price, 1-day return, 5-day return, and turnover (亿元) per stock."""
    stats: dict[str, dict] = {}
    for qcode in qcodes:
        csv_path = csv_dir / f"{qcode}.csv"
        if not csv_path.exists():
            continue
        df = pd.read_csv(csv_path)
        df = df[df["date"] <= eval_date]
        if df.empty:
            continue
        last = df.iloc[-1]
        if str(last["date"]) != eval_date:
            continue
        close_hfq = float(last["close"])
        ret_1d = (close_hfq / float(df.iloc[-2]["close"]) - 1.0) * 100.0 if len(df) >= 2 else np.nan
        ret_5d = (close_hfq / float(df.iloc[-6]["close"]) - 1.0) * 100.0 if len(df) >= 6 else np.nan
        vol = float(last["volume"])
        vwap = float(last["vwap"])
        amount_yi = (vol * vwap) / 1e8

        q = latest_quotes.get(qcode)
        if q and q.get("date") == eval_date and q.get("close", 0) > 0:
            raw_close = q["close"]
            amount_yi = q["amount"] / 1e8
        else:
            raw_close = close_hfq if qcode == "SH000300" else vwap

        limit_pct = 19.5 if (qcode.startswith("SH688") or qcode.startswith("SZ300") or qcode.startswith("SZ301")) else 9.5
        is_limit_up = bool(pd.notna(ret_1d) and ret_1d >= limit_pct)
        is_limit_down = bool(pd.notna(ret_1d) and ret_1d <= -limit_pct)

        stats[qcode] = {
            "price": raw_close,
            "ret_1d": ret_1d,
            "ret_5d": ret_5d,
            "amount_yi": amount_yi,
            "limit_flag": "涨停" if is_limit_up else ("跌停" if is_limit_down else ""),
        }
    return stats


def cs_zscore_series(s: pd.Series) -> pd.Series:
    std = s.std()
    if pd.isna(std) or std == 0:
        return s * 0.0
    return ((s - s.mean()) / std).clip(-3.0, 3.0)


def build_ranking_table(
    preds: dict[str, pd.Series],
    eval_date: str,
    prev_date: str,
    names: dict[str, str],
    mkt_stats: dict[str, dict],
    blend: str = "zscore70",
) -> tuple[pd.DataFrame, set[str], str, str]:
    rows: dict[str, dict] = {}
    has_both = "transformer" in preds and "lightgbm" in preds

    def _compute_day_scores(dt_str: str) -> pd.DataFrame:
        recs: dict[str, dict] = {}
        for model_name, pred_s in preds.items():
            if dt_str not in pred_s.index.get_level_values(0):
                continue
            day_s = pred_s.loc[dt_str].squeeze().dropna()
            z_s = cs_zscore_series(day_s)
            r_s = day_s.rank(pct=True)
            sorted_codes = day_s.sort_values(ascending=False).index.tolist()
            for rank, code in enumerate(sorted_codes, start=1):
                rec = recs.setdefault(code, {"code": code, "name": names.get(code, "")})
                rec[f"{model_name}_score"] = float(day_s.loc[code])
                rec[f"{model_name}_z"] = float(z_s.loc[code])
                rec[f"{model_name}_pct"] = float(r_s.loc[code])
                rec[f"{model_name}_rank"] = rank
        out = pd.DataFrame(recs.values())
        if out.empty:
            return out
        if has_both and "transformer_z" in out.columns and "lightgbm_z" in out.columns:
            out["zscore70_score"] = 0.7 * out["transformer_z"] + 0.3 * out["lightgbm_z"]
            out["zscore50_score"] = 0.5 * out["transformer_z"] + 0.5 * out["lightgbm_z"]
            out["rank50_score"] = 0.5 * out["transformer_pct"] + 0.5 * out["lightgbm_pct"]
            out["rank70_score"] = 0.7 * out["transformer_pct"] + 0.3 * out["lightgbm_pct"]
            for k in ("zscore70", "zscore50", "rank50", "rank70"):
                out[f"{k}_rank"] = out[f"{k}_score"].rank(ascending=False, method="first").astype(int)
            out["avg_rank"] = (out["transformer_rank"] + out["lightgbm_rank"]) / 2.0
            out["consensus"] = (out["transformer_rank"] <= 50) & (out["lightgbm_rank"] <= 50)
        return out

    df = _compute_day_scores(eval_date)
    prev_df = _compute_day_scores(prev_date)

    if has_both and blend in ("zscore70", "zscore50", "rank50", "rank70"):
        primary_col = f"{blend}_rank"
        primary_score_col = f"{blend}_score"
    elif has_both and blend == "v3_v1_open50":
        primary_col = "zscore70_rank"
        primary_score_col = "zscore70_score"
    elif "transformer_rank" in df.columns and blend != "lightgbm":
        primary_col = "transformer_rank"
        primary_score_col = "transformer_score"
    else:
        primary_col = "lightgbm_rank"
        primary_score_col = "lightgbm_score"

    if "consensus" not in df.columns:
        df["consensus"] = False
    if "avg_rank" not in df.columns:
        df["avg_rank"] = df[primary_col].astype(float)

    df = df.sort_values([primary_col, "avg_rank"]).reset_index(drop=True)
    prev_top50: set[str] = set()
    if not prev_df.empty and primary_col in prev_df.columns:
        prev_top50 = set(prev_df.sort_values(primary_col).head(50)["code"].tolist())

    df["price"] = df["code"].map(lambda c: mkt_stats.get(c, {}).get("price", np.nan))
    df["ret_1d"] = df["code"].map(lambda c: mkt_stats.get(c, {}).get("ret_1d", np.nan))
    df["ret_5d"] = df["code"].map(lambda c: mkt_stats.get(c, {}).get("ret_5d", np.nan))
    df["amount_yi"] = df["code"].map(lambda c: mkt_stats.get(c, {}).get("amount_yi", np.nan))
    df["limit_flag"] = df["code"].map(lambda c: mkt_stats.get(c, {}).get("limit_flag", ""))
    df["in_prev_top50"] = df["code"].isin(prev_top50)
    return df, prev_top50, primary_col, primary_score_col


def load_holdings(explicit_path: str | None, picker_dir: Path) -> list[str]:
    candidates = []
    if explicit_path:
        candidates.append(Path(explicit_path).expanduser())
    else:
        candidates.extend([picker_dir / "holdings.txt", Path("~/.qlib/holdings.txt").expanduser()])
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        return []
    codes = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        token = raw.strip().split()[0] if raw.strip() else ""
        if not token or token.startswith("#"):
            continue
        token = token.upper().replace(".", "")
        if len(token) == 6 and token.isdigit():
            token = ("SH" if token.startswith(("6", "9")) else "SZ") + token
        codes.append(token)
    return list(dict.fromkeys(codes))


def compute_topk_dropout_orders(
    df: pd.DataFrame,
    holdings: list[str],
    topk: int = 50,
    n_drop: int = 5,
    rank_col: str = "transformer_rank",
) -> tuple[list[str], list[str]]:
    """Mirror Qlib TopkDropoutStrategy(topk, n_drop) sell/buy suggestions given current holdings.

    Never sells a held stock that ranks higher than every available unheld buy candidate.
    """
    ordered = df.sort_values(rank_col)["code"].tolist()
    rank_map = {c: i for i, c in enumerate(ordered, start=1)}
    held_set = set(holdings)
    held_valid = sorted([c for c in holdings if c in rank_map], key=lambda c: rank_map[c])
    held_delisted = [c for c in holdings if c not in rank_map]
    unheld = [c for c in ordered if c not in held_set]

    # 1. Delisted / removed from universe always sold first
    sells = list(held_delisted)

    # 2. If valid holdings exceed topk, trim worst-ranked excess first
    if len(held_valid) > topk:
        excess = len(held_valid) - topk
        sells.extend(list(reversed(held_valid))[:excess])
        held_pool = held_valid[:topk]
    else:
        held_pool = list(held_valid)

    # 3. Swap remaining valid holdings only against better-ranked unheld candidates, capped by n_drop
    remaining_swap_cap = max(0, n_drop - len(sells))
    if remaining_swap_cap > 0 and held_pool and unheld:
        n_cand = max(0, remaining_swap_cap + topk - len(held_pool))
        today_cands = unheld[:n_cand]
        comb = sorted([*held_pool, *today_cands], key=lambda c: rank_map[c])
        drop_n = min(remaining_swap_cap, max(0, len(comb) - topk))
        if drop_n > 0:
            drop_zone = set(comb[-drop_n:])
            sells.extend(c for c in reversed(held_pool) if c in drop_zone)

    remaining_count = max(0, len(holdings) - len(sells))
    buy_slots = max(0, topk - remaining_count)
    buys = unheld[:buy_slots]
    return sells, buys


BLEND_LABELS = {
    "zscore70_rank": "双模型综合评分 ZScore 70/30（70% Transformer + 30% LightGBM）",
    "zscore50_rank": "双模型综合评分 ZScore 50/50（等权截面标准化）",
    "rank50_rank": "双模型综合评分 Rank 50/50（等权排名百分位）",
    "rank70_rank": "双模型综合评分 Rank 70/30（70% Transformer + 30% LightGBM）",
    "transformer_rank": "Transformer 单模型（20因子×20日序列）",
    "lightgbm_rank": "LightGBM 单模型（Alpha158 全量158因子）",
    "v3_v1_open50_rank": "V3+V1 Open 50/50（进攻稳健主力 · 次日开盘）",
}


def format_markdown_report(
    eval_date: str,
    fetch_info: dict,
    df: pd.DataFrame,
    idx_stat: dict,
    topk: int,
    n_drop: int,
    holdings: list[str],
    primary_col: str,
    primary_score_col: str,
    model_meta: dict | None = None,
) -> str:
    lines: list[str] = []
    providers = fetch_info.get("providers") or []
    primary_provider = providers[0] if providers else "cn_data_hub"
    official_dt = fetch_info.get("official_end_date") or fetch_info.get("baostock_latest_date") or ""
    if fetch_info.get("skipped"):
        data_src = f"本地现有数据至 `{eval_date}`（本次跳过拉取）"
    elif fetch_info.get("tencent_patched_today"):
        data_src = (
            f"{primary_provider} 官方至 `{official_dt}` + 盘后收盘价补齐 `{eval_date}`"
            f"（{fetch_info['tencent_patched_stocks']} 只，已严格后复权对齐）"
        )
    else:
        data_src = f"{primary_provider} 官方日线至 `{eval_date}`"

    primary_label = BLEND_LABELS.get(primary_col, primary_col)
    has_both = "transformer_rank" in df.columns and "lightgbm_rank" in df.columns

    lines.append(f"# A股沪深300 Qlib 每日选股推荐（{eval_date}）\n")
    lines.append(f"- **信号基准日**：`{eval_date}`（适用于下一交易日尾盘参考）")
    lines.append(f"- **数据口径**：{data_src}")
    if model_meta:
        lines.append(
            f"- **模型版本**：`{model_meta.get('version', 'static-2021')}`"
            f"（训练区间 `{model_meta.get('train_start', '2015-01-01')} ~ {model_meta.get('train_end', '2021-12-31')}`"
            f" · 验证区间 `{model_meta.get('valid_start', '2022-01-01')} ~ {model_meta.get('valid_end', '2022-12-31')}`"
            f" · 设备 `{model_meta.get('device', 'local')}`）"
        )
    if idx_stat:
        lines.append(
            f"- **沪深300（SH000300）**：收盘 `{idx_stat['price']:.2f}` | 今日 `{idx_stat['ret_1d']:+.2f}%` | 近5日 `{idx_stat['ret_5d']:+.2f}%` | 成交额 `{idx_stat['amount_yi']:.1f}` 亿元"
        )
    lines.append(f"- **主排序策略**：**{primary_label}**")
    lines.append(
        "- **历史回测参考**（动态无偏差沪深300，万一免五费率，`topk=50, n_drop=5`）："
        "`ZScore 70/30` 在 2023–2026 扣费年化超额 `+10.46%`（IR `1.20`，最大回撤 `-16.45%`），"
        "在 2020–2022 熊市年化超额 `+9.95%`（IR `1.33`）；`Rank 50/50` 在 Top20 集中持仓 2023–2026 年化超额 `+13.71%`（IR `1.11`）。\n"
    )

    show_n = min(topk, 25)
    lines.append(f"## 一、主榜 Top {show_n} 推荐清单（按 {primary_label}）\n")
    if has_both:
        lines.append("| 综合排 | 代码 | 名称 | 收盘价 | 今日涨跌 | 近5日 | 成交额(亿) | 综合分 | TR排 | LGB排 | Rank50排 | 状态 |")
        lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    else:
        lines.append("| 排名 | 代码 | 名称 | 收盘价 | 今日涨跌 | 近5日 | 成交额(亿) | 模型分 | 状态 |")
        lines.append("|---:|---|---|---:|---:|---:|---:|---:|---|")

    for r in df.head(show_n).itertuples():
        tags = []
        if getattr(r, "consensus", False):
            tags.append("双模型共振")
        if r.limit_flag:
            tags.append(f"⚠️{r.limit_flag}")
        if not r.in_prev_top50:
            tags.append("新晋Top50")
        tag_str = " / ".join(tags) if tags else "延续Top50"
        rank = int(getattr(r, primary_col))
        score = float(getattr(r, primary_score_col))
        if has_both:
            r50 = int(getattr(r, "rank50_rank", rank))
            lines.append(
                f"| {rank} | `{r.code}` | {r.name} | {r.price:.2f} | {r.ret_1d:+.2f}% | "
                f"{r.ret_5d:+.2f}% | {r.amount_yi:.1f} | {score:+.3f} | #{int(r.transformer_rank)} | "
                f"#{int(r.lightgbm_rank)} | #{r50} | {tag_str} |"
            )
        else:
            lines.append(
                f"| {rank} | `{r.code}` | {r.name} | {r.price:.2f} | {r.ret_1d:+.2f}% | "
                f"{r.ret_5d:+.2f}% | {r.amount_yi:.1f} | {score:+.4f} | {tag_str} |"
            )
    lines.append("")

    if has_both and "consensus" in df.columns and df["consensus"].any():
        cons = df[df["consensus"]].sort_values("rank50_rank")
        lines.append(f"## 二、双模型共振精选（同时进入 Transformer 与 LightGBM Top 50，共 {len(cons)} 只）\n")
        lines.append("| Rank50序 | 代码 | 名称 | 收盘价 | 今日涨跌 | 近5日 | 成交额(亿) | Transformer排/分 | LightGBM排/分 | 备注 |")
        lines.append("|---:|---|---|---:|---:|---:|---:|---|---|---|")
        for r in cons.head(20).itertuples():
            note = []
            if r.limit_flag:
                note.append(f"⚠️{r.limit_flag}")
            if not r.in_prev_top50:
                note.append("新晋")
            lines.append(
                f"| #{int(r.rank50_rank)} | `{r.code}` | {r.name} | {r.price:.2f} | {r.ret_1d:+.2f}% | {r.ret_5d:+.2f}% | "
                f"{r.amount_yi:.1f} | #{int(r.transformer_rank)} ({r.transformer_score:+.4f}) | "
                f"#{int(r.lightgbm_rank)} ({r.lightgbm_score:+.4f}) | {' '.join(note) or '-'} |"
            )
        lines.append("")

    if has_both:
        lgb_top = df.sort_values("lightgbm_rank").head(10)
        lines.append("## 三、LightGBM（Alpha158 全量158因子）Top 10 独立参考\n")
        lines.append("| 排名 | 代码 | 名称 | 收盘价 | 今日涨跌 | 近5日 | LightGBM分 | Transformer排 | 状态 |")
        lines.append("|---:|---|---|---:|---:|---:|---:|---:|---|")
        for r in lgb_top.itertuples():
            tags = []
            if r.consensus:
                tags.append("双模型共振")
            if r.limit_flag:
                tags.append(f"⚠️{r.limit_flag}")
            lines.append(
                f"| {int(r.lightgbm_rank)} | `{r.code}` | {r.name} | {r.price:.2f} | {r.ret_1d:+.2f}% | "
                f"{r.ret_5d:+.2f}% | {r.lightgbm_score:+.4f} | #{int(r.transformer_rank)} | {' / '.join(tags) or '-'} |"
            )
        lines.append("")

    curr_top50 = set(df.head(topk)["code"].tolist())
    newly_entered = df[df["code"].isin(curr_top50) & (~df["in_prev_top50"])]
    if not newly_entered.empty:
        lines.append(f"## 四、相比上一交易日新晋 Top {topk} 标的（共 {len(newly_entered)} 只）\n")
        items = [f"`{r.code}` {r.name} (#{int(getattr(r, primary_col))}, 今日{r.ret_1d:+.2f}%)" for r in newly_entered.head(15).itertuples()]
        lines.append("、".join(items) + "\n")

    if holdings:
        sells, buys = compute_topk_dropout_orders(df, holdings, topk=topk, n_drop=n_drop, rank_col=primary_col)
        name_map = dict(zip(df["code"], df["name"]))
        lines.append(f"## 五、基于当前持仓的 TopkDropout(topk={topk}, n_drop={n_drop}) 调仓建议\n")
        lines.append(f"- 当前持仓数：`{len(holdings)}` 只")
        lines.append("- **建议卖出**：" + ("、".join(f"`{c}` {name_map.get(c, '')}" for c in sells) if sells else "无"))
        lines.append("- **建议买入**：" + ("、".join(f"`{c}` {name_map.get(c, '')}" for c in buys) if buys else "无"))
        lines.append("")

    lines.append("> 风险提示：模型基于历史量价因子（Alpha158 / 精选20因子）生成日频截面打分，回测超额对应分散持仓（`topk=50, n_drop=5` 或双模型 `topk=20, n_drop=2`）；单票/极度集中持仓波动显著放大，涨停股注意次日成交可行性。")
    return "\n".join(lines)


def main() -> None:
    picker_dir = Path(__file__).resolve().parent
    repo_root = picker_dir.parent

    parser = argparse.ArgumentParser(description="每日更新沪深300数据并运行 Qlib A股选股策略")
    parser.add_argument("--date", default=dt.date.today().isoformat(), help="目标日期 YYYY-MM-DD（默认今天）")
    parser.add_argument("--skip-fetch", action="store_true", help="跳过拉取数据，直接用本地最新数据推理")
    parser.add_argument("--no-tencent-patch", action="store_true", help="禁用盘后快照当日补齐（仅用最终日线数据）")
    parser.add_argument("--model", choices=["both", "transformer", "lightgbm"], default="both", help="运行的模型（默认 both）")
    parser.add_argument(
        "--blend",
        choices=["zscore70", "rank50", "zscore50", "rank70", "transformer", "lightgbm", "v3_v1_open50"],
        default="zscore70",
        help="主排序综合评分方式（默认 zscore70；Top20 进攻稳健主力推荐 v3_v1_open50）",
    )
    parser.add_argument("--topk", type=int, default=50, help="组合持股数（默认 50，与动态池最优回测口径一致）")
    parser.add_argument("--n-drop", type=int, default=5, help="单日最大换股数（默认 5）")
    parser.add_argument("--holdings", default=None, help="可选：当前持仓文件路径（默认读 daily_picker/holdings.txt）")
    parser.add_argument("--csv-dir", default="~/.qlib/stock_data/baostock_csi300")
    parser.add_argument("--qlib-dir", default="~/.qlib/qlib_data/cn_data_csi300")
    parser.add_argument("--models-dir", default=str(picker_dir / "models"))
    parser.add_argument("--out-dir", default="outputs/daily_picks")
    args = parser.parse_args()

    csv_dir = Path(args.csv_dir).expanduser()
    qlib_dir = Path(args.qlib_dir).expanduser()
    models_dir = Path(args.models_dir).expanduser()
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = repo_root / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    fetch_info: dict = {
        "skipped": args.skip_fetch,
        "latest_date": "",
        "baostock_latest_date": "",
        "tencent_patched_today": False,
        "tencent_patched_stocks": 0,
        "latest_quotes": {},
    }

    if not args.skip_fetch:
        print(f"[1/3] 正在更新沪深300数据至 {args.date} ...", file=sys.stderr)
        fetch_info = update_csi300_data(
            target_date=args.date,
            csv_dir=csv_dir,
            qlib_dir=qlib_dir,
            repo_root=repo_root,
            allow_tencent_patch=not args.no_tencent_patch,
        )
        official_dt = fetch_info.get("official_end_date") or fetch_info.get("baostock_latest_date") or ""
        print(
            f"[1/3] 数据更新完成：最新交易日={fetch_info['latest_date']} "
            f"(官方最新={official_dt}, providers={fetch_info.get('providers', [])}, "
            f"盘后补齐今日={fetch_info['tencent_patched_today']} [{fetch_info['tencent_patched_stocks']}只])",
            file=sys.stderr,
        )
    else:
        print("[1/3] 已跳过数据拉取，使用本地现有数据。", file=sys.stderr)

    cal_lines = (qlib_dir / "calendars" / "day.txt").read_text(encoding="utf-8").strip().splitlines()
    cal_dates = [d.strip() for d in cal_lines if d.strip() <= args.date]
    if len(cal_dates) < 2:
        raise RuntimeError(f"交易日历数据不足，无法推理：{qlib_dir / 'calendars' / 'day.txt'}")
    eval_date = cal_dates[-1]
    prev_date = cal_dates[-2]

    model_meta = load_model_meta(models_dir)
    print(f"[2/3] 正在运行 Qlib 模型推理（{args.model}，信号日={eval_date}，模型={model_meta.get('version')}）...", file=sys.stderr)
    preds = run_models(
        qlib_dir=qlib_dir,
        eval_date=eval_date,
        prev_date=prev_date,
        models_root=models_dir,
        model_mode=args.model,
        model_meta=model_meta,
    )

    names = json.loads((qlib_dir / "stock_names.json").read_text(encoding="utf-8"))
    all_pred_codes = sorted({c for s in preds.values() for c in s.loc[eval_date].index.tolist()})
    mkt_stats = compute_market_stats(csv_dir, ["SH000300"] + all_pred_codes, eval_date, fetch_info.get("latest_quotes", {}))
    idx_stat = mkt_stats.get("SH000300", {})

    df, _, primary_col, primary_score_col = build_ranking_table(
        preds, eval_date, prev_date, names, mkt_stats, blend=args.blend
    )
    holdings = load_holdings(args.holdings, picker_dir)

    md_path = out_dir / f"picks_{eval_date}.md"
    csv_path = out_dir / f"picks_{eval_date}.csv"
    tmp_csv = csv_path.with_name(f".{csv_path.name}.tmp.{os.getpid()}")
    df.to_csv(tmp_csv, index=False, encoding="utf-8-sig")
    os.replace(tmp_csv, csv_path)

    # Refresh V3+V1 Open50/50 live signals & enrich picks CSV when V3 live-fold models are installed
    v3_models_dir = Path(os.environ.get("CSI300_V3_MODELS_DIR", "~/.qlib/csi300_v2_models")).expanduser()
    v3_cache_dir = Path(os.environ.get("CSI300_V3_CACHE_DIR", "~/.qlib/csi300_v2_cache")).expanduser()
    v3_script = repo_root / "csi300_v2" / "export_v3_live.py"
    _out_str = str(out_dir.resolve())
    _is_tmp_out = _out_str.startswith(("/tmp/", "/private/tmp/", "/var/folders/"))
    _require_v3 = args.blend == "v3_v1_open50"

    if _require_v3 or (not _is_tmp_out and (v3_models_dir / "v3_live_meta.json").is_file() and v3_script.is_file()):
        if _require_v3 and not ((v3_models_dir / "v3_live_meta.json").is_file() and v3_script.is_file()):
            raise RuntimeError(
                f"--blend v3_v1_open50 需要已安装的 V3 实盘模型与导出脚本，但缺失: "
                f"meta={v3_models_dir / 'v3_live_meta.json'}, script={v3_script}"
            )
        try:
            sys.path.insert(0, str(repo_root / "csi300_v2"))
            import export_v3_live as ev3

            v3_res = ev3.run_export(
                qlib_data_dir=qlib_dir,
                cache_dir=v3_cache_dir,
                models_dir=v3_models_dir,
                rolling_dir=Path("~/.qlib/models/rolling_2020_2026").expanduser(),
                small_cap_panels_dir=Path("~/.qlib/qlib_data/cn_data_full/small_cap_cache/panels").expanduser(),
                picks_dir=out_dir,
                end_date=eval_date,
                enrich_picks=True,
            )
            print(
                f"[V3] 已同步 V3+V1 Open50/50 实时信号至 {v3_res['date_max']} "
                f"（耗时 {v3_res['elapsed_sec']}s，已补齐 {len(v3_res['enriched_picks_dates'])} 日 CSV）",
                file=sys.stderr,
            )
        except Exception as exc:
            if _require_v3:
                raise RuntimeError(f"--blend v3_v1_open50 实时信号同步失败，禁止静默降级为 V1：{exc}") from exc
            print(f"[警告] V3+V1 Open50/50 实时信号同步失败（不影响 V1 推荐）：{exc}", file=sys.stderr)

    if _require_v3:
        enriched_df = pd.read_csv(csv_path, encoding="utf-8-sig")
        if (
            "v3_v1_open50_rank" not in enriched_df.columns
            or "v3_v1_open50_score" not in enriched_df.columns
            or enriched_df["v3_v1_open50_rank"].notna().sum() == 0
        ):
            raise RuntimeError(
                f"--blend v3_v1_open50 导出后 {csv_path.name} 仍缺少有效 v3_v1_open50_rank/score，禁止静默降级！"
            )
        df = enriched_df.sort_values(["v3_v1_open50_rank", "avg_rank"]).reset_index(drop=True)
        primary_col = "v3_v1_open50_rank"
        primary_score_col = "v3_v1_open50_score"

    report_md = format_markdown_report(
        eval_date=eval_date,
        fetch_info=fetch_info,
        df=df,
        idx_stat=idx_stat,
        topk=args.topk,
        n_drop=args.n_drop,
        holdings=holdings,
        primary_col=primary_col,
        primary_score_col=primary_score_col,
        model_meta=model_meta,
    )
    tmp_md = md_path.with_name(f".{md_path.name}.tmp.{os.getpid()}")
    tmp_md.write_text(report_md, encoding="utf-8")
    os.replace(tmp_md, md_path)

    print(f"[3/3] 已生成报告：\n  - {md_path}\n  - {csv_path}\n", file=sys.stderr)
    print(report_md)


if __name__ == "__main__":
    main()
