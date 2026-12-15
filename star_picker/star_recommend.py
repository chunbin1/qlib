"""Daily STAR Market scoring, MA20/60 regime state machine, and recommendation generator.

Reads production weights (`lgb_dual20_pure_5d.txt`, `lgb_star_plus_5d.txt`, and optional `tr_5d.pkl`)
from `~/.qlib/models/star_picker/` (or `star_picker/models/`), computes:
  - Dual-5d mine-sweeping percentile (`mine_rank_pct`, safe if >= 0.35)
  - 60d risk-adjusted Sharpe momentum (`mom60_sharpe` & rank within liquid safe pool)
  - 20d avg daily turnover (`amount_20d_wan`, `liq_pct`, `in_liq30`, `in_liq50`)
  - Adjusted STAR equal-weight MA20/MA60 regime (`bull` 95% / `neutral` 50% / `bear` 0%)

Writes:
  - `outputs/star_picks/picks_YYYY-MM-DD.csv`
  - `outputs/star_picks/picks_YYYY-MM-DD.meta.json`
  - `outputs/star_picks/picks_YYYY-MM-DD.md`
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import sys
import urllib.request
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import lightgbm as lgb
import numpy as np
import pandas as pd
import qlib
from qlib.constant import REG_CN
from qlib.data import D
from qlib.utils import init_instance_by_config

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "daily_picker"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_star_lgb_experiments as lgb_exp  # noqa: E402
from update_star_data import update_star_data  # noqa: E402

QLIB_DATA_DIR = Path("~/.qlib/qlib_data/cn_data_full").expanduser()
HOME_MODELS_DIR = Path("~/.qlib/models/star_picker").expanduser()
LOCAL_MODELS_DIR = Path(__file__).resolve().parent / "models"
DEFAULT_OUT_DIR = REPO_ROOT / "outputs" / "star_picks"
NAMES_JSON = QLIB_DATA_DIR / "star_stock_names.json"
SH000688_CSV = REPO_ROOT / "outputs" / "star_market" / "sh000688.csv"

TRANSFORMER_FEATURES: list[str] = [
    "RESI5", "WVMA5", "RSQR5", "KLEN", "RSQR10",
    "CORR5", "CORD5", "CORR10", "ROC60", "RESI10",
    "VSTD5", "RSQR60", "CORR60", "WVMA60", "STD5",
    "RSQR20", "CORD60", "CORD10", "CORR20", "KLOW",
]


def resolve_models_dir(models_dir: Path | None = None) -> Path:
    if models_dir is not None and (models_dir / "model_meta.json").is_file():
        return models_dir
    if (HOME_MODELS_DIR / "model_meta.json").is_file():
        return HOME_MODELS_DIR
    if (LOCAL_MODELS_DIR / "model_meta.json").is_file():
        return LOCAL_MODELS_DIR
    raise FileNotFoundError("Missing STAR production models. Run `star_picker/retrain.py` first.")


def fetch_star50_latest(*, skip_fetch: bool = False) -> dict[str, Any]:
    """Fetch latest STAR 50 (SH000688) daily bars from Tencent API and update local CSV.

    When `skip_fetch=True`, only reads the local cached CSV without making network requests.
    """
    if not skip_fetch:
        try:
            url = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param=sh000688,day,2022-01-01,2030-12-31,2000,qfq"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=15) as r:
                data = json.loads(r.read().decode("utf-8"))
            bars = data["data"]["sh000688"].get("day") or data["data"]["sh000688"].get("qfqday") or []
            if bars:
                SH000688_CSV.parent.mkdir(parents=True, exist_ok=True)
                with SH000688_CSV.open("w", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    w.writerow(["date", "open", "close", "high", "low", "volume"])
                    for b in bars:
                        w.writerow(b[:6])
                last = bars[-1]
                prev = bars[-2] if len(bars) >= 2 else last
                chg_pct = (float(last[2]) / float(prev[2]) - 1.0) * 100.0 if float(prev[2]) > 0 else 0.0
                return {"date": last[0], "close": round(float(last[2]), 2), "change_pct": round(chg_pct, 2)}
        except Exception:
            pass
    candidates: list[Path] = []
    env_csv = os.environ.get("QLIB_STAR50_CSV", "").strip()
    if env_csv:
        candidates.append(Path(env_csv).expanduser())
    candidates.append(SH000688_CSV)
    for csv_cand in candidates:
        if csv_cand.is_file():
            df = pd.read_csv(csv_cand)
            if len(df) >= 2:
                c1, c0 = float(df.iloc[-1]["close"]), float(df.iloc[-2]["close"])
                return {"date": str(df.iloc[-1]["date"]), "close": round(c1, 2), "change_pct": round((c1 / c0 - 1.0) * 100.0, 2)}
    return {"date": None, "close": None, "change_pct": None}


def _load_torch_pickle_cpu(path: Path) -> Any:
    import io
    import torch

    class _CpuUnpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str) -> Any:
            if module == "torch.storage" and name == "_load_from_bytes":
                return lambda b: torch.load(io.BytesIO(b), map_location="cpu", weights_only=False)
            return super().find_class(module, name)

    with path.open("rb") as f:
        return _CpuUnpickler(f).load()


def score_tr_5d(models_dir: Path, meta: dict[str, Any], target_date: str) -> pd.Series | None:
    tr_path = models_dir / "tr_5d.pkl"
    if not tr_path.is_file():
        return None
    import torch

    model = _load_torch_pickle_cpu(tr_path)
    for attr_name in ("Transformer_model", "model"):
        mod = getattr(model, attr_name, None)
        if mod is not None and hasattr(mod, "to"):
            mod.to("cpu")
    model.device = torch.device("cpu")
    model.n_jobs = 0

    # Build TSDatasetH with exact training fit range for RobustZScoreNorm alignment
    cal = pd.DatetimeIndex(D.calendar(freq="day"))
    t_idx = cal.get_indexer([pd.Timestamp(target_date)], method="pad")[0]
    test_start = cal[max(0, t_idx - 25)].strftime("%Y-%m-%d")
    dataset = init_instance_by_config(
        {
            "class": "TSDatasetH",
            "module_path": "qlib.data.dataset",
            "kwargs": {
                "handler": {
                    "class": "Alpha158",
                    "module_path": "qlib.contrib.data.handler",
                    "kwargs": {
                        "start_time": meta["fit_start_time"],
                        "end_time": max(target_date, meta["fit_end_time"]),
                        "fit_start_time": meta["fit_start_time"],
                        "fit_end_time": meta["fit_end_time"],
                        "instruments": "star_market",
                        "infer_processors": [
                            {"class": "FilterCol", "kwargs": {"fields_group": "feature", "col_list": list(TRANSFORMER_FEATURES)}},
                            {"class": "RobustZScoreNorm", "kwargs": {"fields_group": "feature", "clip_outlier": True}},
                            {"class": "Fillna", "kwargs": {"fields_group": "feature"}},
                        ],
                        "learn_processors": [{"class": "DropnaLabel"}],
                        "label": ["Ref($close, -2) / Ref($close, -1) - 1"],
                    },
                },
                "segments": {
                    "train": [meta["fit_start_time"], meta["fit_end_time"]],
                    "valid": [meta["valid_start"], meta["valid_end"]],
                    "test": [test_start, target_date],
                },
                "step_len": 20,
            },
        }
    )
    pred = model.predict(dataset)
    if isinstance(pred, pd.DataFrame):
        pred = pred.squeeze()
    pred.index.names = ["datetime", "instrument"]
    day_slice = pred.loc[pd.Timestamp(target_date)]
    return day_slice


def generate_picks(
    out_dir: Path,
    target_date: str | None = None,
    skip_fetch: bool = False,
    mirror_main: bool = False,
    *,
    qlib_dir: Path | None = None,
    models_dir: Path | None = None,
    no_tencent_patch: bool = False,
    discover_new: bool = False,
) -> Path:
    data_dir = Path(qlib_dir or QLIB_DATA_DIR).expanduser()
    update_info: dict[str, Any] = {"skipped": bool(skip_fetch)}
    if not skip_fetch:
        print(f"[STAR Picks] Updating STAR Market daily bars in {data_dir}...", flush=True)
        try:
            update_info = update_star_data(
                target_date=target_date,
                qlib_dir=data_dir,
                allow_tencent_patch=not no_tencent_patch,
                discover_new=discover_new,
            )
            print(
                f"[STAR Picks] Data update done: latest={update_info.get('latest_date')}, "
                f"official_updated={update_info.get('official_updated_stocks', 0)}, "
                f"new_ipos={update_info.get('new_stocks_added', 0)}, "
                f"snapshot_patched={update_info.get('tencent_patched_stocks', 0)}, "
                f"providers={update_info.get('providers', [])} "
                f"({update_info.get('elapsed_sec', 0)}s)",
                flush=True,
            )
        except Exception as exc:
            cal_file = data_dir / "calendars" / "day.txt"
            star_file = data_dir / "instruments" / "star_market.txt"
            has_local_star = (
                cal_file.is_file()
                and bool(cal_file.read_text(encoding="utf-8").strip())
                and star_file.is_file()
                and bool(star_file.read_text(encoding="utf-8").strip())
            )
            if not has_local_star:
                raise
            print(
                f"[STAR Picks][警告] 行情更新失败（{exc}），回退使用本地 Qlib 历史数据。",
                file=sys.stderr,
                flush=True,
            )
            update_info = {"fallback_local": True, "error": str(exc)}

    qlib.init(provider_uri=str(data_dir), region=REG_CN)
    resolved_models_dir = resolve_models_dir(models_dir)
    meta = json.loads((resolved_models_dir / "model_meta.json").read_text(encoding="utf-8"))
    names_path = data_dir / "star_stock_names.json"
    names = json.loads(names_path.read_text(encoding="utf-8")) if names_path.is_file() else {}

    cal = pd.DatetimeIndex(D.calendar(freq="day"))
    if len(cal) == 0:
        raise RuntimeError(f"Empty Qlib calendar in {data_dir}")
    if target_date is None:
        target_ts = cal[-1]
        target_date = target_ts.strftime("%Y-%m-%d")
    else:
        req_ts = pd.Timestamp(target_date)
        valid_cal = cal[cal <= req_ts]
        if len(valid_cal) == 0:
            raise ValueError(f"No trading dates <= {target_date} in {data_dir}")
        target_ts = valid_cal[-1]
        target_date = target_ts.strftime("%Y-%m-%d")

    # Load ~180 calendar days of history for 60d momentum, MA60 regime, and Alpha158 rolling features
    t_idx = cal.get_indexer([target_ts], method="pad")[0]
    hist_start = cal[max(0, t_idx - 140)].strftime("%Y-%m-%d")

    star_df, star_plus_cols = lgb_exp.load_panel("star_market", hist_start, target_date, include_custom=True)
    day_feats = star_df.loc[target_ts]

    # 1. LightGBM models inference
    pure_cols = json.loads((resolved_models_dir / "lgb_dual20_pure_5d_features.json").read_text(encoding="utf-8"))
    bst_pure = lgb.Booster(model_file=str(resolved_models_dir / "lgb_dual20_pure_5d.txt"))
    lgb_pure_scores = pd.Series(bst_pure.predict(day_feats[pure_cols]), index=day_feats.index, name="lgb_score")

    plus_cols = json.loads((resolved_models_dir / "lgb_star_plus_5d_features.json").read_text(encoding="utf-8"))
    bst_plus = lgb.Booster(model_file=str(resolved_models_dir / "lgb_star_plus_5d.txt"))
    lgb_plus_scores = pd.Series(bst_plus.predict(day_feats[plus_cols]), index=day_feats.index, name="star_plus_score")

    # 2. Transformer 5d inference (optional graceful degradation)
    tr_scores = score_tr_5d(resolved_models_dir, meta, target_date)
    if tr_scores is not None:
        tr_aligned = tr_scores.reindex(day_feats.index)
        mine_rank = 0.5 * lgb_pure_scores.rank(pct=True) + 0.5 * tr_aligned.rank(pct=True)
        has_tr = True
    else:
        tr_aligned = pd.Series(np.nan, index=day_feats.index)
        mine_rank = lgb_pure_scores.rank(pct=True)
        has_tr = False

    # 3. Market data for price, 20d amount, 60d Sharpe momentum, and MA20/60 regime
    raw = D.features(
        D.instruments("star_market"),
        ["$close", "$factor", "$amount", "$volume"],
        start_time=hist_start,
        end_time=target_date,
    ).swaplevel().sort_index()
    raw.columns = ["close", "factor", "amount", "volume"]
    c_mat = raw["close"].unstack("instrument").sort_index()
    f_mat = raw["factor"].unstack("instrument").sort_index()
    a_mat = raw["amount"].unstack("instrument").sort_index()
    v_mat = raw["volume"].unstack("instrument").sort_index()
    r_mat = c_mat.pct_change(fill_method=None)

    ew_ret = r_mat.mean(axis=1).fillna(0.0)
    ew_nav = (1.0 + ew_ret).cumprod()
    ew_ma20 = ew_nav.rolling(20, min_periods=20).mean()
    ew_ma60 = ew_nav.rolling(60, min_periods=60).mean()
    stock_ma20 = c_mat.rolling(20, min_periods=15).mean()
    breadth20 = float((c_mat.loc[target_ts] > stock_ma20.loc[target_ts]).sum() / max(1, c_mat.loc[target_ts].notna().sum()))

    cur_ew = float(ew_nav.loc[target_ts])
    cur_ma20 = float(ew_ma20.loc[target_ts])
    cur_ma60 = float(ew_ma60.loc[target_ts])
    if pd.isna(cur_ma20) or pd.isna(cur_ma60):
        print(
            f"[STAR Picks][警告] 等权均线数据不足 (MA20={cur_ma20}, MA60={cur_ma60})，回退为震荡半仓 neutral (50%)。",
            file=sys.stderr,
            flush=True,
        )
        regime, target_exp, regime_label = "neutral", 0.50, "震荡半仓 (50%)"
    else:
        a20 = bool(cur_ew > cur_ma20)
        a60 = bool(cur_ew > cur_ma60)
        if a20 and a60:
            regime, target_exp, regime_label = "bull", 0.95, "多头满仓 (95%)"
        elif a20 or a60:
            regime, target_exp, regime_label = "neutral", 0.50, "震荡半仓 (50%)"
        else:
            regime, target_exp, regime_label = "bear", 0.0, "空仓防守 (0%)"

    is_suspended = (c_mat.loc[target_ts].isna() | (v_mat.loc[target_ts].fillna(0.0) <= 0.0)).reindex(day_feats.index).fillna(True)
    c_ff = c_mat.ffill()
    f_ff = f_mat.ffill().replace(0.0, np.nan)
    raw_px = (c_ff.loc[target_ts] / f_ff.loc[target_ts]).reindex(day_feats.index)
    chg_1d = (r_mat.loc[target_ts] * 100.0).reindex(day_feats.index).where(~is_suspended, 0.0)
    amt20_wan = (a_mat.rolling(20, min_periods=5).mean().loc[target_ts] / 10.0).reindex(day_feats.index)  # 千元 -> 万元
    liq_pct = amt20_wan.rank(pct=True)

    mom60_raw = (c_ff / c_ff.shift(60) - 1.0) / (r_mat.rolling(60, min_periods=30).std() * np.sqrt(252) + 0.05)
    mom60_day = mom60_raw.loc[target_ts].reindex(day_feats.index)
    roc60_pct = ((c_ff / c_ff.shift(60) - 1.0) * 100.0).loc[target_ts].reindex(day_feats.index)

    out_df = pd.DataFrame(
        {
            "code": day_feats.index,
            "name": [names.get(c, "") for c in day_feats.index],
            "close": raw_px.round(2).values,
            "change_pct": chg_1d.round(2).values,
            "amount_20d_wan": amt20_wan.round(1).values,
            "liq_pct": liq_pct.round(4).values,
            "in_liq30": ((liq_pct >= 0.70) & (~is_suspended)).values,
            "in_liq50": ((liq_pct >= 0.50) & (~is_suspended)).values,
            "lgb_score": lgb_pure_scores.round(5).values,
            "tr_score": tr_aligned.round(5).values,
            "star_plus_score": lgb_plus_scores.round(5).values,
            "mine_rank_pct": mine_rank.round(4).values,
            "is_mine_safe": (mine_rank >= 0.35).values,
            "mom60_sharpe": mom60_day.round(4).values,
            "roc60_pct": roc60_pct.round(2).values,
        }
    )
    out_df["limit_flag"] = np.where(
        is_suspended.values,
        "停牌",
        np.where(
            out_df["change_pct"] >= 19.5,
            "涨停",
            np.where(out_df["change_pct"] <= -19.5, "跌停", ""),
        ),
    )

    # Compute primary strategy rank (Liq30 + MineSafe -> sorted by mom60_sharpe)
    safe_liq30 = out_df[out_df["in_liq30"] & out_df["is_mine_safe"]].sort_values("mom60_sharpe", ascending=False)
    rank_liq30 = {code: idx + 1 for idx, code in enumerate(safe_liq30["code"])}
    out_df["rank_liq30"] = out_df["code"].map(rank_liq30)

    safe_liq50 = out_df[out_df["in_liq50"] & out_df["is_mine_safe"]].sort_values("mom60_sharpe", ascending=False)
    rank_liq50 = {code: idx + 1 for idx, code in enumerate(safe_liq50["code"])}
    out_df["rank_liq50"] = out_df["code"].map(rank_liq50)

    out_df["rank_star_plus"] = out_df["star_plus_score"].rank(ascending=False, method="first").astype(int)
    out_df = out_df.sort_values(["rank_liq30", "mom60_sharpe"], ascending=[True, False], na_position="last")

    star50_info = fetch_star50_latest(skip_fetch=skip_fetch)

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"picks_{target_date}.csv"
    out_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    meta_out = {
        "date": target_date,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_version": meta.get("version"),
        "has_tr_5d": has_tr,
        "regime": regime,
        "regime_label": regime_label,
        "target_exposure": target_exp,
        "ew_nav": round(cur_ew, 4) if pd.notna(cur_ew) else None,
        "ew_ma20": round(cur_ma20, 4) if pd.notna(cur_ma20) else None,
        "ew_ma60": round(cur_ma60, 4) if pd.notna(cur_ma60) else None,
        "ew_vs_ma20_pct": round((cur_ew / cur_ma20 - 1.0) * 100.0, 2) if pd.notna(cur_ma20) and cur_ma20 > 0 else None,
        "ew_vs_ma60_pct": round((cur_ew / cur_ma60 - 1.0) * 100.0, 2) if pd.notna(cur_ma60) and cur_ma60 > 0 else None,
        "ew_change_pct": round(float(ew_ret.loc[target_ts]) * 100.0, 2),
        "breadth20_pct": round(breadth20 * 100.0, 1),
        "star50": star50_info,
        "total_stocks": int(len(out_df)),
        "liq30_count": int(out_df["in_liq30"].sum()),
        "liq30_safe_count": int(len(safe_liq30)),
        "liq50_safe_count": int(len(safe_liq50)),
        "update_info": update_info,
    }
    meta_path = out_dir / f"picks_{target_date}.meta.json"
    meta_path.write_text(json.dumps(meta_out, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

    # Brief readable Markdown report
    top20 = safe_liq30.head(20)
    ma20_str = f"{meta_out['ew_vs_ma20_pct']:+.2f}%" if meta_out["ew_vs_ma20_pct"] is not None else "N/A"
    ma60_str = f"{meta_out['ew_vs_ma60_pct']:+.2f}%" if meta_out["ew_vs_ma60_pct"] is not None else "N/A"
    md_lines = [
        f"# 科创板选股与风控信号（{target_date}）",
        "",
        f"- **仓位状态机**：`{regime_label}`（目标仓位 `{int(target_exp*100)}%`）",
        f"- **复权科创等权**：`{cur_ew:.4f}`（相对 MA20 `{ma20_str}`，相对 MA60 `{ma60_str}`，市场宽度 `{meta_out['breadth20_pct']}%`）",
        f"- **科创50**：`{star50_info.get('close')}`（`{star50_info.get('change_pct')}%`）",
        f"- **安全池规模**：全池 {len(out_df)} 只 → 流动前30% {meta_out['liq30_count']} 只 → 双5d排雷后安全池 {meta_out['liq30_safe_count']} 只",
        "",
        "## 主推方案（流动前30% · 双5d排雷35% + 60日夏普动量 Top20）",
        "",
        "| 排名 | 代码 | 名称 | 收盘 | 涨跌% | 20日均额(万) | 排雷分位 | 60日夏普动量 | 60日涨幅% |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for idx, r in enumerate(top20.itertuples(), start=1):
        md_lines.append(
            f"| {idx} | {r.code} | {r.name} | {r.close:.2f} | {r.change_pct:+.2f}% | {r.amount_20d_wan:,.0f} | {r.mine_rank_pct*100:.1f}% | {r.mom60_sharpe:.3f} | {r.roc60_pct:+.1f}% |"
        )
    md_path = out_dir / f"picks_{target_date}.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    if mirror_main:
        main_out = Path("/Users/lee/code/qlib/outputs/star_picks")
        if main_out.parent.is_dir():
            main_out.mkdir(parents=True, exist_ok=True)
            for p in (csv_path, meta_path, md_path):
                (main_out / p.name).write_bytes(p.read_bytes())

    print(f"[STAR Picks] Saved {csv_path} (regime={regime}, exp={int(target_exp*100)}%, safe_liq30={len(safe_liq30)})", flush=True)
    return csv_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate daily STAR Market picks")
    parser.add_argument("--date", default=None, help="Target date YYYY-MM-DD (default: latest in Qlib)")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--qlib-dir", type=Path, default=QLIB_DATA_DIR, help="Qlib cn_data_full directory")
    parser.add_argument("--models-dir", type=Path, default=None, help="Optional STAR models directory")
    parser.add_argument("--skip-fetch", action="store_true", help="Skip cn_data_hub update and run on local Qlib data")
    parser.add_argument("--no-tencent-patch", action="store_true", help="Disable post-close snapshot patch (final bars only)")
    parser.add_argument("--discover-new", action="store_true", help="Force cn_data_hub universe discovery for newly listed STAR IPOs")
    parser.add_argument("--mirror-main", action="store_true")
    args = parser.parse_args()
    generate_picks(
        args.out_dir,
        target_date=args.date,
        skip_fetch=args.skip_fetch,
        mirror_main=args.mirror_main,
        qlib_dir=args.qlib_dir,
        models_dir=args.models_dir,
        no_tencent_patch=args.no_tencent_patch,
        discover_new=args.discover_new,
    )


if __name__ == "__main__":
    main()
