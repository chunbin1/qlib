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
import sys
import urllib.request
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import importlib.machinery

REPO_ROOT = Path(__file__).resolve().parent.parent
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

import lightgbm as lgb
import numpy as np
import pandas as pd
import qlib
from qlib.constant import REG_CN
from qlib.data import D
from qlib.utils import init_instance_by_config

if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "daily_picker"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cn_data_hub import io as hub_io  # noqa: E402
from cn_data_hub.calendar import cn_now  # noqa: E402
from cn_data_hub.universe import is_st_name  # noqa: E402
from cn_data_hub.v2.silver import build_pit_st_panel_from_namechanges  # noqa: E402
import train_star_lgb_experiments as lgb_exp  # noqa: E402
from update_star_data import update_star_data  # noqa: E402

QLIB_DATA_DIR = Path("~/.qlib/qlib_data/cn_data_full").expanduser()
HOME_MODELS_DIR = Path("~/.qlib/models/star_picker").expanduser()
DEFAULT_STAR_ROLLING_DIR = Path("~/.qlib/models/rolling_star_v2").expanduser()
LOCAL_MODELS_DIR = Path(__file__).resolve().parent / "models"
DEFAULT_OUT_DIR = REPO_ROOT / "outputs" / "star_picks"
NAMES_JSON = QLIB_DATA_DIR / "star_stock_names.json"
SH000688_CSV = REPO_ROOT / "outputs" / "star_market" / "sh000688.csv"
EXTENSION_META_FILENAME = "oos_extension_meta.json"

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
        except Exception as exc:
            print(f"[WARN] failed to refresh sh000688 daily bar from remote source: {exc}", file=sys.stderr)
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

    class _CpuUnpickler(hub_io.NumpyCompatUnpickler):
        def find_class(self, module: str, name: str) -> Any:
            if module == "torch.storage" and name == "_load_from_bytes":
                return lambda b: torch.load(io.BytesIO(b), map_location="cpu", weights_only=False)
            return super().find_class(module, name)

    with path.open("rb") as f:
        return _CpuUnpickler(f).load()


def predict_tr_5d_range(
    models_dir: Path,
    meta: dict[str, Any],
    start_date: str,
    end_date: str,
) -> pd.Series | None:
    if bool(meta.get("tr_5d_skipped_on_colab")):
        print(
            "[STAR Picks][WARN][DEGRADED] model_meta marks tr_5d_skipped_on_colab=True; "
            "refusing to mix stale cross-generation tr_5d.pkl.",
            file=sys.stderr,
            flush=True,
        )
        return None
    models_block = meta.get("models")
    if isinstance(models_block, dict) and "tr_5d" not in models_block:
        print(
            "[STAR Picks][WARN][DEGRADED] model_meta.models lacks 'tr_5d'; "
            "refusing to mix mismatched tr_5d.pkl.",
            file=sys.stderr,
            flush=True,
        )
        return None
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
    s_idx = cal.get_indexer([pd.Timestamp(start_date)], method="pad")[0]
    test_start = cal[max(0, s_idx - 25)].strftime("%Y-%m-%d")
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
                        "end_time": max(end_date, meta["fit_end_time"]),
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
                    "test": [test_start, end_date],
                },
                "step_len": 20,
            },
        }
    )
    pred = model.predict(dataset)
    if isinstance(pred, pd.DataFrame):
        pred = pred.squeeze()
    pred.index = pd.MultiIndex.from_arrays(
        [
            pd.to_datetime(pred.index.get_level_values(0)),
            pred.index.get_level_values(1).astype(str).str.strip().str.upper(),
        ],
        names=["datetime", "instrument"],
    )
    pred = pred.sort_index()
    dates = pred.index.get_level_values(0)
    mask = (dates >= pd.Timestamp(start_date)) & (dates <= pd.Timestamp(end_date))
    return pred.loc[mask]


def score_tr_5d(models_dir: Path, meta: dict[str, Any], target_date: str) -> pd.Series | None:
    pred = predict_tr_5d_range(models_dir, meta, target_date, target_date)
    if pred is None or pred.empty:
        return None
    return pred.loc[pd.Timestamp(target_date)]


def _write_pickle_atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        df.to_pickle(tmp)
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _write_json_atomic(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _normalize_pred_df(obj: pd.DataFrame | pd.Series, dtype: np.dtype | str | None = None) -> pd.DataFrame:
    if isinstance(obj, pd.Series):
        df = obj.to_frame("score")
    else:
        df = obj.copy()
        df.columns = ["score"]
    df.index = pd.MultiIndex.from_arrays(
        [
            pd.to_datetime(df.index.get_level_values(0)),
            df.index.get_level_values(1).astype(str).str.strip().str.upper(),
        ],
        names=["datetime", "instrument"],
    )
    if dtype is not None:
        df["score"] = df["score"].astype(dtype)
    return df.sort_index()


def extend_star_rolling_preds(
    *,
    qlib_dir: Path | None = None,
    models_dir: Path | None = None,
    rolling_dir: Path | None = None,
    end_date: str | None = None,
    recompute_dates: set[str] | None = None,
    init_qlib: bool = True,
    allow_insample: bool = False,
    allow_overwrite: bool = False,
) -> list[str]:
    """Incrementally append live-fold OOS predictions to STAR rolling `pred_*.pkl`.

    Extends:
      - `pred_lgb_dual20_pure_5d.pkl`
      - `pred_lgb_star_plus_5d.pkl`
      - `pred_tr_5d.pkl`

    Strictly preserves all historical audited OOS rows (`<= oos_base_end_date`) bit-for-bit,
    writes atomically, and is idempotent when called repeatedly.
    """
    data_dir = Path(qlib_dir or QLIB_DATA_DIR).expanduser()
    rdir = Path(rolling_dir or DEFAULT_STAR_ROLLING_DIR).expanduser()
    if not rdir.is_dir():
        return []

    resolved_models_dir = resolve_models_dir(models_dir)
    meta = json.loads((resolved_models_dir / "model_meta.json").read_text(encoding="utf-8"))

    if init_qlib:
        qlib.init(provider_uri=str(data_dir), region=REG_CN, kernels=1)

    cal = pd.DatetimeIndex(D.calendar(freq="day"))
    if end_date is not None:
        cal = cal[cal <= pd.Timestamp(end_date)]
    if len(cal) == 0:
        return []

    meta_path = rdir / EXTENSION_META_FILENAME
    ext_meta: dict[str, Any] = {}
    if meta_path.is_file():
        try:
            ext_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print(f"[STAR Picks][WARN] failed reading {meta_path}: {exc}", file=sys.stderr)
            ext_meta = {}

    model_specs = (
        ("lgb_dual20_pure_5d", rdir / "pred_lgb_dual20_pure_5d.pkl"),
        ("lgb_dual20_plus_20d", rdir / "pred_lgb_dual20_plus_20d.pkl"),
        ("lgb_star_plus_5d", rdir / "pred_lgb_star_plus_5d.pkl"),
        ("tr_5d", rdir / "pred_tr_5d.pkl"),
    )
    recomp_ts = {pd.Timestamp(d).normalize() for d in (recompute_dates or set())}

    plan: list[tuple[str, Path, pd.DataFrame, pd.Timestamp, list[pd.Timestamp]]] = []
    all_target_ts: set[pd.Timestamp] = set()
    needed_models: set[str] = set()

    for key, pkl_path in model_specs:
        if not pkl_path.is_file():
            continue
        existing = _normalize_pred_df(hub_io.read_pickle_compat(pkl_path))
        if existing.empty:
            continue
        last_ts = existing.index.get_level_values(0).max().normalize()
        base_end_str = ext_meta.get("oos_base_end_date")
        base_end_ts = pd.Timestamp(base_end_str).normalize() if base_end_str else last_ts
        targets = [
            ts
            for ts in cal
            if (ts > last_ts) or (ts in recomp_ts and ts > base_end_ts)
        ]
        if not targets:
            continue
        plan.append((key, pkl_path, existing, base_end_ts, targets))
        all_target_ts.update(targets)
        needed_models.add(key)

    if not plan:
        return []

    sorted_all = sorted(all_target_ts)
    start_ts = sorted_all[0]
    end_ts = sorted_all[-1]
    start_str = start_ts.strftime("%Y-%m-%d")
    end_str = end_ts.strftime("%Y-%m-%d")
    all_target_idx = pd.DatetimeIndex(sorted_all)

    valid_end_raw = meta.get("valid_end")
    first_live_raw = meta.get("first_valid_live_score_date")
    min_safe_ts: pd.Timestamp | None = None
    if first_live_raw:
        ts_fl = pd.to_datetime(first_live_raw, errors="coerce")
        if pd.notna(ts_fl):
            min_safe_ts = pd.Timestamp(ts_fl).tz_localize(None).normalize()
    elif valid_end_raw:
        ts_ve = pd.to_datetime(valid_end_raw, errors="coerce")
        if pd.notna(ts_ve):
            purge_td = int(meta.get("purge_trading_days", 7) or 7)
            ve_pos = int(cal.searchsorted(pd.Timestamp(ts_ve).tz_localize(None).normalize(), side="right")) - 1
            safe_pos = ve_pos + purge_td
            if 0 <= safe_pos < len(cal):
                min_safe_ts = cal[safe_pos].normalize()
            else:
                min_safe_ts = pd.Timestamp(ts_ve).tz_localize(None).normalize() + pd.Timedelta(days=purge_td + 3)

    if min_safe_ts is not None:
        overlap_dates = [ts.strftime("%Y-%m-%d") for ts in sorted_all if ts.normalize() < min_safe_ts]
        if overlap_dates and not allow_insample:
            raise ValueError(
                f"Anti-backfill hard guard blocked STAR rolling extension for in-sample/purge dates "
                f"{overlap_dates[:5]} (< first_valid_live_score_date={min_safe_ts.strftime('%Y-%m-%d')}); "
                "pass allow_insample=True only for explicit diagnostics."
            )

    generated: dict[str, pd.DataFrame] = {}

    if any(k in needed_models for k in ("lgb_dual20_pure_5d", "lgb_dual20_plus_20d", "lgb_star_plus_5d")):
        s_pos = cal.get_indexer([start_ts], method="pad")[0]
        hist_start = cal[max(0, s_pos - 140)].strftime("%Y-%m-%d")
        star_df, _ = lgb_exp.load_panel("star_market", hist_start, end_str, include_custom=True)
        sub_feats = star_df.loc[star_df.index.get_level_values(0).isin(all_target_idx)]

        if "lgb_dual20_pure_5d" in needed_models:
            pure_cols = json.loads((resolved_models_dir / "lgb_dual20_pure_5d_features.json").read_text(encoding="utf-8"))
            bst_pure = lgb.Booster(model_file=str(resolved_models_dir / "lgb_dual20_pure_5d.txt"))
            s_pure = pd.Series(bst_pure.predict(sub_feats[pure_cols]), index=sub_feats.index, name="score")
            generated["lgb_dual20_pure_5d"] = _normalize_pred_df(s_pure, dtype=np.float32)

        if "lgb_dual20_plus_20d" in needed_models:
            d20_mpath = resolved_models_dir / "lgb_dual20_plus_20d.txt"
            d20_fpath = resolved_models_dir / "lgb_dual20_plus_20d_features.json"
            if d20_mpath.is_file() and d20_fpath.is_file():
                d20_cols = json.loads(d20_fpath.read_text(encoding="utf-8"))
                bst_d20 = lgb.Booster(model_file=str(d20_mpath))
                s_d20 = pd.Series(bst_d20.predict(sub_feats[d20_cols]), index=sub_feats.index, name="score")
                generated["lgb_dual20_plus_20d"] = _normalize_pred_df(s_d20, dtype=np.float32)

        if "lgb_star_plus_5d" in needed_models:
            plus_cols = json.loads((resolved_models_dir / "lgb_star_plus_5d_features.json").read_text(encoding="utf-8"))
            bst_plus = lgb.Booster(model_file=str(resolved_models_dir / "lgb_star_plus_5d.txt"))
            s_plus = pd.Series(bst_plus.predict(sub_feats[plus_cols]), index=sub_feats.index, name="score")
            generated["lgb_star_plus_5d"] = _normalize_pred_df(s_plus, dtype=np.float32)

    if "tr_5d" in needed_models:
        tr_pred = predict_tr_5d_range(resolved_models_dir, meta, start_str, end_str)
        if tr_pred is not None and not tr_pred.empty:
            generated["tr_5d"] = _normalize_pred_df(tr_pred, dtype=np.float32)

    all_ext_dates: set[str] = set()
    base_end_recorded: str | None = ext_meta.get("oos_base_end_date")

    for key, pkl_path, existing, base_end_ts, targets in plan:
        if key not in generated:
            continue
        orig_dtype = existing["score"].dtype
        target_set = pd.DatetimeIndex(targets)
        new_slice = generated[key]
        new_slice = new_slice.loc[
            new_slice.index.get_level_values(0).isin(target_set)
            & (new_slice.index.get_level_values(0) > base_end_ts)
        ]
        if new_slice.empty:
            continue
        if int(new_slice["score"].isna().sum()) > 0:
            raise ValueError(f"NaN predictions generated for STAR {key} in {start_str}..{end_str}")

        old_dates = existing.index.get_level_values(0)
        if allow_overwrite:
            keep_mask = (~old_dates.isin(target_set)) | (old_dates <= base_end_ts)
            merged = pd.concat([existing.loc[keep_mask], new_slice], axis=0)
            merged = merged[~merged.index.duplicated(keep="last")].sort_index()
        else:
            # Append-Only: never overwrite already-recorded frozen OOS or live dates
            merged = pd.concat([existing, new_slice], axis=0)
            merged = merged[~merged.index.duplicated(keep="first")].sort_index()
        merged["score"] = merged["score"].astype(orig_dtype)

        _write_pickle_atomic(merged, pkl_path)
        all_ext_dates.update(ts.strftime("%Y-%m-%d") for ts in new_slice.index.get_level_values(0).unique())
        base_str = base_end_ts.strftime("%Y-%m-%d")
        if base_end_recorded is None:
            base_end_recorded = base_str
        else:
            base_end_recorded = min(str(base_end_recorded), base_str)

    if all_ext_dates:
        prev_ext = ext_meta.get("oos_extension_dates") or []
        if base_end_recorded is not None:
            existing_base = ext_meta.get("oos_base_end_date")
            if existing_base:
                ext_meta["oos_base_end_date"] = min(str(existing_base), base_end_recorded)
            else:
                ext_meta.setdefault("oos_base_end_date", base_end_recorded)
        ext_meta["oos_extension_dates"] = sorted({str(d) for d in prev_ext} | all_ext_dates)
        ext_meta["oos_extension_source"] = "star_picker"
        ext_meta["model_version"] = meta.get("version")
        ext_meta["updated_at"] = datetime.now(timezone.utc).isoformat()
        _write_json_atomic(ext_meta, meta_path)

    return sorted(all_ext_dates)


def resolve_star_is_st(
    codes: pd.Index | list[str],
    target_ts: pd.Timestamp,
    names: dict[str, str],
    *,
    data_dir: Path | None = None,
    namechange_sources: Any = None,
    is_st_panel: pd.DataFrame | None = None,
    now_ts: pd.Timestamp | None = None,
) -> pd.Series:
    """Resolve strictly PIT ``is_st`` flags for STAR Market stocks on ``target_ts``.

    Priority:
      1. Explicit ``is_st_panel`` when supplied.
      2. Full-market / SSE namechange tables (``namechange.parquet``, ``sh_change_name.parquet``)
         via ``build_pit_st_panel_from_namechanges`` (zero look-ahead on historical dates).
      3. Current exchange stock names (``is_st_name``) ONLY when ``target_ts >= now_ts`` (live date),
         never projecting future live ``*ST`` names backward onto historical replay dates!
    """
    code_idx = pd.Index([str(c) for c in codes])
    out = pd.Series(False, index=code_idx, dtype=bool)
    covered: set[str] = set()
    norm_target = pd.Timestamp(target_ts).tz_localize(None).normalize()
    eff_now = (
        pd.Timestamp(now_ts).tz_localize(None).normalize()
        if now_ts is not None
        else pd.Timestamp(cn_now().date())
    )

    if is_st_panel is not None and not is_st_panel.empty:
        p = is_st_panel.copy()
        p.index = pd.to_datetime(p.index).tz_localize(None)
        if norm_target in p.index:
            common = code_idx.intersection(p.columns)
            if len(common) > 0:
                out.loc[common] = p.loc[norm_target, common].fillna(False).astype(bool)
                covered.update(str(c) for c in common)

    sources: list[Any] = []
    if namechange_sources is not None:
        sources = [namechange_sources] if isinstance(namechange_sources, (str, Path, pd.DataFrame)) else list(namechange_sources)
    elif data_dir is not None:
        st_dir = Path(data_dir).expanduser() / "small_cap_cache" / "st_snapshots"
        sources = [p for p in (st_dir / "namechange.parquet", st_dir / "sh_change_name.parquet") if p.is_file()]

    if sources:
        st_df, nc_cov = build_pit_st_panel_from_namechanges(
            pd.DatetimeIndex([norm_target]),
            list(code_idx),
            sources,
            enable_price_fallback=False,
            return_covered_codes=True,
        )
        for c in nc_cov:
            if c not in covered and c in out.index:
                out.loc[c] = bool(st_df.at[norm_target, c])
                covered.add(c)

    # Overlay live exchange names ONLY on live date (target_ts >= now_ts); zero backward leak on historical dates!
    # On live date, even codes already covered by a stale namechange table (e.g. end_date=NaT before refresh)
    # get OR-updated if the live exchange name is newly capped *ST / delisting '退'.
    if norm_target >= eff_now:
        for c in code_idx:
            live_nm = names.get(c, "")
            if c not in covered:
                out.loc[c] = is_st_name(live_nm)
            elif live_nm and is_st_name(live_nm):
                out.loc[c] = True
    return out


def apply_star_hard_filters(out_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Enforce hard ``~is_st`` filter across STAR Liq30, Liq50, and STAR-Plus rankings."""
    df = out_df.copy()
    is_st_mask = df["is_st"].fillna(False).astype(bool) if "is_st" in df.columns else pd.Series(False, index=df.index)
    df["is_st"] = is_st_mask
    non_st = ~is_st_mask

    df["in_liq30"] = df["in_liq30"].fillna(False).astype(bool) & non_st
    df["in_liq50"] = df["in_liq50"].fillna(False).astype(bool) & non_st

    safe_liq30 = df[df["in_liq30"] & df["is_mine_safe"] & non_st].sort_values("mom60_sharpe", ascending=False)
    rank_liq30 = {code: idx + 1 for idx, code in enumerate(safe_liq30["code"])}
    df["rank_liq30"] = df["code"].map(rank_liq30)

    safe_liq50 = df[df["in_liq50"] & df["is_mine_safe"] & non_st].sort_values("mom60_sharpe", ascending=False)
    rank_liq50 = {code: idx + 1 for idx, code in enumerate(safe_liq50["code"])}
    df["rank_liq50"] = df["code"].map(rank_liq50)

    eligible_plus = df["star_plus_score"].where(non_st)
    df["rank_star_plus"] = eligible_plus.rank(ascending=False, method="first")
    df = df.sort_values(["rank_liq30", "mom60_sharpe"], ascending=[True, False], na_position="last")
    return df, safe_liq30, safe_liq50


def generate_picks(
    out_dir: Path,
    target_date: str | None = None,
    skip_fetch: bool = False,
    mirror_main: bool = False,
    *,
    qlib_dir: Path | None = None,
    models_dir: Path | None = None,
    rolling_dir: Path | None = None,
    no_tencent_patch: bool = False,
    discover_new: bool = False,
    skip_extend_rolling: bool = False,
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

    qlib.init(provider_uri=str(data_dir), region=REG_CN, kernels=1)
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

    # 2. Transformer 5d inference (optional graceful degradation); mine_rank computed after active liq_pool filter
    tr_scores = score_tr_5d(resolved_models_dir, meta, target_date)
    if tr_scores is not None:
        tr_aligned = tr_scores.reindex(day_feats.index)
        has_tr = True
    else:
        tr_aligned = pd.Series(np.nan, index=day_feats.index)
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

    is_st_s = resolve_star_is_st(day_feats.index, target_ts, names, data_dir=data_dir)
    # Match backtest elimination rate: compute mine_rank & 0.35 quantile strictly within active non-suspended, non-ST pool!
    active_non_st = (~is_suspended) & (~is_st_s)
    liq_pool_mask = (liq_pct >= 0.50) & active_non_st
    if has_tr:
        lgb_rk = lgb_pure_scores.where(active_non_st).rank(pct=True)
        tr_rk = tr_aligned.where(active_non_st).rank(pct=True)
        mine_rank = 0.5 * lgb_rk + 0.5 * tr_rk
    else:
        mine_rank = lgb_pure_scores.where(active_non_st).rank(pct=True)
    pool_mine_vals = mine_rank.where(liq_pool_mask).dropna()
    mine_cut = float(pool_mine_vals.quantile(0.35)) if len(pool_mine_vals) >= 10 else 0.35

    out_df = pd.DataFrame(
        {
            "code": day_feats.index,
            "name": [names.get(c, "") for c in day_feats.index],
            "is_st": is_st_s.values,
            "close": raw_px.round(2).values,
            "change_pct": chg_1d.round(2).values,
            "amount_20d_wan": amt20_wan.round(1).values,
            "liq_pct": liq_pct.round(4).values,
            "in_liq30": ((liq_pct >= 0.70) & active_non_st).values,
            "in_liq50": liq_pool_mask.values,
            "lgb_score": lgb_pure_scores.round(5).values,
            "tr_score": tr_aligned.round(5).values,
            "star_plus_score": lgb_plus_scores.round(5).values,
            "mine_rank_pct": mine_rank.round(4).values,
            "is_mine_safe": ((mine_rank >= mine_cut) & active_non_st).fillna(False).values,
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

    # Hard ~is_st filter & primary strategy ranks (Liq30/Liq50 + MineSafe + ~is_st -> sorted by mom60_sharpe)
    out_df, safe_liq30, safe_liq50 = apply_star_hard_filters(out_df)

    star50_info = fetch_star50_latest(skip_fetch=skip_fetch)

    from cn_data_hub import io as hub_io

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"picks_{target_date}.csv"
    hub_io.write_csv_atomic(csv_path, out_df, index=False, encoding="utf-8-sig")

    degraded_reasons: list[str] = []
    if not has_tr:
        if bool(meta.get("tr_5d_skipped_on_colab")):
            degraded_reasons.append("tr_5d_skipped_on_colab")
        else:
            degraded_reasons.append("missing_or_mismatched_tr_5d")

    meta_out = {
        "date": target_date,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_version": meta.get("version"),
        "has_tr_5d": has_tr,
        "degraded": bool(degraded_reasons),
        "degraded_reasons": degraded_reasons,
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
        "st_filtered_count": int(out_df["is_st"].sum()),
        "liq30_count": int(out_df["in_liq30"].sum()),
        "liq30_safe_count": int(len(safe_liq30)),
        "liq50_safe_count": int(len(safe_liq50)),
        "update_info": update_info,
    }
    from cn_data_hub import io as hub_io

    meta_path = out_dir / f"picks_{target_date}.meta.json"
    hub_io.write_text_atomic(meta_path, json.dumps(meta_out, ensure_ascii=False, indent=2, allow_nan=False) + "\n")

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
    hub_io.write_text_atomic(md_path, "\n".join(md_lines) + "\n")

    _out_str = str(out_dir.resolve())
    _is_tmp_out = _out_str.startswith(("/tmp/", "/private/tmp/", "/var/folders/"))
    if not skip_extend_rolling and not _is_tmp_out:
        try:
            ext_dates = extend_star_rolling_preds(
                qlib_dir=data_dir,
                models_dir=resolved_models_dir,
                rolling_dir=rolling_dir,
                end_date=target_date,
                recompute_dates={target_date} if not skip_fetch else None,
                init_qlib=False,
            )
            if ext_dates:
                update_info["preds_extended_dates"] = ext_dates
                print(
                    f"[STAR Picks] Extended rolling_star_v2 OOS preds: {len(ext_dates)} dates ({ext_dates[0]}..{ext_dates[-1]})",
                    flush=True,
                )
        except Exception as pred_exc:
            print(
                f"[STAR Picks][警告] 扩展科创板滚动预测失败（不影响今日选股）：{pred_exc}",
                file=sys.stderr,
                flush=True,
            )

    if mirror_main:
        main_out = Path("~/code/qlib/outputs/star_picks").expanduser()
        if main_out.parent.is_dir() and main_out.resolve() != out_dir.resolve():
            main_out.mkdir(parents=True, exist_ok=True)
            for p in (csv_path, meta_path, md_path):
                dst = main_out / p.name
                tmp_dst = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
                try:
                    tmp_dst.write_bytes(p.read_bytes())
                    os.replace(tmp_dst, dst)
                except BaseException:
                    tmp_dst.unlink(missing_ok=True)
                    raise

    print(f"[STAR Picks] Saved {csv_path} (regime={regime}, exp={int(target_exp*100)}%, safe_liq30={len(safe_liq30)})", flush=True)
    return csv_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate daily STAR Market picks")
    parser.add_argument("--date", default=None, help="Target date YYYY-MM-DD (default: latest in Qlib)")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--qlib-dir", type=Path, default=QLIB_DATA_DIR, help="Qlib cn_data_full directory")
    parser.add_argument("--models-dir", type=Path, default=None, help="Optional STAR models directory")
    parser.add_argument("--rolling-dir", type=Path, default=DEFAULT_STAR_ROLLING_DIR, help="Rolling STAR OOS predictions directory")
    parser.add_argument("--skip-fetch", action="store_true", help="Skip cn_data_hub update and run on local Qlib data")
    parser.add_argument("--no-tencent-patch", action="store_true", help="Disable post-close snapshot patch (final bars only)")
    parser.add_argument("--discover-new", action="store_true", help="Force cn_data_hub universe discovery for newly listed STAR IPOs")
    parser.add_argument("--mirror-main", action="store_true")
    parser.add_argument("--skip-extend-rolling", action="store_true", help="Skip extending rolling_star_v2 predictions")
    parser.add_argument("--extend-rolling-only", action="store_true", help="Only extend rolling_star_v2 predictions and exit")
    args = parser.parse_args()
    if args.extend_rolling_only:
        ext_dates = extend_star_rolling_preds(
            qlib_dir=args.qlib_dir,
            models_dir=args.models_dir,
            rolling_dir=args.rolling_dir,
            end_date=args.date,
        )
        print(f"[STAR Rolling] 增量续接完成: {len(ext_dates)} dates {ext_dates}", flush=True)
        return
    generate_picks(
        args.out_dir,
        target_date=args.date,
        skip_fetch=args.skip_fetch,
        mirror_main=args.mirror_main,
        qlib_dir=args.qlib_dir,
        models_dir=args.models_dir,
        rolling_dir=args.rolling_dir,
        no_tencent_patch=args.no_tencent_patch,
        discover_new=args.discover_new,
        skip_extend_rolling=args.skip_extend_rolling,
    )


if __name__ == "__main__":
    main()
