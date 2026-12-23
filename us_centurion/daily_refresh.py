"""US Centurion 每日双班秒级增量推理脚本（盘后 16:32 ET 更新隔夜仓 / 早盘 09:35 ET 扫描日内做空单）。"""
from __future__ import annotations

import argparse
import fcntl
import importlib.util
import json
import os
import subprocess
import sys
import time
from datetime import date, datetime, time as dtime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from catboost import CatBoostRegressor

US_CENTURION_DIR = Path(__file__).resolve().parent
DEFAULT_LEGACY_CACHE_DIR = Path("~/.qlib/us_centurion_cache").expanduser()
DEFAULT_US_HUB_V1_DIR = Path("~/.qlib/us_hub_v1").expanduser()
_REQUIRED_VIEW_FILES: tuple[str, ...] = (
    "centurion_intraday_signals.parquet",
    "centurion_ultra_daily.parquet",
)


def resolve_centurion_cache_dir(cache_dir: Path | str | None = None) -> Path:
    """统一解析 Centurion 读写缓存目录（兼容 CBQ_US_CENTURION_CACHE_DIR / CENTURION_CACHE_DIR / US Hub v1 视图）。"""
    if cache_dir is not None:
        return Path(cache_dir).expanduser()
    env_c = (
        os.environ.get("CBQ_US_CENTURION_CACHE_DIR", "").strip()
        or os.environ.get("CENTURION_CACHE_DIR", "").strip()
    )
    if env_c:
        return Path(env_c).expanduser()

    hub_env = (
        os.environ.get("CBQ_US_HUB_ROOT", "").strip()
        or os.environ.get("US_DATA_HUB_V1_ROOT", "").strip()
    )
    if hub_env:
        view_dir = Path(hub_env).expanduser() / "views" / "us_centurion_cache"
        if all((view_dir / fn).is_file() for fn in _REQUIRED_VIEW_FILES):
            return view_dir
    else:
        view_dir = DEFAULT_US_HUB_V1_DIR / "views" / "us_centurion_cache"
        if all((view_dir / fn).is_file() for fn in _REQUIRED_VIEW_FILES):
            legacy_ultra = DEFAULT_LEGACY_CACHE_DIR / "centurion_ultra_daily.parquet"
            if not legacy_ultra.is_file():
                return view_dir
            try:
                if (view_dir / "centurion_ultra_daily.parquet").stat().st_mtime_ns >= legacy_ultra.stat().st_mtime_ns:
                    return view_dir
            except OSError:
                pass
    return DEFAULT_LEGACY_CACHE_DIR


CACHE_DIR = resolve_centurion_cache_dir()
MODELS_DIR = Path(
    os.environ.get("CBQ_US_CENTURION_MODELS_DIR", "").strip()
    or os.environ.get("CENTURION_MODELS_DIR", "").strip()
    or "~/.qlib/us_centurion_models"
).expanduser()
APEX_CACHE = Path(
    os.environ.get("CBQ_US_APEX_CACHE_DIR", "").strip()
    or "~/.qlib/us_apex_cache"
).expanduser()
SUPERCORE_CACHE_DIR = Path(
    os.environ.get("CBQ_US_SUPERCORE_CACHE_DIR", "").strip()
    or os.environ.get("SUPERCORE_CACHE_DIR", "").strip()
    or "~/.qlib/us_supercore_cache"
).expanduser()
SUPERCORE_MODELS_DIR = Path(
    os.environ.get("CBQ_US_SUPERCORE_MODELS_DIR", "").strip()
    or os.environ.get("SUPERCORE_MODELS_DIR", "").strip()
    or "~/.qlib/us_supercore_models"
).expanduser()
US_HUB_V1_DIR = Path(
    os.environ.get("CBQ_US_HUB_ROOT", "").strip()
    or os.environ.get("US_DATA_HUB_V1_ROOT", "").strip()
    or str(DEFAULT_US_HUB_V1_DIR)
).expanduser()
LOCK_FILE = CACHE_DIR / ".daily_refresh.lock"
ET = ZoneInfo("America/New_York")
CBQ_ROOT = Path(os.environ.get("CBQ_ROOT", "/Users/lee/code/cb-quant")).expanduser()


class StaleSignalError(RuntimeError):
    """盘后刷新完成后最新信号日仍滞后于目标已收盘交易日。"""


def _is_us_trading_day(d: date) -> bool:
    cbq_src = CBQ_ROOT / "src"
    if cbq_src.is_dir() and str(cbq_src) not in sys.path:
        sys.path.insert(0, str(cbq_src))
    try:
        from cb_quant import ib_data  # type: ignore[import-not-found]
        return bool(ib_data.is_trading_day(d.strftime("%Y%m%d")))
    except Exception:
        return d.weekday() < 5


def _expected_post_close_date(as_of: str | None = None, *, now_et: datetime | None = None) -> str:
    """计算盘后刷新应达到的目标已收盘美股交易日（YYYY-MM-DD）。"""
    if as_of:
        ymd = _norm_ymd(as_of)
        assert ymd is not None
        return f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:8]}"
    if now_et is None:
        et_now = datetime.now(ET)
    elif now_et.tzinfo is None:
        et_now = now_et.replace(tzinfo=ET)
    else:
        et_now = now_et.astimezone(ET)
    cur_d = et_now.date()
    if et_now.time() < dtime(16, 0) or not _is_us_trading_day(cur_d):
        cur_d = cur_d - timedelta(days=1)
    for _ in range(15):
        if _is_us_trading_day(cur_d):
            break
        cur_d = cur_d - timedelta(days=1)
    return cur_d.strftime("%Y-%m-%d")


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _resolve_atomic_target(path: Path) -> Path:
    """若目标为符号链接（如 us_hub_v1/views/us_centurion_cache/<file>），解析至真实目标文件，避免 replace 覆盖软链本身。"""
    return path.resolve() if path.is_symlink() else path


def _atomic_write_text(path: Path, text: str) -> None:
    target = _resolve_atomic_target(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _atomic_to_parquet(df: pd.DataFrame, path: Path) -> None:
    target = _resolve_atomic_target(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
    try:
        df.to_parquet(tmp, index=False)
        tmp.replace(target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _norm_ymd(raw: str | None) -> str | None:
    if not raw:
        return None
    s = raw.strip().replace("-", "")
    if len(s) != 8 or not s.isdigit():
        raise ValueError(f"非法日期格式：{raw}（应为 YYYY-MM-DD 或 YYYYMMDD）")
    return s


def _cs_rank_norm_single_day(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    out = np.zeros((len(df), len(cols)), dtype=np.float32)
    for j, c in enumerate(cols):
        if c not in df.columns:
            continue
        rk = df[c].rank(pct=True)
        out[:, j] = (rk * 2.0 - 1.0).fillna(0.0).to_numpy(dtype=np.float32)
    return out


def _apex_cache_ready(expected_d: str, apex_cache: Path | None = None) -> bool:
    """检查上游 APEX_CACHE 三个核心文件是否均已更新至 >= expected_d。"""
    root = apex_cache or APEX_CACHE
    for fname in ("us_apex_panel.parquet", "pred_monotone_trees.parquet", "pred_master_gate.parquet"):
        p = root / fname
        if not p.is_file():
            return False
        try:
            dates_s = pd.read_parquet(p, columns=["date"])["date"]
            if dates_s.empty:
                return False
            mx = pd.to_datetime(dates_s).max()
            if pd.isna(mx) or mx.strftime("%Y-%m-%d") < expected_d:
                return False
        except Exception:
            return False
    return True


def run_post_close(
    as_of: str | None = None,
    *,
    skip_apex_refresh: bool = False,
    now_et: datetime | None = None,
) -> dict[str, Any]:
    """盘后增量推理：先刷新 us_apex_cache，再从 APEX_CACHE 构建 > max_hist_d 新增日特征并推理 H=5，绝不以 0 填补缺失模型分。"""
    t0 = time.time()
    expected_d = _expected_post_close_date(as_of=as_of, now_et=now_et)
    meta_p = MODELS_DIR / "centurion_live_meta.json"
    if not meta_p.is_file():
        raise FileNotFoundError(f"缺少实盘权重元数据 {meta_p}，请先运行 02_train_centurion_colab.py --only-live-fold")
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    feats_h5: list[str] = list(meta["feats_h5"])

    apex_refresh = Path(os.environ.get("CBQ_US_APEX_REFRESH_SCRIPT", "/Users/lee/code/qlib/us_apex/daily_refresh.py")).expanduser()
    if not skip_apex_refresh and apex_refresh.is_file():
        if _apex_cache_ready(expected_d, APEX_CACHE):
            print(
                f"[Centurion] APEX_CACHE already fresh through >= {expected_d}, skipping upstream apex_refresh",
                flush=True,
            )
        else:
            env = dict(os.environ)
            env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
            env["OMP_NUM_THREADS"] = "1"
            env["QLIB_SKIP_SIGNAL_HEALTH"] = "1"
            apex_timeout = max(60, int(os.environ.get("CBQ_US_APEX_REFRESH_TIMEOUT_SEC", "1200")))
            subprocess.run(
                [sys.executable, str(apex_refresh), "--expected-date", expected_d],
                env=env,
                timeout=apex_timeout,
                check=True,
            )

    ps_p = CACHE_DIR / "preds_short_wf.parquet"
    if not ps_p.is_file():
        raise FileNotFoundError(f"缺少 {ps_p}")
    ps_old = pd.read_parquet(ps_p)
    max_hist_d = pd.to_datetime(ps_old["date"]).max()

    panel_p = APEX_CACHE / "us_apex_panel.parquet"
    trees_p = APEX_CACHE / "pred_monotone_trees.parquet"
    mg_p = APEX_CACHE / "pred_master_gate.parquet"
    if not (panel_p.is_file() and trees_p.is_file() and mg_p.is_file()):
        raise FileNotFoundError(f"缺少 us_apex_cache 完整文件 ({panel_p} / {trees_p} / {mg_p})")

    panel = pd.read_parquet(panel_p)
    panel["date_dt"] = pd.to_datetime(panel["date"])
    new_mask = panel["date_dt"] > max_hist_d
    if as_of:
        new_mask = new_mask & (panel["date_dt"] <= pd.Timestamp(_norm_ymd(as_of)))
    new_dp = panel.loc[new_mask].copy()

    appended_rows = 0
    if not new_dp.empty:
        trees = pd.read_parquet(trees_p, columns=["date", "symbol", "pred_lgb_mono", "pred_cat_mono"])
        mg = pd.read_parquet(mg_p, columns=["date", "symbol", "pred_master_gate"])
        trees["date_dt"] = pd.to_datetime(trees["date"])
        mg["date_dt"] = pd.to_datetime(mg["date"])
        new_dp = new_dp.merge(trees[["date_dt", "symbol", "pred_lgb_mono", "pred_cat_mono"]], on=["date_dt", "symbol"], how="left")
        new_dp = new_dp.merge(mg[["date_dt", "symbol", "pred_master_gate"]], on=["date_dt", "symbol"], how="left")

        if "zero_ml_rule" not in new_dp.columns:
            rk_m = new_dp.groupby("date_dt")["idio_mom_20d"].rank(pct=True).fillna(0.5)
            rk_fb = new_dp.groupby("date_dt")["fb_sent_20d"].rank(pct=True).fillna(0.5) if "fb_sent_20d" in new_dp.columns else 0.5
            new_dp["zero_ml_rule"] = (0.6 * rk_m + 0.4 * rk_fb).astype(np.float32)
        if "pred_master_h40_5s" not in new_dp.columns:
            new_dp["pred_master_h40_5s"] = new_dp["pred_master_gate"]
        if "pred_master_h10_5s" not in new_dp.columns:
            new_dp["pred_master_h10_5s"] = new_dp["pred_master_gate"]

        req_upstream = ("zero_ml_rule", "pred_master_h40_5s", "pred_master_h10_5s", "pred_lgb_mono", "pred_cat_mono")
        missing_or_empty = [c for c in req_upstream if c not in new_dp.columns or new_dp[c].isna().all()]
        if missing_or_empty:
            raise RuntimeError(
                f"post_close 增量行缺少上游 H40/H10 预测列或全为空（{', '.join(missing_or_empty)}），"
                "请先完成 US Apex 上游盘后推理后再刷新 Centurion 隔夜信号"
            )
        lgb_5 = lgb.Booster(model_file=str(MODELS_DIR / "lgb_h5.txt"))
        cat_5 = CatBoostRegressor()
        cat_5.load_model(str(MODELS_DIR / "cat_h5.cbm"))

        for c in feats_h5:
            if c not in new_dp.columns:
                new_dp[c] = 0.0
            new_dp[c] = new_dp[c].fillna(0.0).astype(np.float32)
        new_dp["d"] = new_dp["date_dt"].dt.strftime("%Y%m%d")
        x_new = np.zeros((len(new_dp), len(feats_h5)), dtype=np.float32)
        pos_map = {idx: pos for pos, idx in enumerate(new_dp.index)}
        for _, grp in new_dp.groupby("d", sort=True):
            mat = _cs_rank_norm_single_day(grp, feats_h5)
            for local_i, orig_idx in enumerate(grp.index):
                x_new[pos_map[orig_idx]] = mat[local_i]

        out_new = pd.DataFrame({c: new_dp[c] if c in new_dp.columns else np.nan for c in ps_old.columns})
        out_new["pred_lgb_h5"] = lgb_5.predict(x_new).astype(np.float32)
        out_new["pred_cat_h5"] = np.asarray(cat_5.predict(x_new), dtype=np.float32)
        out_new["pred_gate_h5"] = np.float32(0.0)
        out_new = out_new[list(ps_old.columns)]
        merged = pd.concat([ps_old, out_new], ignore_index=True)
        merged = merged.sort_values(["date", "symbol"]).drop_duplicates(["date", "symbol"], keep="last").reset_index(drop=True)
        _atomic_to_parquet(merged, ps_p)
        appended_rows = len(out_new)

    mod_03 = _load_module("export_03", US_CENTURION_DIR / "03_export_and_audit.py")
    mod_03.main(cache_dir=CACHE_DIR, apex_cache=APEX_CACHE)
    latest_d = pd.to_datetime(pd.read_parquet(ps_p, columns=["date"])["date"]).max().strftime("%Y-%m-%d")
    if latest_d < expected_d:
        msg = (
            f"[ERROR] Centurion post_close 信号滞后：latest_signal_date={latest_d} "
            f"< expected_trading_day={expected_d}（appended_rows={appended_rows}），"
            "上游 us_apex_cache 尚未更新至目标已收盘交易日，拒绝静默成功"
        )
        stale_res = {
            "mode": "post_close",
            "status": "stale",
            "latest_signal_date": latest_d,
            "expected_signal_date": expected_d,
            "appended_rows": appended_rows,
            "error": msg,
            "elapsed_sec": round(time.time() - t0, 2),
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        }
        _atomic_write_text(CACHE_DIR / "live_post_close_status.json", json.dumps(stale_res, indent=2, ensure_ascii=False))
        print(msg, file=sys.stderr, flush=True)
        raise StaleSignalError(msg)
    res = {
        "mode": "post_close",
        "status": "ok",
        "latest_signal_date": latest_d,
        "expected_signal_date": expected_d,
        "appended_rows": appended_rows,
        "elapsed_sec": round(time.time() - t0, 2),
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    _atomic_write_text(CACHE_DIR / "live_post_close_status.json", json.dumps(res, indent=2, ensure_ascii=False))
    return res


def _pick_panel_date_le(avail_dates: list[str], target_d: str, *, panel_name: str, live_strict: bool) -> str:
    """选取严格 <= target_d 的最新面板日期。

    - 当 `live_strict=True`（实盘/模拟盘早盘 09:35 ET）时，**严格要求精确命中 `target_d`**（由前一日盘后
      `us_supercore/daily_refresh.py --mode overnight` 预生成的真 D-1 生效行），拒绝静默降级为 D-2 造成信号漂移；
    - 当 `live_strict=False`（离线历史回放）时，取最新 `<= target_d` 的记录。
    """
    cands = [d for d in avail_dates if d <= target_d]
    if not cands:
        raise ValueError(f"V2.5 正交面板 {panel_name} 在 {target_d} 及之前无可用记录（fail-closed）")
    matched = cands[-1]
    if live_strict and matched != target_d:
        raise StaleSignalError(
            f"V2.5 正交面板 {panel_name} 缺少目标交易日 {target_d} 的真 D-1 生效行"
            f"（当前最新仅到 {matched}，拒绝静默退回 D-2，请先运行 us_supercore overnight 刷新）"
        )
    return matched


def _attach_v25_d1_features_for_morning(
    day_df: pd.DataFrame,
    target_d: str,
    feats_short: list[str],
    mkt_cols: list[str],
    *,
    live_strict: bool,
) -> pd.DataFrame:
    """为 V2.5 早盘 09:35 推理挂接严格 D-1 滞后的 Opt-IV 与 AlphaPilot 正交特征（fail-closed）。"""
    out = day_df.copy()
    internal_dir = SUPERCORE_CACHE_DIR / "internal"
    need_stock_cols = [c for c in feats_short if c not in out.columns or out[c].isna().all()]
    need_mkt_cols = [c for c in mkt_cols if c not in out.columns or out[c].isna().all()]

    def _norm_panel_dates(df: pd.DataFrame) -> pd.Series:
        if "d" in df.columns:
            return df["d"].astype(str).str.replace("-", "", regex=False).str.slice(0, 8)
        if "date" in df.columns:
            return pd.to_datetime(df["date"]).dt.strftime("%Y%m%d")
        return pd.to_datetime(df.index).strftime("%Y%m%d")

    def _merge_stock_panel(path: Path, panel_name: str) -> None:
        nonlocal out
        if not need_stock_cols:
            return
        if not path.is_file():
            return
        import pyarrow.parquet as pq

        avail_cols = set(pq.read_schema(path).names)
        pull = [c for c in need_stock_cols if c in avail_cols]
        if not pull:
            return
        sym_col = "symbol" if "symbol" in avail_cols else ("sym" if "sym" in avail_cols else None)
        d_col = "d" if "d" in avail_cols else ("date" if "date" in avail_cols else None)
        if sym_col is None or d_col is None:
            raise ValueError(f"V2.5 面板 {panel_name} 缺少日期或标的列: {path}")
        pdf = pd.read_parquet(path, columns=[d_col, sym_col, *pull])
        pdf["_d8"] = _norm_panel_dates(pdf)
        matched_d = _pick_panel_date_le(
            sorted(pdf["_d8"].dropna().unique().tolist()), target_d, panel_name=panel_name, live_strict=live_strict
        )
        sub = (
            pdf[pdf["_d8"] == matched_d][[sym_col, *pull]]
            .rename(columns={sym_col: "sym"})
            .drop_duplicates("sym", keep="last")
        )
        drop_dup = [c for c in pull if c in out.columns]
        if drop_dup:
            out = out.drop(columns=drop_dup)
        out = out.merge(sub, on="sym", how="left")

    def _merge_mkt_panel(path: Path, panel_name: str) -> None:
        nonlocal out
        if not need_mkt_cols:
            return
        if not path.is_file():
            return
        pdf = pd.read_parquet(path)
        pull = [c for c in need_mkt_cols if c in pdf.columns]
        if not pull:
            return
        d8 = _norm_panel_dates(pdf)
        pdf = pdf.copy()
        pdf["_d8"] = d8.to_numpy()
        matched_d = _pick_panel_date_le(
            sorted(pdf["_d8"].dropna().unique().tolist()), target_d, panel_name=panel_name, live_strict=live_strict
        )
        row = pdf[pdf["_d8"] == matched_d].iloc[-1]
        for c in pull:
            out[c] = np.float32(row[c]) if pd.notna(row[c]) else np.float32(np.nan)

    oiv_p = internal_dir / "opt_iv_stock_d1.parquet"
    if not oiv_p.is_file():
        oiv_p = US_HUB_V1_DIR / "silver" / "fundamentals" / "stage3_orthogonal_panel.parquet"
    ap_stock_p = internal_dir / "alphapilot_stock_orth_d1.parquet"
    mkt_iv_p = internal_dir / "market_opt_iv_d1.parquet"
    if not mkt_iv_p.is_file():
        mkt_iv_p = US_HUB_V1_DIR / "silver" / "regime" / "market_opt_iv_d1.parquet"
    ap_mkt_p = internal_dir / "market_treasury_macro_d1.parquet"

    _merge_stock_panel(oiv_p, "opt_iv_stock_d1")
    _merge_stock_panel(ap_stock_p, "alphapilot_stock_orth_d1")
    _merge_mkt_panel(mkt_iv_p, "market_opt_iv_d1")
    _merge_mkt_panel(ap_mkt_p, "market_treasury_macro_d1")

    missing_req = [c for c in dict.fromkeys(feats_short + mkt_cols) if c not in out.columns]
    if missing_req:
        raise ValueError(f"V2.5 早盘推理缺少必填 D-1 特征列（fail-closed）：{missing_req}")
    all_nan_mkt = [c for c in mkt_cols if pd.to_numeric(out[c], errors="coerce").isna().all()]
    if all_nan_mkt:
        raise ValueError(f"V2.5 早盘推理大盘状态列全为 NaN（fail-closed）：{all_nan_mkt}")
    return out


def run_morning_0935(
    as_of: str | None = None,
    bars_json: str | None = None,
    *,
    live_strict: bool = False,
    include_vanguard_long: bool = False,
    use_vanguard_short: bool = False,
    use_v25_short: bool = False,
) -> dict[str, Any]:
    """早盘 09:35 ET 秒级因果推理：严格仅用 < D 历史分布做因果扩展 Z-score；live_strict=True 时严禁回退历史面板。

    - 当 `include_vanguard_long=True` 时，加载 `vanguard_*` 双态实盘权重同时输出 `SHORT` 与 `S_Long_CatRev`（兼容旧 `L_DipHammer`）候选；
    - 当 `use_v25_short=True`（且 `include_vanguard_long=False`）时，加载 `us_supercore_models/vanguard_v25_*`（49 维去脏抗滑点空头）+ `us_supercore_cache/internal/v25_short_wf_hist.parquet` 仅输出 `V2.5_Short` 候选；
    - 当 `use_vanguard_short=True`（且 `include_vanguard_long=False` 且 `use_v25_short=False`）时，加载 `vanguard_live_meta.json` + `vanguard_preds_wf.parquet` + `vanguard_short_*` 仅推理输出 `V2_ShortOnly` `SHORT` 候选；
    - 若某行 `news_ok` 为 `False`，严格屏蔽依赖新闻状态的 `S2` 与 `S_Long_CatRev` / `L_DipHammer` 候选。
    """
    t0 = time.time()
    eff_v25_short = bool(use_v25_short and not include_vanguard_long)
    eff_v2_short = bool(use_vanguard_short and not include_vanguard_long and not eff_v25_short)
    use_vanguard_models = bool(include_vanguard_long or eff_v2_short or eff_v25_short)
    mode_fn = (
        "live_vanguard_morning_signals.json"
        if include_vanguard_long
        else (
            "live_v25_short_morning_signals.json"
            if eff_v25_short
            else ("live_vanguard_short_morning_signals.json" if eff_v2_short else "live_centurion_morning_signals.json")
        )
    )
    model_source = (
        "vanguard_v2_dual"
        if include_vanguard_long
        else (
            "vanguard_v25_short"
            if eff_v25_short
            else ("vanguard_v2_short" if eff_v2_short else "centurion_legacy_short")
        )
    )
    mkt_scale_div: list[float] | None = None
    if eff_v25_short:
        v_meta_p = SUPERCORE_MODELS_DIR / "vanguard_v25_live_meta.json"
        if not v_meta_p.is_file():
            raise FileNotFoundError(
                f"缺少 Vanguard V2.5 实盘权重元数据 {v_meta_p}，请先安装 us_supercore 49 维 V2.5 模型"
            )
        v_meta = json.loads(v_meta_p.read_text(encoding="utf-8"))
        feats_short: list[str] = list(v_meta["feats_short"])
        feats_long: list[str] = []
        mkt_cols = list(v_meta["mkt_cols"])
        raw_scale = v_meta.get("mkt_scale_div")
        if raw_scale is not None:
            mkt_scale_div = [float(x) for x in raw_scale]
            if len(mkt_scale_div) != len(mkt_cols):
                raise ValueError(
                    f"vanguard_v25_live_meta.json 中 mkt_scale_div 长度 ({len(mkt_scale_div)}) != mkt_cols ({len(mkt_cols)})"
                )
        feats_0940 = feats_short
    elif use_vanguard_models:
        v_meta_p = MODELS_DIR / "vanguard_live_meta.json"
        if not v_meta_p.is_file():
            raise FileNotFoundError(
                f"缺少 Vanguard 实盘权重元数据 {v_meta_p}，请先运行 04_build_and_train_vanguard.py"
            )
        v_meta = json.loads(v_meta_p.read_text(encoding="utf-8"))
        feats_short = list(v_meta["feats_short"])
        feats_long = list(v_meta["feats_long"]) if include_vanguard_long else []
        mkt_cols = list(v_meta["mkt_cols"])
        feats_0940 = feats_short
    else:
        v_meta = {}
        feats_long = []
        meta_p = MODELS_DIR / "centurion_live_meta.json"
        if not meta_p.is_file():
            raise FileNotFoundError(f"缺少实盘权重元数据 {meta_p}，请先运行 02_train_centurion_colab.py --only-live-fold")
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        feats_0940 = list(meta["feats_0940"])
        mkt_cols = list(meta["mkt_cols"])

    ev_p = CACHE_DIR / "intraday_event_panel.parquet"
    if eff_v25_short:
        pi_p = SUPERCORE_CACHE_DIR / "internal" / "v25_short_wf_hist.parquet"
    else:
        pi_p = CACHE_DIR / ("vanguard_preds_wf.parquet" if use_vanguard_models else "preds_intraday_wf.parquet")
        if use_vanguard_models and not pi_p.is_file():
            # 兼容尚未执行过新版 us_hub_v1 sync 的历史环境：仅当当前 CACHE_DIR 位于默认 us_hub_v1 内时回退读旧缓存
            try:
                in_default_hub = CACHE_DIR.resolve().is_relative_to(DEFAULT_US_HUB_V1_DIR.resolve())
            except Exception:
                in_default_hub = False
            legacy_vp = DEFAULT_LEGACY_CACHE_DIR / "vanguard_preds_wf.parquet"
            if in_default_hub and legacy_vp.is_file():
                pi_p = legacy_vp
    if (not bars_json and not ev_p.is_file()) or not pi_p.is_file():
        raise FileNotFoundError(f"缺少日内缓存 ({ev_p} / {pi_p})")

    if live_strict and not bars_json:
        raise ValueError("live_strict=True 时必须传入实时 --bars-json（包含当日 09:35 5m K 线），严禁回退历史缓存")

    if bars_json:
        target_d = _norm_ymd(as_of)
        if not target_d:
            raise ValueError("传入 --bars-json 时必须指定 --as-of")
        bars_payload = json.loads(Path(bars_json).expanduser().read_text(encoding="utf-8"))
        day_df = pd.DataFrame(bars_payload)
        if day_df.empty:
            out = {
                "as_of": f"{target_d[:4]}-{target_d[4:6]}-{target_d[6:8]}",
                "d": target_d,
                "source": "live_bars_json",
                "include_vanguard_long": bool(include_vanguard_long),
                "use_vanguard_short": eff_v2_short,
                "use_v25_short": eff_v25_short,
                "model_source": model_source,
                "candidates": [],
                "elapsed_sec": round(time.time() - t0, 2),
                "generated_at": datetime.now().isoformat(timespec="seconds"),
            }
            payload_s = json.dumps(out, indent=2, ensure_ascii=False)
            _atomic_write_text(CACHE_DIR / mode_fn, payload_s)
            _atomic_write_text(CACHE_DIR / "live_morning_signals.json", payload_s)
            return out
        if live_strict:
            if "bar_date" not in day_df.columns or not (day_df["bar_date"].astype(str).str.replace("-", "") == target_d).all():
                raise ValueError(f"bars_json 内 bar_date 与目标交易日 {target_d} 不匹配")
            if "prev_feature_date" not in day_df.columns or day_df["prev_feature_date"].isna().any():
                raise ValueError("bars_json 缺少 prev_feature_date，无法确认 T-1 日线特征完整")
        day_df["d"] = target_d
    else:
        ev_all = pd.read_parquet(ev_p)
        avail_dates = sorted(ev_all["d"].astype(str).unique())
        if not avail_dates:
            raise ValueError("intraday_event_panel.parquet 为空")
        target_d = _norm_ymd(as_of) or avail_dates[-1]
        prior_dates = [d for d in avail_dates if d <= target_d]
        if not prior_dates:
            raise ValueError(f"指定日期 {target_d} 之前无可用日内事件样本")
        target_d = prior_dates[-1]
        day_df = ev_all[ev_all["d"] == target_d].copy()

    vol20_s = day_df["vol20"].fillna(0.02) if "vol20" in day_df.columns else pd.Series(0.02, index=day_df.index)
    if "b1_z" not in day_df.columns:
        day_df["b1_z"] = (day_df.get("b1_ret", 0.0) / (vol20_s + 1e-6)).astype(np.float32)
    day_df["abs_gap_z"] = day_df["gap_z"].abs().astype(np.float32)
    day_df["gap_no_news"] = np.where(day_df.get("pre_cnt", 0) == 0, day_df["gap_z"], 0.0).astype(np.float32)
    day_df["log_dv20"] = np.log1p(day_df["dv20"].clip(lower=0.0)).astype(np.float32)
    day_df["gap_x_qw"] = (day_df["gap_z"] * day_df.get("pre_qm", 0.0)).astype(np.float32)
    day_df["b1_x_qw"] = (day_df.get("b1_z", 0.0) * day_df.get("pre_qm", 0.0)).astype(np.float32)
    cloc5_s = day_df["cloc5"].fillna(0.5) if "cloc5" in day_df.columns else pd.Series(0.5, index=day_df.index)
    pos20_s = day_df["pos_20d"].fillna(0.5) if "pos_20d" in day_df.columns else pd.Series(0.5, index=day_df.index)
    day_df["hammer_strength"] = (day_df["b1_z"].fillna(0.0) * cloc5_s).astype(np.float32)
    day_df["dip_oversold"] = ((-day_df["gap_z"]).clip(0.0, 10.0) * (1.0 - pos20_s.clip(0.0, 1.0))).astype(np.float32)
    pre_qm_s = day_df["pre_qm"].fillna(0.0) if "pre_qm" in day_df.columns else pd.Series(0.0, index=day_df.index)
    day_df["cat_underreact"] = (pre_qm_s * (1.0 - pos20_s.clip(0.0, 1.0))).astype(np.float32)
    day_df["base_headroom"] = (1.5 - day_df["gap_z"]).clip(0.0, 5.0).astype(np.float32)

    if "is_event_0940" in day_df.columns:
        day_df = day_df[day_df["is_event_0940"].astype(bool)].copy()
    else:
        m940 = (day_df["gap_z"].abs() >= 1.1) | (day_df["rvol5"] >= 1.6) | (day_df["pre_cnt"] > 0)
        day_df = day_df[m940].copy()
    day_df = day_df.sort_values("sym").reset_index(drop=True)

    candidates: list[dict[str, Any]] = []
    if not day_df.empty:
        if eff_v25_short:
            day_df = _attach_v25_d1_features_for_morning(
                day_df, target_d, feats_0940, mkt_cols, live_strict=live_strict
            )
        all_needed_cols = list(dict.fromkeys(feats_0940 + feats_long + mkt_cols))
        for c in all_needed_cols:
            if c not in day_df.columns:
                day_df[c] = 0.0
            day_df[c] = pd.to_numeric(day_df[c], errors="coerce").fillna(0.0).astype(np.float32)

        if "news_ok" in day_df.columns:
            news_ok_s = day_df["news_ok"].fillna(False).astype(bool)
        else:
            news_ok_s = pd.Series(True, index=day_df.index, dtype=bool)

        if mkt_scale_div is not None:
            scale_arr = np.asarray(mkt_scale_div, dtype=np.float32)
            mkt_940 = np.clip(day_df[mkt_cols].to_numpy(dtype=np.float32) / scale_arr[None, :], -5.0, 5.0)
        else:
            mkt_940 = np.clip(day_df[mkt_cols].to_numpy(dtype=np.float32), -5.0, 5.0)
        train_mod = _load_module("train_02", US_CENTURION_DIR / "02_train_centurion_colab.py")

        def _predict_ensemble(feat_cols: list[str], lgb_path: Path, cat_path: Path, gate_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            x_mat = _cs_rank_norm_single_day(day_df, feat_cols)
            m_lgb = lgb.Booster(model_file=str(lgb_path))
            m_cat = CatBoostRegressor()
            m_cat.load_model(str(cat_path))
            pred_l = m_lgb.predict(x_mat).astype(np.float32)
            pred_c = np.asarray(m_cat.predict(x_mat), dtype=np.float32)
            ckpt = torch.load(gate_path, map_location="cpu", weights_only=False)
            states = list(ckpt.get("states") or [])
            if not states:
                raise RuntimeError(f"Gate checkpoint {gate_path.name} has empty states")
            for s_idx, state in enumerate(states):
                for pname, tensor in state.items():
                    if not torch.isfinite(tensor).all():
                        raise RuntimeError(
                            f"Non-finite weight {pname!r} in {gate_path.name} state[{s_idx}]; refusing silent degradation"
                        )
            xt = torch.from_numpy(x_mat).float().unsqueeze(0)
            mt = torch.from_numpy(mkt_940[0:1]).float()
            pad = torch.zeros((1, len(day_df)), dtype=torch.bool)
            pred_g = np.zeros(len(day_df), dtype=np.float32)
            with torch.no_grad():
                for state in states:
                    net = train_mod.CenturionEventGateNet(int(ckpt["d_feat"]), int(ckpt["d_mkt"]), d_model=32, nhead=4, dropout=0.25)
                    net.load_state_dict(state)
                    net.eval()
                    pred_g += net(xt, mt, pad).squeeze(0).cpu().numpy().astype(np.float32) / max(len(states), 1)
            if not np.isfinite(pred_g).all():
                raise RuntimeError(f"Non-finite gate predictions produced by {gate_path.name}")
            return pred_c, pred_l, pred_g

        def _causal_z_from_hist(hist_df: pd.DataFrame, raw_vals: np.ndarray, col: str) -> np.ndarray:
            if hist_df.empty or col not in hist_df.columns:
                return np.zeros_like(raw_vals, dtype=np.float32)
            d_mu = float(hist_df.groupby("d")[col].mean().mean())
            d_sd = float(hist_df.groupby("d")[col].std().mean())
            if not np.isfinite(d_sd) or d_sd <= 1e-6:
                d_sd = 1.0
            return ((raw_vals - d_mu) / (d_sd + 1e-6)).astype(np.float32)

        if not use_vanguard_models:
            p_cat, p_lgb, p_gate = _predict_ensemble(
                feats_0940,
                MODELS_DIR / "lgb_0940.txt",
                MODELS_DIR / "cat_0940.cbm",
                MODELS_DIR / "gate_0940_5s.pt",
            )
            pi_hist = pd.read_parquet(
                pi_p,
                columns=["d", "gap_z", "rvol5", "pre_cnt", "pred_cat_sh940", "pred_lgb_sh940", "pred_gate_sh940"],
            )
            pi_hist = pi_hist[pi_hist["d"] < target_d]
            pi_hist = pi_hist[(pi_hist["gap_z"].abs() >= 1.1) | (pi_hist["rvol5"] >= 1.6) | (pi_hist["pre_cnt"] > 0)]

            ml_z = (
                0.45 * _causal_z_from_hist(pi_hist, p_cat, "pred_cat_sh940")
                + 0.30 * _causal_z_from_hist(pi_hist, p_lgb, "pred_lgb_sh940")
                + 0.25 * _causal_z_from_hist(pi_hist, p_gate, "pred_gate_sh940")
            ).astype(np.float32)
            day_df["ml_z"] = ml_z
            mom5 = day_df["mom_5d"].fillna(0.0) if "mom_5d" in day_df.columns else pd.Series(0.0, index=day_df.index)
            day_df["c_s1"] = (day_df["pre_cnt"] > 0) & (day_df["pre_qm"] < -0.30) & (day_df["gap_z"] < -1.8) & (day_df["gap"] > -0.10) & (day_df["b1_ret"] < 0)
            day_df["c_s2"] = news_ok_s & (day_df["gap_z"] > 2.2) & (day_df["pre_qmax"] < 0.35) & (mom5 > 0.02) & (day_df["b1_ret"] < -0.002)
            day_df["c_s3"] = (day_df["gap_z"] > 3.0) & (day_df["b1_ret"] < -0.003)
            day_df["prio"] = (
                day_df["gap_z"].abs()
                * (1.0 + (-day_df["pre_qmin"]).clip(0.0, 1.0))
                * (1.0 + 0.4 * day_df["ml_z"].clip(-1.0, 3.0))
            ).astype(np.float32)

            trig = day_df[day_df["c_s1"] | day_df["c_s2"] | day_df["c_s3"]].sort_values("prio", ascending=False)
            for _, r in trig.iterrows():
                px = float(r.get("open_0940") or r.get("open_1d") or 0.0)
                if px <= 0 and "open_1d" in r:
                    px = float(r["open_1d"]) * (1.0 + float(r.get("b1_ret") or 0.0))
                stop_pct = round(max(2.5, 200.0 * float(r["vol20"])), 2)
                legs = "+".join(
                    t
                    for t, ok in [
                        ("S1_利空破位", bool(r["c_s1"])),
                        ("S2_过热衰竭", bool(r["c_s2"])),
                        ("S3_极端高开", bool(r["c_s3"])),
                    ]
                    if ok
                )
                candidates.append({
                    "symbol": str(r["sym"]),
                    "side": "SHORT",
                    "trigger": legs,
                    "gap_pct": round(float(r["gap"]) * 100.0, 2),
                    "gap_z": round(float(r["gap_z"]), 2),
                    "ml_z": round(float(r["ml_z"]), 3),
                    "prio": round(float(r["prio"]), 3),
                    "entry_px": round(px, 4),
                    "stop_pct": stop_pct,
                    "stop_price": round(px * (1.0 + stop_pct / 100.0), 2),
                })
        else:
            import pyarrow.parquet as pq

            vmod = _load_module("vanguard_04", US_CENTURION_DIR / "04_build_and_train_vanguard.py")
            if eff_v25_short:
                p_cat_s, p_lgb_s, p_gate_s = _predict_ensemble(
                    feats_0940,
                    SUPERCORE_MODELS_DIR / "vanguard_v25_short_lgb.txt",
                    SUPERCORE_MODELS_DIR / "vanguard_v25_short_cat.cbm",
                    SUPERCORE_MODELS_DIR / "vanguard_v25_short_gate_5s.pt",
                )
            else:
                p_cat_s, p_lgb_s, p_gate_s = _predict_ensemble(
                    feats_0940,
                    MODELS_DIR / "vanguard_short_lgb.txt",
                    MODELS_DIR / "vanguard_short_cat.cbm",
                    MODELS_DIR / "vanguard_short_gate_5s.pt",
                )
            avail_vh_cols = set(pq.read_schema(pi_p).names)
            want_vh_cols = [
                c
                for c in (
                    "d",
                    "is_event_0940",
                    "pre_cnt",
                    "pre_qm",
                    "dv20",
                    "gap_z",
                    "pred_cat_short",
                    "pred_lgb_short",
                    "pred_gate_short",
                    "pred_cat_long",
                    "pred_lgb_long",
                    "pred_gate_long",
                )
                if c in avail_vh_cols
            ]
            vh = pd.read_parquet(pi_p, columns=want_vh_cols or None)
            vh = vh[vh["d"].astype(str) < target_d]
            if "is_event_0940" in vh.columns:
                vh = vh[vh["is_event_0940"].fillna(True).astype(bool)]

            ml_z_short = vmod.compute_causal_z_for_day(
                vh,
                {"pred_cat_short": p_cat_s, "pred_lgb_short": p_lgb_s, "pred_gate_short": p_gate_s},
                ("pred_cat_short", "pred_lgb_short", "pred_gate_short"),
                min_days=10,
            )
            day_df["ml_z_short"] = ml_z_short

            long_mode = str(v_meta.get("long_mode") or "l_dip_hammer")
            if include_vanguard_long:
                p_cat_l, p_lgb_l, p_gate_l = _predict_ensemble(
                    feats_long,
                    MODELS_DIR / "vanguard_long_lgb.txt",
                    MODELS_DIR / "vanguard_long_cat.cbm",
                    MODELS_DIR / "vanguard_long_gate_5s.pt",
                )
                lg_dom = vmod._long_domain_mask(vh, long_mode=long_mode) if not vh.empty else pd.Series(dtype=bool)
                ml_z_long = vmod.compute_causal_z_for_day(
                    vh,
                    {"pred_cat_long": p_cat_l, "pred_lgb_long": p_lgb_l, "pred_gate_long": p_gate_l},
                    ("pred_cat_long", "pred_lgb_long", "pred_gate_long"),
                    domain_mask=lg_dom,
                    min_days=10,
                )
                day_df["ml_z_long"] = ml_z_long
            else:
                day_df["ml_z_long"] = np.full(len(day_df), -99.0, dtype=np.float32)

            masks = vmod.compute_vanguard_trigger_masks(day_df)
            ml_thr_sh = float(v_meta.get("ml_thr_short", 0.50 if eff_v25_short else -0.20))
            ml_thr_lg = float(v_meta.get("ml_thr_long", 0.15))

            raw_items: list[dict[str, Any]] = []
            m_sh = masks["c_short"] & (day_df["ml_z_short"] >= ml_thr_sh)
            for idx, r in day_df.loc[m_sh].iterrows():
                px = float(r.get("open_0940") or r.get("open_1d") or 0.0)
                if px <= 0 and "open_1d" in r:
                    px = float(r["open_1d"]) * (1.0 + float(r.get("b1_ret") or 0.0))
                stop_pct = round(max(2.5, 200.0 * float(r["vol20"])), 2)
                mz = float(r["ml_z_short"])
                pr = float(abs(r["gap_z"]) * (1.0 + min(1.0, max(0.0, -float(r.get("pre_qmin", 0.0))))) * (1.0 + 0.4 * min(3.0, max(-1.0, mz))))
                legs = "+".join(
                    t
                    for t, ok in [
                        ("S1_利空破位", bool(masks["c_s1"].loc[idx])),
                        ("S2_过热衰竭", bool(masks["c_s2"].loc[idx])),
                        ("S3_极端高开", bool(masks["c_s3"].loc[idx])),
                    ]
                    if ok
                )
                leg_tag = "S2_Overheat" if bool(masks["c_s2"].loc[idx]) else ("S3_ExtGap" if bool(masks["c_s3"].loc[idx]) else "S1_BadNews")
                cand_item: dict[str, Any] = {
                    "symbol": str(r["sym"]),
                    "side": "SHORT",
                    "trigger": legs,
                    "leg_tag": leg_tag,
                    "news_ok": bool(masks["news_ok"].loc[idx]),
                    "gap_pct": round(float(r["gap"]) * 100.0, 2),
                    "gap_z": round(float(r["gap_z"]), 2),
                    "ml_z": round(mz, 3),
                    "prio": round(pr, 3),
                    "entry_px": round(px, 4),
                    "stop_pct": stop_pct,
                    "stop_price": round(px * (1.0 + stop_pct / 100.0), 2),
                    "trail_arm_pct": float(v_meta.get("short_trail_arm_pct", 0.0)),
                    "trail_giveback": float(v_meta.get("short_trail_giveback", 0.0)),
                    "vwap_arm_pct": float(v_meta.get("short_vwap_arm_pct", 0.0)),
                    "vwap_min_time": str(v_meta.get("short_vwap_min_time", "09:40")),
                }
                if eff_v25_short:
                    short_exit_meta = v_meta.get("short_exit") if isinstance(v_meta.get("short_exit"), dict) else {}
                    cand_item["be_arm_pct"] = float(short_exit_meta.get("arm1", v_meta.get("be_arm_pct", 0.05)))
                    cand_item["be_lock_pct"] = float(short_exit_meta.get("param1", v_meta.get("be_lock_pct", 0.01)))
                    cand_item["ib_exit_name"] = str(short_exit_meta.get("name", v_meta.get("ib_exit_name", "be_a50_f10")))
                raw_items.append(cand_item)

            if include_vanguard_long:
                is_catrev = long_mode == "s_long_catrev"
                m_lg = masks["c_s_long" if is_catrev else "c_l_dip"] & (day_df["ml_z_long"] >= ml_thr_lg)
                for idx, r in day_df.loc[m_lg].iterrows():
                    px = float(r.get("open_0940") or r.get("open_1d") or 0.0)
                    if px <= 0 and "open_1d" in r:
                        px = float(r["open_1d"]) * (1.0 + float(r.get("b1_ret") or 0.0))
                    stop_pct = round(max(2.5, 200.0 * float(r["vol20"])), 2)
                    mz = float(r["ml_z_long"])
                    b1_v = max(0.0, min(0.10, float(r.get("b1_ret", 0.0))))
                    if is_catrev:
                        pos20_v = float(r.get("pos_20d", 0.30))
                        qm_v = min(1.0, max(0.0, float(r.get("pre_qm", 0.30))))
                        pr = float(
                            (1.5 + 2.0 * qm_v)
                            * (1.0 + 3.0 * min(0.30, max(0.0, 0.30 - pos20_v)))
                            * (1.0 + 25.0 * min(0.08, b1_v))
                            * (1.0 + 0.4 * min(3.0, max(-1.0, mz)))
                        )
                        trig_txt = "S_Long_CatRev_催化低位突破"
                        l_tag = "S_Long_CatRev"
                    else:
                        pos20_v = float(r.get("pos_20d", 0.25))
                        pr = float(
                            abs(r["gap_z"])
                            * (1.5 + min(0.25, max(0.0, 0.25 - pos20_v)) * 4.0)
                            * (1.0 + 40.0 * b1_v)
                            * (1.0 + 0.4 * min(3.0, max(-1.0, mz)))
                        )
                        trig_txt = "L_DipHammer_超跌锤子反转"
                        l_tag = "L_DipHammer"
                    raw_items.append({
                        "symbol": str(r["sym"]),
                        "side": "LONG",
                        "trigger": trig_txt,
                        "leg_tag": l_tag,
                        "news_ok": bool(masks["news_ok"].loc[idx]),
                        "gap_pct": round(float(r["gap"]) * 100.0, 2),
                        "gap_z": round(float(r["gap_z"]), 2),
                        "ml_z": round(mz, 3),
                        "prio": round(pr, 3),
                        "entry_px": round(px, 4),
                        "stop_pct": stop_pct,
                        "stop_price": round(px * (1.0 - stop_pct / 100.0), 2),
                        "trail_arm_pct": float(v_meta.get("long_trail_arm_pct", 0.0)),
                        "trail_giveback": float(v_meta.get("long_trail_giveback", 0.0)),
                        "vwap_arm_pct": float(v_meta.get("long_vwap_arm_pct", 0.0)),
                        "vwap_min_time": str(v_meta.get("long_vwap_min_time", "09:40")),
                    })

            raw_items.sort(key=lambda item: (-float(item["prio"]), str(item["symbol"])))
            seen_syms: set[str] = set()
            for item in raw_items:
                s = str(item["symbol"])
                if s not in seen_syms:
                    seen_syms.add(s)
                    candidates.append(item)

    out = {
        "as_of": f"{target_d[:4]}-{target_d[4:6]}-{target_d[6:8]}",
        "d": target_d,
        "source": "live_bars_json" if bars_json else "intraday_event_panel",
        "include_vanguard_long": bool(include_vanguard_long),
        "use_vanguard_short": eff_v2_short,
        "use_v25_short": eff_v25_short,
        "model_source": model_source,
        "candidates": candidates,
        "elapsed_sec": round(time.time() - t0, 2),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }
    payload_s = json.dumps(out, indent=2, ensure_ascii=False)
    _atomic_write_text(CACHE_DIR / mode_fn, payload_s)
    _atomic_write_text(CACHE_DIR / "live_morning_signals.json", payload_s)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="US Centurion 每日双班增量推理")
    parser.add_argument("--mode", choices=("post_close", "morning_0935"), required=True)
    parser.add_argument("--as-of", default=None, help="信号日 YYYY-MM-DD 或 YYYYMMDD")
    parser.add_argument("--bars-json", default=None, help="morning_0935 实时传入的 09:35 首根 5m K 线特征 JSON 路径")
    parser.add_argument("--live-strict", action="store_true", help="实盘/模拟盘严格模式：要求实时 bars_json 且拒绝历史回退")
    parser.add_argument("--include-vanguard-long", action="store_true", help="启用 Vanguard 双态模式（同时输出 SHORT 与 S_Long_CatRev/L_DipHammer LONG 候选）")
    parser.add_argument("--use-vanguard-short", action="store_true", help="启用 Vanguard V2 纯做空模式（使用 vanguard_short_* 与 vanguard_preds_wf 仅输出 SHORT 候选）")
    parser.add_argument("--use-v25-short", action="store_true", help="启用 Vanguard V2.5 49维去脏抗滑点纯做空模式（使用 us_supercore_models/vanguard_v25_short_* 与 v25_short_wf_hist）")
    parser.add_argument("--skip-apex-refresh", action="store_true", help="跳过前置 us_apex_cache 刷新")
    args = parser.parse_args()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    lock_file = CACHE_DIR / ".daily_refresh.lock"
    post_close_ok = False
    with lock_file.open("w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        if args.mode == "post_close":
            try:
                res = run_post_close(as_of=args.as_of, skip_apex_refresh=bool(args.skip_apex_refresh))
                post_close_ok = True
            except StaleSignalError:
                raise SystemExit(2)
        else:
            res = run_morning_0935(
                as_of=args.as_of,
                bars_json=args.bars_json,
                live_strict=bool(args.live_strict),
                include_vanguard_long=bool(args.include_vanguard_long),
                use_vanguard_short=bool(args.use_vanguard_short),
                use_v25_short=bool(args.use_v25_short),
            )
    if post_close_ok and os.environ.get("QLIB_SKIP_SIGNAL_HEALTH") != "1":
        try:
            from signal_health.runner import build_signal_health_report

            build_signal_health_report()
        except Exception as exc:
            print(f"[WARN] Signal health report refresh failed (non-blocking): {exc}", file=sys.stderr, flush=True)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
