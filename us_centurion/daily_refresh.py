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
QLIB_REPO_ROOT = US_CENTURION_DIR.parent
if str(QLIB_REPO_ROOT) not in sys.path:
    sys.path.append(str(QLIB_REPO_ROOT))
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
CBQ_ROOT = Path(os.environ.get("CBQ_ROOT", str(Path.home() / "code" / "cb-quant"))).expanduser()


class StaleSignalError(RuntimeError):
    """盘后刷新完成后最新信号日仍滞后于目标已收盘交易日。"""


def _is_us_trading_day(d: date) -> bool:
    from us_data_hub.calendar import is_us_trading_day

    return is_us_trading_day(d)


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
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _atomic_to_parquet(df: pd.DataFrame, path: Path) -> None:
    target = _resolve_atomic_target(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
    try:
        df.to_parquet(tmp, index=False)
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _align_df_to_schema(df_new: pd.DataFrame, ref_df: pd.DataFrame) -> pd.DataFrame:
    """将增量 DataFrame 严格对齐到历史表 `ref_df` 的列顺序与精确 dtype，杜绝 concat 后 float64/object 漂移。"""
    idx = df_new.index
    aligned: dict[str, pd.Series] = {}
    for col in ref_df.columns:
        ref_dtype = ref_df[col].dtype
        has_col = col in df_new.columns
        if pd.api.types.is_datetime64_any_dtype(ref_dtype):
            s = pd.to_datetime(df_new[col], errors="coerce") if has_col else pd.Series(pd.NaT, index=idx)
            aligned[col] = s.astype(ref_dtype)
        elif pd.api.types.is_bool_dtype(ref_dtype):
            s = df_new[col].fillna(False) if has_col else pd.Series(False, index=idx)
            aligned[col] = s.astype(ref_dtype)
        elif pd.api.types.is_float_dtype(ref_dtype):
            s = pd.to_numeric(df_new[col], errors="coerce") if has_col else pd.Series(np.nan, index=idx, dtype=ref_dtype)
            aligned[col] = s.astype(ref_dtype)
        elif pd.api.types.is_integer_dtype(ref_dtype):
            s = pd.to_numeric(df_new[col], errors="coerce").fillna(0) if has_col else pd.Series(0, index=idx)
            aligned[col] = s.astype(ref_dtype)
        else:
            s = df_new[col].fillna("") if has_col else pd.Series("", index=idx)
            aligned[col] = s.astype(ref_dtype)
    out = pd.DataFrame(aligned, index=idx)[list(ref_df.columns)]
    assert out.dtypes.equals(ref_df.dtypes), f"schema alignment failed: {out.dtypes.to_dict()} != {ref_df.dtypes.to_dict()}"
    return out


def _resolve_5m_dirs(
    ib_dir: Path | str | None = None,
    alpaca_dir: Path | str | None = None,
) -> tuple[Path, Path]:
    data_root = Path(os.environ.get("CBQ_DATA_DIR", str(CBQ_ROOT / "data"))).expanduser()
    eff_ib = (
        Path(ib_dir).expanduser()
        if ib_dir is not None
        else Path(os.environ.get("CBQ_IB_DIR", str(data_root / "ib"))).expanduser()
    )
    eff_alp = (
        Path(alpaca_dir).expanduser()
        if alpaca_dir is not None
        else Path(os.environ.get("CBQ_ALPACA_DIR", str(data_root / "alpaca"))).expanduser()
    )
    return eff_ib, eff_alp


def _is_nyse_early_close(ymd: str) -> bool:
    from us_data_hub.calendar import is_nyse_early_close

    return is_nyse_early_close(ymd)


def _load_symbol_5m_day(
    sym: str,
    target_ymd: str,
    ib_dir: Path,
    alpaca_dir: Path,
) -> pd.DataFrame | None:
    """读取单标的指定交易日 `target_ymd` 的常规时段（09:35..15:55/16:00）5m OHLCV K 线。"""
    p = ib_dir / f"{sym}_5m_raw.csv"
    if not p.is_file():
        p = alpaca_dir / f"{sym}_5m.csv"
    if not p.is_file():
        return None
    try:
        bdf = pd.read_csv(p, usecols=["date", "open", "high", "low", "close", "volume"])
    except Exception as exc:
        print(f"[us_centurion][WARN] failed to read daily CSV {p}: {exc}", file=sys.stderr)
        return None
    if bdf.empty:
        return None
    d_s = bdf["date"].astype(str).str.slice(0, 8)
    t_s = bdf["date"].astype(str).str.slice(9, 14)
    m = (d_s == target_ymd) & (t_s >= "09:35") & (t_s <= "15:55")
    if not m.any():
        return None
    sub = bdf.loc[m].copy()
    sub["t"] = t_s.loc[m].to_numpy()
    sub = sub.drop_duplicates("t", keep="last").sort_values("t").reset_index(drop=True)
    return sub


def _resolve_bar_end_0935_entry_px(row: pd.Series | dict[str, Any]) -> float:
    """Resolve `09:35:00 ET` Bar-End entry reference price (`[H-7]`).

    Note: Right-closed 5m bar `"09:35"` spans `[09:30, 09:35) ET`, and `"09:40"` spans `[09:35, 09:40) ET`,
    so `open_0940` is the `09:35:00 ET` first trade. When live `09:35:05 ET` bars omit `open_0940`,
    derive `09:35:00 ET` close as `open_1d * (1 + b1_ret)` rather than falling back to stale `09:30` `open_1d`.
    """
    for k in ("open_0940", "entry_open_0935", "close_0935"):
        v = row.get(k)
        if v is not None and pd.notna(v):
            fv = float(v)
            if np.isfinite(fv) and fv > 0.0:
                return fv
    op1 = row.get("open_1d")
    if op1 is not None and pd.notna(op1):
        fop = float(op1)
        if np.isfinite(fop) and fop > 0.0:
            b1 = float(row.get("b1_ret") or 0.0) if pd.notna(row.get("b1_ret")) else 0.0
            return fop * (1.0 + (b1 if np.isfinite(b1) else 0.0))
    return 0.0


def _reconcile_pool_mkt_b1(
    day_df: pd.DataFrame,
    *,
    target_ymd: str | None = None,
    apex_cache: Path | None = None,
    ib_dir: Path | None = None,
    alpaca_dir: Path | None = None,
) -> pd.DataFrame:
    """Align `mkt_b1` & `rel_b1` to active-pool equal-weight `"09:35"` Bar-End `b1_ret` mean (`[H-7]`).

    Matches `01_build_centurion_dataset.py:357` (`ev.groupby("d")["b1_ret"].transform("mean")`).
    Falls back to `SPY` `09:35` `b1_ret` (or pre-supplied `day_df["mkt_b1"]`) ONLY when valid pool count `< 20`.
    """
    if day_df.empty:
        return day_df
    out = day_df.copy()

    # 1) Check if caller passed full active-pool 09:35 rows (>= 20 valid symbols) in `day_df`
    b1_pool_vals: list[float] = []
    if "b1_ret" in out.columns and "sym" in out.columns:
        dedup_b1 = out[["sym", "b1_ret"]].drop_duplicates("sym", keep="last")
        b1_num = pd.to_numeric(dedup_b1["b1_ret"], errors="coerce")
        valid_b1 = b1_num[np.isfinite(b1_num) & (b1_num.abs() < 0.25)]
        if len(valid_b1) >= 20:
            b1_pool_vals = valid_b1.astype(float).tolist()

    # 2) Otherwise, if 5m directories & wide_univ_mask are available (post_close), scan active pool 09:35 bars
    if len(b1_pool_vals) < 20 and target_ymd and ib_dir is not None and alpaca_dir is not None:
        mask_cands = []
        if apex_cache is not None:
            mask_cands.append(Path(apex_cache) / "wide_univ_mask.parquet")
        mask_cands.append(US_HUB_V1_DIR / "silver" / "bars_wide" / "wide_univ_mask.parquet")
        mask_p = next((p for p in mask_cands if p.is_file()), None)
        if mask_p is not None:
            try:
                wm = pd.read_parquet(mask_p)
                dts_iso = f"{target_ymd[:4]}-{target_ymd[4:6]}-{target_ymd[6:8]}"
                idx_str = pd.to_datetime(wm.index).strftime("%Y-%m-%d")
                hits_d = np.where(idx_str == dts_iso)[0]
                if len(hits_d) > 0:
                    row_m = wm.iloc[int(hits_d[-1])]
                    act_syms = [str(s) for s, val in row_m.items() if pd.notna(val) and float(val) > 0]
                    scanned: list[float] = []
                    for s in act_syms:
                        sub5 = _load_symbol_5m_day(s, target_ymd, ib_dir, alpaca_dir)
                        if sub5 is None or sub5.empty or str(sub5["t"].iloc[0]) != "09:35":
                            continue
                        o0 = float(sub5["open"].iloc[0])
                        c0 = float(sub5["close"].iloc[0])
                        if np.isfinite(o0) and o0 >= 5.0 and np.isfinite(c0) and c0 > 0.0:
                            r_b1 = c0 / o0 - 1.0
                            if np.isfinite(r_b1) and abs(r_b1) < 0.25:
                                scanned.append(float(r_b1))
                    if len(scanned) >= 20:
                        b1_pool_vals = scanned
            except Exception as exc:
                print(f"[WARN] 扫描 wide_univ_mask 补算 mkt_b1 失败（{target_ymd}，改用 SPY 兜底）：{exc}", file=sys.stderr, flush=True)

    eff_mkt_b1: float | None = None
    if len(b1_pool_vals) >= 20:
        eff_mkt_b1 = float(np.mean(b1_pool_vals))
    elif target_ymd and ib_dir is not None and alpaca_dir is not None:
        spy5 = _load_symbol_5m_day("SPY", target_ymd, ib_dir, alpaca_dir)
        if spy5 is not None and not spy5.empty and str(spy5["t"].iloc[0]) == "09:35":
            so0 = float(spy5["open"].iloc[0])
            sc0 = float(spy5["close"].iloc[0])
            if np.isfinite(so0) and so0 > 0.0 and np.isfinite(sc0):
                eff_mkt_b1 = float(sc0 / so0 - 1.0)

    if eff_mkt_b1 is not None:
        out["mkt_b1"] = np.float32(eff_mkt_b1)
        if "b1_ret" in out.columns:
            b1_s = pd.to_numeric(out["b1_ret"], errors="coerce").fillna(0.0)
            b60_s = pd.to_numeric(out["beta60"], errors="coerce").fillna(1.0) if "beta60" in out.columns else 1.0
            out["rel_b1"] = (b1_s - b60_s * eff_mkt_b1).astype(np.float32)
    return out


def _prepare_morning_derived_features(day_df: pd.DataFrame) -> pd.DataFrame:
    df = day_df.copy()
    vol20_s = pd.to_numeric(df["vol20"], errors="coerce").fillna(0.02) if "vol20" in df.columns else pd.Series(0.02, index=df.index)
    if "b1_z" not in df.columns:
        b1_r = pd.to_numeric(df["b1_ret"], errors="coerce").fillna(0.0) if "b1_ret" in df.columns else pd.Series(0.0, index=df.index)
        df["b1_z"] = (b1_r / (vol20_s + 1e-6)).astype(np.float32)
    df["abs_gap_z"] = pd.to_numeric(df["gap_z"], errors="coerce").fillna(0.0).abs().astype(np.float32)
    pre_cnt_s = pd.to_numeric(df["pre_cnt"], errors="coerce").fillna(0.0) if "pre_cnt" in df.columns else pd.Series(0.0, index=df.index)
    pre_qm_s = pd.to_numeric(df["pre_qm"], errors="coerce").fillna(0.0) if "pre_qm" in df.columns else pd.Series(0.0, index=df.index)
    dv20_s = pd.to_numeric(df["dv20"], errors="coerce").fillna(0.0) if "dv20" in df.columns else pd.Series(0.0, index=df.index)
    df["gap_no_news"] = np.where(pre_cnt_s == 0, pd.to_numeric(df["gap_z"], errors="coerce").fillna(0.0), 0.0).astype(np.float32)
    df["log_dv20"] = np.log1p(dv20_s.clip(lower=0.0)).astype(np.float32)
    df["gap_x_qw"] = (pd.to_numeric(df["gap_z"], errors="coerce").fillna(0.0) * pre_qm_s).astype(np.float32)
    df["b1_x_qw"] = (pd.to_numeric(df["b1_z"], errors="coerce").fillna(0.0) * pre_qm_s).astype(np.float32)
    cloc5_s = pd.to_numeric(df["cloc5"], errors="coerce").fillna(0.5) if "cloc5" in df.columns else pd.Series(0.5, index=df.index)
    pos20_s = pd.to_numeric(df["pos_20d"], errors="coerce").fillna(0.5) if "pos_20d" in df.columns else pd.Series(0.5, index=df.index)
    df["hammer_strength"] = (pd.to_numeric(df["b1_z"], errors="coerce").fillna(0.0) * cloc5_s).astype(np.float32)
    df["dip_oversold"] = ((-pd.to_numeric(df["gap_z"], errors="coerce").fillna(0.0)).clip(0.0, 10.0) * (1.0 - pos20_s.clip(0.0, 1.0))).astype(np.float32)
    df["cat_underreact"] = (pre_qm_s * (1.0 - pos20_s.clip(0.0, 1.0))).astype(np.float32)
    df["base_headroom"] = (1.5 - pd.to_numeric(df["gap_z"], errors="coerce").fillna(0.0)).clip(0.0, 5.0).astype(np.float32)
    return df


def _predict_day_ensemble(
    day_df: pd.DataFrame,
    feat_cols: list[str],
    mkt_mat: np.ndarray,
    lgb_path: Path,
    cat_path: Path,
    gate_path: Path,
    train_mod: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
                raise RuntimeError(f"Non-finite weight {pname!r} in {gate_path.name} state[{s_idx}]")
    xt = torch.from_numpy(np.array(x_mat, copy=True)).float().unsqueeze(0)
    mt = torch.from_numpy(np.array(mkt_mat[0:1], copy=True)).float()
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
        raise ValueError(f"因果 Z-score 历史参考表为空或缺少列 {col!r}（fail-closed，拒绝返回全 0）")
    d_mu = float(hist_df.groupby("d")[col].mean().mean())
    d_sd = float(hist_df.groupby("d")[col].std().mean())
    if not np.isfinite(d_sd):
        d_sd = float(hist_df[col].std())
    if not np.isfinite(d_mu) or not np.isfinite(d_sd) or d_sd <= 1e-6:
        raise ValueError(f"因果 Z-score 历史参考列 {col!r} 统计量无效 (mu={d_mu}, sd={d_sd})")
    return ((raw_vals - d_mu) / (d_sd + 1e-6)).astype(np.float32)


def _merge_idempotent_parquet(
    old_df: pd.DataFrame,
    new_df: pd.DataFrame,
    path: Path,
    *,
    key_cols: list[str],
    sort_cols: list[str],
    keep: str = "first",
) -> tuple[pd.DataFrame, int]:
    """幂等 Append-Only 增量追加：严格对齐 dtype、默认 keep='first' 保护历史已冻结记录不被重训覆写。"""
    if new_df.empty:
        return old_df, 0
    aligned_new = _align_df_to_schema(new_df, old_df)
    merged = pd.concat([old_df, aligned_new], ignore_index=True)
    merged = (
        merged.drop_duplicates(subset=key_cols, keep=keep)
        .sort_values(sort_cols, kind="mergesort")
        .reset_index(drop=True)
    )
    assert merged.dtypes.equals(old_df.dtypes), (
        f"{path.name} dtype drift: {merged.dtypes.to_dict()} != {old_df.dtypes.to_dict()}"
    )
    _atomic_to_parquet(merged, path)
    return merged, len(aligned_new)


def archive_post_close_intraday_signals(
    target_d: str,
    *,
    cache_dir: Path | None = None,
    models_dir: Path | None = None,
    apex_cache: Path | None = None,
    ib_dir: Path | str | None = None,
    alpaca_dir: Path | str | None = None,
    prev_centurion_df: pd.DataFrame | None = None,
    min_5m_coverage: float = 0.50,
) -> dict[str, Any]:
    """盘后日内信号增量归档：将已收盘且 5m K 线完整的当日事件幂等追加至
    `centurion_intraday_signals.parquet` 与 `vanguard_intraday_signals.parquet`。

    设计铁律：
    - 若上游当日 5m K 线未补齐（覆盖率 < min_5m_coverage 或无收盘 bar），优雅跳过并打清晰 warning，绝不写残缺脏行；
    - 严保 `merged.dtypes.equals(old_df.dtypes)` 与 `(d, sym)` 去重排序幂等性；
    - 通过 `_atomic_to_parquet`（解析软链 + `.tmp` -> `os.replace`）自动同步更新 `us_hub_v1/gold/us_centurion`。
    """
    c_dir = Path(cache_dir).expanduser() if cache_dir is not None else CACHE_DIR
    m_dir = Path(models_dir).expanduser() if models_dir is not None else MODELS_DIR
    _ = apex_cache
    eff_ib, eff_alp = _resolve_5m_dirs(ib_dir=ib_dir, alpaca_dir=alpaca_dir)
    target_ymd = _norm_ymd(target_d)
    assert target_ymd is not None

    cent_sig_p = c_dir / "centurion_intraday_signals.parquet"
    vg_sig_p = c_dir / "vanguard_intraday_signals.parquet"

    cent_old: pd.DataFrame | None = pd.read_parquet(cent_sig_p) if cent_sig_p.is_file() else None
    vg_old: pd.DataFrame | None = pd.read_parquet(vg_sig_p) if vg_sig_p.is_file() else None

    # 保护先前已归档的较新日期不被 03_export_and_audit.py 回写覆盖
    if cent_old is not None and prev_centurion_df is not None and not prev_centurion_df.empty and "d" in cent_old.columns:
        base_max_d = str(cent_old["d"].astype(str).max()) if not cent_old.empty else ""
        newer_prev = prev_centurion_df[prev_centurion_df["d"].astype(str) > base_max_d]
        if not newer_prev.empty:
            cent_old, _ = _merge_idempotent_parquet(
                cent_old, newer_prev, cent_sig_p, key_cols=["d", "sym"], sort_cols=["d", "sym"]
            )

    if cent_old is None and vg_old is None:
        msg = "未找到 centurion_intraday_signals.parquet 或 vanguard_intraday_signals.parquet，跳过盘后日内增量归档"
        print(f"[WARN] {msg}", file=sys.stderr, flush=True)
        return {"status": "skipped", "target_d": target_ymd, "warning": msg, "centurion_appended": 0, "vanguard_appended": 0}

    max_cent_d = str(cent_old["d"].astype(str).max()) if (cent_old is not None and not cent_old.empty) else ""
    max_vg_d = str(vg_old["d"].astype(str).max()) if (vg_old is not None and not vg_old.empty) else ""
    floor_d = min(d for d in (max_cent_d, max_vg_d) if d) if (max_cent_d or max_vg_d) else ""

    # 收集需归档的日期：Append-Only 仅处理尚未归档且严格大于各自训练截止日的新增日期
    existing_cent_dates = set(cent_old["d"].astype(str).unique()) if (cent_old is not None and not cent_old.empty) else set()
    existing_vg_dates = set(vg_old["d"].astype(str).unique()) if (vg_old is not None and not vg_old.empty) else set()
    cand_dates: set[str] = set()
    if (cent_old is not None and target_ymd not in existing_cent_dates) or (
        vg_old is not None and target_ymd not in existing_vg_dates
    ):
        cand_dates.add(target_ymd)
    for bp in sorted(c_dir.glob("live_0935_bars_*.json")):
        stem_d = bp.stem.removeprefix("live_0935_bars_")
        if len(stem_d) == 8 and stem_d.isdigit() and stem_d <= target_ymd and (not floor_d or stem_d > floor_d):
            cand_dates.add(stem_d)
    dates_to_process = sorted(cand_dates)[-10:]

    b01_mod = _load_module("build_01_archive", US_CENTURION_DIR / "01_build_centurion_dataset.py")
    vmod = _load_module("vanguard_04_archive", US_CENTURION_DIR / "04_build_and_train_vanguard.py")
    train_mod = _load_module("train_02_archive", US_CENTURION_DIR / "02_train_centurion_colab.py")

    cent_appended = 0
    vg_appended = 0
    archived_dates: list[str] = []
    skipped_warnings: list[str] = []

    for dv in dates_to_process:
        bars_json_p = c_dir / f"live_0935_bars_{dv}.json"
        if not bars_json_p.is_file():
            warn_s = f"日期 {dv} 缺少 live_0935_bars_{dv}.json，跳过当日日内信号增量归档"
            print(f"[WARN] {warn_s}", file=sys.stderr, flush=True)
            skipped_warnings.append(warn_s)
            continue
        try:
            raw_rows = json.loads(bars_json_p.read_text(encoding="utf-8"))
        except Exception as exc:
            warn_s = f"日期 {dv} 无法解析 {bars_json_p.name}：{exc}"
            print(f"[WARN] {warn_s}", file=sys.stderr, flush=True)
            skipped_warnings.append(warn_s)
            continue
        if not isinstance(raw_rows, list) or not raw_rows:
            warn_s = f"日期 {dv} {bars_json_p.name} 为空，跳过当日日内信号增量归档"
            print(f"[WARN] {warn_s}", file=sys.stderr, flush=True)
            skipped_warnings.append(warn_s)
            continue

        day_df = pd.DataFrame(raw_rows)
        day_df["d"] = dv
        day_df = _reconcile_pool_mkt_b1(
            day_df, target_ymd=dv, apex_cache=apex_cache, ib_dir=eff_ib, alpaca_dir=eff_alp
        )
        day_df = _prepare_morning_derived_features(day_df)
        if "is_event_0940" in day_df.columns:
            ev_df = day_df[day_df["is_event_0940"].fillna(False).astype(bool)].copy()
        else:
            m940 = (
                (pd.to_numeric(day_df["gap_z"], errors="coerce").abs() >= 1.1)
                | (pd.to_numeric(day_df["rvol5"], errors="coerce") >= 1.6)
                | (pd.to_numeric(day_df.get("pre_cnt", 0), errors="coerce") > 0)
            )
            ev_df = day_df[m940].copy()
        ev_df = ev_df.sort_values("sym").drop_duplicates("sym", keep="last").reset_index(drop=True)
        if ev_df.empty:
            archived_dates.append(dv)
            continue

        # 加载当日完整 5m K 线，严格验证收盘 bar 覆盖率，避免写入半日残缺脏行
        min_close_t = "12:55" if _is_nyse_early_close(dv) else "15:50"
        v_meta_p = m_dir / "vanguard_live_meta.json"
        v_meta = json.loads(v_meta_p.read_text(encoding="utf-8")) if v_meta_p.is_file() else {}
        sh_vwap_arm = float(v_meta.get("short_vwap_arm_pct", 0.0))
        sh_vwap_t = str(v_meta.get("short_vwap_min_time", "09:40"))
        lg_vwap_arm = float(v_meta.get("long_vwap_arm_pct", 0.0))
        lg_vwap_t = str(v_meta.get("long_vwap_min_time", "09:40"))
        sh_trail_arm = float(v_meta.get("short_trail_arm_pct", 0.0))
        sh_trail_gb = float(v_meta.get("short_trail_giveback", 0.0))
        lg_trail_arm = float(v_meta.get("long_trail_arm_pct", 0.0))
        lg_trail_gb = float(v_meta.get("long_trail_giveback", 0.0))

        # 检查当日整体 5m K 线是否已收盘补齐（用于区分“全市场盘中残缺 5m”与“单只标的早盘 LULD 熔断全天停牌”）
        spy5_chk = _load_symbol_5m_day("SPY", dv, eff_ib, eff_alp)
        day_session_closed = bool(spy5_chk is not None and not spy5_chk.empty and str(spy5_chk["t"].iloc[-1]) >= min_close_t)
        sub5_cache: dict[str, pd.DataFrame | None] = {}
        for _, r in ev_df.iterrows():
            sym = str(r["sym"])
            s5 = _load_symbol_5m_day(sym, dv, eff_ib, eff_alp)
            sub5_cache[sym] = s5
            if s5 is not None and not s5.empty and str(s5["t"].iloc[-1]) >= min_close_t:
                day_session_closed = True

        m5_metrics: dict[str, dict[str, Any]] = {}
        for _, r in ev_df.iterrows():
            sym = str(r["sym"])
            sub5 = sub5_cache.get(sym)
            if sub5 is None or sub5.empty:
                continue
            ts_arr = sub5["t"].to_numpy()
            o_a = sub5["open"].to_numpy(dtype=np.float64)
            h_a = sub5["high"].to_numpy(dtype=np.float64)
            l_a = sub5["low"].to_numpy(dtype=np.float64)
            c_a = sub5["close"].to_numpy(dtype=np.float64)
            v_a = sub5["volume"].to_numpy(dtype=np.float64)

            ent_res = b01_mod.resolve_0935_entry_bar(ts_arr, o_a, c_a)
            if ent_res is None:
                continue
            i_ent, ent_px, ent_status = ent_res

            if ent_status == "unfilled" or i_ent < 0:
                if not day_session_closed or not (np.isfinite(ent_px) and ent_px > 0.0):
                    continue
                m5_metrics[sym] = {
                    "open_0940_m5": float(ent_px),
                    "entry_status": "unfilled",
                    "is_unfilled": True,
                    "raw_0940": 0.0,
                    "sh_0940_15": 0.0,
                    "sh_0940_20": 0.0,
                    "lg_0940_20": 0.0,
                    "ret_sh_exec": 0.0,
                    "ret_lg_exec": 0.0,
                }
                continue

            if len(sub5) < 2 or ts_arr[-1] < min_close_t:
                continue
            if not (np.isfinite(o_a[i_ent]) and o_a[i_ent] > 0.0 and np.isfinite(c_a[-1]) and c_a[-1] > 0.0):
                continue
            v20 = float(r.get("vol20") if pd.notna(r.get("vol20")) else 0.02)
            stp_15 = max(0.025, 1.5 * v20)
            stp_20 = max(0.025, 2.0 * v20)
            raw_0940 = float(c_a[-1] / o_a[i_ent] - 1.0)
            sh_15 = float(b01_mod.simulate_bar_by_bar_stop(o_a, h_a, l_a, c_a, i_ent, stp_15, "short"))
            sh_20 = float(b01_mod.simulate_bar_by_bar_stop(o_a, h_a, l_a, c_a, i_ent, stp_20, "short"))
            lg_20 = float(b01_mod.simulate_bar_by_bar_stop(o_a, h_a, l_a, c_a, i_ent, stp_20, "long"))
            if sh_vwap_arm > 0.0:
                ret_sh_exec = float(vmod.simulate_bar_by_bar_stop_and_vwap(o_a, h_a, l_a, c_a, v_a, ts_arr, i_ent, stp_20, sh_vwap_arm, sh_vwap_t, "SHORT"))
            elif sh_trail_arm > 0.0:
                ret_sh_exec = float(vmod.simulate_bar_by_bar_stop_and_trail(o_a, h_a, l_a, c_a, i_ent, stp_20, sh_trail_arm, sh_trail_gb, "SHORT"))
            else:
                ret_sh_exec = sh_20
            if lg_vwap_arm > 0.0:
                ret_lg_exec = float(vmod.simulate_bar_by_bar_stop_and_vwap(o_a, h_a, l_a, c_a, v_a, ts_arr, i_ent, stp_20, lg_vwap_arm, lg_vwap_t, "LONG"))
            elif lg_trail_arm > 0.0:
                ret_lg_exec = float(vmod.simulate_bar_by_bar_stop_and_trail(o_a, h_a, l_a, c_a, i_ent, stp_20, lg_trail_arm, lg_trail_gb, "LONG"))
            else:
                ret_lg_exec = lg_20
            m5_metrics[sym] = {
                "open_0940_m5": float(o_a[i_ent]),
                "entry_status": str(ent_status),
                "is_unfilled": False,
                "raw_0940": raw_0940,
                "sh_0940_15": sh_15,
                "sh_0940_20": sh_20,
                "lg_0940_20": lg_20,
                "ret_sh_exec": ret_sh_exec,
                "ret_lg_exec": ret_lg_exec,
            }

        cov = len(m5_metrics) / max(len(ev_df), 1)
        if not m5_metrics or cov < float(min_5m_coverage):
            warn_s = (
                f"日期 {dv} 上游 5m K 线尚未补齐（完整收盘覆盖 {len(m5_metrics)}/{len(ev_df)} = {cov:.1%} < {min_5m_coverage:.0%}），"
                "优雅跳过日内信号增量归档，绝不写残缺脏行"
            )
            print(f"[WARN] {warn_s}", file=sys.stderr, flush=True)
            skipped_warnings.append(warn_s)
            continue

        ev_done = ev_df[ev_df["sym"].isin(m5_metrics)].copy().reset_index(drop=True)
        for col_k in ("raw_0940", "sh_0940_15", "sh_0940_20", "lg_0940_20", "ret_sh_exec", "ret_lg_exec"):
            ev_done[col_k] = ev_done["sym"].map(lambda s, k=col_k, m5=m5_metrics: m5[s][k]).astype(np.float64)
        ev_done["open_0940"] = ev_done["sym"].map(lambda s, m5=m5_metrics: m5[s]["open_0940_m5"]).astype(np.float64)
        ev_done["entry_status"] = ev_done["sym"].map(lambda s, m5=m5_metrics: str(m5[s]["entry_status"]))
        ev_done["is_unfilled"] = ev_done["sym"].map(lambda s, m5=m5_metrics: bool(m5[s]["is_unfilled"]))

        # 1) 增量追加 centurion_intraday_signals.parquet (Append-Only + 严禁重训回写样本内日期)
        from us_centurion._post_close_helpers import require_columns

        c_meta_p = m_dir / "centurion_live_meta.json"
        pi_p = c_dir / "preds_intraday_wf.parquet"
        if (
            cent_old is not None
            and dv not in existing_cent_dates
            and c_meta_p.is_file()
            and pi_p.is_file()
            and (m_dir / "lgb_0940.txt").is_file()
            and (m_dir / "cat_0940.cbm").is_file()
            and (m_dir / "gate_0940_5s.pt").is_file()
        ):
            c_meta = json.loads(c_meta_p.read_text(encoding="utf-8"))
            c_train_end = _norm_ymd(str(c_meta.get("train_end_intraday") or ""))
            if c_train_end and dv <= c_train_end:
                raise ValueError(
                    f"拒绝用重训后 Centurion 日内权重归档样本内日期 {dv} (<= train_end_intraday={c_train_end})"
                )
            feats_0940 = list(c_meta.get("feats_0940") or [])
            c_mkt_cols = list(c_meta.get("mkt_cols") or [])
            if feats_0940 and c_mkt_cols:
                c_df = ev_done.copy()
                require_columns(c_df, list(dict.fromkeys(feats_0940 + c_mkt_cols)), context=f"Centurion post_close 09:40 ({dv})")
                for col in dict.fromkeys(feats_0940 + c_mkt_cols):
                    c_df[col] = pd.to_numeric(c_df[col], errors="coerce").fillna(0.0).astype(np.float32)
                c_mkt_mat = np.clip(c_df[c_mkt_cols].to_numpy(dtype=np.float32), -5.0, 5.0)
                p_cat, p_lgb, p_gate = _predict_day_ensemble(
                    c_df,
                    feats_0940,
                    c_mkt_mat,
                    m_dir / "lgb_0940.txt",
                    m_dir / "cat_0940.cbm",
                    m_dir / "gate_0940_5s.pt",
                    train_mod,
                )
                pi_hist = pd.read_parquet(
                    pi_p,
                    columns=["d", "gap_z", "rvol5", "pre_cnt", "pred_cat_sh940", "pred_lgb_sh940", "pred_gate_sh940"],
                )
                pi_hist = pi_hist[pi_hist["d"].astype(str) < dv]
                pi_hist = pi_hist[(pi_hist["gap_z"].abs() >= 1.1) | (pi_hist["rvol5"] >= 1.6) | (pi_hist["pre_cnt"] > 0)]
                c_df["ml_z"] = (
                    0.45 * _causal_z_from_hist(pi_hist, p_cat, "pred_cat_sh940")
                    + 0.30 * _causal_z_from_hist(pi_hist, p_lgb, "pred_lgb_sh940")
                    + 0.25 * _causal_z_from_hist(pi_hist, p_gate, "pred_gate_sh940")
                ).astype(np.float32)
                news_ok_s = c_df["news_ok"].fillna(False).astype(bool) if "news_ok" in c_df.columns else pd.Series(True, index=c_df.index)
                mom5_s = pd.to_numeric(c_df["mom_5d"], errors="coerce").fillna(0.0) if "mom_5d" in c_df.columns else pd.Series(0.0, index=c_df.index)
                c_df["c_s1"] = (c_df["pre_cnt"] > 0) & (c_df["pre_qm"] < -0.30) & (c_df["gap_z"] < -1.8) & (c_df["gap"] > -0.10) & (c_df["b1_ret"] < 0)
                c_df["c_s2"] = news_ok_s & (c_df["gap_z"] > 2.2) & (c_df["pre_qmax"] < 0.35) & (mom5_s > 0.02) & (c_df["b1_ret"] < -0.002)
                c_df["c_s3"] = (c_df["gap_z"] > 3.0) & (c_df["b1_ret"] < -0.003)
                c_df["prio"] = (
                    c_df["gap_z"].abs()
                    * (1.0 + (-c_df["pre_qmin"]).clip(0.0, 1.0))
                    * (1.0 + 0.4 * c_df["ml_z"].clip(-1.0, 3.0))
                ).astype(np.float32)
                keep_c = c_df["c_s1"] | c_df["c_s2"] | c_df["c_s3"] | (c_df["ml_z"].abs() >= 0.5)
                c_new = c_df.loc[keep_c].copy()
                cent_old, n_c = _merge_idempotent_parquet(
                    cent_old, c_new, cent_sig_p, key_cols=["d", "sym"], sort_cols=["d", "sym"]
                )
                cent_appended += n_c

        # 2) 增量追加 vanguard_intraday_signals.parquet (Append-Only + 严禁样本内回写 + LONG 异常不静默吞错)
        vp_p = c_dir / "vanguard_preds_wf.parquet"
        if (
            vg_old is not None
            and dv not in existing_vg_dates
            and v_meta_p.is_file()
            and vp_p.is_file()
            and (m_dir / "vanguard_short_lgb.txt").is_file()
            and (m_dir / "vanguard_short_cat.cbm").is_file()
            and (m_dir / "vanguard_short_gate_5s.pt").is_file()
        ):
            import pyarrow.parquet as pq

            v_train_end = _norm_ymd(str(v_meta.get("live_train_end") or ""))
            if v_train_end and dv <= v_train_end:
                raise ValueError(
                    f"拒绝用重训后 Vanguard 权重归档样本内日期 {dv} (<= live_train_end={v_train_end})"
                )
            feats_sh = list(v_meta.get("feats_short") or [])
            feats_lg = list(v_meta.get("feats_long") or [])
            v_mkt_cols = list(v_meta.get("mkt_cols") or [])
            if feats_sh and v_mkt_cols:
                v_df = ev_done.copy()
                long_mode = str(v_meta.get("long_mode") or "s_long_catrev")
                has_long_models = (
                    bool(feats_lg)
                    and (m_dir / "vanguard_long_lgb.txt").is_file()
                    and (m_dir / "vanguard_long_cat.cbm").is_file()
                    and (m_dir / "vanguard_long_gate_5s.pt").is_file()
                )
                req_v_cols = list(dict.fromkeys(feats_sh + (feats_lg if has_long_models else []) + v_mkt_cols))
                require_columns(v_df, req_v_cols, context=f"Vanguard post_close ({dv})")
                for col in req_v_cols:
                    v_df[col] = pd.to_numeric(v_df[col], errors="coerce").fillna(0.0).astype(np.float32)
                v_mkt_mat = np.clip(v_df[v_mkt_cols].to_numpy(dtype=np.float32), -5.0, 5.0)
                p_cat_s, p_lgb_s, p_gate_s = _predict_day_ensemble(
                    v_df,
                    feats_sh,
                    v_mkt_mat,
                    m_dir / "vanguard_short_lgb.txt",
                    m_dir / "vanguard_short_cat.cbm",
                    m_dir / "vanguard_short_gate_5s.pt",
                    train_mod,
                )
                avail_vh_cols = set(pq.read_schema(vp_p).names)
                want_vh_cols = [
                    c for c in (
                        "d", "is_event_0940", "pre_cnt", "pre_qm", "dv20", "gap_z",
                        "pred_cat_short", "pred_lgb_short", "pred_gate_short",
                        "pred_cat_long", "pred_lgb_long", "pred_gate_long",
                    ) if c in avail_vh_cols
                ]
                vh = pd.read_parquet(vp_p, columns=want_vh_cols or None)
                vh = vh[vh["d"].astype(str) < dv]
                if "is_event_0940" in vh.columns:
                    vh = vh[vh["is_event_0940"].fillna(True).astype(bool)]
                v_df["ml_z_short"] = vmod.compute_causal_z_for_day(
                    vh,
                    {"pred_cat_short": p_cat_s, "pred_lgb_short": p_lgb_s, "pred_gate_short": p_gate_s},
                    ("pred_cat_short", "pred_lgb_short", "pred_gate_short"),
                    min_days=10,
                )

                if has_long_models:
                    p_cat_l, p_lgb_l, p_gate_l = _predict_day_ensemble(
                        v_df,
                        feats_lg,
                        v_mkt_mat,
                        m_dir / "vanguard_long_lgb.txt",
                        m_dir / "vanguard_long_cat.cbm",
                        m_dir / "vanguard_long_gate_5s.pt",
                        train_mod,
                    )
                    lg_dom = vmod._long_domain_mask(vh, long_mode=long_mode) if not vh.empty else pd.Series(dtype=bool)
                    v_df["ml_z_long"] = vmod.compute_causal_z_for_day(
                        vh,
                        {"pred_cat_long": p_cat_l, "pred_lgb_long": p_lgb_l, "pred_gate_long": p_gate_l},
                        ("pred_cat_long", "pred_lgb_long", "pred_gate_long"),
                        domain_mask=lg_dom,
                        min_days=10,
                    )
                else:
                    v_df["ml_z_long"] = np.full(len(v_df), -99.0, dtype=np.float32)

                masks = vmod.compute_vanguard_trigger_masks(v_df)
                ml_thr_sh = float(v_meta.get("ml_thr_short", -0.20))
                ml_thr_lg = float(v_meta.get("ml_thr_long", 0.15))
                stop_pct_arr = np.maximum(0.025, 2.0 * v_df["vol20"].fillna(0.02).to_numpy(dtype=np.float64)).astype(np.float32)
                v_df["stop_pct"] = stop_pct_arr

                parts_v: list[pd.DataFrame] = []
                m_sh = masks["c_short"] & (v_df["ml_z_short"] >= ml_thr_sh)
                if m_sh.any():
                    sh_sub = v_df.loc[m_sh].copy()
                    sh_sub["side"] = "SHORT"
                    sh_sub["ml_z"] = sh_sub["ml_z_short"].astype(np.float32)
                    sh_sub["ret_exec"] = sh_sub["ret_sh_exec"].astype(np.float32)
                    pre_qmin_s = sh_sub["pre_qmin"].fillna(0.0) if "pre_qmin" in sh_sub.columns else 0.0
                    sh_sub["prio"] = (
                        sh_sub["gap_z"].abs()
                        * (1.0 + (-pre_qmin_s).clip(0.0, 1.0))
                        * (1.0 + 0.4 * sh_sub["ml_z"].clip(-1.0, 3.0))
                    ).astype(np.float32)
                    sh_sub["leg_tag"] = np.where(
                        masks["c_s2"].loc[m_sh],
                        "S2_Overheat",
                        np.where(masks["c_s3"].loc[m_sh], "S3_ExtGap", "S1_BadNews"),
                    )
                    sh_sub["trail_arm_pct"] = np.float32(sh_trail_arm)
                    sh_sub["trail_giveback"] = np.float32(sh_trail_gb)
                    sh_sub["vwap_arm_pct"] = np.float32(sh_vwap_arm)
                    sh_sub["vwap_min_time"] = str(sh_vwap_t)
                    parts_v.append(sh_sub)

                if has_long_models:
                    is_catrev = long_mode == "s_long_catrev"
                    m_lg = masks["c_s_long" if is_catrev else "c_l_dip"] & (v_df["ml_z_long"] >= ml_thr_lg)
                    if m_lg.any():
                        lg_sub = v_df.loc[m_lg].copy()
                        lg_sub["side"] = "LONG"
                        lg_sub["ml_z"] = lg_sub["ml_z_long"].astype(np.float32)
                        lg_sub["ret_exec"] = lg_sub["ret_lg_exec"].astype(np.float32)
                        if is_catrev:
                            pos20_l = lg_sub["pos_20d"].fillna(0.30)
                            pre_qm_l = lg_sub["pre_qm"].fillna(0.30)
                            lg_sub["prio"] = (
                                (1.5 + 2.0 * pre_qm_l.clip(0.0, 1.0))
                                * (1.0 + 3.0 * (0.30 - pos20_l).clip(0.0, 0.30))
                                * (1.0 + 25.0 * lg_sub["b1_ret"].clip(0.0, 0.08))
                                * (1.0 + 0.4 * lg_sub["ml_z"].clip(-1.0, 3.0))
                            ).astype(np.float32)
                            lg_sub["leg_tag"] = "S_Long_CatRev"
                        else:
                            pos20_l = lg_sub["pos_20d"].fillna(0.25)
                            lg_sub["prio"] = (
                                lg_sub["gap_z"].abs()
                                * (1.5 + (0.25 - pos20_l).clip(0.0, 0.25) * 4.0)
                                * (1.0 + 40.0 * lg_sub["b1_ret"].clip(0.0, 0.10))
                                * (1.0 + 0.4 * lg_sub["ml_z"].clip(-1.0, 3.0))
                            ).astype(np.float32)
                            lg_sub["leg_tag"] = "L_DipHammer"
                        lg_sub["trail_arm_pct"] = np.float32(lg_trail_arm)
                        lg_sub["trail_giveback"] = np.float32(lg_trail_gb)
                        lg_sub["vwap_arm_pct"] = np.float32(lg_vwap_arm)
                        lg_sub["vwap_min_time"] = str(lg_vwap_t)
                        parts_v.append(lg_sub)

                if parts_v:
                    v_new = (
                        pd.concat(parts_v, ignore_index=True)
                        .sort_values(["d", "prio", "sym"], ascending=[True, False, True])
                        .drop_duplicates(subset=["d", "sym"], keep="first")
                        .reset_index(drop=True)
                    )
                    vg_old, n_v = _merge_idempotent_parquet(
                        vg_old, v_new, vg_sig_p, key_cols=["d", "sym"], sort_cols=["d", "sym"]
                    )
                    vg_appended += n_v

        archived_dates.append(dv)

    status = "ok" if archived_dates else "skipped"
    return {
        "status": status,
        "target_d": target_ymd,
        "archived_dates": archived_dates,
        "centurion_appended": cent_appended,
        "vanguard_appended": vg_appended,
        "warnings": skipped_warnings,
    }


def _norm_ymd(raw: str | None) -> str | None:
    if not raw:
        return None
    s = raw.strip().replace("-", "")
    if len(s) != 8 or not s.isdigit():
        raise ValueError(f"非法日期格式：{raw}（应为 YYYY-MM-DD 或 YYYYMMDD）")
    return s


def _cs_rank_norm_single_day(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Symmetric cross-sectional rank in [-1, +1]; single-event days map to neutral 0.0 (never +1.0)."""
    from us_data_hub.v1.pit_common import pit_cs_rank_centered

    out = np.zeros((len(df), len(cols)), dtype=np.float32)
    for j, c in enumerate(cols):
        if c not in df.columns:
            continue
        out[:, j] = pit_cs_rank_centered(df[c]).to_numpy(dtype=np.float32)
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
        except Exception as exc:
            print(f"[us_centurion][WARN] failed to verify panel date freshness: {exc}", file=sys.stderr)
            return False
    return True


def run_post_close(
    as_of: str | None = None,
    *,
    skip_apex_refresh: bool = False,
    now_et: datetime | None = None,
    allow_insample: bool = False,
) -> dict[str, Any]:
    """盘后增量推理：先刷新 us_apex_cache，再从 APEX_CACHE 构建 > max_hist_d 新增日特征并推理 H=5，绝不以 0 填补缺失模型分。"""
    t0 = time.time()
    expected_d = _expected_post_close_date(as_of=as_of, now_et=now_et)
    meta_p = MODELS_DIR / "centurion_live_meta.json"
    if not meta_p.is_file():
        raise FileNotFoundError(f"缺少实盘权重元数据 {meta_p}，请先运行 02_train_centurion_colab.py --only-live-fold")
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    feats_h5: list[str] = list(meta["feats_h5"])

    apex_refresh = Path(os.environ.get("CBQ_US_APEX_REFRESH_SCRIPT", str(Path(__file__).resolve().parents[1] / "us_apex" / "daily_refresh.py"))).expanduser()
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
            qlib_root = str(QLIB_REPO_ROOT)
            pp_parts = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
            if qlib_root not in pp_parts:
                env["PYTHONPATH"] = os.pathsep.join([qlib_root, *pp_parts]) if pp_parts else qlib_root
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
        if not allow_insample:
            train_end_daily_raw = str(meta.get("train_end_daily") or meta.get("live_train_end_daily") or "").strip()
            if train_end_daily_raw:
                te_daily_ts = pd.Timestamp(_norm_ymd(train_end_daily_raw))
                new_dts = pd.to_datetime(new_dp["date_dt"]).dt.normalize()
                bad_daily = sorted({d.strftime("%Y-%m-%d") for d in new_dts[new_dts <= te_daily_ts]})
                if bad_daily:
                    raise ValueError(
                        f"Anti-backfill hard guard blocked Centurion H=5 inference for in-sample dates "
                        f"{bad_daily[:5]} (<= train_end_daily={te_daily_ts.strftime('%Y-%m-%d')})"
                    )
        from us_centurion._post_close_helpers import (
            attach_authentic_h40_h10_5s,
            compute_exact_zero_ml_rule,
            require_columns,
        )

        trees = pd.read_parquet(trees_p, columns=["date", "symbol", "pred_lgb_mono", "pred_cat_mono"])
        mg = pd.read_parquet(mg_p)
        trees["date_dt"] = pd.to_datetime(trees["date"]).dt.normalize()
        mg["date_dt"] = pd.to_datetime(mg["date"]).dt.normalize()
        new_dp["date_dt"] = pd.to_datetime(new_dp["date_dt"]).dt.normalize()
        new_dp = new_dp.merge(trees[["date_dt", "symbol", "pred_lgb_mono", "pred_cat_mono"]], on=["date_dt", "symbol"], how="left")
        if "pred_master_gate" in mg.columns:
            new_dp = new_dp.merge(mg[["date_dt", "symbol", "pred_master_gate"]], on=["date_dt", "symbol"], how="left")

        if "zero_ml_rule" not in new_dp.columns or new_dp["zero_ml_rule"].isna().all():
            new_dp["zero_ml_rule"] = compute_exact_zero_ml_rule(new_dp, date_col="date_dt")

        new_dp = attach_authentic_h40_h10_5s(
            new_dp,
            panel_full=panel,
            apex_cache=APEX_CACHE,
            models_dir=MODELS_DIR,
            mg_df=mg,
        )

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

        require_columns(new_dp, feats_h5, context="Centurion post_close H=5")
        for c in feats_h5:
            new_dp[c] = pd.to_numeric(new_dp[c], errors="coerce").fillna(0.0).astype(np.float32)
        new_dp["d"] = new_dp["date_dt"].dt.strftime("%Y%m%d")
        x_new = np.zeros((len(new_dp), len(feats_h5)), dtype=np.float32)
        pos_map = {idx: pos for pos, idx in enumerate(new_dp.index)}
        for _, grp in new_dp.groupby("d", sort=True):
            mat = _cs_rank_norm_single_day(grp, feats_h5)
            for local_i, orig_idx in enumerate(grp.index):
                x_new[pos_map[orig_idx]] = mat[local_i]

        out_new_raw = new_dp.copy()
        out_new_raw["pred_lgb_h5"] = lgb_5.predict(x_new).astype(np.float32)
        out_new_raw["pred_cat_h5"] = np.asarray(cat_5.predict(x_new), dtype=np.float32)
        out_new_raw["pred_gate_h5"] = np.float32(0.0)
        out_new = _align_df_to_schema(out_new_raw, ps_old)
        merged = pd.concat([ps_old, out_new], ignore_index=True)
        merged = (
            merged.drop_duplicates(["date", "symbol"], keep="first")
            .sort_values(["date", "symbol"], kind="mergesort")
            .reset_index(drop=True)
        )
        assert merged.dtypes.equals(ps_old.dtypes), (
            f"preds_short_wf dtype drift: {merged.dtypes.to_dict()} != {ps_old.dtypes.to_dict()}"
        )
        _atomic_to_parquet(merged, ps_p)
        appended_rows = len(out_new)

    cent_intra_p = CACHE_DIR / "centurion_intraday_signals.parquet"
    prev_cent_intra = pd.read_parquet(cent_intra_p) if cent_intra_p.is_file() else None
    mod_03 = _load_module("export_03", US_CENTURION_DIR / "03_export_and_audit.py")
    mod_03.main(cache_dir=CACHE_DIR, apex_cache=APEX_CACHE)
    try:
        intraday_archive = archive_post_close_intraday_signals(
            expected_d,
            cache_dir=CACHE_DIR,
            models_dir=MODELS_DIR,
            apex_cache=APEX_CACHE,
            prev_centurion_df=prev_cent_intra,
        )
    except Exception as arch_exc:
        warn_msg = f"Centurion post_close 日内信号增量归档异常（非阻塞）：{arch_exc}"
        print(f"[WARN] {warn_msg}", file=sys.stderr, flush=True)
        intraday_archive = {
            "status": "error",
            "target_d": expected_d.replace("-", ""),
            "centurion_appended": 0,
            "vanguard_appended": 0,
            "warnings": [warn_msg],
        }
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
            "intraday_archive": intraday_archive,
            "error": msg,
            "elapsed_sec": round(time.time() - t0, 2),
            "updated_at": datetime.now(ZoneInfo("America/New_York")).isoformat(timespec="seconds"),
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
        "intraday_archive": intraday_archive,
        "elapsed_sec": round(time.time() - t0, 2),
        "updated_at": datetime.now(ZoneInfo("America/New_York")).isoformat(timespec="seconds"),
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
            except OSError:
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
                "generated_at": datetime.now(ZoneInfo("America/New_York")).isoformat(timespec="seconds"),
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
        day_df = _reconcile_pool_mkt_b1(day_df)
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
        from us_centurion._post_close_helpers import require_columns

        all_needed_cols = list(dict.fromkeys(feats_0940 + feats_long + mkt_cols))
        require_columns(day_df, all_needed_cols, context=f"Centurion/Vanguard morning 09:35 ({target_d})")
        for c in all_needed_cols:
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
            xt = torch.from_numpy(np.array(x_mat, copy=True)).float().unsqueeze(0)
            mt = torch.from_numpy(np.array(mkt_940[0:1], copy=True)).float()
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

        def _causal_z_from_hist_morning(hist_df: pd.DataFrame, raw_vals: np.ndarray, col: str) -> np.ndarray:
            return _causal_z_from_hist(hist_df, raw_vals, col)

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
                0.45 * _causal_z_from_hist_morning(pi_hist, p_cat, "pred_cat_sh940")
                + 0.30 * _causal_z_from_hist_morning(pi_hist, p_lgb, "pred_lgb_sh940")
                + 0.25 * _causal_z_from_hist_morning(pi_hist, p_gate, "pred_gate_sh940")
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
                px = _resolve_bar_end_0935_entry_px(r)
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
                px = _resolve_bar_end_0935_entry_px(r)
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
                    px = _resolve_bar_end_0935_entry_px(r)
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
        "generated_at": datetime.now(ZoneInfo("America/New_York")).isoformat(timespec="seconds"),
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
                raise SystemExit(2) from None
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
