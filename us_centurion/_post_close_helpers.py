"""Fail-closed post-close helpers for US Centurion (`zero_ml_rule`, 5-seed H40/H10 MASTER-Gate & intraday archive)."""
from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import sys
import threading
from typing import Any, Callable, Sequence
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import torch

ET = ZoneInfo("America/New_York")
INTRADAY_ARCHIVE_STATE_FILENAME = ".intraday_archive_state.json"
_MARKET_STATE_COL_PREFIXES: tuple[str, ...] = (
    "spy_",
    "qqq_",
    "spmo_",
    "iwm_",
    "tlt_",
    "gld_",
    "bil_",
    "spx_",
)

ZERO_ML_RULE_COLS: tuple[str, ...] = (
    "m5_amihud_20d_fill",
    "idio_mom_120d",
    "fip_cont_60d",
    "anal_fb_60d",
    "fb_sent_20d",
)


def compute_exact_zero_ml_rule(df: pd.DataFrame, *, date_col: str = "date_dt") -> pd.Series:
    """Compute exact 5-factor `zero_ml_rule` matching `03_export_and_audit.py` / `us_apex_recommend.py`.

    Fails closed (`RuntimeError`) if any of the 5 canonical factor columns is absent or all-NaN.
    """
    missing = [c for c in ZERO_ML_RULE_COLS if c not in df.columns]
    if missing:
        raise RuntimeError(
            f"post_close 计算 zero_ml_rule 缺少必需基础因子列（fail-closed，拒绝伪造 2 因子公式）：{missing}"
        )
    all_nan = [c for c in ZERO_ML_RULE_COLS if pd.to_numeric(df[c], errors="coerce").isna().all()]
    if all_nan:
        raise RuntimeError(
            f"post_close 计算 zero_ml_rule 基础因子列全为空（fail-closed）：{all_nan}"
        )
    g = df.groupby(date_col, sort=False)
    rk_amihud = g["m5_amihud_20d_fill"].rank(pct=True).fillna(0.5)
    rk_idio = g["idio_mom_120d"].rank(pct=True).fillna(0.5)
    rk_fip = g["fip_cont_60d"].rank(pct=True).fillna(0.5)
    rk_anal = g["anal_fb_60d"].rank(pct=True).fillna(0.5)
    rk_fb = g["fb_sent_20d"].rank(pct=True).fillna(0.5)
    return ((1.0 - rk_amihud) + rk_idio + rk_fip + 0.5 * rk_anal + 0.5 * rk_fb).astype(np.float32)


def _infer_5seed_master_gate(
    panel_full: pd.DataFrame,
    target_dates: Sequence[pd.Timestamp],
    mkt_raw: pd.DataFrame,
    ckpt_path: Path,
    col_name: str,
) -> pd.DataFrame:
    """Run authentic 5-seed MASTERFactorGateNet inference from `ckpt_path` on `target_dates`."""
    from us_supercore._refresh_common import (
        MASTERFactorGateNet,
        _compute_mkt_z_matrix,
        verify_pt_checkpoint_finite,
    )

    verify_pt_checkpoint_finite(ckpt_path)
    bundle = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    states = list(bundle.get("state_dicts") or bundle.get("states") or [])
    if len(states) < 2:
        raise RuntimeError(
            f"{ckpt_path.name} 仅包含 {len(states)} 个 seed 权重（需要真实多 seed 5s checkpoint），拒绝单种子冒充"
        )
    mono_spec: list[tuple[str, int]] = [(str(c), int(s)) for c, s in bundle["mono_spec"]]
    mkt_cols: list[str] = [str(c) for c in bundle["mkt_cols"]]

    t_set = {pd.Timestamp(d).normalize() for d in target_dates}
    sub = panel_full.copy()
    sub["_dt"] = pd.to_datetime(sub["date"]).dt.normalize()
    sub = sub[sub["_dt"].isin(t_set)].copy().reset_index(drop=True)
    if sub.empty:
        return pd.DataFrame(columns=["date_dt", "symbol", col_name])

    req_feats = [f for f, _ in mono_spec]
    miss = [c for c in req_feats if c not in sub.columns]
    if miss:
        raise RuntimeError(f"{ckpt_path.name} 推理缺少特征列（fail-closed）：{miss}")

    rk_cols: dict[str, np.ndarray] = {}
    for f, sgn in mono_spec:
        rk = pd.to_numeric(sub[f], errors="coerce").groupby(sub["_dt"], sort=False).rank(pct=True)
        rk_cols[f] = ((rk * 2.0 - 1.0).fillna(0.0).to_numpy(dtype=np.float32) * float(sgn))

    mf = mkt_raw.copy()
    if "date" in mf.columns:
        mf["date"] = pd.to_datetime(mf["date"]).dt.normalize()
        mf = mf.set_index("date")
    else:
        mf.index = pd.to_datetime(mf.index).normalize()
    mf = mf[~mf.index.duplicated(keep="last")].sort_index()
    max_t = max(t_set)
    hist_dates = pd.DatetimeIndex(mf.index[mf.index <= max_t])
    for td in sorted(t_set):
        if td not in hist_dates:
            hist_dates = hist_dates.append(pd.DatetimeIndex([td])).sort_values()
    mkt_z = _compute_mkt_z_matrix(mf, hist_dates, mkt_cols)
    d_to_mi = {d: i for i, d in enumerate(hist_dates)}

    nets: list[MASTERFactorGateNet] = []
    for sd in states:
        net = MASTERFactorGateNet(d_feat=len(mono_spec), d_mkt=len(mkt_cols))
        net.load_state_dict(sd)
        net.eval()
        nets.append(net)

    preds = np.full(len(sub), np.nan, dtype=np.float32)
    with torch.no_grad():
        for d_val, grp_idx in sub.groupby("_dt", sort=True).groups.items():
            idx_arr = np.asarray(list(grp_idx), dtype=np.int64)
            x_day = np.column_stack([rk_cols[f][idx_arr] for f, _ in mono_spec]).astype(np.float32)
            x_t = torch.from_numpy(x_day).unsqueeze(0)
            m_t = torch.from_numpy(mkt_z[d_to_mi[pd.Timestamp(d_val)]]).unsqueeze(0)
            pad_t = torch.zeros((1, len(idx_arr)), dtype=torch.bool)
            p_day = np.mean([net(x_t, m_t, pad_t).squeeze(0).numpy() for net in nets], axis=0)
            if not np.isfinite(p_day).all():
                raise RuntimeError(f"{ckpt_path.name} 在 {d_val} 推理产生非有限值（fail-closed）")
            preds[idx_arr] = p_day.astype(np.float32)

    return pd.DataFrame({"date_dt": sub["_dt"], "symbol": sub["symbol"].astype(str), col_name: preds})


def attach_authentic_h40_h10_5s(
    new_dp: pd.DataFrame,
    *,
    panel_full: pd.DataFrame,
    apex_cache: Path,
    models_dir: Path,
    mg_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Attach authentic `pred_master_h40_5s` & `pred_master_h10_5s` from parquets or 5-seed checkpoints.

    Refuses silent substitution of single-seed `pred_master_gate` into H40/H10 5-seed columns!
    """
    out = new_dp.copy()
    apex_models_dir = Path(apex_cache).parent / "us_apex_models"
    target_dts = sorted(pd.to_datetime(out["date_dt"]).dt.normalize().unique())

    for col_name, pq_name, ckpt_name in (
        ("pred_master_h40_5s", "pred_master_h40_5s.parquet", "master_h40_5s.pt"),
        ("pred_master_h10_5s", "pred_master_h10_5s.parquet", "master_h10_5s.pt"),
    ):
        if col_name in out.columns and out[col_name].notna().any():
            continue
        # 1) Check if column already exists inside pred_master_gate.parquet
        if mg_df is not None and col_name in mg_df.columns and mg_df[col_name].notna().any():
            out = out.merge(
                mg_df[["date_dt", "symbol", col_name]].drop_duplicates(["date_dt", "symbol"], keep="last"),
                on=["date_dt", "symbol"],
                how="left",
            )
            if out[col_name].notna().any():
                continue
            out = out.drop(columns=[col_name], errors="ignore")

        # 2) Check dedicated parquet in apex_cache
        pq_p = apex_cache / pq_name
        if pq_p.is_file():
            sub_p = pd.read_parquet(pq_p)
            if col_name in sub_p.columns:
                sub_p["date_dt"] = pd.to_datetime(sub_p["date"]).dt.normalize()
                out = out.merge(
                    sub_p[["date_dt", "symbol", col_name]].drop_duplicates(["date_dt", "symbol"], keep="last"),
                    on=["date_dt", "symbol"],
                    how="left",
                )
                if out[col_name].notna().any():
                    continue
                out = out.drop(columns=[col_name], errors="ignore")

        # 3) Check authentic 5-seed checkpoint in models_dir or apex_models_dir
        ckpt_p = next(
            (p for p in (models_dir / ckpt_name, apex_models_dir / ckpt_name) if p.is_file()),
            None,
        )
        ms_p = apex_cache / "market_state.parquet"
        if ckpt_p is not None and ms_p.is_file():
            mkt_raw = pd.read_parquet(ms_p)
            inf_df = _infer_5seed_master_gate(panel_full, target_dts, mkt_raw, ckpt_p, col_name)
            out = out.merge(inf_df, on=["date_dt", "symbol"], how="left")
            if out[col_name].notna().any():
                continue
            out = out.drop(columns=[col_name], errors="ignore")

        raise RuntimeError(
            f"post_close 缺少真实的 5-seed 预测列 {col_name}（未在 {pq_name} / pred_master_gate.parquet 找到，"
            f"也缺少 5-seed 权重 {ckpt_name}）。拒绝用单种子 pred_master_gate 冒充 5-seed H40/H10（fail-closed）！"
        )

    return out


def require_columns(df: pd.DataFrame, cols: Sequence[str], *, context: str) -> None:
    """Fail closed with ValueError if any required feature/market column is missing from `df`."""
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{context} 缺少必填特征/大盘列（fail-closed，拒绝填 0.0 静默降级）：{missing}")


def enforce_daily_train_end_guard(
    new_dp: pd.DataFrame,
    meta: dict[str, Any],
    *,
    allow_insample: bool = False,
) -> None:
    """Block Centurion daily H=5 post-close inference on dates `<= train_end_daily` unless `allow_insample=True`."""
    if allow_insample or new_dp.empty:
        return
    train_end_daily_raw = str(meta.get("train_end_daily") or meta.get("live_train_end_daily") or "").strip()
    if not train_end_daily_raw:
        return
    te_ymd = _norm_ymd_strict(train_end_daily_raw)
    assert te_ymd is not None
    te_daily_ts = pd.Timestamp(te_ymd)
    new_dts = pd.to_datetime(new_dp["date_dt"]).dt.normalize()
    bad_daily = sorted({d.strftime("%Y-%m-%d") for d in new_dts[new_dts <= te_daily_ts]})
    if bad_daily:
        raise ValueError(
            f"Anti-backfill hard guard blocked Centurion H=5 inference for in-sample dates "
            f"{bad_daily[:5]} (<= train_end_daily={te_daily_ts.strftime('%Y-%m-%d')})"
        )


def _norm_ymd_strict(raw: str | None) -> str | None:
    if not raw:
        return None
    s = str(raw).strip().replace("-", "")
    if len(s) != 8 or not s.isdigit():
        raise ValueError(f"非法日期格式：{raw}（应为 YYYY-MM-DD 或 YYYYMMDD）")
    return s


def load_normalized_market_state(apex_cache: Path | None) -> pd.DataFrame | None:
    """Load `apex_cache/market_state.parquet` with normalized 8-digit `_d8` trading-date column."""
    if apex_cache is None:
        return None
    ms_p = Path(apex_cache).expanduser() / "market_state.parquet"
    if not ms_p.is_file():
        return None
    ms = pd.read_parquet(ms_p)
    if ms.empty:
        return None
    if "date" in ms.columns:
        d8 = pd.to_datetime(ms["date"]).dt.strftime("%Y%m%d")
    elif "d" in ms.columns:
        d8 = ms["d"].astype(str).str.replace("-", "", regex=False).str.slice(0, 8)
    else:
        d8 = pd.to_datetime(ms.index).strftime("%Y%m%d")
    out = ms.copy()
    out["_d8"] = d8.to_numpy()
    return out.drop_duplicates(subset=["_d8"], keep="last").sort_values("_d8").reset_index(drop=True)


def resolve_causal_prev_feature_ymd(day_df: pd.DataFrame, target_ymd: str) -> str:
    """Resolve strictly causal `< target_ymd` (`T-1`) feature date for `day_df`.

    Prefers explicit `prev_feature_date` stamped into `live_0935_bars_{dv}.json` at 09:35 ET
    (rejecting any `>= target_ymd` lookahead or intra-day mismatch); falls back to NYSE calendar
    `prev_us_trading_day(target_ymd)` only when legacy JSON omits `prev_feature_date`.
    """
    from us_data_hub.calendar import prev_us_trading_day

    t_ymd = _norm_ymd_strict(target_ymd)
    assert t_ymd is not None
    if "prev_feature_date" in day_df.columns:
        raw_vals = [
            str(v).strip()
            for v in day_df["prev_feature_date"].dropna().tolist()
            if str(v).strip() and str(v).strip().lower() not in {"nan", "none"}
        ]
        if raw_vals:
            norm_vals = sorted({_norm_ymd_strict(v) or "" for v in raw_vals})
            bad_ge = [d for d in norm_vals if d >= t_ymd]
            if bad_ge:
                raise ValueError(
                    f"日期 {t_ymd} live_0935_bars 中 prev_feature_date={bad_ge} >= 当日（违反 T-1 严格因果，fail-closed）"
                )
            if len(norm_vals) > 1:
                raise ValueError(
                    f"日期 {t_ymd} live_0935_bars 存在多个不一致的 prev_feature_date={norm_vals}（fail-closed）"
                )
            return norm_vals[0]
    return prev_us_trading_day(t_ymd).strftime("%Y%m%d")


def _get_cached_market_state(
    apex_cache: Path | None,
    mkt_state_cache: dict[str, pd.DataFrame | None] | None,
) -> pd.DataFrame | None:
    if mkt_state_cache is None:
        return load_normalized_market_state(apex_cache)
    if "ms" not in mkt_state_cache:
        mkt_state_cache["ms"] = load_normalized_market_state(apex_cache)
    return mkt_state_cache["ms"]


def _extract_finite_ms_row_values(
    ms: pd.DataFrame,
    *,
    prev_ymd: str,
    target_ymd: str,
    cols_to_backfill: Sequence[str],
    ctx: str,
) -> dict[str, np.float32]:
    ms_hit = ms[ms["_d8"] == prev_ymd]
    if ms_hit.empty:
        raise ValueError(
            f"{ctx} 需因果回填大盘状态列 {list(cols_to_backfill)}，但 market_state.parquet 缺少 T-1 交易日 {prev_ymd} (< {target_ymd}) 记录（fail-closed）"
        )
    ms_row = ms_hit.iloc[-1]
    fill_vals: dict[str, np.float32] = {}
    bad_nan_cols: list[str] = []
    for col in cols_to_backfill:
        raw_v = ms_row[col]
        fv = float(raw_v) if pd.notna(raw_v) else float("nan")
        if not np.isfinite(fv):
            bad_nan_cols.append(col)
        else:
            fill_vals[col] = np.float32(fv)
    if bad_nan_cols:
        raise ValueError(
            f"{ctx} 上游 market_state.parquet 在 T-1 交易日 {prev_ymd} 列值为 NaN/Inf（fail-closed，拒绝填 0.0 静默降级）：{bad_nan_cols}"
        )
    return fill_vals


def backfill_lagged_market_state_cols(
    df: pd.DataFrame,
    target_ymd: str,
    required_cols: Sequence[str],
    *,
    mkt_cols: Sequence[str] = (),
    apex_cache: Path | None = None,
    mkt_state_cache: dict[str, pd.DataFrame | None] | None = None,
    context: str = "",
) -> pd.DataFrame:
    """Causally backfill missing or all-NaN market-state columns from `apex_cache/market_state.parquet` at `T-1`.

    Fail-Closed invariants:
    - Never touches columns already present with finite values in `df`, nor falsely rejects existing sparse
      stock-level columns (e.g. `earn_pead_score`, `fb_sent_20d`) that happen to be all-NaN on a low-event day.
    - Strictly matches `prev_ymd` (`prev_feature_date` / NYSE `T-1` `< target_ymd`), never peeking `>= target_ymd`
      and never silently degrading to stale `T-2`/`T-k` rows when `prev_ymd` is missing from `market_state.parquet`.
    - Raises `ValueError` if any column is physically missing and not in `market_state.parquet`, if any market-state
      column is 100% NaN and cannot be backfilled, or if `market_state.parquet` lacks `prev_ymd` / has NaN.
    """
    ctx = context or f"post_close ({target_ymd})"
    dedup_cols = list(dict.fromkeys(required_cols))
    missing_cols = [c for c in dedup_cols if c not in df.columns]
    present_all_nan = [
        c for c in dedup_cols if c in df.columns and pd.to_numeric(df[c], errors="coerce").isna().all()
    ]
    if not missing_cols and not present_all_nan:
        return df

    ms = _get_cached_market_state(apex_cache, mkt_state_cache)
    ms_col_set = (set(ms.columns) - {"_d8", "date", "d"}) if (ms is not None and not ms.empty) else set()
    mkt_col_set = set(mkt_cols)

    if ms is None or ms.empty:
        nan_mkt_without_ms = [
            c for c in present_all_nan if c in mkt_col_set or c.startswith(_MARKET_STATE_COL_PREFIXES)
        ]
        bad_without_ms = list(dict.fromkeys(missing_cols + nan_mkt_without_ms))
        if not bad_without_ms:
            return df
        prev_ymd = resolve_causal_prev_feature_ymd(df, target_ymd)
        raise ValueError(
            f"{ctx} 缺少必填特征/大盘列（fail-closed，未找到上游 market_state.parquet 无法执行 T-1={prev_ymd} 因果回填，拒绝填 0.0）：{bad_without_ms}"
        )

    non_ms_missing = [c for c in missing_cols if c not in ms_col_set]
    non_ms_mkt_nan = [
        c for c in present_all_nan if (c in mkt_col_set or c.startswith(_MARKET_STATE_COL_PREFIXES)) and c not in ms_col_set
    ]
    unrecoverable = list(dict.fromkeys(non_ms_missing + non_ms_mkt_nan))
    if unrecoverable:
        raise ValueError(f"{ctx} 缺少必填特征/大盘列（fail-closed，拒绝填 0.0 静默降级）：{unrecoverable}")

    cols_to_backfill = list(dict.fromkeys(missing_cols + [c for c in present_all_nan if c in ms_col_set]))
    if not cols_to_backfill:
        return df

    prev_ymd = resolve_causal_prev_feature_ymd(df, target_ymd)
    fill_vals = _extract_finite_ms_row_values(
        ms, prev_ymd=prev_ymd, target_ymd=target_ymd, cols_to_backfill=cols_to_backfill, ctx=ctx
    )
    out = df.copy()
    for col, val in fill_vals.items():
        out[col] = val
    return out


def resolve_intraday_archive_state_path(cache_dir: Path) -> Path:
    """Resolve canonical hidden `.intraday_archive_state.json` path (following hub view symlinks when present)."""
    c_dir = Path(cache_dir).expanduser()
    for pq_name in ("vanguard_intraday_signals.parquet", "centurion_intraday_signals.parquet"):
        cand = c_dir / pq_name
        if cand.is_symlink() or cand.exists():
            real_p = cand.resolve() if cand.is_symlink() else cand
            return real_p.parent / INTRADAY_ARCHIVE_STATE_FILENAME
    return c_dir / INTRADAY_ARCHIVE_STATE_FILENAME


def load_intraday_archive_state(state_path: Path) -> dict[str, Any]:
    """Load persisted sparse-archive ledger (0-hit watermarks & pending failed dates)."""
    empty: dict[str, Any] = {"centurion_counts": {}, "vanguard_counts": {}, "failed_dates": {}}
    if not state_path.is_file():
        return empty
    try:
        raw = json.loads(state_path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"[WARN] 读取日内归档状态账本 {state_path} 失败，回退按信号表重扫：{exc}", file=sys.stderr, flush=True)
        return empty
    if not isinstance(raw, dict):
        return empty

    def _clean_counts(obj: Any) -> dict[str, int]:
        if not isinstance(obj, dict):
            return {}
        out_c: dict[str, int] = {}
        for k, v in obj.items():
            ks = str(k).strip()
            if len(ks) == 8 and ks.isdigit() and isinstance(v, (int, float)) and not isinstance(v, bool):
                out_c[ks] = int(v)
        return out_c

    raw_failed = raw.get("failed_dates")
    failed_map: dict[str, str] = {}
    if isinstance(raw_failed, dict):
        for k, v in raw_failed.items():
            ks = str(k).strip()
            if len(ks) == 8 and ks.isdigit():
                failed_map[ks] = str(v)
    return {
        "centurion_counts": _clean_counts(raw.get("centurion_counts")),
        "vanguard_counts": _clean_counts(raw.get("vanguard_counts")),
        "failed_dates": failed_map,
    }


def save_intraday_archive_state(
    state_path: Path,
    *,
    centurion_counts: dict[str, int],
    vanguard_counts: dict[str, int],
    failed_dates: dict[str, str],
) -> None:
    """Atomically persist `.intraday_archive_state.json` via PID+TID `.tmp` + `os.replace`."""
    target = state_path.resolve() if state_path.is_symlink() else state_path
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "centurion_counts": dict(sorted(centurion_counts.items())),
        "vanguard_counts": dict(sorted(vanguard_counts.items())),
        "failed_dates": dict(sorted(failed_dates.items())),
        "updated_at": datetime.now(ET).isoformat(timespec="seconds"),
    }
    tmp = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def select_intraday_archive_dates(
    target_ymd: str,
    *,
    cache_dir: Path,
    has_centurion: bool,
    existing_cent_dates: set[str],
    has_vanguard: bool,
    existing_vg_dates: set[str],
    state: dict[str, Any],
) -> tuple[list[str], set[str], set[str]]:
    """Compute chronological candidate dates requiring Centurion or Vanguard post-close archive.

    A date `d` is considered settled for a signal table iff:
    1) `d` physically exists in that signal parquet (`existing_*_dates`), OR
    2) `d` was previously evaluated cleanly with 0 qualifying signal rows (`*_counts.get(d) == 0`).
    If `d` previously had `> 0` rows in `*_counts` but was later removed from the parquet, it is NOT settled
    and automatically replays. Previously failed dates (`failed_dates`) remain eligible for retry until healed.
    """
    cent_counts: dict[str, int] = state.get("centurion_counts") or {}
    vg_counts: dict[str, int] = state.get("vanguard_counts") or {}
    prev_failed: dict[str, str] = state.get("failed_dates") or {}

    settled_cent = set(existing_cent_dates) | {d for d, cnt in cent_counts.items() if cnt == 0}
    settled_vg = set(existing_vg_dates) | {d for d, cnt in vg_counts.items() if cnt == 0}

    active_maxes: list[str] = []
    if has_centurion:
        active_maxes.append(max(settled_cent) if settled_cent else "")
    if has_vanguard:
        active_maxes.append(max(settled_vg) if settled_vg else "")
    non_empty = [d for d in active_maxes if d]
    floor_d = min(non_empty) if (active_maxes and len(non_empty) == len(active_maxes)) else ""

    def _needs_archive(d_str: str) -> bool:
        return (has_centurion and d_str not in settled_cent) or (has_vanguard and d_str not in settled_vg)

    cand_dates: set[str] = set()
    if _needs_archive(target_ymd):
        cand_dates.add(target_ymd)
    for bp in sorted(cache_dir.glob("live_0935_bars_*.json")):
        stem_d = bp.stem.removeprefix("live_0935_bars_")
        if len(stem_d) == 8 and stem_d.isdigit() and stem_d <= target_ymd and _needs_archive(stem_d):
            if (not floor_d) or (stem_d > floor_d) or (stem_d in prev_failed):
                cand_dates.add(stem_d)
    return sorted(cand_dates), settled_cent, settled_vg


def archive_centurion_day(
    dv: str,
    ev_done: pd.DataFrame,
    *,
    cent_old: pd.DataFrame,
    cent_sig_p: Path,
    cache_dir: Path,
    models_dir: Path,
    apex_cache: Path | None,
    mkt_state_cache: dict[str, pd.DataFrame | None],
    train_mod: Any,
    predict_fn: Callable[..., tuple[np.ndarray, np.ndarray, np.ndarray]],
    causal_z_fn: Callable[[pd.DataFrame, np.ndarray, str], np.ndarray],
    merge_fn: Callable[..., tuple[pd.DataFrame, int]],
) -> tuple[pd.DataFrame, int, bool, int]:
    """Evaluate & idempotently append a single day `dv` into `centurion_intraday_signals.parquet`."""
    c_meta_p = models_dir / "centurion_live_meta.json"
    pi_p = cache_dir / "preds_intraday_wf.parquet"
    if not (
        c_meta_p.is_file()
        and pi_p.is_file()
        and (models_dir / "lgb_0940.txt").is_file()
        and (models_dir / "cat_0940.cbm").is_file()
        and (models_dir / "gate_0940_5s.pt").is_file()
    ):
        return cent_old, 0, False, 0

    c_meta = json.loads(c_meta_p.read_text(encoding="utf-8"))
    c_train_end = _norm_ymd_strict(str(c_meta.get("train_end_intraday") or ""))
    if c_train_end and dv <= c_train_end:
        raise ValueError(
            f"拒绝用重训后 Centurion 日内权重归档样本内日期 {dv} (<= train_end_intraday={c_train_end})"
        )
    feats_0940 = list(c_meta.get("feats_0940") or [])
    c_mkt_cols = list(c_meta.get("mkt_cols") or [])
    if not (feats_0940 and c_mkt_cols):
        return cent_old, 0, False, 0

    req_c_cols = list(dict.fromkeys(feats_0940 + c_mkt_cols))
    ctx = f"Centurion post_close 09:40 ({dv})"
    c_df = backfill_lagged_market_state_cols(
        ev_done.copy(),
        dv,
        req_c_cols,
        mkt_cols=c_mkt_cols,
        apex_cache=apex_cache,
        mkt_state_cache=mkt_state_cache,
        context=ctx,
    )
    require_columns(c_df, req_c_cols, context=ctx)
    for col in req_c_cols:
        c_df[col] = pd.to_numeric(c_df[col], errors="coerce").fillna(0.0).astype(np.float32)

    c_mkt_mat = np.clip(c_df[c_mkt_cols].to_numpy(dtype=np.float32), -5.0, 5.0)
    p_cat, p_lgb, p_gate = predict_fn(
        c_df,
        feats_0940,
        c_mkt_mat,
        models_dir / "lgb_0940.txt",
        models_dir / "cat_0940.cbm",
        models_dir / "gate_0940_5s.pt",
        train_mod,
    )
    pi_hist = pd.read_parquet(
        pi_p,
        columns=["d", "gap_z", "rvol5", "pre_cnt", "pred_cat_sh940", "pred_lgb_sh940", "pred_gate_sh940"],
    )
    pi_hist = pi_hist[pi_hist["d"].astype(str) < dv]
    pi_hist = pi_hist[(pi_hist["gap_z"].abs() >= 1.1) | (pi_hist["rvol5"] >= 1.6) | (pi_hist["pre_cnt"] > 0)]
    c_df["ml_z"] = (
        0.45 * causal_z_fn(pi_hist, p_cat, "pred_cat_sh940")
        + 0.30 * causal_z_fn(pi_hist, p_lgb, "pred_lgb_sh940")
        + 0.25 * causal_z_fn(pi_hist, p_gate, "pred_gate_sh940")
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
    cent_updated, n_c = merge_fn(
        cent_old, c_new, cent_sig_p, key_cols=["d", "sym"], sort_cols=["d", "sym"]
    )
    return cent_updated, n_c, True, int(len(c_new))


def _build_vanguard_day_candidates(
    v_df: pd.DataFrame,
    *,
    v_meta: dict[str, Any],
    vmod: Any,
    has_long_models: bool,
    long_mode: str,
) -> pd.DataFrame | None:
    """Filter & rank SHORT + optional LONG Vanguard candidates for a single day."""
    sh_vwap_arm = float(v_meta.get("short_vwap_arm_pct", 0.0))
    sh_vwap_t = str(v_meta.get("short_vwap_min_time", "09:40"))
    lg_vwap_arm = float(v_meta.get("long_vwap_arm_pct", 0.0))
    lg_vwap_t = str(v_meta.get("long_vwap_min_time", "09:40"))
    sh_trail_arm = float(v_meta.get("short_trail_arm_pct", 0.0))
    sh_trail_gb = float(v_meta.get("short_trail_giveback", 0.0))
    lg_trail_arm = float(v_meta.get("long_trail_arm_pct", 0.0))
    lg_trail_gb = float(v_meta.get("long_trail_giveback", 0.0))

    masks = vmod.compute_vanguard_trigger_masks(v_df)
    ml_thr_sh = float(v_meta.get("ml_thr_short", -0.20))
    ml_thr_lg = float(v_meta.get("ml_thr_long", 0.15))
    v_df["stop_pct"] = np.maximum(0.025, 2.0 * v_df["vol20"].fillna(0.02).to_numpy(dtype=np.float64)).astype(np.float32)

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

    if not parts_v:
        return None
    return (
        pd.concat(parts_v, ignore_index=True)
        .sort_values(["d", "prio", "sym"], ascending=[True, False, True])
        .drop_duplicates(subset=["d", "sym"], keep="first")
        .reset_index(drop=True)
    )


def archive_vanguard_day(
    dv: str,
    ev_done: pd.DataFrame,
    *,
    vg_old: pd.DataFrame,
    vg_sig_p: Path,
    v_meta: dict[str, Any],
    v_meta_exists: bool,
    cache_dir: Path,
    models_dir: Path,
    apex_cache: Path | None,
    mkt_state_cache: dict[str, pd.DataFrame | None],
    vmod: Any,
    train_mod: Any,
    predict_fn: Callable[..., tuple[np.ndarray, np.ndarray, np.ndarray]],
    merge_fn: Callable[..., tuple[pd.DataFrame, int]],
) -> tuple[pd.DataFrame, int, bool, int]:
    """Evaluate & idempotently append a single day `dv` into `vanguard_intraday_signals.parquet`."""
    vp_p = cache_dir / "vanguard_preds_wf.parquet"
    if not (
        v_meta_exists
        and vp_p.is_file()
        and (models_dir / "vanguard_short_lgb.txt").is_file()
        and (models_dir / "vanguard_short_cat.cbm").is_file()
        and (models_dir / "vanguard_short_gate_5s.pt").is_file()
    ):
        return vg_old, 0, False, 0

    import pyarrow.parquet as pq

    v_train_end = _norm_ymd_strict(str(v_meta.get("live_train_end") or ""))
    if v_train_end and dv <= v_train_end:
        raise ValueError(
            f"拒绝用重训后 Vanguard 权重归档样本内日期 {dv} (<= live_train_end={v_train_end})"
        )
    feats_sh = list(v_meta.get("feats_short") or [])
    feats_lg = list(v_meta.get("feats_long") or [])
    v_mkt_cols = list(v_meta.get("mkt_cols") or [])
    if not (feats_sh and v_mkt_cols):
        return vg_old, 0, False, 0

    long_mode = str(v_meta.get("long_mode") or "s_long_catrev")
    has_long_models = (
        bool(feats_lg)
        and (models_dir / "vanguard_long_lgb.txt").is_file()
        and (models_dir / "vanguard_long_cat.cbm").is_file()
        and (models_dir / "vanguard_long_gate_5s.pt").is_file()
    )
    req_v_cols = list(dict.fromkeys(feats_sh + (feats_lg if has_long_models else []) + v_mkt_cols))
    ctx = f"Vanguard post_close ({dv})"
    v_df = backfill_lagged_market_state_cols(
        ev_done.copy(),
        dv,
        req_v_cols,
        mkt_cols=v_mkt_cols,
        apex_cache=apex_cache,
        mkt_state_cache=mkt_state_cache,
        context=ctx,
    )
    require_columns(v_df, req_v_cols, context=ctx)
    for col in req_v_cols:
        v_df[col] = pd.to_numeric(v_df[col], errors="coerce").fillna(0.0).astype(np.float32)

    v_mkt_mat = np.clip(v_df[v_mkt_cols].to_numpy(dtype=np.float32), -5.0, 5.0)
    p_cat_s, p_lgb_s, p_gate_s = predict_fn(
        v_df,
        feats_sh,
        v_mkt_mat,
        models_dir / "vanguard_short_lgb.txt",
        models_dir / "vanguard_short_cat.cbm",
        models_dir / "vanguard_short_gate_5s.pt",
        train_mod,
    )
    avail_vh_cols = set(pq.read_schema(vp_p).names)
    want_vh_cols = [
        c
        for c in (
            "d", "is_event_0940", "pre_cnt", "pre_qm", "dv20", "gap_z",
            "pred_cat_short", "pred_lgb_short", "pred_gate_short",
            "pred_cat_long", "pred_lgb_long", "pred_gate_long",
        )
        if c in avail_vh_cols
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
        p_cat_l, p_lgb_l, p_gate_l = predict_fn(
            v_df,
            feats_lg,
            v_mkt_mat,
            models_dir / "vanguard_long_lgb.txt",
            models_dir / "vanguard_long_cat.cbm",
            models_dir / "vanguard_long_gate_5s.pt",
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

    v_new = _build_vanguard_day_candidates(
        v_df, v_meta=v_meta, vmod=vmod, has_long_models=has_long_models, long_mode=long_mode
    )
    if v_new is None or v_new.empty:
        return vg_old, 0, True, 0
    vg_updated, n_v = merge_fn(
        vg_old, v_new, vg_sig_p, key_cols=["d", "sym"], sort_cols=["d", "sym"]
    )
    return vg_updated, n_v, True, int(len(v_new))
