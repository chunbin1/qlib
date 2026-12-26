"""Generate daily micro-cap candidate pool, ML/LowTurn scores & MA60/120 regime signals."""
from __future__ import annotations

import argparse
from collections.abc import Iterable
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import lightgbm as lgb
import numpy as np
import pandas as pd

from small_cap.engine import CACHE_DIR, load_panels
from small_cap.train_rolling_lgb import build_feature_dict
from small_cap.update_micro_data import (
    DEFAULT_MODELS_DIR,
    DEFAULT_ROLLING_DIR,
    NAMES_FILENAME,
    extend_rolling_oos_preds,
    is_st_name,
    update_micro_data,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "outputs" / "micro_picks"
MAIN_OUT_DIR = Path("~/code/qlib/outputs/micro_picks").expanduser()
MODEL_DIR = DEFAULT_MODELS_DIR
NAMES_CACHE = CACHE_DIR.parent / NAMES_FILENAME


def load_stock_names(
    names_path: Path | None = None,
    *,
    skip_fetch: bool = False,
) -> dict[str, str]:
    """Load stock names from local `cn_stock_names.json`; only falls back to network if `skip_fetch=False`."""
    path = Path(names_path or NAMES_CACHE).expanduser()
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data:
                return {str(k).upper(): str(v).strip() for k, v in data.items() if v}
        except Exception as exc:
            print(f"[WARN] failed to read local stock names cache {path}: {exc}", file=sys.stderr)
    if skip_fetch:
        return {}
    try:
        import akshare as ak

        df = ak.stock_info_a_code_name()
        mapping: dict[str, str] = {}
        for _, row in df.iterrows():
            raw = str(row["code"]).zfill(6)
            nm = str(row["name"]).strip()
            if not nm:
                continue
            if raw.startswith(("6", "9")):
                mapping[f"SH{raw}"] = nm
            elif raw.startswith(("0", "3")):
                mapping[f"SZ{raw}"] = nm
        if mapping:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
            tmp.write_text(json.dumps(mapping, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp, path)
            return mapping
    except Exception as exc:
        print(f"[WARN] failed to fetch stock names from akshare: {exc}", file=sys.stderr)
    return {}


def _safe_round(val: Any, digits: int = 4) -> float | None:
    if val is None or pd.isna(val):
        return None
    f = float(val)
    if not np.isfinite(f):
        return None
    return round(f, digits)


def _is_same_file_path(src: Path, dst: Path) -> bool:
    try:
        if src.resolve() == dst.resolve():
            return True
        return dst.exists() and os.path.samefile(src, dst)
    except (OSError, RuntimeError):
        return False


def mirror_output_files(files: Iterable[Path], target_dir: Path) -> list[Path]:
    """Mirror output files to `target_dir`, safely skipping any file resolving to the same path."""
    dest_dir = Path(target_dir).expanduser()
    if not dest_dir.parent.is_dir():
        return []
    if dest_dir.is_symlink() and not dest_dir.exists():
        return []

    copied: list[Path] = []
    dir_ready = False
    for src in files:
        src_path = Path(src).expanduser()
        dst_path = dest_dir / src_path.name
        if _is_same_file_path(src_path, dst_path):
            continue
        if not dir_ready:
            dest_dir.mkdir(parents=True, exist_ok=True)
            dir_ready = True
        tmp_path = dest_dir / f".{dst_path.name}.tmp.{os.getpid()}"
        try:
            shutil.copy2(src_path, tmp_path)
            os.replace(tmp_path, dst_path)
        except BaseException:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        copied.append(dst_path)
    return copied


def _resolve_v2_cache_dir(explicit: Path | None) -> Path:
    if explicit is not None:
        return Path(explicit).expanduser()
    raw = (
        os.environ.get("CBQ_QLIB_MICRO_V2_CACHE_DIR", "").strip()
        or os.environ.get("CBQ_SMALL_CAP_V2_CACHE_DIR", "").strip()
    )
    return Path(raw).expanduser() if raw else (Path.home() / ".qlib" / "small_cap_v2_cache")


def _resolve_v2_models_dir(explicit: Path | None) -> Path:
    if explicit is not None:
        return Path(explicit).expanduser()
    raw = (
        os.environ.get("CBQ_QLIB_MICRO_V2_MODELS_DIR", "").strip()
        or os.environ.get("CBQ_SMALL_CAP_V2_MODELS_DIR", "").strip()
    )
    return Path(raw).expanduser() if raw else (Path.home() / ".qlib" / "small_cap_v2_models")


def generate_micro_picks(
    out_dir: Path = OUT_DIR,
    *,
    target_date: str | None = None,
    skip_fetch: bool = False,
    mirror_main: bool = False,
    cache_dir: Path | None = None,
    models_dir: Path | None = None,
    rolling_dir: Path | None = None,
    no_tencent_patch: bool = False,
    main_out_dir: Path = MAIN_OUT_DIR,
    use_data_hub: bool = True,
    skip_v2: bool = False,
    require_v2: bool = False,
    v2_cache_dir: Path | None = None,
    v2_models_dir: Path | None = None,
) -> Path:
    out_dir = Path(out_dir).expanduser()
    main_out_dir = Path(main_out_dir).expanduser()
    cdir = Path(cache_dir or CACHE_DIR).expanduser()
    qdir = cdir.parent
    mdir = Path(models_dir or MODEL_DIR).expanduser()
    rdir = Path(rolling_dir or DEFAULT_ROLLING_DIR).expanduser()
    v2_cdir = _resolve_v2_cache_dir(v2_cache_dir)
    v2_mdir = _resolve_v2_models_dir(v2_models_dir)
    names_path = qdir / NAMES_FILENAME

    update_info: dict[str, Any] = {"skipped": bool(skip_fetch)}
    if not skip_fetch:
        print(f"[Micro Picks] Updating Small/Micro-Cap panels in {cdir}...", flush=True)
        hub_done = False
        if use_data_hub:
            try:
                from cn_data_hub.pipelines.micro_panels import update_micro_panels

                update_info = update_micro_panels(
                    target_date=target_date,
                    cache_dir=cdir,
                    v2_cache_dir=v2_cdir,
                    allow_snapshot_patch=not no_tencent_patch,
                )
                hub_done = True
                try:
                    preds_extended_dates = extend_rolling_oos_preds(
                        cdir,
                        models_dir=mdir,
                        rolling_dir=rdir,
                        recompute_dates=set(update_info.get("appended_dates") or []),
                    )
                    update_info["preds_extended_dates"] = preds_extended_dates
                except Exception as pred_exc:
                    print(
                        f"[Micro Picks][警告] 扩展 V1 OOS 预测失败（不影响面板与选股）：{pred_exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                print(
                    f"[Micro Picks] cn_data_hub micro_panels update done: "
                    f"latest={update_info.get('final_end_date') or update_info.get('latest_date')}, "
                    f"preds_ext={len(update_info.get('preds_extended_dates') or [])}",
                    flush=True,
                )
            except Exception as hub_exc:
                print(
                    f"[Micro Picks][警告] cn_data_hub 更新失败（{hub_exc}），回退至 legacy update_micro_data。",
                    file=sys.stderr,
                    flush=True,
                )
        if not hub_done:
            try:
                update_info = update_micro_data(
                    target_date=target_date,
                    cache_dir=cdir,
                    qlib_dir=qdir,
                    models_dir=mdir,
                    rolling_dir=rdir,
                    allow_tencent_patch=not no_tencent_patch,
                )
                print(
                    f"[Micro Picks] Data update done: latest={update_info.get('latest_date')}, "
                    f"official={update_info.get('official_updated_stocks', 0)}, "
                    f"tx_patched={update_info.get('tencent_patched_stocks', 0)}, "
                    f"st_flagged={update_info.get('st_names_flagged', 0)}, "
                    f"preds_ext={len(update_info.get('preds_extended_dates') or [])} "
                    f"({update_info.get('elapsed_sec', 0)}s)",
                    flush=True,
                )
            except Exception as exc:
                has_local_panels = (cdir / "panels" / "raw_close.parquet").is_file() and (
                    cdir / "benchmarks.parquet"
                ).is_file()
                if not has_local_panels:
                    raise
                print(
                    f"[Micro Picks][警告] 行情更新失败（{exc}），回退使用本地小微盘缓存数据。",
                    file=sys.stderr,
                    flush=True,
                )
                update_info = {"fallback_local": True, "error": str(exc)}

    out_dir.mkdir(parents=True, exist_ok=True)
    panels = load_panels(cache_dir=cdir)
    cal = panels.cal
    codes = panels.codes
    if len(cal) == 0:
        raise RuntimeError(f"Empty panel calendar in {cdir}")

    names_map = load_stock_names(names_path, skip_fetch=skip_fetch)

    if target_date:
        req_ts = pd.Timestamp(target_date)
        valid_cal = cal[cal <= req_ts]
        if len(valid_cal) == 0:
            raise ValueError(f"No trading dates <= {target_date} in {cdir}")
        target_dt = valid_cal[-1]
    else:
        target_dt = cal[-1]
    date_str = target_dt.strftime("%Y-%m-%d")

    feats = build_feature_dict(panels)
    feat_names = json.loads((mdir / "feature_names.json").read_text(encoding="utf-8"))
    b5 = lgb.Booster(model_file=str(mdir / "lgb_micro_5d.txt"))
    b10 = lgb.Booster(model_file=str(mdir / "lgb_micro_10d.txt"))

    # Live ST / delisting-risk name guard layered on top of panel `is_st` only on the latest panel date
    eff_is_st = panels.is_st.copy()
    if target_dt == cal[-1]:
        live_st_row = pd.Series([is_st_name(names_map.get(c)) for c in codes], index=codes, dtype=bool)
        eff_is_st.loc[target_dt] = eff_is_st.loc[target_dt] | live_st_row

    base_elig = (
        (panels.amount_yuan > 0)
        & (~eff_is_st)
        & (panels.listed_days >= 60)
        & panels.circ_mv.notna()
        & panels.adj_close.notna()
    )
    amt_med20 = panels.amount_yuan.rolling(20, min_periods=5).median()
    turn20 = panels.turn_pct.rolling(20, min_periods=5).mean()
    vol20 = panels.adj_ret.rolling(20, min_periods=10).std()
    pb_ratio = (panels.raw_close / panels.pit_bps.where(panels.pit_bps > 0.05)).clip(0.0, 100.0)

    elig_safe = (
        (panels.amount_yuan > 0)
        & (~eff_is_st)
        & (panels.listed_days >= 1095)
        & (panels.raw_close >= 2.0)
        & (amt_med20 >= 2e7)
        & (~panels.pit_fin_risk)
        & panels.circ_mv.notna()
        & panels.adj_close.notna()
    )
    mv_rk = panels.circ_mv.where(elig_safe).rank(axis=1, ascending=True, method="first")
    pool400 = elig_safe & (mv_rk <= 400)

    # Causal EW index of Safe Bottom-400 (1095d+) & Slow MA60/MA120 regime
    ew_ret = panels.adj_ret.where(pool400.shift(1)).mean(axis=1).fillna(0.0)
    micro_ew = (1.0 + ew_ret).cumprod()
    ma60 = micro_ew.rolling(60, min_periods=60).mean()
    ma120 = micro_ew.rolling(120, min_periods=120).mean()

    ew_val = float(micro_ew.loc[target_dt])
    ma60_val = float(ma60.loc[target_dt]) if pd.notna(ma60.loc[target_dt]) else np.nan
    ma120_val = float(ma120.loc[target_dt]) if pd.notna(ma120.loc[target_dt]) else np.nan
    if pd.isna(ma60_val) or pd.isna(ma120_val):
        regime = "neutral"
        target_exp = 0.70
    elif ew_val > ma60_val:
        regime = "bull"
        target_exp = 1.00
    elif ew_val > ma120_val:
        regime = "neutral"
        target_exp = 0.70
    else:
        regime = "bear"
        target_exp = 0.35

    csi_px = panels.benchmarks["SH000300"].reindex(cal).ffill()
    csi_ma60 = csi_px.rolling(60, min_periods=30).mean()
    csi_close = float(csi_px.loc[target_dt]) if pd.notna(csi_px.loc[target_dt]) else np.nan
    csi_ma60_val = float(csi_ma60.loc[target_dt]) if pd.notna(csi_ma60.loc[target_dt]) else np.nan
    csi_bull = bool(np.isfinite(csi_close) and np.isfinite(csi_ma60_val) and csi_close > csi_ma60_val)
    csi_rot_exp = round(max(0.0, 1.0 - target_exp), 2) if csi_bull else 0.0

    # Score target date cross-section
    row_base = base_elig.loc[target_dt]
    X_row = {}
    for fn in feat_names:
        s = feats[fn].loc[target_dt].where(row_base).rank(pct=True)
        X_row[fn] = s
    X_mat = pd.DataFrame(X_row).reindex(codes).astype("float32")

    p5 = pd.Series(b5.predict(X_mat), index=codes)
    p10 = pd.Series(b10.predict(X_mat), index=codes)

    pool_codes = mv_rk.loc[target_dt][pool400.loc[target_dt]].sort_values().index.tolist()
    p5_sub = p5.reindex(pool_codes)
    p10_sub = p10.reindex(pool_codes)
    ml_blend_pct = (0.5 * p5_sub.rank(pct=True) + 0.5 * p10_sub.rank(pct=True)).rank(pct=True)
    lowturn_pct = (-turn20.loc[target_dt, pool_codes]).rank(pct=True)

    rc_row = panels.raw_close.loc[target_dt]
    amt_row = panels.amount_yuan.loc[target_dt]
    lu_row = panels.limit_up.loc[target_dt]
    ld_row = panels.limit_down.loc[target_dt]

    rows = []
    for rk_i, code in enumerate(pool_codes, start=1):
        ml_pct = float(ml_blend_pct.loc[code])
        lt_pct = float(lowturn_pct.loc[code])
        board = "主板" if code.startswith(("SH60", "SZ00")) else ("创业板" if code.startswith("SZ30") else "科创板")

        is_susp = pd.isna(rc_row.loc[code]) or pd.isna(amt_row.loc[code]) or float(amt_row.loc[code]) <= 0.0
        if is_susp:
            limit_flag = "停牌"
        elif bool(lu_row.loc[code]):
            limit_flag = "涨停"
        elif bool(ld_row.loc[code]):
            limit_flag = "跌停"
        else:
            limit_flag = ""

        rows.append(
            {
                "code": code,
                "name": names_map.get(code, code),
                "board": board,
                "raw_close": _safe_round(rc_row.loc[code], 2),
                "circ_mv_yi": _safe_round(float(panels.circ_mv.loc[target_dt, code]) / 1e8, 2),
                "amt_med20_wan": _safe_round(float(amt_med20.loc[target_dt, code]) / 1e4, 1),
                "turn_20d": _safe_round(turn20.loc[target_dt, code], 2),
                "vol_20d": _safe_round(float(vol20.loc[target_dt, code]) * 100.0, 2)
                if pd.notna(vol20.loc[target_dt, code])
                else None,
                "pit_pb": _safe_round(pb_ratio.loc[target_dt, code], 2),
                "pit_roe": _safe_round(panels.pit_roe.loc[target_dt, code], 2),
                "mv_rank": rk_i,
                "in_main_chinext": bool(code.startswith(("SH60", "SZ00", "SZ30"))),
                "score_lgb_5d": round(float(p5_sub.loc[code]), 5),
                "score_lgb_10d": round(float(p10_sub.loc[code]), 5),
                "ml_blend_pct": round(ml_pct, 4),
                "lowturn_pct": round(lt_pct, 4),
                "is_ml_mine_25": bool(ml_pct <= 0.25),
                "is_turn_mine_20": bool(lt_pct <= 0.20),
                "limit_flag": limit_flag,
            }
        )

    df_out = pd.DataFrame(rows)
    csv_path = out_dir / f"picks_{date_str}.csv"
    df_out.to_csv(csv_path, index=False, encoding="utf-8-sig")

    model_meta: dict[str, Any] = {}
    meta_file = mdir / "model_meta.json"
    if meta_file.is_file():
        model_meta = json.loads(meta_file.read_text(encoding="utf-8"))

    meta_payload = {
        "date": date_str,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "pool_count": int(len(df_out)),
        "regime": regime,
        "ew_close": _safe_round(ew_val, 4),
        "ma60": _safe_round(ma60_val, 4),
        "ma120": _safe_round(ma120_val, 4),
        "csi300_close": _safe_round(csi_close, 2),
        "csi300_ma60": _safe_round(csi_ma60_val, 2),
        "csi300_bull": csi_bull,
        "target_exposure": target_exp,
        "csi300_rot_exposure": csi_rot_exp,
        "model_meta": model_meta,
        "update_info": update_info,
    }
    meta_path = out_dir / f"picks_{date_str}.meta.json"
    meta_path.write_text(json.dumps(meta_payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")

    ma60_txt = f"{ma60_val:.3f}" if np.isfinite(ma60_val) else "N/A"
    ma120_txt = f"{ma120_val:.3f}" if np.isfinite(ma120_val) else "N/A"
    md_lines = [
        f"# 小微盘每日信号 ({date_str})",
        f"- 趋势状态：`{regime}`（微盘指数={ew_val:.3f} | MA60={ma60_txt} | MA120={ma120_txt}）",
        f"- 建议微盘仓位：**{int(target_exp * 100)}%** | 沪深300轮动仓位：**{int(csi_rot_exp * 100)}%**",
        f"- 安全底400池数量：{len(df_out)} 只",
    ]
    md_path = out_dir / f"picks_{date_str}.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[micro_recommend] Saved {csv_path}, {meta_path}, {md_path}", flush=True)

    if mirror_main:
        copied = mirror_output_files((csv_path, meta_path, md_path), main_out_dir)
        if copied:
            print(f"[micro_recommend] Mirrored {len(copied)} files to {main_out_dir}", flush=True)
        elif out_dir.resolve() == main_out_dir.resolve():
            print(f"[micro_recommend] Skipped mirroring (same directory: {main_out_dir})", flush=True)

    # Emit SmallCap V2 picks right after V1 picks when V2 live models are installed
    if not skip_v2:
        v2_meta_file = v2_mdir / "v2_live_meta.json"
        if v2_meta_file.is_file():
            try:
                from small_cap_v2.export_v2_live import generate_v2_picks

                generate_v2_picks(
                    target_date=date_str,
                    skip_fetch=True,
                    update_data=False,
                    raw_cache_dir=cdir,
                    v2_cache_dir=v2_cdir,
                    models_dir=v2_mdir,
                    out_dir=out_dir,
                    mirror_main=mirror_main,
                    main_out_dir=main_out_dir,
                )
            except Exception as v2_exc:
                print(
                    f"[micro_recommend][警告] SmallCap V2 选股导出失败（{v2_exc}），V1 选股已完整保留。",
                    file=sys.stderr,
                    flush=True,
                )
                if require_v2:
                    raise
        else:
            print(
                f"[micro_recommend][警告] 未找到 SmallCap V2 模型元数据 {v2_meta_file}，跳过 V2 选股导出。",
                file=sys.stderr,
                flush=True,
            )
            if require_v2:
                raise FileNotFoundError(f"SmallCap V2 live model metadata missing: {v2_meta_file}")

    return csv_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate daily micro-cap picks & regime signals")
    parser.add_argument("--skip-fetch", action="store_true", help="Use cached panels without updating (no network calls)")
    parser.add_argument("--date", default=None, help="Target signal date YYYY-MM-DD (clamped to latest panel date)")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR, help="Output directory for picks_{date}.{csv,meta.json,md}")
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR, help="small_cap_cache directory")
    parser.add_argument("--models-dir", type=Path, default=MODEL_DIR, help="Production micro_picker models directory")
    parser.add_argument("--rolling-dir", type=Path, default=DEFAULT_ROLLING_DIR, help="Rolling OOS predictions directory")
    parser.add_argument("--no-tencent-patch", action="store_true", help="Disable same-day Tencent post-close patch")
    parser.add_argument("--mirror-main", action="store_true", help="Mirror outputs to ~/code/qlib/outputs/micro_picks")
    parser.add_argument(
        "--use-data-hub",
        dest="use_data_hub",
        action="store_true",
        help="Use cn_data_hub.pipelines.micro_panels for panel updates (default)",
    )
    parser.add_argument(
        "--no-data-hub",
        dest="use_data_hub",
        action="store_false",
        help="Disable cn_data_hub and use legacy small_cap/update_micro_data.py",
    )
    parser.set_defaults(use_data_hub=True)
    parser.add_argument("--skip-v2", action="store_true", help="Skip SmallCap V2 picks export")
    parser.add_argument("--require-v2", action="store_true", help="Fail loudly if SmallCap V2 export is missing or errors")
    parser.add_argument("--v2-cache-dir", type=Path, default=None, help="small_cap_v2_cache directory")
    parser.add_argument("--v2-models-dir", type=Path, default=None, help="small_cap_v2_models directory")
    args = parser.parse_args()

    generate_micro_picks(
        args.out_dir,
        target_date=args.date,
        skip_fetch=args.skip_fetch,
        mirror_main=args.mirror_main,
        cache_dir=args.cache_dir,
        models_dir=args.models_dir,
        rolling_dir=args.rolling_dir,
        no_tencent_patch=args.no_tencent_patch,
        use_data_hub=args.use_data_hub,
        skip_v2=args.skip_v2,
        require_v2=args.require_v2,
        v2_cache_dir=args.v2_cache_dir,
        v2_models_dir=args.v2_models_dir,
    )


if __name__ == "__main__":
    main()
