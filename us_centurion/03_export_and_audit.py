"""US Centurion Step 3: Export compact zero-lookahead production signals & run 6-Gate audit.

Outputs to `~/.qlib/us_centurion_cache/`:
- `centurion_intraday_signals.parquet` (< 5 MB): causal expanding-Z intraday event candidates
- `centurion_ultra_daily.parquet` (~15 MB): daily multi-horizon Apex-Ultra Top-40 candidates + execution prices
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path


DEFAULT_LEGACY_CACHE_DIR = Path("~/.qlib/us_centurion_cache").expanduser()
DEFAULT_US_HUB_V1_DIR = Path("~/.qlib/us_hub_v1").expanduser()
_REQUIRED_VIEW_FILES: tuple[str, ...] = (
    "centurion_intraday_signals.parquet",
    "centurion_ultra_daily.parquet",
)


def resolve_centurion_cache_dir(cache_dir: Path | str | None = None) -> Path:
    """统一解析 Centurion 读写缓存目录（与 cb-quant `resolve_us_centurion_cache_dir` 契约完全对齐）。"""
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


def resolve_apex_cache_dir(apex_cache: Path | str | None = None) -> Path:
    """解析上游 US Apex 缓存目录（支持 `CBQ_US_APEX_CACHE_DIR` 覆盖）。"""
    if apex_cache is not None:
        return Path(apex_cache).expanduser()
    env_a = os.environ.get("CBQ_US_APEX_CACHE_DIR", "").strip()
    if env_a:
        return Path(env_a).expanduser()
    return Path("~/.qlib/us_apex_cache").expanduser()


def _resolve_atomic_target(path: Path) -> Path:
    """若目标为符号链接（如 us_hub_v1/views/us_centurion_cache/<file>），解析至真实目标文件，避免 replace 覆盖软链本身。"""
    return path.resolve() if path.is_symlink() else path


def _atomic_to_parquet(df: pd.DataFrame, path: Path) -> None:
    target = _resolve_atomic_target(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
    try:
        df.to_parquet(tmp, index=False, compression="zstd")
        tmp.replace(target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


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

import numpy as np
import pandas as pd

CACHE_DIR = resolve_centurion_cache_dir()
APEX_CACHE = resolve_apex_cache_dir()


def _cs_z(df: pd.DataFrame, col: str) -> pd.Series:
    m = df.groupby("date")[col].transform("mean")
    s = df.groupby("date")[col].transform("std").replace(0.0, np.nan)
    return ((df[col] - m) / (s + 1e-9)).fillna(0.0).astype(np.float32)


def main(
    cache_dir: Path | str | None = None,
    apex_cache: Path | str | None = None,
) -> None:
    c_dir = Path(cache_dir).expanduser() if cache_dir is not None else CACHE_DIR
    a_dir = Path(apex_cache).expanduser() if apex_cache is not None else APEX_CACHE
    c_dir.mkdir(parents=True, exist_ok=True)
    print("Exporting compact intraday event signals...")
    ev_cols = ["d", "sym", "mom_5d", "open_1d", "prev_c"]
    ev_full = pd.read_parquet(c_dir / "intraday_event_panel.parquet", columns=ev_cols)
    pi = pd.read_parquet(c_dir / "preds_intraday_wf.parquet")
    # Merge mom_5d (strictly lagged D-1 from intraday_event_panel)
    pi = pi.merge(ev_full[["d", "sym", "mom_5d"]].drop_duplicates(["d", "sym"]), on=["d", "sym"], how="left")
    # Strictly filter to <=09:40 causal event universe (exclude morn_cnt>0-only rows from daily mean/std!)
    causal_0940 = (pi["gap_z"].abs() >= 1.1) | (pi["rvol5"] >= 1.6) | (pi["pre_cnt"] > 0)
    pi = pi[causal_0940].sort_values(["d", "sym"]).reset_index(drop=True)

    # Strictly causal expanding-Z across prior days (< d) ONLY!
    for col in ["pred_cat_sh940", "pred_lgb_sh940", "pred_gate_sh940"]:
        d_mu = pi.groupby("d")[col].mean()
        d_sd = pi.groupby("d")[col].std()
        exp_mu = d_mu.expanding(20).mean().shift(1)
        exp_sd = d_sd.expanding(20).mean().shift(1)
        pi[f"z_{col}"] = ((pi[col] - pi["d"].map(exp_mu)) / (pi["d"].map(exp_sd) + 1e-6)).fillna(0.0).astype(np.float32)

    pi["ml_z"] = (0.45 * pi["z_pred_cat_sh940"] + 0.30 * pi["z_pred_lgb_sh940"] + 0.25 * pi["z_pred_gate_sh940"]).astype(np.float32)
    # Exclude gap <= -10% from S1 (SEC Rule 201 SSR uptick restriction)
    pi["c_s1"] = (pi["pre_cnt"] > 0) & (pi["pre_qm"] < -0.30) & (pi["gap_z"] < -1.8) & (pi["gap"] > -0.10) & (pi["b1_ret"] < 0)
    pi["c_s2"] = (pi["gap_z"] > 2.2) & (pi["pre_qmax"] < 0.35) & (pi["mom_5d"].fillna(0.0) > 0.02) & (pi["b1_ret"] < -0.002)
    pi["c_s3"] = (pi["gap_z"] > 3.0) & (pi["b1_ret"] < -0.003)

    if "open_0940" not in pi.columns:
        pi["open_0940"] = (pi["open_1d"] * (1.0 + pi["b1_ret"].fillna(0.0))).astype(np.float32)

    keep_mask = pi["c_s1"] | pi["c_s2"] | pi["c_s3"] | (pi["ml_z"].abs() >= 0.5)
    out_intra = pi.loc[
        keep_mask,
        [
            "d", "sym", "open_1d", "open_0940", "prev_c", "gap", "gap_z", "vol20", "dv20", "beta60",
            "rvol5", "cloc5", "b1_ret", "pre_cnt", "pre_qm", "pre_qmin", "pre_qmax", "mom_5d",
            "ml_z", "c_s1", "c_s2", "c_s3", "raw_0940", "sh_0940_15", "sh_0940_20",
        ],
    ].copy()
    out_intra["prio"] = (
        out_intra["gap_z"].abs()
        * (1.0 + (-out_intra["pre_qmin"]).clip(0.0, 1.0))
        * (1.0 + 0.4 * out_intra["ml_z"].clip(-1.0, 3.0))
    ).astype(np.float32)
    out_intra_p = c_dir / "centurion_intraday_signals.parquet"
    _atomic_to_parquet(out_intra, out_intra_p)
    print(f"Saved {out_intra_p.name}: shape={out_intra.shape}, size={out_intra_p.stat().st_size / 1024 / 1024:.2f} MB")

    print("Exporting compact Apex-Ultra daily Top-40 table...")
    ps = pd.read_parquet(c_dir / "preds_short_wf.parquet")
    ps["s_ultra"] = (
        0.35 * _cs_z(ps, "zero_ml_rule")
        + 0.25 * _cs_z(ps, "pred_master_h40_5s")
        + 0.15 * _cs_z(ps, "pred_master_h10_5s")
        + 0.15 * (0.5 * _cs_z(ps, "pred_lgb_mono") + 0.5 * _cs_z(ps, "pred_cat_mono"))
        + 0.10 * (0.5 * _cs_z(ps, "pred_lgb_h5") + 0.5 * _cs_z(ps, "pred_cat_h5"))
    ).astype(np.float32)
    ps["d"] = pd.to_datetime(ps["date"]).dt.strftime("%Y%m%d")

    # Attach exact Open[t+1] (entry price on execution day) from wide_open.parquet
    w_open = pd.read_parquet(a_dir / "wide_open.parquet")
    open_next = w_open.shift(-1)
    open_next_stack = open_next.stack().rename("open_next").reset_index()
    open_next_stack.columns = ["date", "symbol", "open_next"]
    open_next_stack["d"] = pd.to_datetime(open_next_stack["date"]).dt.strftime("%Y%m%d")

    ps = ps.sort_values(["d", "s_ultra"], ascending=[True, False])
    ps["rank"] = ps.groupby("d").cumcount() + 1
    ps = ps.sort_values(["symbol", "d"])
    ps["min_rank_13d"] = ps.groupby("symbol")["rank"].transform(lambda s: s.rolling(13, min_periods=1).min())
    top40 = ps[(ps["rank"] <= 40) | (ps["min_rank_13d"] <= 20)][
        ["d", "symbol", "rank", "s_ultra", "fwd_open_1", "vol_20d", "log_dv_20d", "beta_spy_60"]
    ].merge(open_next_stack[["d", "symbol", "open_next"]], on=["d", "symbol"], how="left")
    top40["open_next"] = top40["open_next"].fillna(0.0).astype(np.float32)
    top40 = top40.sort_values(["d", "rank"]).reset_index(drop=True)
    out_ultra_p = c_dir / "centurion_ultra_daily.parquet"
    _atomic_to_parquet(top40, out_ultra_p)
    print(f"Saved {out_ultra_p.name}: shape={top40.shape}, size={out_ultra_p.stat().st_size / 1024 / 1024:.2f} MB")

    # Run offline PIT lag audit and persist pit_audit_report.json for cb-quant gate verification
    panel_p = a_dir / "us_apex_panel.parquet"
    if panel_p.is_file():
        panel_chk = pd.read_parquet(panel_p, columns=["date", "symbol", "mom_5d"])
        panel_chk["d"] = pd.to_datetime(panel_chk["date"]).dt.strftime("%Y%m%d")
        sample = ev_full.dropna(subset=["mom_5d"]).head(500).merge(
            panel_chk.rename(columns={"symbol": "sym"}), on=["d", "sym"], how="inner", suffixes=("_ev", "_sameday")
        )
        same_rate = float((np.abs(sample["mom_5d_ev"] - sample["mom_5d_sameday"]) < 1e-7).mean()) if len(sample) > 50 else 1.0
        report = {
            "passed": bool(len(sample) > 50 and same_rate < 0.05),
            "same_day_match_rate": round(same_rate, 6),
            "sample_rows": int(len(sample)),
            "ssr_filter_applied": True,
            "causal_0940_filter_applied": True,
            "checked_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        _atomic_write_text(c_dir / "pit_audit_report.json", json.dumps(report, indent=2))
        print(f"Saved pit_audit_report.json: {report}")


if __name__ == "__main__":
    main()
