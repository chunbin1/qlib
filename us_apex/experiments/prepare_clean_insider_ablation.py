#!/usr/bin/env python3
"""Lightweight local builder for Clean Insider Orthogonal Panel, PIT Audit & Colab Bundles (<15s).

Strict Isolation Guarantees:
- NEVER modifies `~/.qlib/us_opt_roadmap/stage4_100cagr/alphapilot/stage4_stock_orth_panel.parquet`
- NEVER touches `~/.qlib/us_supercore_cache/`, `~/.qlib/us_supercore_models/`, or `~/.qlib/us_hub_v1/`
- Writes ALL outputs exclusively into `~/.qlib/us_opt_roadmap/stage4_100cagr/clean_insider_exp/`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tarfile
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from us_apex.experiments.stage4_supercore_colab import (
    OPT_IV_MG_SPEC,
    RAW_INS_COLS,
    RAW_INS_PREFIX,
    TRAIN_START_DATE,
)
from us_data_hub.v1.alphapilot_us import (
    FG_INSIDER_COLS,
    _to_date,
    build_insider_features,
    next_td_strictly_after,
)

DEFAULT_EXP_DIR = Path("~/.qlib/us_opt_roadmap/stage4_100cagr/clean_insider_exp").expanduser()
DEFAULT_OLD_ORTH = Path("~/.qlib/us_opt_roadmap/stage4_100cagr/alphapilot/stage4_stock_orth_panel.parquet").expanduser()
DEFAULT_AP_MKT = Path("~/.qlib/us_opt_roadmap/stage4_100cagr/alphapilot/market_treasury_macro_d1.parquet").expanduser()
DEFAULT_INSIDER_RAW_DIR = Path("~/.qlib/us_supercore_cache/alphapilot_raw/insider_us").expanduser()
DEFAULT_APEX_PANEL = Path("~/.qlib/us_hub_v1/gold/us_apex/us_apex_panel.parquet").expanduser()
DEFAULT_WIDE_CLOSE = Path("~/.qlib/us_hub_v1/silver/bars_wide/wide_close.parquet").expanduser()
DEFAULT_WIDE_VOL = Path("~/.qlib/us_hub_v1/silver/bars_wide/wide_vol.parquet").expanduser()
DEFAULT_STAGE3_ORTH = Path("~/.qlib/us_opt_roadmap/stage3/processed/stage3_orthogonal_panel.parquet").expanduser()
DEFAULT_MARKET_STATE = Path("~/.qlib/us_hub_v1/silver/regime/market_state.parquet").expanduser()
DEFAULT_MARKET_OPT_IV = Path("~/.qlib/us_apex_cache/market_opt_iv_d1.parquet").expanduser()
DEFAULT_V25_ENRICHED = Path("~/.qlib/us_opt_roadmap/stage4_100cagr/intraday/v25_enriched_0935.parquet").expanduser()


def _atomic_to_parquet(df: pd.DataFrame, path: Path, *, compression: str = "zstd") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        df.to_parquet(tmp, index=False, compression=compression)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _atomic_write_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def build_clean_panel_and_audit(
    *,
    exp_dir: Path = DEFAULT_EXP_DIR,
    old_orth_path: Path = DEFAULT_OLD_ORTH,
    insider_raw_dir: Path = DEFAULT_INSIDER_RAW_DIR,
    wide_close_path: Path = DEFAULT_WIDE_CLOSE,
    wide_vol_path: Path = DEFAULT_WIDE_VOL,
    pack_colab_bundles: bool = True,
) -> dict[str, Any]:
    t0 = time.time()
    exp_dir = Path(exp_dir).expanduser()
    exp_dir.mkdir(parents=True, exist_ok=True)

    # 1. Read existing stage4_stock_orth_panel read-only to preserve 100% bit-identical non-insider cols
    old_orth = pd.read_parquet(old_orth_path)
    old_orth["date"] = pd.to_datetime(old_orth["date"]).dt.normalize()
    old_orth["symbol"] = old_orth["symbol"].astype(str)

    calendar_ts = sorted(old_orth["date"].unique())
    calendar_dates = [pd.Timestamp(t).date() for t in calendar_ts]
    cal_index = pd.DatetimeIndex(calendar_ts, name="date")
    symbols = sorted(old_orth["symbol"].unique().tolist())
    sym_set = set(symbols)

    # 2. Load latest Form 4 insider_us/2015..YYYY.parquet (strictly read-only) & canonicalize verified aliases
    from us_data_hub.v1.pit_common import build_symbol_alias_map, canonicalize_symbol_series

    ins_files = sorted(insider_raw_dir.glob("*.parquet"))
    if not ins_files:
        raise FileNotFoundError(f"No insider parquet files in {insider_raw_dir}")
    insider_df = pd.concat([pd.read_parquet(p) for p in ins_files], ignore_index=True)
    if "symbol" in insider_df.columns and not insider_df.empty:
        alias_map = build_symbol_alias_map(symbols)
        mapped_s = canonicalize_symbol_series(insider_df["symbol"].astype(str), alias_map, sym_set)
        insider_df = insider_df.assign(symbol=mapped_s.fillna(insider_df["symbol"].astype(str)))

    # 3. Build D-1 ADV20 & drawdown60 from read-only wide bars
    wc = pd.read_parquet(wide_close_path)
    wv = pd.read_parquet(wide_vol_path)
    wc.index = pd.to_datetime(wc.index).normalize()
    wv.index = pd.to_datetime(wv.index).normalize()
    wc_a = wc.reindex(index=cal_index, columns=symbols)
    wv_a = wv.reindex(index=cal_index, columns=symbols)
    adv20_d1 = (wc_a * wv_a).rolling(20, min_periods=10).mean().shift(1)
    dd60_d1 = (wc_a / wc_a.rolling(60, min_periods=20).max() - 1.0).shift(1)

    # 4. Build clean insider features (clean_mode=True)
    t_ins = time.time()
    fg_clean = build_insider_features(
        insider_df,
        calendar_dates,
        symbols,
        adv20_d1_wide=adv20_d1,
        drawdown60_d1_wide=dd60_d1,
        clean_mode=True,
    )
    ins_elapsed = round(time.time() - t_ins, 2)

    # 5. Assemble clean panel aligned 1:1 to old_orth (date, symbol)
    d_pos = {ts: i for i, ts in enumerate(cal_index)}
    s_pos = {s: j for j, s in enumerate(symbols)}
    ti = old_orth["date"].map(d_pos).to_numpy(dtype=np.int64)
    si = old_orth["symbol"].map(s_pos).to_numpy(dtype=np.int64)

    clean_orth = old_orth.copy()
    for col in FG_INSIDER_COLS:
        arr = fg_clean[col].to_numpy(dtype=np.float32)
        clean_orth[col] = arr[ti, si]

    # Put FG_INSIDER_COLS in clean canonical order right at the front after (date, symbol)
    other_cols = [c for c in clean_orth.columns if c not in ("date", "symbol") and c not in FG_INSIDER_COLS]
    clean_orth = clean_orth[["date", "symbol", *FG_INSIDER_COLS, *other_cols]]

    clean_panel_path = exp_dir / "stage4_stock_orth_panel_clean.parquet"
    _atomic_to_parquet(clean_orth, clean_panel_path)

    # 6. Strict PIT Audit:
    #    a) Truncation invariance at cutoff = 2022-06-30 AND 2024-06-28 across active + edge-case symbols
    audit_syms = [
        s for s in ["AAPL", "NVDA", "MSFT", "SPG", "ROL", "ETN", "CRH", "BRK.B", "ACN", "AMT", "JPM", "XOM"]
        if s in sym_set
    ]
    trunc_checks: dict[str, dict[str, float]] = {}
    global_max_diff = 0.0
    for cut_str, cut_dt in (("2022-06-30", date(2022, 6, 30)), ("2024-06-28", date(2024, 6, 28))):
        cal_trunc = [d for d in calendar_dates if d <= cut_dt]
        tn = len(cal_trunc)
        fg_t = build_insider_features(
            insider_df,
            cal_trunc,
            audit_syms,
            adv20_d1_wide=adv20_d1.iloc[:tn][audit_syms],
            drawdown60_d1_wide=dd60_d1.iloc[:tn][audit_syms],
            cutoff_date=cut_dt,
            clean_mode=True,
        )
        per_col: dict[str, float] = {}
        for k in FG_INSIDER_COLS:
            a = fg_clean[k].iloc[:tn][audit_syms].to_numpy(dtype=np.float64)
            b = fg_t[k].to_numpy(dtype=np.float64)
            d_val = float(np.nanmax(np.abs(a - b)))
            if np.isnan(d_val):
                d_val = 0.0
            per_col[k] = d_val
            global_max_diff = max(global_max_diff, d_val)
        trunc_checks[cut_str] = per_col

    #    b) Same-day leak check: for any isolated officer buy >= $25k with filing_date `fd` on a trading day
    #       and zero buys in prior 60 td, `ins_buy_owners_60d` MUST be 0 on `fd` and > 0 ONLY on `next_td(fd)`!
    cal_pos = {d: i for i, d in enumerate(calendar_dates)}
    ins_off_p = insider_df[
        insider_df["symbol"].isin(sym_set)
        & (insider_df["code"] == "P")
        & (insider_df["officer"].fillna(False).astype(bool))
    ].copy()
    ins_off_p["_fd"] = ins_off_p["filing_date"].map(_to_date)
    ins_off_p["shares"] = pd.to_numeric(ins_off_p["shares"], errors="coerce")
    ins_off_p["price"] = pd.to_numeric(ins_off_p["price"], errors="coerce")
    ins_off_p = ins_off_p.dropna(subset=["_fd", "shares", "price"])
    ins_off_p = ins_off_p[(ins_off_p["shares"] * ins_off_p["price"] >= 25_000.0) & (ins_off_p["price"] < 1e6)]
    ins_off_p["_eff"] = [next_td_strictly_after(d, calendar_dates) for d in ins_off_p["_fd"]]
    eff_by_sym = ins_off_p.groupby("symbol")["_eff"].apply(set).to_dict()
    same_day_checked = 0
    same_day_violations = 0
    buy_mat = fg_clean["ins_buy_owners_60d"]
    for sym_v, fd_v in zip(ins_off_p["symbol"].iloc[:1000], ins_off_p["_fd"].iloc[:1000]):
        pos = cal_pos.get(fd_v)
        if pos is None or pos < 65 or pos + 1 >= len(calendar_dates):
            continue
        # Only check isolated filings where previous day had 0 active buyers AND no prior filing takes effect on `pos`
        if float(buy_mat.iloc[pos - 1][sym_v]) == 0.0 and pos not in eff_by_sym.get(sym_v, set()):
            same_day_checked += 1
            if float(buy_mat.iloc[pos][sym_v]) != 0.0:
                same_day_violations += 1
            if next_td_strictly_after(fd_v, calendar_dates) != pos + 1:
                same_day_violations += 1

    # 7. Before vs After cleaning statistics
    stats_compare: dict[str, dict[str, Any]] = {}
    for col in FG_INSIDER_COLS:
        c_vals = clean_orth[col].to_numpy(dtype=np.float64)
        c_nz = float((c_vals != 0.0).mean())
        c_pos = float((c_vals > 0.0).mean())
        entry: dict[str, Any] = {
            "clean_nonzero_rate": round(c_nz, 6),
            "clean_positive_rate": round(c_pos, 6),
            "clean_mean": round(float(np.nanmean(c_vals)), 6),
            "clean_max": round(float(np.nanmax(c_vals)), 4),
            "clean_nonfinite": int((~np.isfinite(c_vals)).sum()),
        }
        if col in old_orth.columns:
            o_vals = old_orth[col].to_numpy(dtype=np.float64)
            entry["raw_nonzero_rate"] = round(float((o_vals != 0.0).mean()), 6)
            entry["raw_positive_rate"] = round(float((o_vals > 0.0).mean()), 6)
            entry["raw_mean"] = round(float(np.nanmean(o_vals)), 6)
            entry["raw_max"] = round(float(np.nanmax(o_vals)), 4)
        stats_compare[col] = entry

    # Spot-check latest date on iconic tickers (SPG, ROL, ETN, CRH, BRK.B, ACN, AMT)
    latest_d = old_orth["date"].max()
    spot_syms = ["SPG", "ROL", "ETN", "CRH", "BRK.B", "ACN", "AMT"]
    old_last = old_orth[(old_orth["date"] == latest_d) & (old_orth["symbol"].isin(spot_syms))].set_index("symbol")
    cln_last = clean_orth[(clean_orth["date"] == latest_d) & (clean_orth["symbol"].isin(spot_syms))].set_index("symbol")
    spot_checks: dict[str, Any] = {}
    for s in spot_syms:
        if s in cln_last.index:
            spot_checks[s] = {
                "raw_ins_buy_owners_60d": float(old_last.loc[s, "ins_buy_owners_60d"]) if s in old_last.index else None,
                "clean_ins_buy_owners_60d": float(cln_last.loc[s, "ins_buy_owners_60d"]),
                "raw_ins_csuite_buy_60d": round(float(old_last.loc[s, "ins_csuite_buy_60d"]), 4) if s in old_last.index else None,
                "clean_ins_csuite_buy_60d": round(float(cln_last.loc[s, "ins_csuite_buy_60d"]), 4),
                "clean_ins_officer_fresh_buy_decay": round(float(cln_last.loc[s, "ins_officer_fresh_buy_decay"]), 4),
            }

    bundles_info: dict[str, Any] = {}
    if pack_colab_bundles:
        # Bundle 1: Overnight 4-arm Insider Ablation bundle
        base_cols = [
            "date", "symbol", "fwd_open_40", "fwd_open_20", "fwd_open_1",
            "idio_mom_120d", "fip_cont_60d", "fip_cont_120d", "sharpe_mom_120d",
            "m5_late_early_diff_20d_fill", "anal_fb_60d", "fb_sent_20d",
            "fb_sent_accel", "earn_pead_score", "earn_fb_decay", "m5_amihud_20d_fill",
            "ivol_60d",
        ]
        apex = pd.read_parquet(DEFAULT_APEX_PANEL, columns=base_cols)
        apex["date"] = pd.to_datetime(apex["date"]).dt.normalize()
        apex["symbol"] = apex["symbol"].astype(str)
        apex = apex[(apex["date"] >= TRAIN_START_DATE) & (apex["date"] <= latest_d)].copy()

        s3_cols = ["date", "symbol"] + [c for c, _ in OPT_IV_MG_SPEC]
        s3 = pd.read_parquet(DEFAULT_STAGE3_ORTH, columns=s3_cols)
        s3["date"] = pd.to_datetime(s3["date"]).dt.normalize()
        s3["symbol"] = s3["symbol"].astype(str)
        merged = apex.merge(s3.drop_duplicates(["date", "symbol"]), on=["date", "symbol"], how="left")

        cln_keep = ["date", "symbol"] + [c for c in clean_orth.columns if c not in merged.columns]
        merged = merged.merge(clean_orth[cln_keep].drop_duplicates(["date", "symbol"]), on=["date", "symbol"], how="left")

        raw_sub = old_orth[["date", "symbol", *RAW_INS_COLS]].rename(
            columns={c: f"{RAW_INS_PREFIX}{c}" for c in RAW_INS_COLS}
        )
        merged = merged.merge(raw_sub.drop_duplicates(["date", "symbol"]), on=["date", "symbol"], how="left")
        for c in merged.columns:
            if c not in ("date", "symbol") and pd.api.types.is_numeric_dtype(merged[c]):
                merged[c] = merged[c].astype("float32")
        merged["symbol"] = merged["symbol"].astype("category")

        ms = pd.read_parquet(DEFAULT_MARKET_STATE)
        ms.index = pd.to_datetime(ms.index)
        iv_m = pd.read_parquet(DEFAULT_MARKET_OPT_IV)
        iv_m.index = pd.to_datetime(iv_m.index)
        ap_m = pd.read_parquet(DEFAULT_AP_MKT)
        if "date" in ap_m.columns:
            ap_m["date"] = pd.to_datetime(ap_m["date"])
            ap_m = ap_m.set_index("date")
        else:
            ap_m.index = pd.to_datetime(ap_m.index)
        ap_m_new = ap_m[[c for c in ap_m.columns if c not in ms.columns and c not in iv_m.columns]]
        mkt_all = ms.join(iv_m, how="left").join(ap_m_new, how="left").astype("float32")

        tmp_p = exp_dir / "_tmp_stage4_ablation_panel.parquet"
        tmp_m = exp_dir / "_tmp_stage4_market_state.parquet"
        merged.to_parquet(tmp_p, index=False, compression="zstd", compression_level=6)
        mkt_all.to_parquet(tmp_m, compression="zstd", compression_level=6)

        abl_tar = exp_dir / "insider_ablation_bundle.tar.gz"
        tmp_tar = abl_tar.with_suffix(".tar.gz.tmp")
        with tarfile.open(tmp_tar, "w:gz", compresslevel=1) as tf:
            tf.add(tmp_p, arcname="stage4_ablation_panel.parquet")
            tf.add(tmp_m, arcname="stage4_market_state.parquet")
            tf.add(_REPO_ROOT / "us_apex/experiments/stage4_supercore_colab.py", arcname="stage4_supercore_colab.py")
        os.replace(tmp_tar, abl_tar)
        tmp_p.unlink(missing_ok=True)
        tmp_m.unlink(missing_ok=True)
        bundles_info["insider_ablation_bundle"] = {
            "path": str(abl_tar),
            "size_mb": round(abl_tar.stat().st_size / (1024 * 1024), 2),
            "panel_shape": list(merged.shape),
            "mkt_shape": list(mkt_all.shape),
            "run_cmd": "{py} -u {work}/stage4_supercore_colab.py --mode insider_ablation_remote --insider-ablation --work-dir {work} --out-dir {out}",
        }

        # Bundle 2: Intraday v25_short clean bundle
        if DEFAULT_V25_ENRICHED.is_file():
            v25_tar = exp_dir / "v25_short_clean_bundle.tar.gz"
            tmp_v25_tar = v25_tar.with_suffix(".tar.gz.tmp")
            with tarfile.open(tmp_v25_tar, "w:gz", compresslevel=1) as tf:
                tf.add(DEFAULT_V25_ENRICHED, arcname="v25_enriched_0935.parquet")
                tf.add(_REPO_ROOT / "us_centurion/experiments/stage4_vanguard_v25.py", arcname="stage4_vanguard_v25.py")
            os.replace(tmp_v25_tar, v25_tar)
            bundles_info["v25_short_clean_bundle"] = {
                "path": str(v25_tar),
                "size_mb": round(v25_tar.stat().st_size / (1024 * 1024), 2),
                "run_cmd": "{py} -u {work}/stage4_vanguard_v25.py --mode train-short-only --enriched-panel {work}/v25_enriched_0935.parquet --out-dir {out}/cache --models-dir {out}/models --backend-label colab-a100",
            }

    audit_report = {
        "schema_version": "us_supercore.clean_insider_pit_audit.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "clean_panel_path": str(clean_panel_path),
        "raw_panel_path_untouched": str(old_orth_path),
        "insider_raw_dir": str(insider_raw_dir),
        "panel_rows": int(len(clean_orth)),
        "panel_date_range": [str(clean_orth["date"].min().date()), str(latest_d.date())],
        "n_symbols": int(len(symbols)),
        "fg_insider_cols": list(FG_INSIDER_COLS),
        "pit_audit": {
            "passed": bool(global_max_diff == 0.0 and same_day_violations == 0 and same_day_checked > 0),
            "global_truncation_max_diff": global_max_diff,
            "truncation_by_cutoff": trunc_checks,
            "same_day_violations": same_day_violations,
            "same_day_checked": same_day_checked,
        },
        "before_vs_after_stats": stats_compare,
        "spot_checks_latest_date": {"date": str(latest_d.date()), "symbols": spot_checks},
        "colab_bundles": bundles_info,
        "insider_build_sec": ins_elapsed,
        "total_elapsed_sec": round(time.time() - t0, 2),
    }

    audit_path = exp_dir / "clean_insider_pit_audit.json"
    _atomic_write_json(audit_report, audit_path)
    if not audit_report["pit_audit"]["passed"]:
        raise RuntimeError(f"PIT audit FAILED: {audit_report['pit_audit']}")
    return audit_report


def main() -> int:
    parser = argparse.ArgumentParser(description="Build isolated clean insider panel, PIT audit, and Colab bundles.")
    parser.add_argument("--exp-dir", type=Path, default=DEFAULT_EXP_DIR)
    parser.add_argument("--no-bundles", action="store_true")
    args = parser.parse_args()
    rep = build_clean_panel_and_audit(exp_dir=args.exp_dir, pack_colab_bundles=not args.no_bundles)
    print(json.dumps({
        "pit_audit": rep["pit_audit"],
        "before_vs_after_stats": rep["before_vs_after_stats"],
        "spot_checks_latest_date": rep["spot_checks_latest_date"],
        "colab_bundles": rep["colab_bundles"],
        "insider_build_sec": rep["insider_build_sec"],
        "total_elapsed_sec": rep["total_elapsed_sec"],
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
