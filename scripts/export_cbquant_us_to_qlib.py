"""Export cb-quant US IB + Alpaca daily CSVs and dynamic SPX_history.csv to Qlib bin format (read-only on cb-quant)."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd


def _default_cbquant_data_dir() -> Path:
    cbq_root = os.environ.get("CBQ_ROOT")
    if cbq_root:
        return Path(cbq_root).expanduser().resolve() / "data"
    return Path(__file__).resolve().parents[2] / "cb-quant" / "data"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def pick_best_ib_file(ib_dir: Path, sym: str) -> Path | None:
    for suffix in ["_1d_20y.csv", "_1d_10y.csv", "_1d_5y.csv", "_1d_3y.csv", "_1d_1y.csv"]:
        p = ib_dir / f"{sym}{suffix}"
        if p.exists() and p.stat().st_size > 100:
            return p
    return None


def pick_alpaca_file(alpaca_dir: Path, sym: str) -> Path | None:
    p = alpaca_dir / f"{sym}_1d.csv"
    if p.exists() and p.stat().st_size > 100:
        return p
    return None


def load_clean_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if df.empty or "date" not in df.columns:
        return pd.DataFrame()
    raw_date = df["date"].astype(str).str.strip()
    parsed = pd.to_datetime(raw_date, format="%Y%m%d", errors="coerce")
    if parsed.isna().all():
        parsed = pd.to_datetime(raw_date, errors="coerce")
    df["date"] = parsed.dt.strftime("%Y-%m-%d")
    required = ["open", "high", "low", "close", "volume"]
    if any(c not in df.columns for c in required):
        return pd.DataFrame()
    for c in required:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["date", *required]).copy()
    df = df[df["volume"] > 0].drop_duplicates(subset=["date"]).sort_values("date")
    if df.empty:
        return df

    # Prefer real source vwap -> real amount/volume -> explicit typical-price approximation
    typical_vwap = (df["high"] + df["low"] + df["close"]) / 3.0
    if "vwap" in df.columns:
        src_vwap = pd.to_numeric(df["vwap"], errors="coerce")
        valid_vwap = src_vwap.where(np.isfinite(src_vwap) & (src_vwap > 0))
        if valid_vwap.isna().any():
            warnings.warn(
                f"{path.name}: {int(valid_vwap.isna().sum())} rows missing real vwap; filling with typical price (H+L+C)/3",
                RuntimeWarning,
                stacklevel=2,
            )
        df["vwap"] = valid_vwap.fillna(typical_vwap)
    elif "amount" in df.columns:
        src_amt = pd.to_numeric(df["amount"], errors="coerce")
        calc_vwap = (src_amt / df["volume"]).where(np.isfinite(src_amt) & (src_amt > 0))
        if calc_vwap.isna().any():
            warnings.warn(
                f"{path.name}: {int(calc_vwap.isna().sum())} rows missing positive amount; filling vwap with typical price (H+L+C)/3",
                RuntimeWarning,
                stacklevel=2,
            )
        df["vwap"] = calc_vwap.fillna(typical_vwap)
    else:
        warnings.warn(
            f"{path.name}: no source vwap/amount column; approximating vwap with typical price (H+L+C)/3",
            RuntimeWarning,
            stacklevel=2,
        )
        df["vwap"] = typical_vwap

    if "factor" in df.columns:
        src_fac = pd.to_numeric(df["factor"], errors="coerce")
        df["factor"] = src_fac.where(np.isfinite(src_fac) & (src_fac > 0), 1.0)
    else:
        df["factor"] = 1.0

    out = df[["date", "open", "high", "low", "close", "volume", "vwap", "factor"]].copy()
    out = out.dropna(subset=["vwap", "factor"])
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cbquant-data", type=Path, default=_default_cbquant_data_dir())
    parser.add_argument("--csv-dir", type=Path, default=Path("~/.qlib/stock_data/cbq_us_csv").expanduser())
    parser.add_argument("--qlib-dir", type=Path, default=Path("~/.qlib/qlib_data/us_data_cbq").expanduser())
    parser.add_argument("--start-date", default="2010-01-01")
    args = parser.parse_args()

    ib_dir = args.cbquant_data / "ib"
    alpaca_dir = args.cbquant_data / "alpaca"
    spx_csv = args.cbquant_data / "universes" / "SPX_history.csv"

    spx_df = pd.read_csv(spx_csv)
    spx_df = spx_df[spx_df["date"] >= args.start_date].sort_values("date")

    # Collect all tickers that ever appeared in SPX since start_date + SPY
    all_spx_tickers: set[str] = set()
    date_tickers: list[tuple[str, set[str]]] = []
    for _, row in spx_df.iterrows():
        tset = {t.strip().upper() for t in str(row["tickers"]).split(",") if t.strip()}
        all_spx_tickers |= tset
        date_tickers.append((str(row["date"]), tset))

    args.csv_dir.mkdir(parents=True, exist_ok=True)
    exported: dict[str, tuple[str, str]] = {}

    for sym in sorted(all_spx_tickers | {"SPY"}):
        src = pick_best_ib_file(ib_dir, sym) or pick_alpaca_file(alpaca_dir, sym)
        if src is None:
            continue
        df = load_clean_csv(src)
        if df.empty:
            continue
        df = df[df["date"] >= args.start_date]
        if len(df) < 5:
            continue
        _atomic_write_csv(df, args.csv_dir / f"{sym}.csv")
        exported[sym] = (str(df["date"].iloc[0]), str(df["date"].iloc[-1]))

    repo_root = Path(__file__).resolve().parent.parent
    dump_script = repo_root / "scripts" / "dump_bin.py"
    subprocess.run(
        [
            sys.executable,
            str(dump_script),
            "dump_all",
            "--data_path",
            str(args.csv_dir),
            "--qlib_dir",
            str(args.qlib_dir),
            "--freq",
            "day",
            "--date_field_name",
            "date",
            "--include_fields",
            "open,high,low,close,volume,vwap,factor",
        ],
        check=True,
    )

    # Build dynamic spx.txt intervals (no survivorship bias!)
    intervals: list[tuple[str, str, str]] = []
    active_start: dict[str, str] = {}
    prev_date: str | None = None
    for dt, tset in date_tickers:
        valid_tset = {t for t in tset if t in exported and exported[t][0] <= dt <= exported[t][1]}
        for t in list(active_start.keys()):
            if t not in valid_tset:
                intervals.append((t, active_start.pop(t), prev_date or dt))
        for t in valid_tset:
            if t not in active_start:
                active_start[t] = dt
        prev_date = dt
    for t, s_dt in active_start.items():
        intervals.append((t, s_dt, prev_date or s_dt))

    inst_file = args.qlib_dir / "instruments" / "spx.txt"
    lines = [f"{sym}\t{s_dt}\t{e_dt}\n" for sym, s_dt, e_dt in sorted(intervals)]
    _atomic_write_text(inst_file, "".join(lines))

    print(f"Exported {len(exported)} US tickers (with {len(intervals)} dynamic SPX intervals) to {args.qlib_dir}")


if __name__ == "__main__":
    main()
