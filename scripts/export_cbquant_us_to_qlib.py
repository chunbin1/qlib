"""Export cb-quant US IB + Alpaca daily CSVs and dynamic SPX_history.csv to Qlib bin format (read-only on cb-quant)."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd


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
    df["date"] = pd.to_datetime(df["date"].astype(str), format="%Y%m%d", errors="coerce").dt.strftime("%Y-%m-%d")
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["date", "open", "high", "low", "close", "volume"]).copy()
    df = df[df["volume"] > 0].drop_duplicates(subset=["date"]).sort_values("date")
    if df.empty:
        return df
    df["vwap"] = (df["open"] + df["high"] + df["low"] + df["close"]) / 4.0
    df["factor"] = 1.0
    return df[["date", "open", "high", "low", "close", "volume", "vwap", "factor"]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cbquant-data", type=Path, default=Path("/Users/lee/code/cb-quant/data"))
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
        df.to_csv(args.csv_dir / f"{sym}.csv", index=False)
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
    inst_file.parent.mkdir(parents=True, exist_ok=True)
    with inst_file.open("w", encoding="utf-8") as f:
        for sym, s_dt, e_dt in sorted(intervals):
            f.write(f"{sym}\t{s_dt}\t{e_dt}\n")

    print(f"Exported {len(exported)} US tickers (with {len(intervals)} dynamic SPX intervals) to {args.qlib_dir}")


if __name__ == "__main__":
    main()
