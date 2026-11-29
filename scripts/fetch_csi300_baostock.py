"""Fetch CSI300 constituents + SH000300 daily bars (2015-2026) via BaoStock and dump to Qlib bin."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import baostock as bs
import pandas as pd
from tqdm import tqdm


def bs_code_to_qlib(code: str) -> str:
    """Convert 'sh.600000' -> 'SH600000'."""
    ex, num = code.split(".")
    return f"{ex.upper()}{num}"


def fetch_bars(code: str, start_date: str, end_date: str, adjustflag: str = "1") -> pd.DataFrame:
    fields = "date,open,high,low,close,volume,amount"
    rs = bs.query_history_k_data_plus(
        code,
        fields,
        start_date=start_date,
        end_date=end_date,
        frequency="d",
        adjustflag=adjustflag,
    )
    rows = []
    while rs.error_code == "0" and rs.next():
        rows.append(rs.get_row_data())
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows, columns=fields.split(","))
    for col in ["open", "high", "low", "close", "volume", "amount"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["date", "open", "high", "low", "close", "volume"]).copy()
    df = df[df["volume"] > 0].copy()
    if df.empty:
        return df
    df["vwap"] = (df["amount"] / df["volume"]).where(df["volume"] > 0, df["close"])
    df["factor"] = 1.0
    return df[["date", "open", "high", "low", "close", "volume", "vwap", "factor"]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2015-01-01")
    parser.add_argument("--end", default="2026-11-29")
    parser.add_argument("--csv-dir", default="~/.qlib/stock_data/baostock_csi300")
    parser.add_argument("--qlib-dir", default="~/.qlib/qlib_data/cn_data_csi300")
    args = parser.parse_args()

    csv_dir = Path(args.csv_dir).expanduser()
    qlib_dir = Path(args.qlib_dir).expanduser()
    csv_dir.mkdir(parents=True, exist_ok=True)

    lg = bs.login()
    if lg.error_code != "0":
        raise RuntimeError(f"baostock login failed: {lg.error_msg}")

    try:
        rs = bs.query_hs300_stocks()
        csi300_codes: list[str] = []
        while rs.error_code == "0" and rs.next():
            csi300_codes.append(rs.get_row_data()[1])
        if not csi300_codes:
            raise RuntimeError("Failed to fetch CSI300 constituent list")

        all_codes = ["sh.000300"] + csi300_codes
        inst_ranges: list[tuple[str, str, str]] = []

        for code in tqdm(all_codes, desc="Fetching BaoStock CSI300"):
            qcode = bs_code_to_qlib(code)
            out_csv = csv_dir / f"{qcode}.csv"
            if out_csv.exists() and out_csv.stat().st_size > 100:
                df = pd.read_csv(out_csv)
            else:
                adj = "3" if code == "sh.000300" else "1"
                df = fetch_bars(code, args.start, args.end, adjustflag=adj)
                if not df.empty:
                    df.to_csv(out_csv, index=False)
            if not df.empty and code != "sh.000300":
                inst_ranges.append((qcode, str(df["date"].iloc[0]), str(df["date"].iloc[-1])))
    finally:
        bs.logout()

    repo_root = Path(__file__).resolve().parent.parent
    dump_script = repo_root / "scripts" / "dump_bin.py"
    cmd = [
        sys.executable,
        str(dump_script),
        "dump_all",
        "--data_path",
        str(csv_dir),
        "--qlib_dir",
        str(qlib_dir),
        "--freq",
        "day",
        "--date_field_name",
        "date",
        "--include_fields",
        "open,high,low,close,volume,vwap,factor",
    ]
    subprocess.run(cmd, check=True)

    inst_file = qlib_dir / "instruments" / "csi300.txt"
    inst_file.parent.mkdir(parents=True, exist_ok=True)
    with inst_file.open("w", encoding="utf-8") as f:
        for qcode, s_dt, e_dt in sorted(inst_ranges):
            f.write(f"{qcode}\t{s_dt}\t{e_dt}\n")

    print(f"Done! Qlib data ready at {qlib_dir} ({len(inst_ranges)} stocks + SH000300)")


if __name__ == "__main__":
    main()
