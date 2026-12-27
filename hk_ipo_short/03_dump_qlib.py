#!/usr/bin/env python3
"""
Step 3: Dump the Point-in-Time HKEX IPO & Short-Selling panel into standard
Qlib binary format at ~/.qlib/qlib_data/hk_ipo_short/ so it can be loaded directly
by `qlib.init(provider_uri="~/.qlib/qlib_data/hk_ipo_short")` and `qrun`.
"""
import os
import shutil
import subprocess
import sys
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
CSV_STAGE = os.path.join(DATA_DIR, "qlib_csv_stage")
QLIB_REPO = os.path.dirname(BASE_DIR)
QLIB_OUT = os.path.expanduser("~/.qlib/qlib_data/hk_ipo_short")

EXPORT_FIELDS = [
    "open", "high", "low", "close", "volume", "factor",
    "is_traded", "is_shortable", "is_consumer", "is_food18",
    "days_since_ipo", "days_to_unlock_6m", "in_unlock_window", "days_since_shortable",
    "sfc_short_shares", "sfc_short_hkd", "days_to_cover", "sfc_si_chg_4w", "sfc_si_to_turn20",
    "rev_yoy", "ni_yoy", "gpm", "roe", "ep_ttm", "bp_ttm", "ni_yoy_accel", "rev_yoy_accel",
    "ret_vs_d1", "dd_from_ath", "ret_5d", "ret_20d", "ret_60d", "vol_20d",
    "ma20_ratio", "ma60_ratio", "ma_bear_align", "log_turnover_20d", "turnover_20d_hkd",
    "vol_ratio_5_20", "rel_ret_20d_hsi",
]


def main():
    panel = pd.read_parquet(os.path.join(DATA_DIR, "hk_ipo_panel.parquet"))
    bench = pd.read_parquet(os.path.join(DATA_DIR, "benchmark_2800.parquet"))

    if os.path.exists(CSV_STAGE):
        shutil.rmtree(CSV_STAGE)
    os.makedirs(CSV_STAGE, exist_ok=True)

    # Export benchmark HK02800 for Qlib backtest benchmark
    b_df = bench[["date", "open", "high", "low", "close", "volume", "factor"]].copy()
    for col in EXPORT_FIELDS:
        if col not in b_df.columns:
            b_df[col] = 0.0
    b_df.to_csv(os.path.join(CSV_STAGE, "HK02800.csv"), index=False)

    consumer_rows = []
    food18_rows = []
    count = 0
    for sym, g in panel.groupby("symbol"):
        g = g.sort_values("date").drop_duplicates("date")
        if len(g) < 15:
            continue
        sub = g[["date"] + EXPORT_FIELDS].copy()
        sub.to_csv(os.path.join(CSV_STAGE, f"{sym}.csv"), index=False)
        count += 1
        d_min, d_max = g["date"].iloc[0], g["date"].iloc[-1]
        if int(g["is_consumer"].iloc[0]) == 1:
            consumer_rows.append(f"{sym}\t{d_min}\t{d_max}\n")
        if int(g["is_food18"].iloc[0]) == 1:
            food18_rows.append(f"{sym}\t{d_min}\t{d_max}\n")

    print(f"Staged {count} stock CSVs + HK02800 benchmark into {CSV_STAGE}")

    if os.path.exists(QLIB_OUT):
        shutil.rmtree(QLIB_OUT)

    dump_script = os.path.join(QLIB_REPO, "scripts", "dump_bin.py")
    cmd = [
        sys.executable, dump_script, "dump_all",
        "--data_path", CSV_STAGE,
        "--qlib_dir", QLIB_OUT,
        "--date_field_name", "date",
        "--include_fields", ",".join(EXPORT_FIELDS),
    ]
    print("Running Qlib dump_bin.py ...")
    subprocess.run(cmd, check=True, timeout=600)

    # Write consumer & food18 instrument lists alongside all.txt
    inst_dir = os.path.join(QLIB_OUT, "instruments")
    with open(os.path.join(inst_dir, "hk_consumer.txt"), "w") as f:
        f.writelines(sorted(consumer_rows))
    with open(os.path.join(inst_dir, "hk_food18.txt"), "w") as f:
        f.writelines(sorted(food18_rows))

    # Also build hk_ipo_ex_bench.txt (excluding HK02800 benchmark)
    all_lines = open(os.path.join(inst_dir, "all.txt")).readlines()
    with open(os.path.join(inst_dir, "hk_ipo_all.txt"), "w") as f:
        f.writelines([ln for ln in all_lines if not ln.startswith("HK02800\t")])

    print(f"\n==> Qlib dataset ready at: {QLIB_OUT}")
    print(f"    Instruments: hk_ipo_all ({len(all_lines)-1}), hk_consumer ({len(consumer_rows)}), hk_food18 ({len(food18_rows)})")


if __name__ == "__main__":
    main()
