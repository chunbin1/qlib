"""Export daily buy/sell trade records from Qlib positions_normal_1day.pkl."""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import pandas as pd


def find_latest_positions_pkl(mlruns_dir: Path) -> Path:
    candidates = list(mlruns_dir.glob("*/*/artifacts/portfolio_analysis/positions_normal_1day.pkl"))
    if not candidates:
        raise FileNotFoundError(f"No positions_normal_1day.pkl found under {mlruns_dir}")
    return max(candidates, key=lambda p: p.stat().st_mtime)


def extract_trades(pkl_path: Path) -> pd.DataFrame:
    with pkl_path.open("rb") as f:
        positions_by_date = pickle.load(f)

    dates = sorted(positions_by_date.keys())
    prev_amounts: dict[str, float] = {}
    records: list[dict[str, object]] = []

    for dt in dates:
        pos_dict = positions_by_date[dt].position
        cur_amounts: dict[str, float] = {}
        cur_prices: dict[str, float] = {}

        for sym, val in pos_dict.items():
            if isinstance(val, dict) and "amount" in val:
                amt = float(val["amount"])
                if amt > 0:
                    cur_amounts[sym] = amt
                    cur_prices[sym] = float(val.get("price", 0.0))

        all_syms = sorted(set(prev_amounts) | set(cur_amounts))
        for sym in all_syms:
            prev_amt = prev_amounts.get(sym, 0.0)
            cur_amt = cur_amounts.get(sym, 0.0)
            delta = cur_amt - prev_amt
            if abs(delta) < 1e-6:
                continue

            price = cur_prices.get(sym)
            if price is None:
                # Sold out completely: fallback to previous day's price in position if available
                prev_pos = positions_by_date[prev_dt].position.get(sym, {}) if records else {}
                price = float(prev_pos.get("price", 0.0)) if isinstance(prev_pos, dict) else 0.0

            records.append(
                {
                    "date": str(dt)[:10],
                    "symbol": sym,
                    "side": "BUY" if delta > 0 else "SELL",
                    "shares": round(abs(delta), 2),
                    "ref_price": round(price, 4),
                    "est_amount": round(abs(delta) * price, 2),
                    "after_shares": round(cur_amt, 2),
                }
            )

        prev_amounts = cur_amounts
        prev_dt = dt

    return pd.DataFrame(records)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pkl", type=Path, default=None, help="Path to positions_normal_1day.pkl")
    parser.add_argument("--out", type=Path, default=Path("outputs/trades_export.csv"), help="Output CSV path")
    parser.add_argument("--head", type=int, default=20, help="Rows to preview")
    args = parser.parse_args()

    pkl_path = args.pkl or find_latest_positions_pkl(Path("mlruns"))
    df = extract_trades(pkl_path)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    print(f"Source: {pkl_path}")
    print(f"Saved {len(df)} trade rows to {args.out}\n")
    print(df.head(args.head).to_string(index=False))


if __name__ == "__main__":
    main()
