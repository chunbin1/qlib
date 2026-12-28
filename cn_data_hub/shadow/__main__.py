"""CLI entry point for `python -m cn_data_hub.shadow`.

Safely copies & rewinds production stores into `~/.qlib/cn_data_hub_shadow/<run_id>/`,
replays updates via `cn_data_hub`, runs strict diffs + corp-action replays, and emits
`shadow_report.{json,md}`.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

from cn_data_hub import io as hub_io
from cn_data_hub.calendar import cn_now
from cn_data_hub.chain import ProviderChain
from cn_data_hub.pipelines.csi300_csv import update_csi300_store
from cn_data_hub.pipelines.star_full import META_FILENAME, update_star_market
from .diff import (
    DEFAULT_CSI300_CORP_ACTIONS,
    DEFAULT_STAR_CORP_ACTIONS,
    diff_csi300_store,
    diff_full_store,
    render_report,
    verify_corp_action_replay,
)
from .sandbox import (
    DEFAULT_PROD_CSI300_CSV_DIR,
    DEFAULT_PROD_CSI300_QLIB_DIR,
    DEFAULT_PROD_FULL_DIR,
    DEFAULT_SHADOW_ROOT,
    build_sandbox,
    rewind_csi300_store,
    rewind_full_store,
)


def _detect_prod_official_end_star(prod_full_dir: Path) -> str:
    meta = hub_io.load_json(prod_full_dir / META_FILENAME, default={})
    if isinstance(meta, dict) and meta.get("official_end_date"):
        return str(meta["official_end_date"])
    cal = hub_io.read_calendar(prod_full_dir)
    return cal[-1] if cal else ""


def _detect_prod_official_end_csi300(prod_csv_dir: Path) -> str:
    import pandas as pd

    patched = set((hub_io.load_json(prod_csv_dir / ".tencent_patched.json", default={}) or {}).get("dates") or [])
    idx_csv = prod_csv_dir / "SH000300.csv"
    if not idx_csv.is_file():
        return ""
    df = pd.read_csv(idx_csv, usecols=["date"])
    df["date"] = df["date"].astype(str)
    official = df[~df["date"].isin(patched)]
    if not official.empty:
        return str(official["date"].iloc[-1])
    return str(df["date"].iloc[-1]) if not df.empty else ""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run cn_data_hub shadow-mode verification")
    parser.add_argument("--stores", default="star,csi300", help="Comma-separated stores: star,csi300")
    parser.add_argument("--anchor", default="2026-12-03", help="Rewind anchor date YYYY-MM-DD")
    parser.add_argument("--target", default="2026-12-14", help="Replay target date YYYY-MM-DD")
    parser.add_argument(
        "--providers",
        default=None,
        help="Optional provider chain override (e.g. 'hithink,tencent' or 'tencent')",
    )
    parser.add_argument("--corp-actions", action="store_true", help="Also run historical corp-action replay (§7.5)")
    parser.add_argument("--run-dump", action="store_true", help="Run dump_bin.py dump_all in CSI300 sandbox")
    parser.add_argument("--shadow-root", type=Path, default=DEFAULT_SHADOW_ROOT)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--prod-full-dir", type=Path, default=DEFAULT_PROD_FULL_DIR)
    parser.add_argument("--prod-csi300-csv-dir", type=Path, default=DEFAULT_PROD_CSI300_CSV_DIR)
    parser.add_argument("--prod-csi300-qlib-dir", type=Path, default=DEFAULT_PROD_CSI300_QLIB_DIR)
    parser.add_argument("--star-codes", default=None, help="Optional comma-separated STAR codes subset")
    parser.add_argument("--csi300-codes", default=None, help="Optional comma-separated CSI300 codes subset")
    args = parser.parse_args(argv)

    stores = tuple(s.strip().lower() for s in args.stores.split(",") if s.strip())
    env = dict(os.environ)
    if args.providers:
        env["CN_DATA_HUB_PROVIDERS"] = args.providers

    chain = ProviderChain.default(env=env)
    run_id = args.run_id or cn_now().strftime("%Y%m%d_%H%M%S")
    shadow_dir = args.shadow_root.expanduser() / run_id
    repo_root = Path(__file__).resolve().parents[2]

    star_codes = [c.strip().upper() for c in args.star_codes.split(",") if c.strip()] if args.star_codes else None
    csi300_codes = (
        [c.strip().upper() for c in args.csi300_codes.split(",") if c.strip()] if args.csi300_codes else None
    )

    sb = build_sandbox(
        shadow_dir,
        stores=stores,
        prod_full_dir=args.prod_full_dir,
        prod_csi300_csv_dir=args.prod_csi300_csv_dir,
        prod_csi300_qlib_dir=args.prod_csi300_qlib_dir,
        star_codes=star_codes,
        csi300_codes=csi300_codes,
    )

    store_reports: dict[str, Any] = {}
    all_pass = True

    if "star" in stores:
        rewind_info = rewind_full_store(sb["full_dir"], args.anchor)
        prod_off_star = _detect_prod_official_end_star(args.prod_full_dir.expanduser())
        update_info = update_star_market(
            target_date=args.target,
            qlib_dir=sb["full_dir"],
            chain=chain,
            allow_snapshot_patch=False,
            discover_new=False,
        )
        rep_star = diff_full_store(
            sb["full_dir"],
            args.prod_full_dir,
            anchor_date=rewind_info["anchor_date"],
            prod_official_end=min(prod_off_star, args.target) if prod_off_star else args.target,
            codes=star_codes,
            target_date=args.target,
        )
        rep_star["update_info"] = update_info
        store_reports["star"] = rep_star
        if rep_star["verdict"] != "PASS":
            all_pass = False

    if "csi300" in stores:
        rewind_info = rewind_csi300_store(sb["csi300_csv_dir"], sb["csi300_qlib_dir"], args.anchor)
        prod_off_csi = _detect_prod_official_end_csi300(args.prod_csi300_csv_dir.expanduser())
        update_info = update_csi300_store(
            target_date=args.target,
            csv_dir=sb["csi300_csv_dir"],
            qlib_dir=sb["csi300_qlib_dir"],
            repo_root=repo_root,
            chain=chain,
            allow_snapshot_patch=False,
            run_dump=args.run_dump,
        )
        rep_csi = diff_csi300_store(
            sb["csi300_csv_dir"],
            sb["csi300_qlib_dir"],
            args.prod_csi300_csv_dir,
            args.prod_csi300_qlib_dir,
            anchor_date=rewind_info["anchor_date"],
            prod_official_end=min(prod_off_csi, args.target) if prod_off_csi else args.target,
            codes=csi300_codes,
            target_date=args.target,
        )
        rep_csi["update_info"] = {k: v for k, v in update_info.items() if k != "latest_quotes"}
        store_reports["csi300"] = rep_csi
        if rep_csi["verdict"] != "PASS":
            all_pass = False

    corp_report = None
    if args.corp_actions and ("star" in stores or "csi300" in stores):
        corp_report = verify_corp_action_replay(
            shadow_dir,
            args.prod_full_dir if "star" in stores else None,
            chain=chain,
            cases=DEFAULT_STAR_CORP_ACTIONS if "star" in stores else (),
            csi300_cases=DEFAULT_CSI300_CORP_ACTIONS if "csi300" in stores else (),
            prod_csi300_csv_dir=args.prod_csi300_csv_dir if "csi300" in stores else None,
            prod_csi300_qlib_dir=args.prod_csi300_qlib_dir if "csi300" in stores else None,
            repo_root=repo_root,
        )
        if corp_report["verdict"] != "PASS":
            all_pass = False

    report = {
        "run_id": run_id,
        "verdict": "PASS" if all_pass else "FAIL",
        "providers": chain.describe(),
        "anchor_date": args.anchor,
        "target_date": args.target,
        "shadow_dir": str(shadow_dir),
        "stores": store_reports,
        "corp_actions": corp_report,
    }
    hub_io.save_json_atomic(shadow_dir / "shadow_report.json", report)
    md_text = render_report(report)
    hub_io.write_text_atomic(shadow_dir / "shadow_report.md", md_text)

    print(md_text)
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
