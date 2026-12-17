"""Unified CLI for ``us_data_hub.v1`` (``python -m us_data_hub.v1.cli <subcommand>``)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from cn_data_hub.v2.cloud import GDRIVE_AUTH_REMEDIATION, GDriveAuthError, GDriveError, probe_gdrive_auth
from us_data_hub.v1.hub import (
    DEFAULT_US_GDRIVE_FOLDER,
    DEFAULT_US_HUB_ROOT,
    LEGACY_APEX_CACHE,
    LEGACY_CENTURION_CACHE,
    build_us_hub,
    collect_us_hub_status,
    push_us_hub_to_gdrive,
    sync_daily_us_hub,
    verify_us_manifest,
)


def _emit(payload: dict[str, Any], *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
    else:
        print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m us_data_hub.v1.cli",
        description="Unified CLI for US Data Hub v1 (Silver/Gold consolidation & Google Drive mirror)",
    )
    ap.add_argument("--hub-root", default=str(DEFAULT_US_HUB_ROOT))
    ap.add_argument("--json", action="store_true", help="Emit structured JSON output")

    sub = ap.add_subparsers(dest="command", required=True)

    p_b = sub.add_parser("build", help="Consolidate US Apex & Centurion caches into us_hub_v1")
    p_b.add_argument("--apex-cache", default=str(LEGACY_APEX_CACHE))
    p_b.add_argument("--centurion-cache", default=str(LEGACY_CENTURION_CACHE))
    p_b.add_argument("--json", action="store_true", dest="cmd_json")

    p_s = sub.add_parser("status", help="Inspect us_hub_v1 manifest & Google Drive sync status")
    p_s.add_argument("--json", action="store_true", dest="cmd_json")

    p_v = sub.add_parser("verify", help="Verify us_hub_v1 shards against manifest.json")
    p_v.add_argument("--json", action="store_true", dest="cmd_json")

    p_sd = sub.add_parser("sync-daily", help="Sync latest US datasets into us_hub_v1 and optionally push cloud")
    p_sd.add_argument("--apex-cache", default=str(LEGACY_APEX_CACHE))
    p_sd.add_argument("--centurion-cache", default=str(LEGACY_CENTURION_CACHE))
    p_sd.add_argument("--push-cloud", action="store_true")
    p_sd.add_argument("--dry-run", action="store_true")
    p_sd.add_argument("--json", action="store_true", dest="cmd_json")

    p_cp = sub.add_parser("cloud-push", help="Incrementally mirror us_hub_v1 to private Drive qlib_us_hub_v1")
    p_cp.add_argument("--folder-name", default=DEFAULT_US_GDRIVE_FOLDER)
    p_cp.add_argument("--force", action="store_true")
    p_cp.add_argument("--dry-run", action="store_true")
    p_cp.add_argument("--json", action="store_true", dest="cmd_json")

    p_as = sub.add_parser("auth-status", help="Probe standalone gdrive CLI authentication status")
    p_as.add_argument("--json", action="store_true", dest="cmd_json")

    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(list(argv) if argv is not None else None)
    as_json = bool(getattr(args, "json", False) or getattr(args, "cmd_json", False))
    hub_root = Path(args.hub_root).expanduser()
    log_fn = None if as_json else (lambda msg: print(msg, file=sys.stderr, flush=True))

    if args.command == "build":
        res = build_us_hub(
            hub_root,
            apex_cache=args.apex_cache,
            centurion_cache=args.centurion_cache,
        )
        _emit(res, as_json=as_json)
        return 0 if res.get("ok") else 1

    if args.command == "status":
        res = collect_us_hub_status(hub_root)
        _emit(res, as_json=as_json)
        return 0

    if args.command == "verify":
        res = verify_us_manifest(hub_root)
        _emit(res, as_json=as_json)
        return 0 if res.get("ok") else 1

    if args.command == "sync-daily":
        res = sync_daily_us_hub(
            hub_root,
            apex_cache=args.apex_cache,
            centurion_cache=args.centurion_cache,
            push_cloud=args.push_cloud,
            dry_run=args.dry_run,
            log_fn=log_fn,
        )
        _emit(res, as_json=as_json)
        return 0 if res.get("ok") else 1

    if args.command == "cloud-push":
        try:
            res = push_us_hub_to_gdrive(
                hub_root,
                folder_name=args.folder_name,
                force=args.force,
                dry_run=args.dry_run,
                log_fn=log_fn,
            )
        except GDriveAuthError as exc:
            res = {
                "ok": False,
                "status": "cloud_auth_required",
                "error_code": "gdrive_auth_required",
                "auth_error": True,
                "cloud_error": str(exc),
                "remediation": GDRIVE_AUTH_REMEDIATION,
                "error": f"{exc} | {GDRIVE_AUTH_REMEDIATION}",
            }
        except GDriveError as exc:
            res = {
                "ok": False,
                "status": "error",
                "error_code": "gdrive_error",
                "auth_error": False,
                "cloud_error": str(exc),
                "error": str(exc),
            }
        _emit(res, as_json=as_json)
        return 0 if res.get("ok") else 1

    if args.command == "auth-status":
        res = probe_gdrive_auth()
        _emit(res, as_json=as_json)
        return 0 if res.get("authenticated") else 1

    ap.print_help()
    return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
