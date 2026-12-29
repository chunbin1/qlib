"""Unified CLI for ``cn_data_hub`` v2 (``python -m cn_data_hub.v2 <subcommand>``).

Subcommands:
- ``status``         Inspect Silver lake, Gold feature store, and manifest/Drive sync state.
- ``verify``         Verify local shards against ``manifests/manifest.json`` (size & SHA-256).
- ``manifest``       Build or refresh ``manifests/manifest.json`` preserving Drive IDs.
- ``cloud push``     Incrementally sync cold/hot shards to private Google Drive folder.
- ``cloud pull``     Zero-popup dual-mode pull into headless Colab runtime.
- ``cloud verify-remote``  Verify Colab scratch dir SHA-256 parity against local manifest.
- ``silver``         Delegate to Phase 1 Silver lake build/update helpers when installed.
- ``features``       Delegate to Phase 2 Gold feature store build/update helpers when installed.
- ``sync-daily``     One-shot daily pipeline: silver update -> features update -> manifest verify -> hot cloud push.
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

from cn_data_hub.v2.contract import (
    DEFAULT_BRONZE_5M_DIR,
    DEFAULT_BRONZE_ETF_5M_DIR,
    SILVER_DOMAIN_RELPATHS,
    default_hot_year,
    list_shards_for_range,
    seal_year_shards,
)

from cn_data_hub.v2.cloud import (
    DEFAULT_COLAB_SCRATCH_DIR,
    DEFAULT_GDRIVE_FOLDER,
    DEFAULT_HUB_ROOT,
    DEFAULT_PULL_LAYERS,
    GDRIVE_AUTH_REMEDIATION,
    GDriveAuthError,
    GDriveError,
    build_manifest,
    collect_hub_status,
    probe_gdrive_auth,
    pull_into_colab,
    push_to_gdrive,
    verify_manifest,
    verify_remote_colab,
)


def _parse_csv(raw: str | None) -> list[str] | None:
    if not raw:
        return None
    items = [part.strip() for part in raw.split(",") if part.strip()]
    return items or None


def _parse_years(raw: str | None) -> list[int] | None:
    if not raw:
        return None
    out: list[int] = []
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok:
            a, b = tok.split("-", 1)
            out.extend(range(int(a.strip()), int(b.strip()) + 1))
        else:
            out.append(int(tok))
    return sorted(set(out)) or None


def _emit(payload: dict[str, Any], *, as_json: bool, human_fn: Any = None) -> None:
    if as_json or human_fn is None:
        print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
    else:
        print(human_fn(payload), flush=True)


def _fmt_status(st: dict[str, Any]) -> str:
    lines = [
        f"cn_data_hub v2 status ({st['hub_root']})",
        f"  Total local footprint: {st['total_mb']:.2f} MB",
    ]
    for layer, info in st.get("layers", {}).items():
        lines.append(f"  Layer [{layer}]: {info['shard_count']} shards, {info['total_mb']:.2f} MB")
        for grp, ginfo in sorted(info.get("groups", {}).items()):
            lines.append(
                f"    - {grp}: {ginfo['shards']} shards "
                f"(cold={ginfo['cold']}, hot={ginfo['hot']}), {ginfo['mb']:.2f} MB"
            )
    m = st.get("manifest", {})
    if m.get("exists"):
        lines.append(
            f"  Manifest: {m['path']} (sha={str(m.get('manifest_sha256') or '')[:12]}, "
            f"shards={m.get('shard_count', 0)}, cold={m.get('cold_count', 0)}, "
            f"hot={m.get('hot_count', 0)}, gdrive_synced={m.get('synced_to_gdrive', 0)})"
        )
    else:
        lines.append(f"  Manifest: NOT FOUND ({m.get('path')})")
    return "\n".join(lines)


def _fmt_verify(res: dict[str, Any]) -> str:
    tag = "OK" if res["ok"] else "FAILED"
    lines = [
        f"cn_data_hub v2 verify: {tag}",
        f"  Manifest: {res['manifest_path']} (sha={str(res.get('manifest_sha256') or '')[:12]})",
        f"  Verified: {res['verified_count']}/{res['total_entries']} shards "
        f"(cold={res['cold_count']}, hot={res['hot_count']}, synced={res['synced_count']}, "
        f"{res['total_mb']:.2f} MB)",
    ]
    if res["missing"]:
        lines.append(f"  Missing ({len(res['missing'])}): {', '.join(res['missing'][:5])}")
    if res["size_mismatch"]:
        lines.append(f"  Size mismatch ({len(res['size_mismatch'])}): {res['size_mismatch'][:3]}")
    if res["sha256_mismatch"]:
        lines.append(f"  SHA256 mismatch ({len(res['sha256_mismatch'])}): {res['sha256_mismatch'][:3]}")
    if res["untracked"]:
        lines.append(f"  Untracked ({len(res['untracked'])}): {', '.join(res['untracked'][:5])}")
    return "\n".join(lines)


def _fmt_push(res: dict[str, Any]) -> str:
    prefix = "[DRY-RUN] " if res.get("dry_run") else ""
    return (
        f"{prefix}cn_data_hub v2 cloud push -> {res['folder_name']} "
        f"(root_id={res.get('root_folder_id')})\n"
        f"  uploaded={len(res['uploaded'])}, updated={len(res['updated'])}, "
        f"skipped_cold={len(res['skipped_cold'])}, skipped_unchanged={len(res['skipped_unchanged'])}\n"
        f"  transferred={res['bytes_transferred'] / 1e6:.2f} MB, "
        f"skipped={res['bytes_skipped'] / 1e6:.2f} MB, "
        f"calls={res['gdrive_calls']}, retries={res['gdrive_retries']}, "
        f"elapsed={res['elapsed_sec']:.2f}s"
    )


def _fmt_pull(res: dict[str, Any]) -> str:
    if res.get("dry_run"):
        return (
            f"[DRY-RUN] cn_data_hub v2 cloud pull mode={res['mode']} -> {res['remote_dir']}\n"
            f"  selected_shards={len(res['selected_shards'])}, "
            f"selected_mb={res['selected_bytes'] / 1e6:.2f} MB"
        )
    return (
        f"cn_data_hub v2 cloud pull mode={res['mode']} -> {res['remote_dir']}\n"
        f"  downloaded={len(res['downloaded'])}, skipped={len(res['skipped'])}\n"
        f"  transferred={res['bytes_transferred'] / 1e6:.2f} MB, "
        f"skipped={res['bytes_skipped'] / 1e6:.2f} MB, "
        f"elapsed={res['elapsed_sec']:.2f}s, throughput={res.get('throughput_mb_s', 0):.2f} MB/s"
    )


def _fmt_sync_daily(res: dict[str, Any]) -> str:
    status = str(res.get("status") or ("ok" if res.get("ok") else "error"))
    if res.get("ok"):
        tag = "OK"
    elif res.get("local_ok"):
        tag = f"PARTIAL ({status})"
    else:
        tag = "FAILED"
    steps = res.get("steps", {})
    verify_s = steps.get("verify", {})
    cloud_s = steps.get("cloud")
    lines = [
        f"cn_data_hub v2 sync-daily: {tag} (target_date={res.get('target_date') or 'latest'})",
        f"  Manifest verify: ok={verify_s.get('ok')} ({verify_s.get('verified_count', 0)}/{verify_s.get('total_entries', 0)} shards)",
    ]
    if cloud_s is None:
        lines.append("  Cloud push: skipped (--no-cloud)")
    elif cloud_s.get("ok", True) is False:
        lines.append(f"  Cloud push: FAILED ({cloud_s.get('error_code') or 'error'}) - {cloud_s.get('error')}")
        if cloud_s.get("remediation"):
            lines.append(f"  Remediation: {cloud_s['remediation']}")
    else:
        lines.append(
            f"  Cloud push: uploaded={len(cloud_s.get('uploaded', []))}, "
            f"updated={len(cloud_s.get('updated', []))}, "
            f"skipped={len(cloud_s.get('skipped_cold', [])) + len(cloud_s.get('skipped_unchanged', []))}, "
            f"calls={cloud_s.get('gdrive_calls', 0)}"
        )
    return "\n".join(lines)


def _list_silver_equity_dates_between(
    silver_dir: Path,
    start_excl: str | None,
    end_incl: str,
) -> list[str]:
    """Read distinct Silver equity trading dates in ``(start_excl, end_incl]`` for multi-day lag healing."""
    eq_dir = silver_dir / SILVER_DOMAIN_RELPATHS["equities"]
    shards = list_shards_for_range(eq_dir, start=start_excl, end=end_incl)
    if not shards:
        return []
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    found: set[str] = set()
    for p in shards:
        try:
            tbl = pq.read_table(p, columns=["date"])
        except (OSError, ValueError, KeyError, pa.ArrowInvalid):
            continue
        if tbl.num_rows == 0:
            continue
        dts = pd.to_datetime(tbl.column("date").to_pandas()).dt.strftime("%Y-%m-%d").unique().tolist()
        for d_str in dts:
            if d_str <= end_incl and (start_excl is None or d_str > start_excl):
                found.add(str(d_str))
    return sorted(found)


def run_sync_daily(
    hub_root: Path | str = DEFAULT_HUB_ROOT,
    *,
    target_date: str | None = None,
    lookback_days: int = 140,
    no_cloud: bool = False,
    folder_name: str = DEFAULT_GDRIVE_FOLDER,
    dry_run: bool = False,
    log_fn: Any = None,
    silver_update_fn: Any = None,
    features_update_fn: Any = None,
    cloud_push_fn: Any = None,
    sync_micro_5m: bool | None = None,
    micro_5m_providers: Sequence[str] | str | None = None,
    micro_5m_sync_fn: Any = None,
    bronze_5m_dir: Path | str = DEFAULT_BRONZE_5M_DIR,
    sync_etf_5m: bool | None = None,
    etf_5m_sync_fn: Any = None,
    bronze_etf_5m_dir: Path | str = DEFAULT_BRONZE_ETF_5M_DIR,
    quote_supplement: Any = None,
    pit_update_fn: Any = None,
    sync_pit_fundamentals: bool | None = None,
    sync_features_u8: bool | None = None,
    u8_update_fn: Any = None,
) -> dict[str, Any]:
    """Run one-shot daily chain: PIT ledger -> silver -> features -> features_u8 -> manifest -> hot cloud push."""
    from .contract import SILVER_PIT_YJBB_RELPATH

    root = Path(hub_root).expanduser()
    silver_dir = root / "silver"
    features_dir = root / "features"
    features_u8_dir = root / "features_u8"

    # Incremental PIT fundamentals ledger update before Silver so exact_pit_fin_risk sees latest disclosures
    pit_res: dict[str, Any] | None = None
    if pit_update_fn is not None:
        raw_pit = pit_update_fn(silver_dir=silver_dir, target_date=target_date)
        pit_res = raw_pit if isinstance(raw_pit, dict) else {"ok": True, "result": str(raw_pit)}
    else:
        eff_sync_pit = (
            bool(sync_pit_fundamentals)
            if sync_pit_fundamentals is not None
            else (silver_update_fn is None and (silver_dir / SILVER_PIT_YJBB_RELPATH).is_file())
        )
        if eff_sync_pit:
            try:
                raw_pit = _call_optional_module_fn(
                    "cn_data_hub.v2.silver",
                    ("sync_pit_fundamentals_yjbb",),
                    {"silver_dir": silver_dir, "target_date": target_date},
                )
                pit_res = raw_pit if isinstance(raw_pit, dict) else {"status": "ok", "result": str(raw_pit)}
            except Exception as exc:
                pit_res = {"status": "warn_pit_sync_failed", "error": str(exc)}

    if silver_update_fn is not None:
        silver_kwargs: dict[str, Any] = {"silver_dir": silver_dir, "target_date": target_date}
        if quote_supplement is not None:
            silver_kwargs["quote_supplement"] = quote_supplement
        silver_res = silver_update_fn(**silver_kwargs)
    else:
        silver_call_kwargs: dict[str, Any] = {"hub_root": root, "silver_dir": silver_dir, "target_date": target_date}
        if quote_supplement is not None:
            silver_call_kwargs["quote_supplement"] = quote_supplement
        silver_res = _call_optional_module_fn(
            "cn_data_hub.v2.silver",
            ("update_daily_silver", "append_daily_equities"),
            silver_call_kwargs,
        )

    eff_date: str | None = str(target_date) if target_date else None
    dates_to_update: list[str] = []
    if eff_date is not None:
        dates_to_update = [eff_date[:10]]
    elif isinstance(silver_res, dict):
        appended = [str(d)[:10] for d in (silver_res.get("appended_dates") or []) if d]
        if appended:
            dates_to_update = sorted(set(appended))
            eff_date = dates_to_update[-1]
        else:
            raw_last = (
                silver_res.get("last_date")
                or silver_res.get("target_date")
                or silver_res.get("latest_date")
            )
            eff_date = str(raw_last)[:10] if raw_last else None

    if eff_date is None:
        raise ValueError(
            "Cannot determine target_date for features update: silver update returned "
            "neither appended_dates nor last_date"
        )

    feat_meta_path = features_dir / "features_meta.json"
    feat_max_date: str | None = None
    if feat_meta_path.is_file():
        try:
            fmeta = json.loads(feat_meta_path.read_text(encoding="utf-8"))
            dr = fmeta.get("date_range") if isinstance(fmeta, dict) else None
            if isinstance(dr, list) and len(dr) >= 2 and dr[1]:
                feat_max_date = str(dr[1])[:10]
        except Exception:
            feat_max_date = None

    eff_iso = eff_date[:10]
    feat_res: Any
    if feat_max_date is not None and feat_max_date < eff_iso:
        missing_silver_dates = _list_silver_equity_dates_between(
            silver_dir, feat_max_date, eff_iso
        )
        merged_dates = sorted(set(dates_to_update) | set(missing_silver_dates))
        dates_to_update = merged_dates or [eff_iso]
    elif not dates_to_update:
        if feat_max_date is not None and feat_max_date >= eff_iso:
            feat_res = {"status": "up_to_date", "target_date": eff_date, "skipped": True}
        else:
            dates_to_update = [eff_iso]

    if dates_to_update:
        per_day_results: list[Any] = []
        for upd_date in dates_to_update:
            if features_update_fn is not None:
                r = features_update_fn(
                    silver_dir=silver_dir,
                    out_dir=features_dir,
                    target_date=upd_date,
                    lookback_days=lookback_days,
                )
            else:
                r = _call_optional_module_fn(
                    "cn_data_hub.v2.features",
                    ("update_daily_features",),
                    {
                        "silver_dir": silver_dir,
                        "out_dir": features_dir,
                        "target_date": upd_date,
                        "lookback_days": lookback_days,
                    },
                )
            per_day_results.append(r)
        if len(per_day_results) == 1:
            feat_res = per_day_results[0]
        else:
            feat_res = {
                "status": "ok",
                "updated_dates": dates_to_update,
                "results": per_day_results,
            }

    # Incremental features_u8 mirror sync whenever features_u8/ already exists or explicitly requested
    eff_sync_u8 = bool(sync_features_u8) if sync_features_u8 is not None else features_u8_dir.is_dir()
    u8_res: dict[str, Any] | None = None
    if eff_sync_u8 and dates_to_update:
        touched_years = sorted({int(str(d)[:4]) for d in dates_to_update if str(d)[:4].isdigit()})
        if u8_update_fn is not None:
            raw_u8 = u8_update_fn(features_dir=features_dir, out_u8_dir=features_u8_dir, target_years=touched_years)
        else:
            raw_u8 = _call_optional_module_fn(
                "cn_data_hub.v2.features",
                ("update_daily_u8_mirror",),
                {"features_dir": features_dir, "out_u8_dir": features_u8_dir, "target_years": touched_years},
            )
        u8_res = raw_u8 if isinstance(raw_u8, dict) else {"status": "ok", "result": str(raw_u8)}

    # Optional non-blocking 5m microstructure incremental sync (NEVER fails daily sync!)
    eff_sync_5m = (
        bool(sync_micro_5m)
        if sync_micro_5m is not None
        else os.environ.get("HUB_V2_SYNC_MICRO_5M", "").strip().lower() in ("1", "true", "yes")
    )
    micro_5m_res: dict[str, Any] | None = None
    if eff_sync_5m:
        try:
            if micro_5m_sync_fn is not None:
                raw_5m = micro_5m_sync_fn(
                    hub_root=root,
                    bronze_dir=Path(bronze_5m_dir).expanduser(),
                    end_date=eff_date,
                )
            else:
                raw_5m = _call_optional_module_fn(
                    "cn_data_hub.v2.micro_5m",
                    ("sync_micro_5m", "sync_micro_5m_from_xtdata"),
                    {
                        "hub_root": root,
                        "bronze_dir": Path(bronze_5m_dir).expanduser(),
                        "end_date": eff_date,
                        "providers": micro_5m_providers,
                        "update_manifest": False,
                    },
                )
            micro_5m_res = raw_5m if isinstance(raw_5m, dict) else {"ok": True, "result": str(raw_5m)}
        except Exception as exc:
            micro_5m_res = {
                "ok": False,
                "status": "non_blocking_error",
                "error": str(exc),
            }

    # Default lightweight ETF NAV/IOPV + 5m checkpoint sync (13 ETFs, <1.5s; non-blocking)
    eff_sync_etf_5m = (
        bool(sync_etf_5m)
        if sync_etf_5m is not None
        else (silver_update_fn is None and (silver_dir / SILVER_DOMAIN_RELPATHS["etfs"]).is_dir())
    )
    etf_5m_res: dict[str, Any] | None = None
    if eff_sync_etf_5m:
        try:
            if etf_5m_sync_fn is not None:
                raw_etf_5m = etf_5m_sync_fn(
                    hub_root=root,
                    bronze_etf_5m_dir=Path(bronze_etf_5m_dir).expanduser(),
                    target_date=eff_date,
                )
            else:
                raw_etf_5m = _call_optional_module_fn(
                    "cn_data_hub.v2.etf_nav_5m",
                    ("sync_etf_nav_5m",),
                    {
                        "hub_root": root,
                        "bronze_etf_5m_dir": Path(bronze_etf_5m_dir).expanduser(),
                        "target_date": eff_date,
                        "providers_5m": micro_5m_providers,
                        "update_manifest": False,
                    },
                )
            etf_5m_res = raw_etf_5m if isinstance(raw_etf_5m, dict) else {"ok": True, "result": str(raw_etf_5m)}
        except Exception as exc:
            etf_5m_res = {
                "ok": False,
                "status": "non_blocking_error",
                "error": str(exc),
            }

    manifest = build_manifest(root, preserve_existing=True, write=True, gdrive_folder_name=folder_name)
    verify_res = verify_manifest(root)

    steps: dict[str, Any] = {
        "pit": pit_res,
        "silver": silver_res if isinstance(silver_res, dict) else {"result": str(silver_res)},
        "features": feat_res if isinstance(feat_res, dict) else {"result": str(feat_res)},
        "features_u8": u8_res,
        "micro_5m": micro_5m_res,
        "etf_5m": etf_5m_res,
        "manifest": {
            "manifest_sha256": manifest.get("manifest_sha256"),
            "summary": manifest.get("summary"),
        },
        "verify": verify_res,
        "cloud": None,
    }

    if not verify_res.get("ok"):
        return {
            "ok": False,
            "local_ok": False,
            "cloud_ok": None,
            "status": "error",
            "target_date": eff_date,
            "hub_root": str(root),
            "error": "Manifest verification failed; aborted cloud push",
            "steps": steps,
        }

    cloud_ok: bool | None = None
    cloud_error: str | None = None
    cloud_error_code: str | None = None
    remediation: str | None = None
    err_msg: str | None = None
    status = "ok"

    if not no_cloud:
        push_fn = cloud_push_fn or push_to_gdrive
        try:
            cloud_res = push_fn(
                root,
                folder_name=folder_name,
                layers=DEFAULT_PULL_LAYERS,
                hot_only=True,
                dry_run=dry_run,
                log_fn=log_fn,
            )
        except GDriveAuthError as exc:
            cloud_res = {
                "ok": False,
                "status": "cloud_auth_required",
                "error_code": "gdrive_auth_required",
                "auth_error": True,
                "error": str(exc),
                "remediation": GDRIVE_AUTH_REMEDIATION,
                "uploaded": [],
                "updated": [],
                "skipped_cold": [],
                "skipped_unchanged": [],
                "gdrive_calls": 1,
                "gdrive_retries": 0,
            }
        except GDriveError as exc:
            cloud_res = {
                "ok": False,
                "status": "cloud_error",
                "error_code": "gdrive_error",
                "auth_error": False,
                "error": str(exc),
                "uploaded": [],
                "updated": [],
                "skipped_cold": [],
                "skipped_unchanged": [],
                "gdrive_calls": 1,
                "gdrive_retries": 0,
            }
        steps["cloud"] = cloud_res
        cloud_ok = bool(cloud_res.get("ok"))
        ok = cloud_ok
        if not cloud_ok:
            status = "cloud_auth_required" if cloud_res.get("auth_error") else "partial"
            cloud_error = str(cloud_res.get("error") or "Google Drive cloud push failed").strip()
            cloud_error_code = str(cloud_res.get("error_code") or "gdrive_error").strip()
            remediation = str(cloud_res.get("remediation") or "").strip() or None
            err_msg = f"{cloud_error} | {remediation}" if remediation else cloud_error
    else:
        ok = True

    return {
        "ok": ok,
        "local_ok": True,
        "cloud_ok": cloud_ok,
        "status": status,
        "target_date": eff_date,
        "hub_root": str(root),
        "cloud_error": cloud_error,
        "cloud_error_code": cloud_error_code,
        "remediation": remediation,
        "error": err_msg,
        "steps": steps,
    }


def _call_optional_module_fn(
    module_name: str,
    candidate_names: Sequence[str],
    kwargs: dict[str, Any],
) -> Any:
    mod = importlib.import_module(module_name)
    for fn_name in candidate_names:
        fn = getattr(mod, fn_name, None)
        if callable(fn):
            sig = inspect.signature(fn)
            accepted: dict[str, Any] = {}
            has_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            for k, v in kwargs.items():
                if v is None:
                    continue
                if has_var_kw or k in sig.parameters:
                    accepted[k] = v
            return fn(**accepted)
    raise AttributeError(
        f"None of {list(candidate_names)} found in {module_name}"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m cn_data_hub.v2",
        description="Unified CLI for cn_data_hub v2 (Silver Lake, Gold Features, Cloud Sync)",
    )
    parser.add_argument(
        "--hub-root",
        default=str(DEFAULT_HUB_ROOT),
        help=f"Root directory of hub_v2 store (default: {DEFAULT_HUB_ROOT})",
    )
    parser.add_argument("--json", action="store_true", help="Emit structured JSON output")

    sub = parser.add_subparsers(dest="command", required=True)

    # status
    p_status = sub.add_parser("status", help="Show local Silver/Features/Manifest status")
    p_status.add_argument("--manifest", default=None, help="Override manifest.json path")
    p_status.add_argument("--json", action="store_true", dest="cmd_json", help="JSON output")

    # verify
    p_verify = sub.add_parser("verify", help="Verify local shards against manifest.json")
    p_verify.add_argument("--manifest", default=None, help="Override manifest.json path")
    p_verify.add_argument(
        "--ignore-untracked",
        action="store_true",
        help="Do not fail if untracked files exist on disk",
    )
    p_verify.add_argument("--json", action="store_true", dest="cmd_json", help="JSON output")

    # manifest
    p_manifest = sub.add_parser("manifest", help="Build or refresh manifests/manifest.json")
    p_manifest.add_argument("--out", default=None, help="Override output manifest.json path")
    p_manifest.add_argument(
        "--no-preserve",
        action="store_true",
        help="Discard cached gdrive_file_id metadata when rebuilding manifest",
    )
    p_manifest.add_argument(
        "--hot-year",
        type=int,
        default=None,
        help="Treat year >= hot-year shards as hot (default: only *_ytd & unsharded are hot)",
    )
    p_manifest.add_argument("--json", action="store_true", dest="cmd_json", help="JSON output")

    # cloud
    p_cloud = sub.add_parser("cloud", help="Google Drive & Colab cloud synchronization")
    cloud_sub = p_cloud.add_subparsers(dest="cloud_cmd", required=True)

    p_push = cloud_sub.add_parser("push", help="Incremental cold/hot sync to Google Drive")
    p_push.add_argument("--manifest", default=None)
    p_push.add_argument("--folder-name", default=DEFAULT_GDRIVE_FOLDER)
    p_push.add_argument(
        "--layers",
        default=None,
        help="Comma-separated layers (default: all tracked; e.g. silver,features or features_u8)",
    )
    p_push.add_argument("--groups", default=None, help="Comma-separated groups to sync")
    p_push.add_argument("--hot-only", action="store_true", help="Only sync hot/YTD shards")
    p_push.add_argument("--force", action="store_true", help="Force re-upload/update all selected shards")
    p_push.add_argument("--dry-run", action="store_true", help="Plan sync without mutating Drive")
    p_push.add_argument("--json", action="store_true", dest="cmd_json", help="JSON output")

    p_pull = cloud_sub.add_parser("pull", help="Zero-popup dual-mode pull into Colab runtime")
    p_pull.add_argument("--manifest", default=None)
    p_pull.add_argument("--mode", choices=["auto", "drive", "delta"], default="auto")
    p_pull.add_argument("--remote-dir", default=DEFAULT_COLAB_SCRATCH_DIR)
    p_pull.add_argument(
        "--layers",
        default=None,
        help="Comma-separated layers (default: silver,features lossless main store; pass features_u8 explicitly if needed)",
    )
    p_pull.add_argument("--groups", default=None, help="Comma-separated groups")
    p_pull.add_argument("--years", default=None, help="Year list or range, e.g. 2020-2026")
    p_pull.add_argument("--columns", default=None, help="Optional comma-separated feature columns")
    p_pull.add_argument("--max-workers", type=int, default=4)
    p_pull.add_argument("--chunk-mb", type=int, default=16)
    p_pull.add_argument("--force", action="store_true")
    p_pull.add_argument("--dry-run", action="store_true")
    p_pull.add_argument("--json", action="store_true", dest="cmd_json", help="JSON output")

    p_vrem = cloud_sub.add_parser(
        "verify-remote", help="Verify Colab scratch dir SHA-256 parity against local manifest"
    )
    p_vrem.add_argument("--manifest", default=None)
    p_vrem.add_argument("--remote-dir", default=DEFAULT_COLAB_SCRATCH_DIR)
    p_vrem.add_argument(
        "--layers",
        default=None,
        help="Comma-separated layers (default: silver,features lossless main store)",
    )
    p_vrem.add_argument("--groups", default=None)
    p_vrem.add_argument("--years", default=None)
    p_vrem.add_argument("--json", action="store_true", dest="cmd_json", help="JSON output")

    p_auth = cloud_sub.add_parser(
        "auth-status", help="Probe standalone gdrive CLI authentication status"
    )
    p_auth.add_argument("--json", action="store_true", dest="cmd_json", help="JSON output")

    # silver (delegates to cn_data_hub.v2.silver)
    p_silver = sub.add_parser("silver", help="Silver bitemporal data lake commands")
    silver_sub = p_silver.add_subparsers(dest="silver_cmd", required=True)
    p_sb = silver_sub.add_parser("build", help="Bootstrap Silver bitemporal data lake")
    p_sb.add_argument("--json", action="store_true", dest="cmd_json")
    p_su = silver_sub.add_parser("update", help="Incrementally append daily Silver bars")
    p_su.add_argument("--target-date", default=None)
    p_su.add_argument("--json", action="store_true", dest="cmd_json")

    # features (delegates to cn_data_hub.v2.features)
    p_feat = sub.add_parser("features", help="Gold central feature store commands")
    feat_sub = p_feat.add_subparsers(dest="features_cmd", required=True)
    p_fb = feat_sub.add_parser("build", help="Build full 2019-2026 Gold feature store")
    p_fb.add_argument("--json", action="store_true", dest="cmd_json")
    p_fu = feat_sub.add_parser("update", help="Stream-batch isomorphic daily feature update")
    p_fu.add_argument("--target-date", required=True)
    p_fu.add_argument("--lookback-days", type=int, default=140)
    p_fu.add_argument("--json", action="store_true", dest="cmd_json")

    # micro-5m (Bronze -> Silver micro_5m_daily -> Gold fg_micro_5m)
    p_m5 = sub.add_parser("micro-5m", help="5-minute microstructure lake commands (fg_micro_5m)")
    m5_sub = p_m5.add_subparsers(dest="micro_5m_cmd", required=True)
    p_m5b = m5_sub.add_parser("build", help="Full Bronze -> Silver/Gold fg_micro_5m historical build")
    p_m5b.add_argument("--bronze-dir", default=str(DEFAULT_BRONZE_5M_DIR))
    p_m5b.add_argument("--start-year", type=int, default=2018)
    p_m5b.add_argument("--emit-start", default="2019-01-02")
    p_m5b.add_argument("--hot-year", type=int, default=None, help="Hot YTD year (default: dynamically derived from hub/calendar)")
    p_m5b.add_argument("--update-manifest", action="store_true", help="Refresh manifests/manifest.json after build")
    p_m5b.add_argument("--json", action="store_true", dest="cmd_json")

    p_m5_sync = m5_sub.add_parser(
        "sync",
        help="Multi-source 5m backfill & daily incremental sync (default: tencent,sina; xtdata optional)",
    )
    p_m5_sync.add_argument("--bronze-dir", default=str(DEFAULT_BRONZE_5M_DIR))
    p_m5_sync.add_argument("--start-date", default=None, help="Inclusive start date YYYY-MM-DD (default: day after latest Silver 5m)")
    p_m5_sync.add_argument("--end-date", default=None, help="Inclusive end date YYYY-MM-DD (default: latest Hub-v2 equity date)")
    p_m5_sync.add_argument(
        "--providers",
        default=None,
        help="Comma-separated ordered 5m providers (e.g. tencent,sina or xtdata,tencent,sina; default: env HUB_V2_MICRO_5M_PROVIDERS or tencent,sina)",
    )
    p_m5_sync.add_argument("--ssh-host", default="win-gpu")
    p_m5_sync.add_argument("--win-python", default=None)
    p_m5_sync.add_argument("--hot-year", type=int, default=None, help="Hot YTD year (default: dynamically derived from hub/calendar)")
    p_m5_sync.add_argument("--min-daily-stocks", type=int, default=3500, help="Min complete 48-bar stocks per day gate (0 disables)")
    p_m5_sync.add_argument("--update-manifest", action="store_true", help="Refresh manifests/manifest.json after sync")
    p_m5_sync.add_argument("--json", action="store_true", dest="cmd_json")

    p_m5s = m5_sub.add_parser("sync-xtdata", help="Read-only MiniQMT xtdata 5m backfill & daily incremental sync")
    p_m5s.add_argument("--bronze-dir", default=str(DEFAULT_BRONZE_5M_DIR))
    p_m5s.add_argument("--start-date", default=None, help="Inclusive start date YYYY-MM-DD (default: day after latest Silver 5m)")
    p_m5s.add_argument("--end-date", default=None, help="Inclusive end date YYYY-MM-DD (default: latest Hub-v2 equity date)")
    p_m5s.add_argument("--ssh-host", default="win-gpu")
    p_m5s.add_argument("--win-python", default=None)
    p_m5s.add_argument("--hot-year", type=int, default=None, help="Hot YTD year (default: dynamically derived from hub/calendar)")
    p_m5s.add_argument("--min-daily-stocks", type=int, default=3500, help="Min complete 48-bar stocks per day gate (0 disables)")
    p_m5s.add_argument("--update-manifest", action="store_true", help="Refresh manifests/manifest.json after sync")
    p_m5s.add_argument("--json", action="store_true", dest="cmd_json")

    # etf-5m (ETF Official Unit NAV / IOPV + 5m morning-halt & intraday checkpoints)
    p_e5 = sub.add_parser("etf-5m", help="ETF Official Unit NAV/IOPV & 5m morning-halt sidecar commands")
    e5_sub = p_e5.add_subparsers(dest="etf_5m_cmd", required=True)
    p_e5b = e5_sub.add_parser("bootstrap", help="Bootstrap 2019..present silver/etf_5m_daily sidecar shards")
    p_e5b.add_argument("--bronze-dir", default=str(DEFAULT_BRONZE_ETF_5M_DIR))
    p_e5b.add_argument("--start-date", default="2019-01-02")
    p_e5b.add_argument("--end-date", default=None)
    p_e5b.add_argument("--providers", default="sina,tencent")
    p_e5b.add_argument("--hot-year", type=int, default=None)
    p_e5b.add_argument("--no-manifest", action="store_true")
    p_e5b.add_argument("--json", action="store_true", dest="cmd_json")

    p_e5s = e5_sub.add_parser("sync", help="Incremental daily sync of ETF NAV/IOPV & 5m checkpoints")
    p_e5s.add_argument("--bronze-dir", default=str(DEFAULT_BRONZE_ETF_5M_DIR))
    p_e5s.add_argument("--target-date", default=None)
    p_e5s.add_argument("--lookback-days", type=int, default=35)
    p_e5s.add_argument("--providers", default="sina,tencent")
    p_e5s.add_argument("--hot-year", type=int, default=None)
    p_e5s.add_argument("--update-manifest", action="store_true")
    p_e5s.add_argument("--json", action="store_true", dest="cmd_json")

    # seal-year (atomic cold rollover from year=YYYY_ytd.parquet -> year=YYYY.parquet)
    p_seal = sub.add_parser(
        "seal-year",
        help="Atomically seal a completed year's _ytd shards into immutable cold year=YYYY.parquet shards",
    )
    p_seal.add_argument("--year", type=int, required=True, help="Calendar year to seal (e.g. 2026)")
    p_seal.add_argument("--no-manifest", action="store_true", help="Skip rebuilding manifests/manifest.json")
    p_seal.add_argument("--json", action="store_true", dest="cmd_json")

    # sync-daily
    p_sd = sub.add_parser(
        "sync-daily",
        help="One-shot daily chain: silver update -> features update -> manifest verify -> hot cloud push",
    )
    p_sd.add_argument("--target-date", default=None, help="Target trade date YYYY-MM-DD (default: latest)")
    p_sd.add_argument("--lookback-days", type=int, default=140, help="Trailing lookback days for features update")
    p_sd.add_argument("--with-micro-5m", action="store_true", help="Also run non-blocking multi-source 5m incremental sync")
    p_sd.add_argument(
        "--micro-5m-providers",
        default=None,
        help="Comma-separated ordered 5m providers for --with-micro-5m (default: env HUB_V2_MICRO_5M_PROVIDERS or tencent,sina)",
    )
    p_sd.add_argument("--bronze-5m-dir", default=str(DEFAULT_BRONZE_5M_DIR))
    p_sd.add_argument("--no-cloud", action="store_true", help="Skip Google Drive hot push")
    p_sd.add_argument("--folder-name", default=DEFAULT_GDRIVE_FOLDER)
    p_sd.add_argument("--dry-run", action="store_true", help="Dry-run cloud push step")
    p_sd.add_argument("--json", action="store_true", dest="cmd_json")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    as_json = bool(getattr(args, "json", False) or getattr(args, "cmd_json", False))
    hub_root = Path(args.hub_root).expanduser()

    log_fn = None if as_json else (lambda msg: print(msg, file=sys.stderr, flush=True))

    if args.command == "status":
        res = collect_hub_status(hub_root, manifest_path=args.manifest)
        _emit(res, as_json=as_json, human_fn=_fmt_status)
        return 0

    if args.command == "verify":
        res = verify_manifest(
            hub_root,
            manifest_path=args.manifest,
            check_untracked=not args.ignore_untracked,
        )
        _emit(res, as_json=as_json, human_fn=_fmt_verify)
        return 0 if res["ok"] else 1

    if args.command == "manifest":
        m = build_manifest(
            hub_root,
            manifest_path=args.out,
            preserve_existing=not args.no_preserve,
            write=True,
            hot_year=args.hot_year,
        )
        out = {
            "ok": True,
            "manifest_path": str(args.out or (hub_root / "manifests" / "manifest.json")),
            "manifest_sha256": m["manifest_sha256"],
            "summary": m["summary"],
        }
        _emit(out, as_json=as_json)
        return 0

    if args.command == "cloud":
        if args.cloud_cmd == "push":
            try:
                res = push_to_gdrive(
                    hub_root,
                    manifest_path=args.manifest,
                    folder_name=args.folder_name,
                    layers=_parse_csv(args.layers),
                    groups=_parse_csv(args.groups),
                    hot_only=args.hot_only,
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
            if res.get("ok"):
                _emit(res, as_json=as_json, human_fn=_fmt_push)
            else:
                _emit(res, as_json=as_json)
            return 0 if res.get("ok") else 1

        if args.cloud_cmd == "auth-status":
            res = probe_gdrive_auth()
            _emit(res, as_json=as_json)
            return 0 if res.get("authenticated") else 1

        if args.cloud_cmd == "pull":
            res = pull_into_colab(
                hub_root,
                manifest_path=args.manifest,
                mode=args.mode,
                remote_dir=args.remote_dir,
                layers=_parse_csv(args.layers),
                groups=_parse_csv(args.groups),
                years=_parse_years(args.years),
                columns=_parse_csv(args.columns),
                max_workers=args.max_workers,
                chunk_mb=args.chunk_mb,
                force=args.force,
                dry_run=args.dry_run,
                log_fn=log_fn,
            )
            _emit(res, as_json=as_json, human_fn=_fmt_pull)
            return 0 if res.get("ok") else 1

        if args.cloud_cmd == "verify-remote":
            res = verify_remote_colab(
                hub_root,
                manifest_path=args.manifest,
                remote_dir=args.remote_dir,
                layers=_parse_csv(args.layers),
                groups=_parse_csv(args.groups),
                years=_parse_years(args.years),
            )
            _emit(res, as_json=as_json)
            return 0 if res.get("ok") else 1

    if args.command == "silver":
        silver_dir = hub_root / "silver"
        if args.silver_cmd == "build":
            res = _call_optional_module_fn(
                "cn_data_hub.v2.silver",
                ("build_silver_lake", "materialize_silver_lake", "bootstrap_silver"),
                {"hub_root": hub_root, "silver_dir": silver_dir, "out_dir": silver_dir},
            )
        else:
            res = _call_optional_module_fn(
                "cn_data_hub.v2.silver",
                ("update_daily_silver", "append_daily_equities"),
                {
                    "hub_root": hub_root,
                    "silver_dir": silver_dir,
                    "target_date": args.target_date,
                },
            )
        payload = res if isinstance(res, dict) else {"ok": True, "result": str(res)}
        _emit(payload, as_json=as_json)
        return 0

    if args.command == "features":
        silver_dir = hub_root / "silver"
        features_dir = hub_root / "features"
        if args.features_cmd == "build":
            res = _call_optional_module_fn(
                "cn_data_hub.v2.features",
                ("build_all_features",),
                {"silver_dir": silver_dir, "out_dir": features_dir, "hub_root": hub_root},
            )
        else:
            res = _call_optional_module_fn(
                "cn_data_hub.v2.features",
                ("update_daily_features",),
                {
                    "silver_dir": silver_dir,
                    "out_dir": features_dir,
                    "target_date": args.target_date,
                    "lookback_days": args.lookback_days,
                },
            )
        payload = res if isinstance(res, dict) else {"ok": True, "result": str(res)}
        _emit(payload, as_json=as_json)
        return 0

    if args.command == "micro-5m":
        from cn_data_hub.v2.micro_5m import build_all_micro_5m, sync_micro_5m, sync_micro_5m_from_xtdata

        eff_hot_year = args.hot_year if args.hot_year is not None else default_hot_year(hub_root)
        if args.micro_5m_cmd == "build":
            res = build_all_micro_5m(
                bronze_dir=args.bronze_dir,
                hub_root=hub_root,
                start_year=args.start_year,
                emit_start_date=args.emit_start,
                hot_year=eff_hot_year,
                log_fn=log_fn,
            )
            if args.update_manifest and res.get("ok"):
                m = build_manifest(hub_root, preserve_existing=True, write=True, hot_year=eff_hot_year)
                res["manifest_sha256"] = m.get("manifest_sha256")
            _emit(res, as_json=as_json)
            return 0 if res.get("ok") else 1
        if args.micro_5m_cmd == "sync":
            res = sync_micro_5m(
                hub_root=hub_root,
                bronze_dir=args.bronze_dir,
                start_date=args.start_date,
                end_date=args.end_date,
                providers=args.providers,
                ssh_host=args.ssh_host,
                win_python=args.win_python,
                hot_year=eff_hot_year,
                min_daily_stocks=args.min_daily_stocks,
                update_manifest=args.update_manifest,
            )
            _emit(res, as_json=as_json)
            return 0 if res.get("ok") else 1
        res = sync_micro_5m_from_xtdata(
            hub_root=hub_root,
            bronze_dir=args.bronze_dir,
            start_date=args.start_date,
            end_date=args.end_date,
            ssh_host=args.ssh_host,
            win_python=args.win_python,
            hot_year=eff_hot_year,
            min_daily_stocks=args.min_daily_stocks,
            update_manifest=args.update_manifest,
        )
        _emit(res, as_json=as_json)
        return 0 if res.get("ok") else 1

    if args.command == "etf-5m":
        from cn_data_hub.v2.etf_nav_5m import bootstrap_etf_5m_daily, sync_etf_nav_5m

        eff_hot_year = args.hot_year if args.hot_year is not None else default_hot_year(hub_root)
        if args.etf_5m_cmd == "bootstrap":
            res = bootstrap_etf_5m_daily(
                hub_root=hub_root,
                bronze_etf_5m_dir=args.bronze_dir,
                start_date=args.start_date,
                end_date=args.end_date,
                providers_5m=args.providers,
                hot_year=eff_hot_year,
                update_manifest=not args.no_manifest,
            )
            _emit(res, as_json=as_json)
            return 0 if res.get("ok") else 1
        res = sync_etf_nav_5m(
            hub_root=hub_root,
            bronze_etf_5m_dir=args.bronze_dir,
            target_date=args.target_date,
            lookback_days=args.lookback_days,
            providers_5m=args.providers,
            hot_year=eff_hot_year,
            update_manifest=args.update_manifest,
        )
        _emit(res, as_json=as_json)
        return 0 if res.get("ok") else 1

    if args.command == "seal-year":
        res = seal_year_shards(
            hub_root,
            year=args.year,
            update_manifest=not args.no_manifest,
        )
        _emit(res, as_json=as_json)
        return 0 if res.get("ok") else 1

    if args.command == "sync-daily":
        res = run_sync_daily(
            hub_root,
            target_date=args.target_date,
            lookback_days=args.lookback_days,
            no_cloud=args.no_cloud,
            folder_name=args.folder_name,
            dry_run=args.dry_run,
            log_fn=log_fn,
            sync_micro_5m=True if args.with_micro_5m else None,
            micro_5m_providers=args.micro_5m_providers,
            bronze_5m_dir=args.bronze_5m_dir,
        )
        _emit(res, as_json=as_json, human_fn=_fmt_sync_daily)
        return 0 if res.get("ok") else 1

    parser.print_help()
    return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
