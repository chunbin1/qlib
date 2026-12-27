"""Unified US Data Hub (`us_data_hub/v1`) — Silver/Gold Store, Compatibility Views & Private Google Drive Mirror.

Consolidates canonical US training & inference artifacts from:
- `~/.qlib/us_apex_cache/`      -> `silver/{bars_wide,intraday,news,regime}/` & `gold/us_apex/`
- `~/.qlib/us_centurion_cache/` -> `gold/us_centurion/`
- `~/.qlib/us_supercore_cache/` -> `gold/us_supercore/`

Zero-disruption compatibility:
- NEVER deletes or mutates legacy `~/.qlib/us_apex_cache/` or `~/.qlib/us_centurion_cache/`.
- Maintains `views/{us_apex_cache,us_centurion_cache,us_supercore_cache}/` compatibility symlinks inside `us_hub_v1`.
- Maintains `manifest.json` (SHA-256, `latest_trade_date`, `n_symbols`, `total_mb`) and
  `gdrive_sync_state.json` (private Google Drive folder `qlib_us_hub_v1`, zero public sharing).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import os
from pathlib import Path
import shutil
import time
from typing import Any, Callable, Sequence

import pyarrow.parquet as pq

from cn_data_hub.io import StoreLock, load_json, save_json_atomic
from cn_data_hub.v2.cloud import (
    GDRIVE_AUTH_REMEDIATION,
    GDriveAuthError,
    GDriveClient,
    GDriveError,
    compute_sha256,
)

SCHEMA_VERSION = "us_hub_v1.manifest.v1"
DEFAULT_US_HUB_ROOT = Path(
    os.environ.get("CBQ_US_HUB_ROOT", str(Path.home() / ".qlib" / "us_hub_v1"))
).expanduser()
DEFAULT_US_GDRIVE_FOLDER = "qlib_us_hub_v1"
LEGACY_APEX_CACHE = Path("~/.qlib/us_apex_cache").expanduser()
LEGACY_CENTURION_CACHE = Path("~/.qlib/us_centurion_cache").expanduser()
LEGACY_SUPERCORE_CACHE = Path("~/.qlib/us_supercore_cache").expanduser()

# Canonical mapping: (source_domain, filename) -> relative path inside us_hub_v1
APEX_FILE_MAP: dict[str, str] = {
    "wide_open.parquet": "silver/bars_wide/wide_open.parquet",
    "wide_high.parquet": "silver/bars_wide/wide_high.parquet",
    "wide_low.parquet": "silver/bars_wide/wide_low.parquet",
    "wide_close.parquet": "silver/bars_wide/wide_close.parquet",
    "wide_vol.parquet": "silver/bars_wide/wide_vol.parquet",
    "wide_spx_mask.parquet": "silver/bars_wide/wide_spx_mask.parquet",
    "wide_ndx_mask.parquet": "silver/bars_wide/wide_ndx_mask.parquet",
    "wide_univ_mask.parquet": "silver/bars_wide/wide_univ_mask.parquet",
    "micro_5m.parquet": "silver/intraday/micro_5m.parquet",
    "clean_news_for_finbert.parquet": "silver/news/clean_news_for_finbert.parquet",
    "finbert_scored.parquet": "silver/news/finbert_scored.parquet",
    "market_state.parquet": "silver/regime/market_state.parquet",
    "us_apex_panel.parquet": "gold/us_apex/us_apex_panel.parquet",
    "pred_monotone_trees.parquet": "gold/us_apex/pred_monotone_trees.parquet",
    "pred_master_gate.parquet": "gold/us_apex/pred_master_gate.parquet",
    "pred_dual_trees.parquet": "gold/us_apex/pred_dual_trees.parquet",
    "pred_trees_h10.parquet": "gold/us_apex/pred_trees_h10.parquet",
    "pred_trees_h20.parquet": "gold/us_apex/pred_trees_h20.parquet",
    "latest_recommendation.json": "gold/us_apex/latest_recommendation.json",
    # Optional Stage-3 orthogonal shards (100% backward compatible; skipped gracefully when absent)
    "market_opt_iv_d1.parquet": "silver/regime/market_opt_iv_d1.parquet",
    "stage3_orthogonal_panel.parquet": "silver/fundamentals/stage3_orthogonal_panel.parquet",
    "pred_opt_iv.parquet": "gold/us_apex/pred_opt_iv.parquet",
}

CENTURION_FILE_MAP: dict[str, str] = {
    "intraday_event_panel.parquet": "gold/us_centurion/intraday_event_panel.parquet",
    "daily_short_horizon_panel.parquet": "gold/us_centurion/daily_short_horizon_panel.parquet",
    "centurion_intraday_signals.parquet": "gold/us_centurion/centurion_intraday_signals.parquet",
    "centurion_ultra_daily.parquet": "gold/us_centurion/centurion_ultra_daily.parquet",
    "vanguard_intraday_signals.parquet": "gold/us_centurion/vanguard_intraday_signals.parquet",
    "vanguard_model_meta.json": "gold/us_centurion/vanguard_model_meta.json",
    "vanguard_preds_wf.parquet": "gold/us_centurion/vanguard_preds_wf.parquet",
    "preds_intraday_wf.parquet": "gold/us_centurion/preds_intraday_wf.parquet",
    "preds_short_wf.parquet": "gold/us_centurion/preds_short_wf.parquet",
    "pit_audit_report.json": "gold/us_centurion/pit_audit_report.json",
    "centurion_model_meta.json": "gold/us_centurion/centurion_model_meta.json",
    "live_post_close_status.json": "gold/us_centurion/live_post_close_status.json",
    "live_morning_signals.json": "gold/us_centurion/live_morning_signals.json",
    "live_centurion_morning_signals.json": "gold/us_centurion/live_centurion_morning_signals.json",
    "live_vanguard_morning_signals.json": "gold/us_centurion/live_vanguard_morning_signals.json",
    "live_vanguard_short_morning_signals.json": "gold/us_centurion/live_vanguard_short_morning_signals.json",
}

SUPERCORE_FILE_MAP: dict[str, str] = {
    "supercore_overnight_signals.parquet": "gold/us_supercore/supercore_overnight_signals.parquet",
    "supercore_fundamental_signals.parquet": "gold/us_supercore/supercore_fundamental_signals.parquet",
    "supercore_supply_chain_map.json": "gold/us_supercore/supercore_supply_chain_map.json",
    "supercore_dynamic_signals.parquet": "gold/us_supercore/supercore_dynamic_signals.parquet",
    "supercore_dynamic_anchors.parquet": "gold/us_supercore/supercore_dynamic_anchors.parquet",
    "supercore_dynamic_map.json": "gold/us_supercore/supercore_dynamic_map.json",
    "supercore_macro_gate_d1.parquet": "gold/us_supercore/supercore_macro_gate_d1.parquet",
    "supercore_intraday_be_signals.parquet": "gold/us_supercore/supercore_intraday_be_signals.parquet",
    "supercore_v25_short_signals.parquet": "gold/us_supercore/supercore_v25_short_signals.parquet",
    "supercore_model_meta.json": "gold/us_supercore/supercore_model_meta.json",
    "supercore_refresh_status.json": "gold/us_supercore/supercore_refresh_status.json",
    "supercore_stage5_signals.parquet": "gold/us_supercore/supercore_stage5_signals.parquet",
    "supercore_stage5_regime_d1.parquet": "gold/us_supercore/supercore_stage5_regime_d1.parquet",
    "supercore_stage5_meta.json": "gold/us_supercore/supercore_stage5_meta.json",
}

SCAN_LAYERS: tuple[str, ...] = ("silver", "gold")
_DATE_COL_CANDIDATES: tuple[str, ...] = ("date", "d", "trade_date", "datetime", "timestamp")


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _format_date(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, dt.datetime):
        return val.strftime("%Y-%m-%d")
    if isinstance(val, dt.date):
        return val.isoformat()
    s = str(val).strip()
    if not s or s.lower() in ("nat", "none", "nan"):
        return None
    if len(s) == 8 and s.isdigit():
        return f"{s[:4]}-{s[4:6]}-{s[6:8]}"
    if len(s) >= 10 and s[4] == "-" and s[7] == "-":
        return s[:10]
    return None


def _inspect_parquet(path: Path) -> tuple[int | None, str | None, str | None, int | None]:
    """Return ``(row_count, min_date, max_date, n_cols)`` via Parquet footer metadata."""
    try:
        pf = pq.ParquetFile(path)
    except (OSError, ValueError, pq.lib.ArrowException):
        return None, None, None, None
    meta = pf.metadata
    row_count = int(meta.num_rows) if meta is not None else None
    names = list(pf.schema_arrow.names)
    n_cols = len(names)
    if not row_count:
        return row_count, None, None, n_cols

    # Check explicit date column or pandas DatetimeIndex column
    col_idx: int | None = None
    col_name: str | None = None
    lower_map = {n.lower(): (i, n) for i, n in enumerate(names)}
    for cand in (*_DATE_COL_CANDIDATES, "__index_level_0__"):
        if cand in lower_map:
            col_idx, col_name = lower_map[cand]
            break

    if col_idx is None or col_name is None:
        return row_count, None, None, n_cols

    mins: list[str] = []
    maxs: list[str] = []
    if meta is not None and meta.num_row_groups > 0:
        for rg_i in range(meta.num_row_groups):
            st = meta.row_group(rg_i).column(col_idx).statistics
            if st is not None and st.has_min_max:
                mn = _format_date(st.min)
                mx = _format_date(st.max)
                if mn:
                    mins.append(mn)
                if mx:
                    maxs.append(mx)
    if mins and maxs:
        return row_count, min(mins), max(maxs), n_cols
    return row_count, None, None, n_cols


def _copy_if_changed(src: Path, dst: Path) -> bool:
    """Atomically copy ``src`` to ``dst`` only when size or SHA-256 differs and ``dst`` is not newer. Returns True if copied."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file():
        if src.resolve() == dst.resolve():
            return False
        src_st = src.stat()
        dst_st = dst.stat()
        if dst_st.st_mtime_ns > src_st.st_mtime_ns:
            return False
        if int(dst_st.st_size) == int(src_st.st_size) and compute_sha256(src) == compute_sha256(dst):
            return False
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return True


def _refresh_compat_views(hub_root: Path) -> None:
    """Create/update ``views/{us_apex_cache,us_centurion_cache,us_supercore_cache}/`` symlinks to canonical hub files."""
    for view_name, mapping in (
        ("us_apex_cache", APEX_FILE_MAP),
        ("us_centurion_cache", CENTURION_FILE_MAP),
        ("us_supercore_cache", SUPERCORE_FILE_MAP),
    ):
        if view_name == "us_supercore_cache":
            # Only create us_supercore_cache view dir when at least one supercore gold or view file exists
            has_any = any((hub_root / rel_target).is_file() for rel_target in mapping.values())
            vdir_chk = hub_root / "views" / view_name
            if not has_any and not vdir_chk.is_dir():
                continue
        vdir = hub_root / "views" / view_name
        vdir.mkdir(parents=True, exist_ok=True)
        for fname, rel_target in mapping.items():
            target = hub_root / rel_target
            link = vdir / fname
            if link.exists() and not link.is_symlink() and link.is_file():
                _copy_if_changed(link, target)
            if not target.is_file():
                continue
            rel_link = os.path.relpath(target, vdir)
            if link.is_symlink():
                if os.readlink(link) == rel_link:
                    continue
                link.unlink()
            elif link.exists():
                link.unlink()
            os.symlink(rel_link, link)


def _discover_us_files(hub_root: Path) -> list[Path]:
    found: list[Path] = []
    for layer in SCAN_LAYERS:
        ldir = hub_root / layer
        if not ldir.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(ldir):
            dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
            for fn in sorted(filenames):
                if fn.startswith(".") or ".tmp." in fn or fn.endswith(".lock"):
                    continue
                if fn.endswith((".parquet", ".json")):
                    found.append(Path(dirpath) / fn)
    found.sort(key=lambda p: p.relative_to(hub_root).as_posix())
    return found


def compute_us_manifest_sha256(shards: Sequence[dict[str, Any]]) -> str:
    h = hashlib.sha256()
    for s in sorted(shards, key=lambda x: str(x["rel_path"])):
        h.update(f"{s['rel_path']}:{s['sha256']}:{int(s['size_bytes'])}\n".encode("utf-8"))
    return h.hexdigest()


def build_us_manifest(
    hub_root: Path | str = DEFAULT_US_HUB_ROOT,
    *,
    write: bool = True,
    gdrive_folder_name: str = DEFAULT_US_GDRIVE_FOLDER,
) -> dict[str, Any]:
    """Scan ``hub_root/{silver,gold}`` and write canonical ``manifest.json``."""
    root = Path(hub_root).expanduser().resolve()
    mpath = root / "manifest.json"
    sync_state = load_json(root / "gdrive_sync_state.json", default={})
    synced_files = sync_state.get("files", {}) if isinstance(sync_state, dict) else {}

    files = _discover_us_files(root)
    shards: list[dict[str, Any]] = []
    total_bytes = 0
    latest_dates: list[str] = []
    n_symbols = 0

    for fp in files:
        rel_path = fp.relative_to(root).as_posix()
        parts = Path(rel_path).parts
        layer = parts[0] if parts else "other"
        group = "/".join(parts[1:-1]) if len(parts) >= 3 else layer
        st = fp.stat()
        size_bytes = int(st.st_size)
        sha = compute_sha256(fp)
        row_count: int | None = None
        min_date: str | None = None
        max_date: str | None = None
        if fp.suffix == ".parquet":
            row_count, min_date, max_date, n_cols = _inspect_parquet(fp)
            if rel_path == "silver/bars_wide/wide_close.parquet" and n_cols:
                # wide_close columns are ticker symbols (minus optional index col)
                n_symbols = max(0, int(n_cols) - 1)
            if max_date and rel_path in (
                "silver/bars_wide/wide_close.parquet",
                "gold/us_apex/us_apex_panel.parquet",
                "gold/us_centurion/centurion_ultra_daily.parquet",
                "gold/us_supercore/supercore_overnight_signals.parquet",
            ):
                latest_dates.append(max_date)

        rem = synced_files.get(rel_path, {}) if isinstance(synced_files, dict) else {}
        shards.append(
            {
                "rel_path": rel_path,
                "layer": layer,
                "group": group,
                "size_bytes": size_bytes,
                "sha256": sha,
                "row_count": row_count,
                "min_date": min_date,
                "max_date": max_date,
                "mtime_utc": dt.datetime.fromtimestamp(st.st_mtime, tz=dt.timezone.utc).strftime(
                    "%Y-%m-%dT%H:%M:%SZ"
                ),
                "gdrive_file_id": rem.get("gdrive_file_id"),
                "gdrive_sha256": rem.get("sha256"),
            }
        )
        total_bytes += size_bytes

    latest_trade_date = max(latest_dates) if latest_dates else None
    manifest_sha256 = compute_us_manifest_sha256(shards)
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": _utc_now(),
        "hub_root": str(root),
        "gdrive_folder_name": gdrive_folder_name,
        "manifest_sha256": manifest_sha256,
        "latest_trade_date": latest_trade_date,
        "n_symbols": n_symbols,
        "total_shards": len(shards),
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "shards": shards,
    }
    if write:
        save_json_atomic(mpath, manifest, indent=2)
    return manifest


def build_us_hub(
    hub_root: Path | str = DEFAULT_US_HUB_ROOT,
    *,
    apex_cache: Path | str = LEGACY_APEX_CACHE,
    centurion_cache: Path | str = LEGACY_CENTURION_CACHE,
    supercore_cache: Path | str | None = None,
    use_lock: bool = True,
) -> dict[str, Any]:
    """Consolidate US Apex, US Centurion & US SuperCore datasets into ``hub_root`` (zero legacy disruption)."""
    t0 = time.monotonic()
    root = Path(hub_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    apex_dir = Path(apex_cache).expanduser()
    cent_dir = Path(centurion_cache).expanduser()
    if supercore_cache is not None:
        sc_dir: Path | None = Path(supercore_cache).expanduser()
    elif apex_dir == LEGACY_APEX_CACHE and cent_dir == LEGACY_CENTURION_CACHE:
        sc_dir = LEGACY_SUPERCORE_CACHE
    else:
        sc_dir = None

    def _work() -> dict[str, Any]:
        copied: list[str] = []
        skipped: list[str] = []
        missing_src: list[str] = []

        # Promote any regular (non-symlink) files freshly written into views/ into gold/
        # before legacy copy, so newer files in views/ are never orphaned or clobbered by stale legacy.
        for view_name, mapping in (
            ("us_apex_cache", APEX_FILE_MAP),
            ("us_centurion_cache", CENTURION_FILE_MAP),
            ("us_supercore_cache", SUPERCORE_FILE_MAP),
        ):
            vdir = root / "views" / view_name
            if not vdir.is_dir():
                continue
            for fname, rel_dst in mapping.items():
                vfp = vdir / fname
                if vfp.exists() and not vfp.is_symlink() and vfp.is_file():
                    if _copy_if_changed(vfp, root / rel_dst):
                        copied.append(rel_dst)

        src_mappings: list[tuple[Path, dict[str, str], bool]] = [
            (apex_dir, APEX_FILE_MAP, True),
            (cent_dir, CENTURION_FILE_MAP, True),
        ]
        if sc_dir is not None and sc_dir.is_dir():
            src_mappings.append((sc_dir, SUPERCORE_FILE_MAP, False))

        for src_dir, mapping, track_missing in src_mappings:
            for fname, rel_dst in mapping.items():
                src_fp = src_dir / fname
                if not src_fp.is_file():
                    if track_missing and not (root / rel_dst).is_file():
                        missing_src.append(rel_dst)
                    continue
                if _copy_if_changed(src_fp, root / rel_dst):
                    copied.append(rel_dst)
                else:
                    skipped.append(rel_dst)

        _refresh_compat_views(root)
        manifest = build_us_manifest(root, write=True)
        return {
            "ok": True,
            "hub_root": str(root),
            "manifest_sha256": manifest["manifest_sha256"],
            "latest_trade_date": manifest["latest_trade_date"],
            "n_symbols": manifest["n_symbols"],
            "total_shards": manifest["total_shards"],
            "total_mb": manifest["total_mb"],
            "copied_count": len(copied),
            "skipped_count": len(skipped),
            "missing_sources": missing_src,
            "elapsed_sec": round(time.monotonic() - t0, 3),
        }

    if use_lock:
        with StoreLock(root):
            return _work()
    return _work()


def verify_us_manifest(hub_root: Path | str = DEFAULT_US_HUB_ROOT) -> dict[str, Any]:
    """Verify every shard in ``hub_root/manifest.json`` against disk size and SHA-256."""
    root = Path(hub_root).expanduser().resolve()
    mpath = root / "manifest.json"
    if not mpath.is_file():
        return {"ok": False, "error": f"Manifest not found: {mpath}", "total_shards": 0, "verified_count": 0}
    manifest = load_json(mpath, default={})
    shards = manifest.get("shards", []) if isinstance(manifest, dict) else []

    missing: list[str] = []
    size_mismatch: list[str] = []
    sha_mismatch: list[str] = []
    verified = 0
    for s in shards:
        rp = str(s["rel_path"])
        fp = root / rp
        if not fp.is_file():
            missing.append(rp)
            continue
        if int(fp.stat().st_size) != int(s["size_bytes"]):
            size_mismatch.append(rp)
            continue
        if compute_sha256(fp) != str(s["sha256"]):
            sha_mismatch.append(rp)
            continue
        verified += 1

    fp_ok = manifest.get("manifest_sha256") == compute_us_manifest_sha256(shards)
    return {
        "ok": not missing and not size_mismatch and not sha_mismatch and fp_ok,
        "hub_root": str(root),
        "manifest_sha256": manifest.get("manifest_sha256"),
        "fingerprint_ok": fp_ok,
        "total_shards": len(shards),
        "verified_count": verified,
        "missing": missing,
        "size_mismatch": size_mismatch,
        "sha256_mismatch": sha_mismatch,
    }


def _is_folder_item(item: dict[str, Any]) -> bool:
    mt = str(item.get("mimeType") or item.get("mime_type") or item.get("type") or "").lower()
    return mt == "application/vnd.google-apps.folder" or mt == "folder"


def push_us_hub_to_gdrive(
    hub_root: Path | str = DEFAULT_US_HUB_ROOT,
    *,
    folder_name: str = DEFAULT_US_GDRIVE_FOLDER,
    client: GDriveClient | None = None,
    force: bool = False,
    dry_run: bool = False,
    use_lock: bool = True,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Incrementally push ``hub_root/{silver,gold}`` + ``manifest.json`` to private Drive ``qlib_us_hub_v1``."""
    t0 = time.monotonic()
    root = Path(hub_root).expanduser().resolve()
    state_path = root / "gdrive_sync_state.json"
    drv = client or GDriveClient(log_fn=log_fn)

    def _work() -> dict[str, Any]:
        manifest = build_us_manifest(root, write=not dry_run, gdrive_folder_name=folder_name)
        state = load_json(state_path, default={})
        if not isinstance(state, dict):
            state = {}
        files_state: dict[str, dict[str, Any]] = dict(state.get("files") or {})
        folders_cache: dict[str, str] = dict(state.get("folders") or {})
        listed_cache: dict[str, dict[str, dict[str, Any]]] = {}

        def _list_children(fid: str) -> dict[str, dict[str, Any]]:
            if fid not in listed_cache:
                items = drv.list_folder(fid)
                listed_cache[fid] = {str(it.get("name", "")): it for it in items if it.get("name")}
            return listed_cache[fid]

        def _ensure_root() -> str:
            cached = state.get("root_folder_id") or folders_cache.get("")
            if cached:
                folders_cache[""] = str(cached)
                return str(cached)
            hits = drv.search_folder(folder_name)
            if hits:
                fid = str(hits[0]["id"])
            elif dry_run:
                return "<dry-run-root>"
            else:
                fid = drv.mkdir(folder_name)
            state["root_folder_id"] = fid
            folders_cache[""] = fid
            return fid

        def _ensure_rel_dir(rel_dir: str, root_id: str) -> str:
            rel_dir = rel_dir.strip("/")
            if not rel_dir:
                return root_id
            if rel_dir in folders_cache:
                return folders_cache[rel_dir]
            cur_rel = ""
            parent_id = root_id
            for part in rel_dir.split("/"):
                cur_rel = f"{cur_rel}/{part}" if cur_rel else part
                if cur_rel in folders_cache:
                    parent_id = folders_cache[cur_rel]
                    continue
                if dry_run and parent_id.startswith("<dry-run"):
                    fid = f"<dry-run:{cur_rel}>"
                else:
                    children = _list_children(parent_id)
                    hit = children.get(part)
                    if hit and _is_folder_item(hit) and hit.get("id"):
                        fid = str(hit["id"])
                    elif dry_run:
                        fid = f"<dry-run:{cur_rel}>"
                    else:
                        fid = drv.mkdir(part, parent_id=parent_id)
                        listed_cache.setdefault(parent_id, {})[part] = {
                            "id": fid,
                            "name": part,
                            "mimeType": "application/vnd.google-apps.folder",
                        }
                folders_cache[cur_rel] = fid
                parent_id = fid
            return parent_id

        shards = manifest.get("shards", [])
        pending: list[dict[str, Any]] = []
        skipped: list[str] = []
        bytes_skipped = 0

        for s in shards:
            rp = str(s["rel_path"])
            prev = files_state.get(rp, {})
            if (
                not force
                and prev.get("gdrive_file_id")
                and prev.get("sha256") == s["sha256"]
            ):
                skipped.append(rp)
                bytes_skipped += int(s["size_bytes"])
            else:
                pending.append(s)

        manifest_needs_sync = (
            force
            or not state.get("manifest_file_id")
            or state.get("manifest_sha256") != manifest.get("manifest_sha256")
            or bool(pending)
        )

        if not pending and not manifest_needs_sync:
            return {
                "ok": True,
                "dry_run": dry_run,
                "folder_name": folder_name,
                "root_folder_id": state.get("root_folder_id"),
                "manifest_file_id": state.get("manifest_file_id"),
                "manifest_sha256": manifest.get("manifest_sha256"),
                "total_shards": len(shards),
                "synced_shards": len(skipped),
                "uploaded": [],
                "updated": [],
                "skipped": skipped,
                "bytes_transferred": 0,
                "bytes_skipped": bytes_skipped,
                "gdrive_calls": drv.call_count,
                "gdrive_retries": drv.retry_count,
                "elapsed_sec": round(time.monotonic() - t0, 3),
            }

        root_id = _ensure_root()
        uploaded: list[str] = []
        updated: list[str] = []
        bytes_transferred = 0

        def _save_state() -> None:
            synced_cnt = sum(
                1
                for item in shards
                if files_state.get(str(item["rel_path"]), {}).get("gdrive_file_id")
                and files_state.get(str(item["rel_path"]), {}).get("sha256") == item["sha256"]
            )
            synced_b = sum(
                int(item["size_bytes"])
                for item in shards
                if files_state.get(str(item["rel_path"]), {}).get("gdrive_file_id")
                and files_state.get(str(item["rel_path"]), {}).get("sha256") == item["sha256"]
            )
            new_state = {
                "folder_name": folder_name,
                "root_folder_id": state.get("root_folder_id"),
                "manifest_file_id": state.get("manifest_file_id"),
                "manifest_sha256": state.get("manifest_sha256"),
                "total_shards": len(shards),
                "synced_shards": synced_cnt,
                "synced_bytes": synced_b,
                "synced_mb": round(synced_b / (1024 * 1024), 2),
                "last_sync_utc": _utc_now(),
                "folders": dict(folders_cache),
                "files": files_state,
            }
            save_json_atomic(state_path, new_state, indent=2)

        for s in pending:
            rp = str(s["rel_path"])
            local_fp = root / rp
            parent_rel = Path(rp).parent.as_posix()
            if parent_rel == ".":
                parent_rel = ""
            parent_id = _ensure_rel_dir(parent_rel, root_id)

            prev_fid = files_state.get(rp, {}).get("gdrive_file_id")
            if not prev_fid and not dry_run:
                children = _list_children(parent_id)
                hit = children.get(local_fp.name)
                if hit and not _is_folder_item(hit) and hit.get("id"):
                    prev_fid = str(hit["id"])

            if dry_run:
                (updated if prev_fid else uploaded).append(rp)
                bytes_transferred += int(s["size_bytes"])
                continue

            if prev_fid:
                if log_fn:
                    log_fn(f"[us-gdrive] update {rp} ({int(s['size_bytes'])/1e6:.2f} MB)")
                fid = drv.update(str(prev_fid), local_fp)
                updated.append(rp)
            else:
                if log_fn:
                    log_fn(f"[us-gdrive] upload {rp} ({int(s['size_bytes'])/1e6:.2f} MB)")
                fid = drv.upload(local_fp, parent_id=parent_id)
                uploaded.append(rp)
                listed_cache.setdefault(parent_id, {})[local_fp.name] = {
                    "id": fid,
                    "name": local_fp.name,
                }

            files_state[rp] = {
                "gdrive_file_id": fid,
                "sha256": s["sha256"],
                "size_bytes": int(s["size_bytes"]),
                "updated_at": _utc_now(),
            }
            bytes_transferred += int(s["size_bytes"])
            _save_state()

        if manifest_needs_sync and not dry_run:
            # Refresh manifest.json with updated gdrive_file_ids before uploading
            manifest = build_us_manifest(root, write=True, gdrive_folder_name=folder_name)
            mpath = root / "manifest.json"
            mfid = state.get("manifest_file_id")
            if not mfid:
                root_children = _list_children(root_id)
                mhit = root_children.get("manifest.json")
                if mhit and not _is_folder_item(mhit) and mhit.get("id"):
                    mfid = str(mhit["id"])
            if mfid:
                mfid = drv.update(str(mfid), mpath, mime_type="application/json")
            else:
                mfid = drv.upload(mpath, parent_id=root_id, mime_type="application/json")
            state["manifest_file_id"] = mfid
            state["manifest_sha256"] = manifest.get("manifest_sha256")
            _save_state()

        final_synced = len(skipped) + len(uploaded) + len(updated)
        return {
            "ok": True,
            "dry_run": dry_run,
            "folder_name": folder_name,
            "root_folder_id": state.get("root_folder_id"),
            "manifest_file_id": state.get("manifest_file_id"),
            "manifest_sha256": manifest.get("manifest_sha256"),
            "total_shards": len(shards),
            "synced_shards": final_synced,
            "uploaded": uploaded,
            "updated": updated,
            "skipped": skipped,
            "bytes_transferred": bytes_transferred,
            "bytes_skipped": bytes_skipped,
            "gdrive_calls": drv.call_count,
            "gdrive_retries": drv.retry_count,
            "elapsed_sec": round(time.monotonic() - t0, 3),
        }

    if use_lock and not dry_run:
        with StoreLock(root):
            return _work()
    return _work()


def sync_daily_us_hub(
    hub_root: Path | str = DEFAULT_US_HUB_ROOT,
    *,
    apex_cache: Path | str = LEGACY_APEX_CACHE,
    centurion_cache: Path | str = LEGACY_CENTURION_CACHE,
    supercore_cache: Path | str | None = None,
    push_cloud: bool = False,
    dry_run: bool = False,
    client: GDriveClient | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Incrementally sync latest US Apex, Centurion & SuperCore artifacts into ``us_hub_v1`` and optionally push to Drive."""
    build_res = build_us_hub(
        hub_root,
        apex_cache=apex_cache,
        centurion_cache=centurion_cache,
        supercore_cache=supercore_cache,
        use_lock=True,
    )
    verify_res = verify_us_manifest(hub_root)
    root_resolved = Path(hub_root).expanduser().resolve()
    views_ready = {
        "us_apex_cache": (
            root_resolved / "views" / "us_apex_cache" / "pred_monotone_trees.parquet"
        ).is_file(),
        "us_centurion_cache": (
            root_resolved / "views" / "us_centurion_cache" / "centurion_ultra_daily.parquet"
        ).is_file(),
    }
    sc_ready = (
        root_resolved / "views" / "us_supercore_cache" / "supercore_overnight_signals.parquet"
    ).is_file()
    if supercore_cache is not None or sc_ready:
        views_ready["us_supercore_cache"] = sc_ready
    local_ok = bool(build_res.get("ok") and verify_res.get("ok"))
    cloud_res: dict[str, Any] | None = None
    if push_cloud and local_ok:
        eff_client = client or GDriveClient(log_fn=log_fn)
        try:
            cloud_res = push_us_hub_to_gdrive(
                hub_root,
                client=eff_client,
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
                "skipped": [],
                "gdrive_calls": eff_client.call_count,
                "gdrive_retries": eff_client.retry_count,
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
                "skipped": [],
                "gdrive_calls": eff_client.call_count,
                "gdrive_retries": eff_client.retry_count,
            }

    cloud_ok: bool | None = None if cloud_res is None else bool(cloud_res.get("ok"))
    ok = bool(local_ok and (cloud_ok is not False))
    if not local_ok:
        status = "error"
        err_msg: str | None = (
            str(verify_res.get("error") or build_res.get("error") or "").strip()
            or "US Hub v1 local build or manifest verification failed"
        )
    elif cloud_ok is False and isinstance(cloud_res, dict):
        status = "cloud_auth_required" if cloud_res.get("auth_error") else "partial"
        raw_cerr = str(cloud_res.get("error") or "Google Drive cloud push failed").strip()
        rem = str(cloud_res.get("remediation") or "").strip()
        err_msg = f"{raw_cerr} | {rem}" if rem else raw_cerr
    else:
        status = "ok"
        err_msg = None

    cloud_error = (
        str(cloud_res.get("error")).strip()
        if isinstance(cloud_res, dict) and cloud_ok is False and cloud_res.get("error")
        else None
    )
    cloud_error_code = (
        str(cloud_res.get("error_code")).strip()
        if isinstance(cloud_res, dict) and cloud_ok is False and cloud_res.get("error_code")
        else None
    )
    remediation = (
        str(cloud_res.get("remediation")).strip()
        if isinstance(cloud_res, dict) and cloud_res.get("remediation")
        else None
    )

    return {
        "ok": ok,
        "local_ok": local_ok,
        "cloud_ok": cloud_ok,
        "status": status,
        "hub_root": str(root_resolved),
        "latest_trade_date": build_res.get("latest_trade_date"),
        "manifest_sha256": build_res.get("manifest_sha256"),
        "views_ready": views_ready,
        "cloud_error": cloud_error,
        "cloud_error_code": cloud_error_code,
        "remediation": remediation,
        "error": err_msg,
        "steps": {
            "build": build_res,
            "verify": verify_res,
            "cloud": cloud_res,
        },
    }


def collect_us_hub_status(hub_root: Path | str = DEFAULT_US_HUB_ROOT) -> dict[str, Any]:
    """Return structured status summary for `python -m us_data_hub.v1.cli status --json`."""
    root = Path(hub_root).expanduser().resolve()
    mpath = root / "manifest.json"
    spath = root / "gdrive_sync_state.json"
    m = load_json(mpath, default={}) if mpath.is_file() else {}
    st = load_json(spath, default={}) if spath.is_file() else {}

    return {
        "ok": True,
        "hub_exists": mpath.is_file(),
        "hub_root": str(root),
        "manifest_path": str(mpath),
        "manifest_sha256": m.get("manifest_sha256"),
        "latest_trade_date": m.get("latest_trade_date"),
        "n_symbols": m.get("n_symbols", 0),
        "total_shards": m.get("total_shards", 0),
        "total_bytes": m.get("total_bytes", 0),
        "total_mb": m.get("total_mb", 0.0),
        "generated_at_utc": m.get("generated_at_utc"),
        "gdrive": {
            "folder_name": st.get("folder_name", DEFAULT_US_GDRIVE_FOLDER),
            "root_folder_id": st.get("root_folder_id"),
            "manifest_file_id": st.get("manifest_file_id"),
            "synced_shards": st.get("synced_shards", 0),
            "total_shards": st.get("total_shards", m.get("total_shards", 0)),
            "synced_mb": st.get("synced_mb", 0.0),
            "last_sync_utc": st.get("last_sync_utc"),
        },
    }
