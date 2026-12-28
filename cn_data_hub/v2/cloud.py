"""Phase 3: Incremental SHA256 Manifest, Google Drive Cold/Hot Sync & Colab Fast-Pull SDK.

Design highlights:
- Zero ``import qlib`` dependency; pure stdlib + pyarrow + requests + websocket-client.
- Cold shards (``year=2019..2025.parquet``) upload ONCE (SHA256 match -> 0ms skip);
  daily runs only ``gdrive mutate update`` hot shards (``year=YYYY_ytd.parquet`` &
  mutable ledgers) plus ``manifests/manifest.json``.
- Built-in rate-limit exponential backoff + jitter (``8s, 20s, 45s, 75s, 125s``) plus
  request pacing & persistent local push cache (``.cloud_pushed_manifest.json``) for bare
  ``gdrive`` CLI calls against shared GCP project quota (``403 rateLimitExceeded``).
- Hard security guardrails: NEVER runs ``gdrive mutate share`` / ``trash`` /
  ``empty-trash``, NEVER logs ``COLAB_TOKEN`` or ``GDRIVE_ACCESS_TOKEN``, and NEVER
  deletes a Colab runtime (only cleans up its own kernel session).
- Dual-mode zero-popup Colab pull (``pull_into_colab``):
  - Mode A: Google internal backbone Drive v3 ``alt=media`` concurrent pull into
    ``/mnt/local-scratch/hub_v2/`` (150-300 MB/s) when a Drive access token is supplied.
  - Mode B: Delta Zstd sync that inspects remote ``/mnt/local-scratch/hub_v2/``
    SHA256 hashes first, skips all unchanged cold shards, optionally prunes columns
    with Zstd level 6 compression, transfers only delta shards concurrently, and
    verifies exact byte size + SHA256 on Colab disk.
"""

from __future__ import annotations

import base64
import concurrent.futures
import datetime as dt
import hashlib
import json
import os
import random
import re
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path
import shutil
from typing import Any, Callable, Mapping, Sequence

import pyarrow.parquet as pq
import requests

from cn_data_hub.io import StoreLock, load_json, save_json_atomic
from cn_data_hub.v2.contract import (
    DEFAULT_GDRIVE_FOLDER_NAME,
    default_hot_year,
    DEFAULT_HUB_ROOT as _CONTRACT_HUB_ROOT,
    FEATURE_GROUP_ALIASES,
    HUB_V2_VERSION,
    PARQUET_COMPRESSION,
    PARQUET_COMPRESSION_LEVEL,
    ShardEntry,
    classify_shard_tier,
    compute_file_sha256,
    inspect_parquet_shard,
    parse_shard_year,
)

try:
    import websocket as _websocket  # type: ignore[import-untyped]
except Exception:  # pragma: no cover - optional only if Colab kernel exec unused
    _websocket = None

SCHEMA_VERSION = HUB_V2_VERSION
DEFAULT_HUB_ROOT = Path(
    os.environ.get("CN_DATA_HUB_V2_ROOT", str(_CONTRACT_HUB_ROOT))
).expanduser()
DEFAULT_MANIFEST_REL = Path("manifests") / "manifest.json"
DEFAULT_CLOUD_STATE_REL = Path("manifests") / ".cloud_pushed_manifest.json"
DEFAULT_GDRIVE_FOLDER = DEFAULT_GDRIVE_FOLDER_NAME
DEFAULT_COLAB_SCRATCH_DIR = "/mnt/local-scratch/hub_v2"
FALLBACK_COLAB_DIR = "/content/hub_v2"
DEFAULT_RATE_LIMIT_BACKOFF_SEC: tuple[float, ...] = (8.0, 20.0, 45.0, 75.0, 125.0)
DEFAULT_GDRIVE_MIN_INTERVAL_SEC: float = 0.8
DEFAULT_GDRIVE_MUTATE_INTERVAL_SEC: float = 1.2
DEFAULT_GDRIVE_ADAPTIVE_MAX_INTERVAL_SEC: float = 5.0
SCAN_LAYERS: tuple[str, ...] = ("silver", "features", "features_u8")
DEFAULT_PULL_LAYERS: tuple[str, ...] = ("silver", "features")
TRACKED_SUFFIXES: tuple[str, ...] = (".parquet", ".json")

# Hard security guardrail: never expose user data publicly or destroy Drive trash.
FORBIDDEN_GDRIVE_OPS: frozenset[str] = frozenset(
    {"share", "empty-trash", "trash", "remove-permission"}
)

_FROZEN_YEAR_RE = re.compile(r"^year=(\d{4})\.parquet$")
_YTD_YEAR_RE = re.compile(r"^year=(\d{4})_ytd\.parquet$")
_ANY_YEAR_RE = re.compile(r"year=(\d{4})(?:_ytd)?\.parquet$")
_DATE_COL_CANDIDATES: tuple[str, ...] = ("date", "trade_date", "report_date", "first_notice_ts")

_RATE_LIMIT_PATTERNS: tuple[str, ...] = (
    "ratelimitexceeded",
    "rate_limit_exceeded",
    "userratelimitexceeded",
    "quota exceeded",
    "defaultperminuteperproject",
    "error 429",
    "http 429",
    "error 500",
    "error 502",
    "error 503",
    "error 504",
    "backenderror",
    "temporarily unavailable",
    "connection reset by peer",
    "timed out",
)

_AUTH_ERROR_PATTERNS: tuple[str, ...] = (
    "needs authentication",
    "no credentials found",
    "run gdrive auth login",
    "run 'gdrive auth login'",
    "gcli_access_token",
    "invalid_grant",
    "token expired",
    "token has been expired or revoked",
    "error 401",
    "http 401",
    "unauthenticated",
)

GDRIVE_AUTH_REMEDIATION = (
    "请在独立终端运行 'gdrive auth login' 完成持久化登录，"
    "或在 .env 配置 GCLI_ACCESS_TOKEN（及可选 GDRIVE_BIN），"
    "或在数据底座同步设置中关闭 cloud_push_enabled。"
)

_FALLBACK_GDRIVE_PATHS: tuple[Path, ...] = (
    Path("/opt/homebrew/bin/gdrive"),
    Path("/usr/local/bin/gdrive"),
    Path.home() / ".local" / "bin" / "gdrive",
    Path.home() / ".gemini" / "antigravity" / "bin" / "gdrive",
)


class GDriveError(RuntimeError):
    """Base error raised by bare ``gdrive`` CLI invocations."""


class GDriveAuthError(GDriveError):
    """Raised on non-retryable Google Drive authentication failures."""


class GDriveRateLimitError(GDriveError):
    """Raised when Google Drive rate-limit/transient retries are exhausted."""


class GDriveSecurityError(GDriveError):
    """Raised if forbidden/unsafe ``gdrive`` operations are requested."""


class CloudSyncError(RuntimeError):
    """Raised on manifest verification or Colab pull failures."""


# ---------------------------------------------------------------------------
# Hashing, Classification & Parquet Metadata Inspection
# ---------------------------------------------------------------------------
def compute_sha256(path: Path | str, *, chunk_size: int = 1024 * 1024) -> str:
    """Stream SHA-256 hex digest of a file using bounded memory."""
    return compute_file_sha256(path, chunk_size=chunk_size)


def classify_cold_or_hot(
    rel_path: str,
    *,
    hot_year: int | None = None,
    hub_root: Path | str | None = None,
) -> str:
    """Classify a shard relative path as ``'cold'`` (frozen historical) or ``'hot'`` (mutable/YTD)."""
    eff_hot_year = default_hot_year(hub_root) if hot_year is None else int(hot_year)
    return classify_shard_tier(rel_path, hot_year=eff_hot_year)


def extract_shard_year(rel_path: str) -> int | None:
    """Return integer year from ``year=YYYY[_ytd].parquet``, or None if unsharded."""
    parsed = parse_shard_year(rel_path)
    return parsed[0] if parsed is not None else None


def _format_date_scalar(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, dt.datetime):
        return val.strftime("%Y-%m-%d")
    if isinstance(val, dt.date):
        return val.isoformat()
    if isinstance(val, (bytes, bytearray)):
        val = val.decode("utf-8", errors="ignore")
    s = str(val).strip()
    if not s or s.lower() in ("nat", "none", "nan"):
        return None
    if len(s) == 8 and s.isdigit():
        return f"{s[:4]}-{s[4:6]}-{s[6:8]}"
    if len(s) >= 10 and s[4] == "-" and s[7] == "-":
        return s[:10]
    return s


def _extract_parquet_stats(path: Path) -> tuple[int | None, str | None, str | None]:
    """Read ``(row_count, min_date, max_date)`` via Parquet footer metadata first (O(row_groups))."""
    try:
        pf = pq.ParquetFile(path)
    except Exception:
        return None, None, None

    meta = pf.metadata
    row_count = int(meta.num_rows) if meta is not None else None
    if not row_count:
        return row_count, None, None

    arrow_schema = pf.schema_arrow
    col_name: str | None = None
    col_idx: int | None = None
    names_lower = {name.lower(): (idx, name) for idx, name in enumerate(arrow_schema.names)}
    for cand in _DATE_COL_CANDIDATES:
        if cand in names_lower:
            col_idx, col_name = names_lower[cand]
            break

    if col_name is None or col_idx is None:
        return row_count, None, None

    # Fast path: Parquet row-group statistics (zero column I/O)
    mins: list[str] = []
    maxs: list[str] = []
    if meta is not None and meta.num_row_groups > 0:
        all_have_stats = True
        for rg_idx in range(meta.num_row_groups):
            col_meta = meta.row_group(rg_idx).column(col_idx)
            stats = col_meta.statistics if col_meta is not None else None
            if stats is None or not stats.has_min_max:
                all_have_stats = False
                break
            dmin = _format_date_scalar(stats.min)
            dmax = _format_date_scalar(stats.max)
            if dmin is not None:
                mins.append(dmin)
            if dmax is not None:
                maxs.append(dmax)
        if all_have_stats and mins and maxs:
            return row_count, min(mins), max(maxs)

    # Fallback: read only the single date column
    try:
        table = pq.read_table(path, columns=[col_name])
        col = table.column(0).drop_null()
        if len(col) == 0:
            return row_count, None, None
        vals = [_format_date_scalar(v) for v in col.to_pylist()]
        clean = [v for v in vals if v is not None]
        if clean:
            return row_count, min(clean), max(clean)
    except Exception:
        pass
    return row_count, None, None


def _derive_layer_and_group(rel_path: str) -> tuple[str, str]:
    parts = Path(rel_path).parts
    if not parts:
        return "other", ""
    layer = parts[0] if parts[0] in SCAN_LAYERS else "other"
    if len(parts) >= 3:
        # e.g. features/fg_price_vol/year=2025.parquet -> group='fg_price_vol'
        # e.g. silver/bars_1d/equities/year=2025.parquet -> group='bars_1d/equities'
        group = "/".join(parts[1:-1])
    elif len(parts) == 2:
        group = Path(parts[1]).stem
    else:
        group = Path(parts[0]).stem
    return layer, group


def compute_manifest_fingerprint(entries: Sequence[dict[str, Any]]) -> str:
    """Compute canonical SHA-256 matching :meth:`HubManifest.compute_manifest_sha256`."""
    h = hashlib.sha256()
    for e in sorted(entries, key=lambda x: str(x["rel_path"])):
        line = f"{e['rel_path']}:{e['sha256']}:{int(e['size_bytes'])}\n"
        h.update(line.encode("utf-8"))
    return h.hexdigest()


def discover_hub_files(
    hub_root: Path | str,
    *,
    layers: Sequence[str] = SCAN_LAYERS,
) -> list[Path]:
    """Return sorted tracked shard files under ``hub_root/{silver,features}``."""
    root = Path(hub_root).expanduser().resolve()
    found: list[Path] = []
    for layer in layers:
        layer_dir = root / layer
        if not layer_dir.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(layer_dir):
            dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
            for fn in sorted(filenames):
                if fn.startswith(".") or ".tmp." in fn or fn.endswith(".lock"):
                    continue
                if not fn.endswith(TRACKED_SUFFIXES):
                    continue
                found.append(Path(dirpath) / fn)
    found.sort(key=lambda p: p.relative_to(root).as_posix())
    return found


def manifest_path_for(hub_root: Path | str, manifest_path: Path | str | None = None) -> Path:
    if manifest_path is not None:
        return Path(manifest_path).expanduser()
    return Path(hub_root).expanduser() / DEFAULT_MANIFEST_REL


def cloud_state_path_for(hub_root: Path | str, manifest_path: Path | str | None = None) -> Path:
    """Return local persistent cloud push state cache path sibling to ``manifest.json``."""
    mpath = manifest_path_for(hub_root, manifest_path)
    return mpath.parent / DEFAULT_CLOUD_STATE_REL.name


def load_cloud_pushed_state(state_path: Path | str) -> dict[str, Any]:
    """Load persisted local Google Drive push state cache (returns empty dict if absent)."""
    p = Path(state_path).expanduser()
    if not p.is_file():
        return {}
    loaded = load_json(p, default={})
    return loaded if isinstance(loaded, dict) else {}


def save_cloud_pushed_state(manifest: dict[str, Any], state_path: Path | str) -> Path:
    """Atomically persist Drive file IDs, synced SHA-256 hashes, and folder cache."""
    p = Path(state_path).expanduser()
    gdrive_meta = manifest.get("gdrive") if isinstance(manifest.get("gdrive"), dict) else {}
    pushed_shards: dict[str, dict[str, Any]] = {}
    for entry in manifest.get("shards", []):
        if not isinstance(entry, dict):
            continue
        rel_path = str(entry.get("rel_path") or "").strip()
        fid = entry.get("gdrive_file_id")
        gsha = entry.get("gdrive_sha256")
        if rel_path and (fid or gsha):
            pushed_shards[rel_path] = {
                "gdrive_file_id": fid,
                "gdrive_sha256": gsha,
                "gdrive_updated_at": entry.get("gdrive_updated_at"),
                "size_bytes": entry.get("size_bytes"),
                "cold_or_hot": entry.get("cold_or_hot"),
            }
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "updated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gdrive": {
            "folder_name": gdrive_meta.get("folder_name") or manifest.get("gdrive_folder_name"),
            "root_folder_id": gdrive_meta.get("root_folder_id") or manifest.get("gdrive_folder_id"),
            "manifest_file_id": gdrive_meta.get("manifest_file_id"),
            "manifest_sha256_synced": gdrive_meta.get("manifest_sha256_synced"),
            "folders": dict(gdrive_meta.get("folders") or {}),
        },
        "shards": pushed_shards,
    }
    save_json_atomic(p, payload, indent=2)
    return p


def load_manifest(manifest_path: Path | str) -> dict[str, Any]:
    """Load an existing manifest JSON; raises FileNotFoundError if missing."""
    p = Path(manifest_path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"Hub v2 manifest not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "shards" not in data:
        raise ValueError(f"Invalid Hub v2 manifest format in {p}")
    return data


def save_manifest(manifest: dict[str, Any], manifest_path: Path | str) -> Path:
    p = Path(manifest_path).expanduser()
    save_json_atomic(p, manifest, indent=2)
    return p


def build_manifest(
    hub_root: Path | str = DEFAULT_HUB_ROOT,
    *,
    manifest_path: Path | str | None = None,
    preserve_existing: bool = True,
    write: bool = True,
    hot_year: int | None = None,
    gdrive_folder_name: str = DEFAULT_GDRIVE_FOLDER,
) -> dict[str, Any]:
    """Scan ``hub_root/{silver,features}`` and build an incremental SHA-256 manifest.

    Preserves ``gdrive_file_id``, ``gdrive_sha256``, ``gdrive_updated_at`` and folder ID
    caches from any existing ``manifest.json`` so unchanged cold shards skip in 0ms on
    subsequent ``push_to_gdrive`` runs.
    """
    root = Path(hub_root).expanduser().resolve()
    mpath = manifest_path_for(root, manifest_path)

    existing: dict[str, Any] = {}
    existing_by_path: dict[str, dict[str, Any]] = {}
    if preserve_existing:
        state_data = load_cloud_pushed_state(cloud_state_path_for(root, mpath))
        if isinstance(state_data, dict) and state_data:
            state_shards = state_data.get("shards")
            if isinstance(state_shards, dict):
                for rp, info in state_shards.items():
                    if isinstance(info, dict) and rp:
                        existing_by_path[str(rp)] = dict(info)
            state_gdrive = state_data.get("gdrive")
            if isinstance(state_gdrive, dict):
                existing["gdrive"] = dict(state_gdrive)
                if state_gdrive.get("folder_name"):
                    existing["gdrive_folder_name"] = state_gdrive["folder_name"]
                if state_gdrive.get("root_folder_id"):
                    existing["gdrive_folder_id"] = state_gdrive["root_folder_id"]

        if mpath.is_file():
            loaded = load_json(mpath, default={})
            if isinstance(loaded, dict):
                prev_gdrive = dict(existing.get("gdrive") or {})
                loaded_gdrive = loaded.get("gdrive") if isinstance(loaded.get("gdrive"), dict) else {}
                merged_folders = dict(prev_gdrive.get("folders") or {})
                merged_folders.update(dict(loaded_gdrive.get("folders") or {}))
                merged_gdrive = {
                    "folder_name": loaded_gdrive.get("folder_name") or prev_gdrive.get("folder_name"),
                    "root_folder_id": loaded_gdrive.get("root_folder_id") or prev_gdrive.get("root_folder_id"),
                    "manifest_file_id": loaded_gdrive.get("manifest_file_id") or prev_gdrive.get("manifest_file_id"),
                    "manifest_sha256_synced": (
                        loaded_gdrive.get("manifest_sha256_synced")
                        or prev_gdrive.get("manifest_sha256_synced")
                    ),
                    "folders": merged_folders,
                }
                existing = dict(loaded)
                existing["gdrive"] = merged_gdrive
                for item in loaded.get("shards", []):
                    if isinstance(item, dict) and item.get("rel_path"):
                        rp = str(item["rel_path"])
                        cached_item = existing_by_path.get(rp, {})
                        merged_item = dict(cached_item)
                        merged_item.update(item)
                        if not merged_item.get("gdrive_file_id") and cached_item.get("gdrive_file_id"):
                            merged_item["gdrive_file_id"] = cached_item["gdrive_file_id"]
                        if not merged_item.get("gdrive_sha256") and cached_item.get("gdrive_sha256"):
                            merged_item["gdrive_sha256"] = cached_item["gdrive_sha256"]
                        if not merged_item.get("gdrive_updated_at") and cached_item.get("gdrive_updated_at"):
                            merged_item["gdrive_updated_at"] = cached_item["gdrive_updated_at"]
                        existing_by_path[rp] = merged_item

    eff_hot_year = default_hot_year(root) if hot_year is None else int(hot_year)
    files = discover_hub_files(root)
    shards: list[dict[str, Any]] = []
    total_bytes = 0
    cold_count = 0
    hot_count = 0

    for fp in files:
        rel_path = fp.relative_to(root).as_posix()
        prev = existing_by_path.get(rel_path, {})
        shard_obj: ShardEntry = inspect_parquet_shard(
            fp,
            root,
            existing_gdrive_id=prev.get("gdrive_file_id"),
            hot_year=eff_hot_year,
        )
        layer, group = _derive_layer_and_group(rel_path)

        entry: dict[str, Any] = shard_obj.to_dict()
        entry.update(
            {
                "layer": layer,
                "group": group,
                "year": extract_shard_year(rel_path),
                "mtime_utc": shard_obj.updated_at,
                "gdrive_sha256": prev.get("gdrive_sha256"),
                "gdrive_updated_at": prev.get("gdrive_updated_at"),
            }
        )
        shards.append(entry)
        total_bytes += int(shard_obj.size_bytes)
        if shard_obj.cold_or_hot == "cold":
            cold_count += 1
        else:
            hot_count += 1

    now_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest_sha256 = compute_manifest_fingerprint(shards)
    existing_gdrive = existing.get("gdrive", {}) if isinstance(existing.get("gdrive"), dict) else {}
    eff_folder_name = (
        existing_gdrive.get("folder_name")
        or existing.get("gdrive_folder_name")
        or gdrive_folder_name
    )
    eff_root_folder_id = existing_gdrive.get("root_folder_id") or existing.get("gdrive_folder_id")

    manifest: dict[str, Any] = {
        "version": HUB_V2_VERSION,
        "schema_version": SCHEMA_VERSION,
        "created_at": now_utc,
        "generated_at_utc": now_utc,
        "hub_root": str(root),
        "gdrive_folder_name": eff_folder_name,
        "gdrive_folder_id": eff_root_folder_id,
        "hot_year": eff_hot_year,
        "manifest_sha256": manifest_sha256,
        "total_shards": len(shards),
        "total_bytes": total_bytes,
        "summary": {
            "shard_count": len(shards),
            "cold_count": cold_count,
            "hot_count": hot_count,
            "total_bytes": total_bytes,
            "total_mb": round(total_bytes / (1024 * 1024), 2),
        },
        "gdrive": {
            "folder_name": eff_folder_name,
            "root_folder_id": eff_root_folder_id,
            "manifest_file_id": existing_gdrive.get("manifest_file_id"),
            "manifest_sha256_synced": existing_gdrive.get("manifest_sha256_synced"),
            "folders": dict(existing_gdrive.get("folders", {})),
        },
        "shards": shards,
    }

    if write:
        save_manifest(manifest, mpath)
    return manifest


def verify_manifest(
    hub_root: Path | str = DEFAULT_HUB_ROOT,
    *,
    manifest_path: Path | str | None = None,
    check_untracked: bool = True,
) -> dict[str, Any]:
    """Verify every shard in ``manifest.json`` against local disk size & SHA-256."""
    root = Path(hub_root).expanduser().resolve()
    mpath = manifest_path_for(root, manifest_path)
    manifest = load_manifest(mpath)
    shards = manifest.get("shards", [])

    missing: list[str] = []
    size_mismatch: list[dict[str, Any]] = []
    sha256_mismatch: list[dict[str, Any]] = []
    verified_count = 0
    total_bytes = 0
    cold_count = 0
    hot_count = 0
    synced_count = 0
    tracked_paths: set[str] = set()

    for entry in shards:
        rel_path = str(entry["rel_path"])
        tracked_paths.add(rel_path)
        fp = root / rel_path
        if entry.get("cold_or_hot") == "cold":
            cold_count += 1
        else:
            hot_count += 1
        if entry.get("gdrive_file_id") and entry.get("gdrive_sha256") == entry.get("sha256"):
            synced_count += 1

        if not fp.is_file():
            missing.append(rel_path)
            continue
        actual_size = int(fp.stat().st_size)
        expected_size = int(entry["size_bytes"])
        if actual_size != expected_size:
            size_mismatch.append(
                {"rel_path": rel_path, "expected": expected_size, "actual": actual_size}
            )
            continue
        actual_sha = compute_sha256(fp)
        expected_sha = str(entry["sha256"])
        if actual_sha != expected_sha:
            sha256_mismatch.append(
                {"rel_path": rel_path, "expected": expected_sha, "actual": actual_sha}
            )
            continue
        verified_count += 1
        total_bytes += actual_size

    untracked: list[str] = []
    if check_untracked:
        for fp in discover_hub_files(root):
            rp = fp.relative_to(root).as_posix()
            if rp not in tracked_paths:
                untracked.append(rp)

    expected_fp = compute_manifest_fingerprint(shards)
    fingerprint_ok = manifest.get("manifest_sha256") == expected_fp

    ok = (
        not missing
        and not size_mismatch
        and not sha256_mismatch
        and not untracked
        and fingerprint_ok
    )
    return {
        "ok": ok,
        "hub_root": str(root),
        "manifest_path": str(mpath),
        "manifest_sha256": manifest.get("manifest_sha256"),
        "fingerprint_ok": fingerprint_ok,
        "total_entries": len(shards),
        "verified_count": verified_count,
        "cold_count": cold_count,
        "hot_count": hot_count,
        "synced_count": synced_count,
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "missing": missing,
        "size_mismatch": size_mismatch,
        "sha256_mismatch": sha256_mismatch,
        "untracked": untracked,
    }


# ---------------------------------------------------------------------------
# Bare `gdrive` CLI Wrapper with Exponential Backoff + Jitter
# ---------------------------------------------------------------------------
def is_rate_limit_or_transient(output: str) -> bool:
    low = output.lower()
    if any(pat in low for pat in _RATE_LIMIT_PATTERNS):
        return True
    if "error 403" in low and ("quota" in low or "rate" in low or "limit" in low):
        return True
    return False


def is_auth_error(output: str) -> bool:
    low = output.lower()
    return any(pat in low for pat in _AUTH_ERROR_PATTERNS)


def build_gdrive_subprocess_env(base_env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Build subprocess env for bare ``gdrive`` CLI, bridging ``GDRIVE_ACCESS_TOKEN`` -> ``GCLI_ACCESS_TOKEN``.

    Security guardrail: token values are NEVER logged or included in error strings.
    """
    eff_env = dict(os.environ if base_env is None else base_env)
    gcli_tok = eff_env.get("GCLI_ACCESS_TOKEN", "").strip()
    gdrive_tok = eff_env.get("GDRIVE_ACCESS_TOKEN", "").strip()
    if not gcli_tok and gdrive_tok:
        eff_env["GCLI_ACCESS_TOKEN"] = gdrive_tok
    return eff_env


def resolve_gdrive_bin(
    gdrive_bin: str | Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
    search_fallbacks: bool = True,
) -> str:
    """Resolve ``gdrive`` executable path from explicit arg, ``GDRIVE_BIN`` env, ``PATH``, or standard locations."""
    if gdrive_bin is not None and str(gdrive_bin).strip():
        return str(Path(str(gdrive_bin).strip()).expanduser())
    eff_env = os.environ if env is None else env
    env_bin = str(eff_env.get("GDRIVE_BIN", "") or "").strip()
    if env_bin:
        return str(Path(env_bin).expanduser())
    if shutil.which("gdrive", path=eff_env.get("PATH")) is not None:
        return "gdrive"
    if search_fallbacks:
        for cand in _FALLBACK_GDRIVE_PATHS:
            if cand.is_file() and os.access(cand, os.X_OK):
                return str(cand)
    return "gdrive"


def probe_gdrive_auth(
    *,
    gdrive_bin: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    timeout_sec: float = 5.0,
) -> dict[str, Any]:
    """Fast (<50ms), zero-mutation preflight check for standalone ``gdrive`` credentials.

    Checks ``GCLI_ACCESS_TOKEN`` / ``GDRIVE_ACCESS_TOKEN`` first (since ``gdrive auth status``
    only inspects on-disk ``token.json``), then verifies binary availability and ``gdrive auth status --json``.
    """
    eff_env = build_gdrive_subprocess_env(env)
    custom_runner = runner is not None
    cmd0 = resolve_gdrive_bin(gdrive_bin, env=eff_env, search_fallbacks=not custom_runner)

    if eff_env.get("GCLI_ACCESS_TOKEN", "").strip():
        return {
            "ok": True,
            "authenticated": True,
            "source": "env_token",
            "gdrive_bin": cmd0,
            "token_file": None,
            "error": None,
        }

    if not custom_runner:
        bin_exists = (
            shutil.which("gdrive", path=eff_env.get("PATH")) is not None
            if cmd0 == "gdrive"
            else (Path(cmd0).is_file() and os.access(cmd0, os.X_OK))
        )
        if not bin_exists:
            return {
                "ok": False,
                "authenticated": False,
                "source": "missing_binary",
                "gdrive_bin": cmd0,
                "token_file": None,
                "error": f"gdrive CLI binary not found ({cmd0!r}); set GDRIVE_BIN in .env or add gdrive to PATH",
            }

    eff_runner = runner or subprocess.run
    cmd = [cmd0, "auth", "status", "--json"]
    try:
        if custom_runner:
            proc = eff_runner(
                cmd,
                capture_output=True,
                text=True,
                timeout=int(max(1.0, timeout_sec)),
                check=False,
            )
        else:
            proc = eff_runner(
                cmd,
                env=eff_env,
                capture_output=True,
                text=True,
                timeout=int(max(1.0, timeout_sec)),
                check=False,
            )
    except FileNotFoundError as exc:
        return {
            "ok": False,
            "authenticated": False,
            "source": "missing_binary",
            "gdrive_bin": cmd0,
            "token_file": None,
            "error": f"gdrive CLI binary not found ({cmd0!r}): {exc}",
        }
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "authenticated": False,
            "source": "timeout",
            "gdrive_bin": cmd0,
            "token_file": None,
            "error": f"gdrive auth status timed out after {timeout_sec:.1f}s",
        }

    parsed = _parse_gdrive_json(proc.stdout or "")
    token_file = str(parsed.get("token_file") or "").strip() or None if isinstance(parsed, dict) else None
    authenticated = bool(isinstance(parsed, dict) and parsed.get("authenticated") is True)
    if authenticated:
        return {
            "ok": True,
            "authenticated": True,
            "source": "token_file",
            "gdrive_bin": cmd0,
            "token_file": token_file,
            "error": None,
        }
    combined = "\n".join(part for part in (proc.stderr, proc.stdout) if part).strip()
    return {
        "ok": False,
        "authenticated": False,
        "source": "unauthenticated",
        "gdrive_bin": cmd0,
        "token_file": token_file,
        "error": (
            f"no credentials found (token_file={token_file or 'unset'}): "
            "run 'gdrive auth login' to log in, or set GCLI_ACCESS_TOKEN"
            if isinstance(parsed, dict)
            else (combined or f"gdrive auth status exited with code {proc.returncode}")
        ),
    }


def _parse_gdrive_json(stdout: str) -> Any:
    text = stdout.strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Handle any leading status lines before JSON payload
        for opener in ("{", "["):
            idx = text.find(opener)
            if idx != -1:
                try:
                    return json.loads(text[idx:])
                except json.JSONDecodeError:
                    pass
    return None


def _extract_items_from_payload(payload: Any) -> list[dict[str, Any]]:
    if payload is None:
        return []
    if isinstance(payload, list):
        return [it for it in payload if isinstance(it, dict)]
    if isinstance(payload, dict):
        for key in ("files", "items", "results", "data"):
            val = payload.get(key)
            if isinstance(val, list):
                return [it for it in val if isinstance(it, dict)]
        if "id" in payload:
            return [payload]
    return []


def _extract_file_id(payload: Any, raw_stdout: str) -> str:
    if isinstance(payload, dict):
        if payload.get("id"):
            return str(payload["id"])
        for nested in ("file", "folder", "data", "result"):
            sub = payload.get(nested)
            if isinstance(sub, dict) and sub.get("id"):
                return str(sub["id"])
    elif isinstance(payload, list) and payload and isinstance(payload[0], dict):
        if payload[0].get("id"):
            return str(payload[0]["id"])

    # Text fallback: e.g. "ID: 1AbCdEf...", "(id: 1AbCdEf...)", or Drive URL
    m = re.search(
        r"(?:\b(?:id|ID)[\"']?\s*[:=]\s*[\"']?|/(?:d|folders)/)([A-Za-z0-9_-]{10,})",
        raw_stdout,
    )
    if m:
        return m.group(1)
    raise GDriveError(f"Could not parse Drive file ID from gdrive output: {raw_stdout[:300]!r}")


class GDriveClient:
    """Thin, rate-limit-resilient wrapper around bare ``gdrive`` CLI.

    Enforces:
    - Always invokes bare ``gdrive`` under ``readonly`` or ``mutate`` namespaces.
    - Blocks forbidden operations (``share``, ``trash``, ``empty-trash``, ``remove-permission``).
    - Retries ``403 rateLimitExceeded`` and transient 429/5xx errors with exponential
      backoff + jitter (default ``5s, 15s, 35s, 65s``).
    """

    def __init__(
        self,
        *,
        gdrive_bin: str | Path | None = None,
        env: Mapping[str, str] | None = None,
        backoff_schedule: Sequence[float] = DEFAULT_RATE_LIMIT_BACKOFF_SEC,
        jitter_max_sec: float = 5.0,
        min_interval_sec: float = DEFAULT_GDRIVE_MIN_INTERVAL_SEC,
        mutate_interval_sec: float | None = None,
        adaptive_pacing: bool = True,
        timeout_sec: int = 600,
        runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        rand_fn: Callable[[float, float], float] = random.uniform,
        log_fn: Callable[[str], None] | None = None,
    ):
        self.backoff_schedule = tuple(float(x) for x in backoff_schedule)
        self.jitter_max_sec = float(jitter_max_sec)
        self.min_interval_sec = float(min_interval_sec)
        if mutate_interval_sec is not None:
            self.mutate_interval_sec = float(mutate_interval_sec)
        elif self.min_interval_sec > 0:
            self.mutate_interval_sec = max(self.min_interval_sec, DEFAULT_GDRIVE_MUTATE_INTERVAL_SEC)
        else:
            self.mutate_interval_sec = 0.0
        self.adaptive_pacing = bool(adaptive_pacing)
        self.timeout_sec = int(timeout_sec)
        self._explicit_gdrive_bin = gdrive_bin
        self._explicit_env = dict(env) if env is not None else None
        self._has_custom_runner = runner is not None
        self._runner = runner or subprocess.run
        self._sleep = sleep_fn
        self._rand = rand_fn
        self._log = log_fn
        self._last_call_monotonic: float = 0.0
        self._adaptive_interval_sec: float = 0.0
        self.retry_count: int = 0
        self.call_count: int = 0

    def _resolve_cmd_and_env(self) -> tuple[str, dict[str, str]]:
        eff_env = build_gdrive_subprocess_env(self._explicit_env)
        if self._explicit_gdrive_bin is not None or eff_env.get("GDRIVE_BIN", "").strip():
            cmd0 = resolve_gdrive_bin(self._explicit_gdrive_bin, env=eff_env, search_fallbacks=False)
        elif self._has_custom_runner:
            cmd0 = "gdrive"
        else:
            cmd0 = resolve_gdrive_bin(None, env=eff_env, search_fallbacks=True)
        return cmd0, eff_env

    def probe_auth(self, *, timeout_sec: float = 5.0) -> dict[str, Any]:
        """Inspect standalone ``gdrive`` authentication status without mutating Drive."""
        return probe_gdrive_auth(
            gdrive_bin=self._explicit_gdrive_bin,
            env=self._explicit_env,
            runner=self._runner if self._has_custom_runner else None,
            timeout_sec=timeout_sec,
        )

    def _validate_args(self, args: Sequence[str]) -> None:
        if len(args) < 2:
            raise GDriveSecurityError(f"Expected '<namespace> <op>' for gdrive, got: {list(args)}")
        ns, op = args[0], args[1]
        if ns not in ("readonly", "mutate"):
            raise GDriveSecurityError(f"Unsupported gdrive namespace {ns!r}; only readonly/mutate allowed")
        if op in FORBIDDEN_GDRIVE_OPS:
            raise GDriveSecurityError(
                f"Operation 'gdrive {ns} {op}' is forbidden by cn_data_hub v2 security policy"
            )
        if any("--type" in a and "anyone" in " ".join(args) for a in args):
            raise GDriveSecurityError("Public sharing (--type anyone) is strictly forbidden")

    def run(self, args: Sequence[str], *, expect_json: bool = True) -> tuple[Any, str]:
        self._validate_args(args)
        cmd0, eff_env = self._resolve_cmd_and_env()
        cmd = [cmd0, *args]
        if expect_json and "--json" not in cmd:
            cmd.append("--json")

        max_attempts = len(self.backoff_schedule) + 1
        last_err = ""
        is_mutate = args[0] == "mutate"
        req_interval = self.mutate_interval_sec if is_mutate else self.min_interval_sec
        for attempt in range(max_attempts):
            eff_interval = max(req_interval, self._adaptive_interval_sec)
            if eff_interval > 0 and self._last_call_monotonic > 0:
                elapsed = time.monotonic() - self._last_call_monotonic
                if elapsed < eff_interval:
                    self._sleep(eff_interval - elapsed)

            self.call_count += 1
            self._last_call_monotonic = time.monotonic()
            try:
                if self._has_custom_runner:
                    if self._explicit_env is not None:
                        try:
                            proc = self._runner(
                                cmd,
                                env=eff_env,
                                capture_output=True,
                                text=True,
                                timeout=self.timeout_sec,
                                check=False,
                            )
                        except TypeError:
                            proc = self._runner(
                                cmd,
                                capture_output=True,
                                text=True,
                                timeout=self.timeout_sec,
                                check=False,
                            )
                    else:
                        proc = self._runner(
                            cmd,
                            capture_output=True,
                            text=True,
                            timeout=self.timeout_sec,
                            check=False,
                        )
                else:
                    proc = self._runner(
                        cmd,
                        env=eff_env,
                        capture_output=True,
                        text=True,
                        timeout=self.timeout_sec,
                        check=False,
                    )
            except FileNotFoundError as exc:
                raise GDriveError(
                    f"gdrive CLI binary not found ({cmd0!r}): install gdrive or set GDRIVE_BIN in .env ({exc})"
                ) from exc
            combined = "\n".join(part for part in (proc.stderr, proc.stdout) if part).strip()

            if proc.returncode == 0 and not is_rate_limit_or_transient(proc.stderr or ""):
                parsed = _parse_gdrive_json(proc.stdout) if expect_json else None
                return parsed, proc.stdout

            last_err = combined or f"exit code {proc.returncode}"
            if is_auth_error(last_err):
                raise GDriveAuthError(f"gdrive authentication error: {last_err}")

            if is_rate_limit_or_transient(last_err):
                if self.adaptive_pacing and req_interval > 0:
                    self._adaptive_interval_sec = min(
                        DEFAULT_GDRIVE_ADAPTIVE_MAX_INTERVAL_SEC,
                        max(self._adaptive_interval_sec * 1.5, req_interval * 1.5, 2.0),
                    )
                if attempt < len(self.backoff_schedule):
                    base_wait = self.backoff_schedule[attempt]
                    jitter = self._rand(0.0, self.jitter_max_sec) if self.jitter_max_sec > 0 else 0.0
                    wait_sec = base_wait + jitter
                    self.retry_count += 1
                    if self._log:
                        self._log(
                            f"[gdrive] rate-limit/transient error on {' '.join(args[:2])}; "
                            f"retry {attempt + 1}/{len(self.backoff_schedule)} in {wait_sec:.1f}s"
                        )
                    self._sleep(wait_sec)
                    continue
                raise GDriveRateLimitError(
                    f"gdrive rate limit persisted after {len(self.backoff_schedule)} retries "
                    f"on {cmd[:3]}: {last_err}"
                )

            raise GDriveError(f"gdrive command failed ({cmd[:3]}, rc={proc.returncode}): {last_err}")

        raise GDriveRateLimitError(f"gdrive exhausted retries on {cmd[:3]}: {last_err}")

    def search_folder(self, name: str, *, parent_id: str | None = None) -> list[dict[str, Any]]:
        args = ["readonly", "search", "--name-exact", name, "--type", "folder"]
        if parent_id:
            args.extend(["--parent-id", parent_id])
        payload, _ = self.run(args, expect_json=True)
        items = _extract_items_from_payload(payload)
        return [it for it in items if not it.get("trashed")]

    def list_folder(self, folder_id: str) -> list[dict[str, Any]]:
        payload, _ = self.run(["readonly", "ls", folder_id], expect_json=True)
        items = _extract_items_from_payload(payload)
        return [it for it in items if not it.get("trashed")]

    def mkdir(self, name: str, *, parent_id: str | None = None) -> str:
        args = ["mutate", "mkdir", name]
        if parent_id:
            args.extend(["--parent", parent_id])
        payload, stdout = self.run(args, expect_json=True)
        return _extract_file_id(payload, stdout)

    def upload(
        self,
        local_path: Path | str,
        *,
        parent_id: str,
        mime_type: str | None = None,
    ) -> str:
        args = ["mutate", "upload", str(local_path), "--parent", parent_id]
        if mime_type:
            args.extend(["--mime-type", mime_type])
        payload, stdout = self.run(args, expect_json=True)
        return _extract_file_id(payload, stdout)

    def update(
        self,
        file_id: str,
        local_path: Path | str,
        *,
        mime_type: str | None = None,
    ) -> str:
        args = ["mutate", "update", file_id, str(local_path)]
        if mime_type:
            args.extend(["--mime-type", mime_type])
        payload, stdout = self.run(args, expect_json=True)
        try:
            return _extract_file_id(payload, stdout)
        except GDriveError:
            # In-place update preserves the existing file_id even if output is minimal text.
            return file_id

    def download(self, file_id: str, out_path: Path | str) -> Path:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        self.run(["readonly", "download", file_id, "--out", str(out)], expect_json=False)
        return out


# ---------------------------------------------------------------------------
# Shard Selection & Incremental Google Drive Push
# ---------------------------------------------------------------------------
def select_shards(
    manifest: dict[str, Any],
    *,
    layers: Sequence[str] | None = None,
    groups: Sequence[str] | None = None,
    years: Sequence[int] | None = None,
    hot_only: bool = False,
) -> list[dict[str, Any]]:
    """Filter manifest shards by layer, feature/silver group (supports aliases), year, or hot-only."""
    layer_set = {str(x).strip() for x in layers} if layers else None
    group_set: set[str] | None = None
    if groups:
        group_set = set()
        for raw_g in groups:
            cleaned = str(raw_g).strip().strip("/")
            group_set.add(cleaned)
            alias = FEATURE_GROUP_ALIASES.get(cleaned.lower())
            if alias:
                group_set.add(alias)
    year_set = {int(y) for y in years} if years else None

    selected: list[dict[str, Any]] = []
    for entry in manifest.get("shards", []):
        if layer_set is not None and entry.get("layer") not in layer_set:
            continue
        if group_set is not None:
            g = str(entry.get("group", "")).strip("/")
            rp = str(entry.get("rel_path", ""))
            matched = g in group_set or any(
                g.startswith(f"{req}/") or rp.startswith(f"{req}/") for req in group_set
            )
            if not matched:
                continue
        if hot_only and entry.get("cold_or_hot") != "hot":
            continue
        if year_set is not None:
            yr = entry.get("year")
            # Keep unsharded auxiliary files (year is None) plus matching year shards
            if yr is not None and int(yr) not in year_set:
                continue
        selected.append(entry)
    return selected


def _is_folder_item(item: dict[str, Any]) -> bool:
    mt = str(item.get("mimeType") or item.get("mime_type") or item.get("type") or "").lower()
    return mt == "application/vnd.google-apps.folder" or mt == "folder"


def push_to_gdrive(
    hub_root: Path | str = DEFAULT_HUB_ROOT,
    *,
    manifest_path: Path | str | None = None,
    folder_name: str = DEFAULT_GDRIVE_FOLDER,
    client: GDriveClient | None = None,
    layers: Sequence[str] | None = None,
    groups: Sequence[str] | None = None,
    hot_only: bool = False,
    force: bool = False,
    dry_run: bool = False,
    use_lock: bool = True,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Incrementally sync ``hub_root`` shards & ``manifest.json`` to private Drive folder.

    - Cold shards (``year=2019..2025.parquet``) upload once; subsequent runs skip in 0ms
      whenever ``gdrive_file_id`` is present and ``gdrive_sha256 == sha256``.
    - Hot shards (``year=2026_ytd.parquet`` & mutable tables) update in-place via
      ``gdrive mutate update`` preserving Drive file IDs.
    - Checkpoints ``manifest.json`` atomically after each uploaded/updated shard so
      interrupted runs resume cleanly.
    """
    t0 = time.monotonic()
    root = Path(hub_root).expanduser().resolve()
    mpath = manifest_path_for(root, manifest_path)
    state_path = cloud_state_path_for(root, mpath)
    drv = client or GDriveClient(log_fn=log_fn)

    def _run_locked() -> dict[str, Any]:
        manifest = build_manifest(
            root,
            manifest_path=mpath,
            preserve_existing=True,
            write=not dry_run,
            gdrive_folder_name=folder_name,
        )
        gdrive_meta = manifest.setdefault("gdrive", {})
        gdrive_meta["folder_name"] = folder_name
        folder_cache: dict[str, str] = dict(gdrive_meta.get("folders") or {})
        listed_children_cache: dict[str, dict[str, dict[str, Any]]] = {}

        def _list_children(fid: str) -> dict[str, dict[str, Any]]:
            if fid not in listed_children_cache:
                items = drv.list_folder(fid)
                listed_children_cache[fid] = {
                    str(it.get("name", "")): it for it in items if it.get("name")
                }
            return listed_children_cache[fid]

        def _ensure_root_folder() -> str:
            cached = gdrive_meta.get("root_folder_id") or folder_cache.get("")
            if cached:
                folder_cache[""] = str(cached)
                return str(cached)
            hits = drv.search_folder(folder_name)
            if hits:
                fid = str(hits[0]["id"])
            else:
                if dry_run:
                    return "<dry-run-root-folder>"
                fid = drv.mkdir(folder_name)
            gdrive_meta["root_folder_id"] = fid
            manifest["gdrive_folder_id"] = fid
            manifest["gdrive_folder_name"] = folder_name
            folder_cache[""] = fid
            gdrive_meta["folders"] = dict(folder_cache)
            return fid

        def _ensure_rel_folder(rel_dir: str, root_id: str) -> str:
            rel_dir = rel_dir.strip("/")
            if not rel_dir:
                return root_id
            if rel_dir in folder_cache:
                return folder_cache[rel_dir]
            parts = rel_dir.split("/")
            cur_rel = ""
            parent_id = root_id
            for part in parts:
                cur_rel = f"{cur_rel}/{part}" if cur_rel else part
                if cur_rel in folder_cache:
                    parent_id = folder_cache[cur_rel]
                    continue
                if dry_run and parent_id.startswith("<dry-run"):
                    fid = f"<dry-run-folder:{cur_rel}>"
                else:
                    children = _list_children(parent_id)
                    existing_item = children.get(part)
                    if existing_item and _is_folder_item(existing_item) and existing_item.get("id"):
                        fid = str(existing_item["id"])
                    elif dry_run:
                        fid = f"<dry-run-folder:{cur_rel}>"
                    else:
                        fid = drv.mkdir(part, parent_id=parent_id)
                        listed_children_cache.setdefault(parent_id, {})[part] = {
                            "id": fid,
                            "name": part,
                            "mimeType": "application/vnd.google-apps.folder",
                        }
                folder_cache[cur_rel] = fid
                parent_id = fid
            gdrive_meta["folders"] = dict(folder_cache)
            return parent_id

        # If local manifest has no synced file IDs yet, attempt to adopt remote manifest.json
        # so re-syncing from a fresh machine skips already-uploaded cold shards.
        target_shards = select_shards(
            manifest,
            layers=layers,
            groups=groups,
            hot_only=hot_only,
        )

        # Fast-path check: do we have ANY work to upload/update?
        def _needs_sync(entry: dict[str, Any]) -> bool:
            if force:
                return True
            return not (
                entry.get("gdrive_file_id")
                and entry.get("gdrive_sha256") == entry.get("sha256")
            )

        pending = [e for e in target_shards if _needs_sync(e)]
        manifest_needs_sync = (
            force
            or not gdrive_meta.get("manifest_file_id")
            or gdrive_meta.get("manifest_sha256_synced") != manifest.get("manifest_sha256")
            or bool(pending)
        )

        uploaded: list[str] = []
        updated: list[str] = []
        skipped_cold: list[str] = []
        skipped_unchanged: list[str] = []
        bytes_transferred = 0
        bytes_skipped = 0

        for entry in target_shards:
            if not _needs_sync(entry):
                bytes_skipped += int(entry["size_bytes"])
                if entry.get("cold_or_hot") == "cold":
                    skipped_cold.append(str(entry["rel_path"]))
                else:
                    skipped_unchanged.append(str(entry["rel_path"]))

        if not pending and not manifest_needs_sync:
            if not dry_run and not state_path.is_file() and any(e.get("gdrive_file_id") for e in manifest["shards"]):
                save_cloud_pushed_state(manifest, state_path)
            return {
                "ok": True,
                "dry_run": dry_run,
                "folder_name": folder_name,
                "root_folder_id": gdrive_meta.get("root_folder_id"),
                "manifest_file_id": gdrive_meta.get("manifest_file_id"),
                "manifest_path": str(mpath),
                "cloud_state_path": str(state_path),
                "manifest_sha256": manifest.get("manifest_sha256"),
                "uploaded": uploaded,
                "updated": updated,
                "skipped_cold": skipped_cold,
                "skipped_unchanged": skipped_unchanged,
                "bytes_transferred": 0,
                "bytes_skipped": bytes_skipped,
                "gdrive_calls": drv.call_count,
                "gdrive_retries": drv.retry_count,
                "elapsed_sec": round(time.monotonic() - t0, 3),
            }

        has_any_local_ids = any(e.get("gdrive_file_id") for e in manifest["shards"])
        needs_root_lookup = (
            (not dry_run and not has_any_local_ids)
            or any(not e.get("gdrive_file_id") for e in pending)
            or ((manifest_needs_sync or bool(pending)) and not gdrive_meta.get("manifest_file_id"))
        )
        root_id: str | None = str(gdrive_meta["root_folder_id"]) if gdrive_meta.get("root_folder_id") else None
        if needs_root_lookup and not root_id:
            root_id = _ensure_root_folder()

        # Bootstrap remote manifest.json once if we have no local gdrive_file_ids yet
        if not dry_run and not has_any_local_ids:
            if not root_id:
                root_id = _ensure_root_folder()
            try:
                root_children = _list_children(root_id)
                m_folder = root_children.get("manifests")
                if m_folder and _is_folder_item(m_folder) and m_folder.get("id"):
                    mf_id = str(m_folder["id"])
                    folder_cache["manifests"] = mf_id
                    m_children = _list_children(mf_id)
                    m_file = m_children.get("manifest.json")
                    if m_file and m_file.get("id"):
                        gdrive_meta["manifest_file_id"] = str(m_file["id"])
                        with tempfile.TemporaryDirectory() as td:
                            tmp_m = Path(td) / "remote_manifest.json"
                            drv.download(str(m_file["id"]), tmp_m)
                            remote_m = load_json(tmp_m, default={})
                            remote_gdrive = remote_m.get("gdrive") if isinstance(remote_m.get("gdrive"), dict) else {}
                            if isinstance(remote_gdrive.get("folders"), dict):
                                for k_f, v_f in remote_gdrive["folders"].items():
                                    if k_f and v_f:
                                        folder_cache.setdefault(str(k_f), str(v_f))
                            remote_by_path = {
                                str(s["rel_path"]): s
                                for s in remote_m.get("shards", [])
                                if isinstance(s, dict) and s.get("rel_path")
                            }
                            for entry in manifest["shards"]:
                                rem = remote_by_path.get(str(entry["rel_path"]))
                                if rem and rem.get("gdrive_file_id"):
                                    entry["gdrive_file_id"] = rem["gdrive_file_id"]
                                    entry["gdrive_sha256"] = rem.get("gdrive_sha256")
                                    entry["gdrive_updated_at"] = rem.get("gdrive_updated_at")
                            gdrive_meta["folders"] = dict(folder_cache)
                            if remote_m.get("manifest_sha256") == manifest.get("manifest_sha256"):
                                gdrive_meta["manifest_sha256_synced"] = manifest.get("manifest_sha256")
                            save_manifest(manifest, mpath)
                            save_cloud_pushed_state(manifest, state_path)
                            # Recompute skipped vs pending after adopting remote IDs
                            uploaded.clear()
                            updated.clear()
                            skipped_cold.clear()
                            skipped_unchanged.clear()
                            bytes_skipped = 0
                            pending = []
                            for entry in target_shards:
                                if not _needs_sync(entry):
                                    bytes_skipped += int(entry["size_bytes"])
                                    if entry.get("cold_or_hot") == "cold":
                                        skipped_cold.append(str(entry["rel_path"]))
                                    else:
                                        skipped_unchanged.append(str(entry["rel_path"]))
                                else:
                                    pending.append(entry)
                            manifest_needs_sync = (
                                force
                                or not gdrive_meta.get("manifest_file_id")
                                or gdrive_meta.get("manifest_sha256_synced") != manifest.get("manifest_sha256")
                                or bool(pending)
                            )
            except Exception as exc:
                if log_fn:
                    log_fn(f"[gdrive] remote manifest bootstrap skipped: {exc}")

        for entry in pending:
            rel_path = str(entry["rel_path"])
            local_fp = root / rel_path
            existing_file_id = entry.get("gdrive_file_id")
            parent_id: str | None = None

            if not existing_file_id:
                parent_rel = Path(rel_path).parent.as_posix()
                if parent_rel == ".":
                    parent_rel = ""
                if not root_id:
                    root_id = _ensure_root_folder()
                parent_id = _ensure_rel_folder(parent_rel, root_id)
                if not dry_run:
                    children = _list_children(parent_id)
                    match = children.get(local_fp.name)
                    if match and not _is_folder_item(match) and match.get("id"):
                        existing_file_id = str(match["id"])

            if dry_run:
                if existing_file_id:
                    updated.append(rel_path)
                else:
                    uploaded.append(rel_path)
                bytes_transferred += int(entry["size_bytes"])
                continue

            if existing_file_id:
                if log_fn:
                    log_fn(
                        f"[gdrive] update {rel_path} ({entry['size_bytes'] / 1e6:.2f} MB, {entry['cold_or_hot']})"
                    )
                fid = drv.update(str(existing_file_id), local_fp)
                updated.append(rel_path)
            else:
                assert parent_id is not None
                if log_fn:
                    log_fn(
                        f"[gdrive] upload {rel_path} ({entry['size_bytes'] / 1e6:.2f} MB, {entry['cold_or_hot']})"
                    )
                fid = drv.upload(local_fp, parent_id=parent_id)
                uploaded.append(rel_path)
                listed_children_cache.setdefault(parent_id, {})[local_fp.name] = {
                    "id": fid,
                    "name": local_fp.name,
                }

            entry["gdrive_file_id"] = fid
            entry["gdrive_sha256"] = entry["sha256"]
            entry["gdrive_updated_at"] = dt.datetime.now(dt.timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            )
            bytes_transferred += int(entry["size_bytes"])
            gdrive_meta["folders"] = dict(folder_cache)
            # Atomic checkpoint after each shard upload/update (manifest + persistent cloud cache)
            save_manifest(manifest, mpath)
            save_cloud_pushed_state(manifest, state_path)

        # Upload/update manifest.json into qlib_hub_v2/manifests/manifest.json
        if manifest_needs_sync or uploaded or updated:
            if not dry_run:
                gdrive_meta["folders"] = dict(folder_cache)
                gdrive_meta["manifest_sha256_synced"] = manifest.get("manifest_sha256")
                save_manifest(manifest, mpath)

                m_file_id = gdrive_meta.get("manifest_file_id")
                if not m_file_id:
                    if not root_id:
                        root_id = _ensure_root_folder()
                    manifests_folder_id = _ensure_rel_folder("manifests", root_id)
                    m_children = _list_children(manifests_folder_id)
                    m_hit = m_children.get("manifest.json")
                    if m_hit and not _is_folder_item(m_hit) and m_hit.get("id"):
                        m_file_id = str(m_hit["id"])
                    if m_file_id:
                        m_file_id = drv.update(
                            str(m_file_id), mpath, mime_type="application/json"
                        )
                    else:
                        m_file_id = drv.upload(
                            mpath, parent_id=manifests_folder_id, mime_type="application/json"
                        )
                else:
                    m_file_id = drv.update(
                        str(m_file_id), mpath, mime_type="application/json"
                    )
                gdrive_meta["manifest_file_id"] = m_file_id
                save_manifest(manifest, mpath)
                save_cloud_pushed_state(manifest, state_path)
            elif not gdrive_meta.get("manifest_file_id"):
                if not root_id:
                    root_id = _ensure_root_folder()
                _ensure_rel_folder("manifests", root_id)

        return {
            "ok": True,
            "dry_run": dry_run,
            "folder_name": folder_name,
            "root_folder_id": gdrive_meta.get("root_folder_id"),
            "manifest_file_id": gdrive_meta.get("manifest_file_id"),
            "manifest_path": str(mpath),
            "cloud_state_path": str(state_path),
            "manifest_sha256": manifest.get("manifest_sha256"),
            "uploaded": uploaded,
            "updated": updated,
            "skipped_cold": skipped_cold,
            "skipped_unchanged": skipped_unchanged,
            "bytes_transferred": bytes_transferred,
            "bytes_skipped": bytes_skipped,
            "gdrive_calls": drv.call_count,
            "gdrive_retries": drv.retry_count,
            "elapsed_sec": round(time.monotonic() - t0, 3),
        }

    if use_lock and not dry_run:
        with StoreLock(root):
            return _run_locked()
    return _run_locked()


# ---------------------------------------------------------------------------
# Colab Mode A (Direct Drive v3 Concurrent Pull) — Runs natively or in Colab
# ---------------------------------------------------------------------------
def pull_from_gdrive_direct(
    manifest: dict[str, Any],
    dest_dir: Path | str = DEFAULT_COLAB_SCRATCH_DIR,
    access_token: str | None = None,
    *,
    layers: Sequence[str] | None = None,
    groups: Sequence[str] | None = None,
    years: Sequence[int] | None = None,
    max_workers: int = 8,
    force: bool = False,
    backoff_schedule: Sequence[float] = DEFAULT_RATE_LIMIT_BACKOFF_SEC,
    session_factory: Callable[[], requests.Session] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Stream shards concurrently via Google Drive v3 ``alt=media`` with SHA-256 verification.

    Designed for zero-popup internal Google backbone speeds (150-300 MB/s inside Colab).
    Token is read from ``access_token`` arg or ``GDRIVE_ACCESS_TOKEN`` env var and is NEVER logged.
    """
    t0 = time.monotonic()
    token = (access_token or os.environ.get("GDRIVE_ACCESS_TOKEN", "")).strip()
    if not token:
        raise CloudSyncError("Missing Drive OAuth access token for direct Mode A pull")

    dest = Path(dest_dir).expanduser()
    dest.mkdir(parents=True, exist_ok=True)
    eff_layers = DEFAULT_PULL_LAYERS if layers is None else layers
    shards = select_shards(manifest, layers=eff_layers, groups=groups, years=years)
    missing_ids = [s["rel_path"] for s in shards if not s.get("gdrive_file_id")]
    if missing_ids:
        raise CloudSyncError(
            f"Cannot run Drive Mode A pull: {len(missing_ids)} shards lack gdrive_file_id "
            f"(first: {missing_ids[0]})"
        )

    downloaded: list[str] = []
    skipped: list[str] = []
    bytes_downloaded = 0
    bytes_skipped = 0
    lock = threading.Lock()
    tls = threading.local()

    def _get_session() -> requests.Session:
        sess = getattr(tls, "sess", None)
        if sess is None:
            sess = session_factory() if session_factory else requests.Session()
            sess.headers.update({"Authorization": f"Bearer {token}"})
            tls.sess = sess
        return sess

    def _download_one(entry: dict[str, Any]) -> tuple[str, str, int]:
        rel_path = str(entry["rel_path"])
        target = dest / rel_path
        expected_size = int(entry["size_bytes"])
        expected_sha = str(entry["sha256"])
        file_id = str(entry["gdrive_file_id"])

        if not force and target.is_file() and target.stat().st_size == expected_size:
            if compute_sha256(target) == expected_sha:
                return "skipped", rel_path, expected_size

        target.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://www.googleapis.com/drive/v3/files/{file_id}?alt=media"
        sess = _get_session()

        max_attempts = len(backoff_schedule) + 1
        last_err = ""
        for attempt in range(max_attempts):
            tmp = target.with_name(f".{target.name}.tmp.{uuid.uuid4().hex[:8]}")
            try:
                resp = sess.get(url, stream=True, timeout=(30, 300))
                if resp.status_code in (429, 500, 502, 503, 504) or (
                    resp.status_code == 403 and is_rate_limit_or_transient(resp.text[:500])
                ):
                    last_err = f"HTTP {resp.status_code}"
                    if attempt < len(backoff_schedule):
                        sleep_fn(backoff_schedule[attempt])
                        continue
                    raise GDriveRateLimitError(
                        f"Drive v3 rate limit persisted on {rel_path} ({last_err})"
                    )
                if resp.status_code == 401:
                    raise GDriveAuthError("Drive v3 returned HTTP 401 Unauthorized")
                resp.raise_for_status()

                h = hashlib.sha256()
                nbytes = 0
                with open(tmp, "wb") as fh:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            fh.write(chunk)
                            h.update(chunk)
                            nbytes += len(chunk)
                actual_sha = h.hexdigest()
                if nbytes != expected_size or actual_sha != expected_sha:
                    raise CloudSyncError(
                        f"Integrity mismatch on {rel_path}: "
                        f"size {nbytes}!={expected_size} or sha {actual_sha[:12]}!={expected_sha[:12]}"
                    )
                os.replace(tmp, target)
                return "downloaded", rel_path, nbytes
            except (GDriveAuthError, GDriveRateLimitError, CloudSyncError):
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
                raise
            except Exception as exc:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
                last_err = str(exc)
                if attempt < len(backoff_schedule):
                    sleep_fn(backoff_schedule[attempt])
                    continue
                raise CloudSyncError(f"Failed downloading {rel_path}: {last_err}") from exc
        raise CloudSyncError(f"Failed downloading {rel_path}: {last_err}")

    workers = max(1, min(int(max_workers), len(shards) or 1))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_download_one, entry) for entry in shards]
        for fut in concurrent.futures.as_completed(futs):
            status, rel_path, nbytes = fut.result()
            with lock:
                if status == "downloaded":
                    downloaded.append(rel_path)
                    bytes_downloaded += nbytes
                else:
                    skipped.append(rel_path)
                    bytes_skipped += nbytes

    downloaded.sort()
    skipped.sort()
    save_manifest(manifest, dest / DEFAULT_MANIFEST_REL)
    elapsed = max(1e-6, time.monotonic() - t0)
    return {
        "ok": True,
        "mode": "drive_direct",
        "dest_dir": str(dest),
        "manifest_sha256": manifest.get("manifest_sha256"),
        "downloaded": downloaded,
        "skipped": skipped,
        "bytes_downloaded": bytes_downloaded,
        "bytes_skipped": bytes_skipped,
        "elapsed_sec": round(elapsed, 3),
        "throughput_mb_s": round((bytes_downloaded / (1024 * 1024)) / elapsed, 2),
    }


# ---------------------------------------------------------------------------
# Headless Colab Orchestrator Client (Mode A Backbone & Mode B Zstd Delta)
# ---------------------------------------------------------------------------
def _colab_headers(token: str) -> dict[str, str]:
    return {
        "X-Colab-Runtime-Proxy-Token": token,
        "X-Colab-Client-Agent": "vscode",
    }


def _detect_colab_content_prefix(url: str, sess: requests.Session) -> str:
    r = sess.get(f"{url}/api/contents", timeout=30)
    r.raise_for_status()
    items = r.json().get("content", [])
    names = {it.get("name") for it in items if isinstance(it, dict)}
    if "content" in names and "usr" in names:
        return "content"
    return ""


def _ensure_colab_dir(url: str, sess: requests.Session, rel_dir: str) -> None:
    parts = [p for p in rel_dir.strip("/").split("/") if p]
    cur = ""
    for p in parts:
        cur = f"{cur}/{p}" if cur else p
        r = sess.get(f"{url}/api/contents/{cur}?content=0", timeout=30)
        if r.status_code == 200:
            continue
        r2 = sess.put(f"{url}/api/contents/{cur}", json={"type": "directory"}, timeout=30)
        r2.raise_for_status()


def _colab_remote_file_size(url: str, sess: requests.Session, remote_rel_path: str) -> int | None:
    r = sess.get(f"{url}/api/contents/{remote_rel_path}?content=0", timeout=30)
    if r.status_code == 200:
        sz = r.json().get("size")
        return int(sz) if sz is not None else None
    return None


def _upload_file_to_colab_staging(
    url: str,
    sess: requests.Session,
    local_path: Path,
    remote_rel_path: str,
    *,
    chunk_bytes: int = 16 * 1024 * 1024,
    retry_sleep_sec: float = 2.0,
) -> int:
    """Double-append-safe upload of a Zstd-compressed shard to Colab staging dir."""
    size = int(local_path.stat().st_size)
    n_chunks = max(1, (size + chunk_bytes - 1) // chunk_bytes)
    with local_path.open("rb") as fh:
        if n_chunks == 1:
            payload = {
                "type": "file",
                "format": "base64",
                "content": base64.b64encode(fh.read()).decode("ascii"),
            }
            for attempt in range(3):
                try:
                    r = sess.put(f"{url}/api/contents/{remote_rel_path}", json=payload, timeout=180)
                    r.raise_for_status()
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    if retry_sleep_sec > 0:
                        time.sleep(retry_sleep_sec)
        else:
            for idx in range(n_chunks):
                raw = fh.read(chunk_bytes)
                expected_before = idx * chunk_bytes
                expected_after = expected_before + len(raw)
                payload = {
                    "type": "file",
                    "format": "base64",
                    "content": base64.b64encode(raw).decode("ascii"),
                    "chunk": -1 if idx == n_chunks - 1 else (idx + 1),
                }
                for attempt in range(3):
                    if attempt > 0 and idx > 0:
                        cur = _colab_remote_file_size(url, sess, remote_rel_path)
                        if cur == expected_after:
                            break
                        if cur != expected_before:
                            raise CloudSyncError(
                                f"Inconsistent remote size on {remote_rel_path} chunk {idx + 1}: "
                                f"{cur} != {expected_before}"
                            )
                    try:
                        r = sess.put(f"{url}/api/contents/{remote_rel_path}", json=payload, timeout=300)
                        r.raise_for_status()
                        break
                    except Exception:
                        if attempt == 2:
                            raise
                        if retry_sleep_sec > 0:
                            time.sleep(retry_sleep_sec)

    final_size = _colab_remote_file_size(url, sess, remote_rel_path)
    if final_size != size:
        raise CloudSyncError(
            f"Staging upload size mismatch for {local_path.name}: remote={final_size}, local={size}"
        )
    return size


class _ColabKernelSession:
    """Manages an isolated Colab kernel session and guarantees cleanup ONLY of itself."""

    def __init__(self, url: str, token: str, sess: requests.Session):
        self.url = url.rstrip("/")
        self.token = token
        self.sess = sess
        self.kernel_id: str | None = None

    def __enter__(self) -> "_ColabKernelSession":
        r = self.sess.post(f"{self.url}/api/kernels", json={"name": "python3"}, timeout=60)
        r.raise_for_status()
        self.kernel_id = str(r.json()["id"])
        return self

    def __exit__(self, *exc: Any) -> None:
        kid, self.kernel_id = self.kernel_id, None
        if kid:
            try:
                # ONLY clean up our own kernel session; NEVER delete the Colab runtime!
                self.sess.delete(f"{self.url}/api/kernels/{kid}", timeout=30)
            except Exception:
                pass

    def execute_json(self, code: str, *, timeout_sec: int = 600) -> dict[str, Any]:
        """Execute code inside this kernel and parse the JSON printed after sentinel marker."""
        if _websocket is None:
            raise CloudSyncError("websocket-client is required for Colab kernel execution")
        if not self.kernel_id:
            raise CloudSyncError("Colab kernel session not started")

        ws_base = self.url.replace("https://", "wss://").replace("http://", "ws://")
        session_id = uuid.uuid4().hex
        ws_url = f"{ws_base}/api/kernels/{self.kernel_id}/channels?session_id={session_id}"
        ws_headers = [
            f"X-Colab-Runtime-Proxy-Token: {self.token}",
            "X-Colab-Client-Agent: vscode",
        ]
        ws = _websocket.create_connection(ws_url, header=ws_headers, timeout=60)
        msg_id = uuid.uuid4().hex
        exec_msg = {
            "header": {
                "msg_id": msg_id,
                "username": "cn-data-hub-v2",
                "session": session_id,
                "msg_type": "execute_request",
                "version": "5.3",
            },
            "parent_header": {},
            "metadata": {},
            "content": {
                "code": code,
                "silent": False,
                "store_history": False,
                "user_expressions": {},
                "allow_stdin": False,
                "stop_on_error": True,
            },
            "channel": "shell",
        }
        ws.send(json.dumps(exec_msg))

        deadline = time.monotonic() + timeout_sec
        ws.settimeout(30)
        stdout_parts: list[str] = []
        stderr_parts: list[str] = []
        got_reply = False
        got_idle = False
        reply_ok = True
        err_summary = ""
        try:
            while True:
                if time.monotonic() > deadline:
                    raise TimeoutError(f"Colab kernel execution timed out after {timeout_sec}s")
                try:
                    raw = ws.recv()
                    if not raw:
                        raise CloudSyncError("Empty WebSocket frame from Colab kernel")
                except _websocket.WebSocketTimeoutException:
                    ws.ping()
                    continue

                msg = json.loads(raw)
                if msg.get("parent_header", {}).get("msg_id") != msg_id:
                    continue
                mtype = msg.get("msg_type")
                content = msg.get("content", {})
                if mtype == "stream":
                    if content.get("name") == "stderr":
                        stderr_parts.append(content.get("text", ""))
                    else:
                        stdout_parts.append(content.get("text", ""))
                elif mtype == "error":
                    reply_ok = False
                    err_summary = f"{content.get('ename')}: {content.get('evalue')}"
                elif mtype == "execute_reply":
                    got_reply = True
                    if content.get("status") != "ok":
                        reply_ok = False
                elif mtype == "status" and content.get("execution_state") == "idle":
                    got_idle = True
                if got_reply and got_idle:
                    break
        finally:
            try:
                ws.close()
            except Exception:
                pass

        if not reply_ok:
            raise CloudSyncError(
                f"Colab kernel error: {err_summary or ''.join(stderr_parts)[-500:]}"
            )

        out_text = "".join(stdout_parts)
        marker = "__HUB_V2_JSON__"
        idx = out_text.rfind(marker)
        if idx == -1:
            raise CloudSyncError(f"Missing JSON result sentinel from Colab kernel: {out_text[-300:]!r}")
        return json.loads(out_text[idx + len(marker) :].strip())


def _project_parquet_columns(
    src_path: Path,
    dst_path: Path,
    columns: Sequence[str],
    *,
    always_keep: Sequence[str] = ("date", "trade_date", "code", "thscode"),
) -> tuple[int, str]:
    """Write a Zstd level-6 column-projected Parquet shard for Mode B slim transfer."""
    pf = pq.ParquetFile(src_path)
    avail = set(pf.schema_arrow.names)
    ordered: list[str] = []
    seen: set[str] = set()
    for c in (*always_keep, *columns):
        if c in avail and c not in seen:
            ordered.append(c)
            seen.add(c)
    if not ordered or len(ordered) == len(avail):
        # Nothing to prune; caller can transfer source directly
        return int(src_path.stat().st_size), compute_sha256(src_path)
    table = pq.read_table(src_path, columns=ordered)
    pq.write_table(
        table,
        dst_path,
        compression=PARQUET_COMPRESSION,
        compression_level=PARQUET_COMPRESSION_LEVEL,
    )
    return int(dst_path.stat().st_size), compute_sha256(dst_path)


def _build_colab_probe_code(preferred_dir: str, fallback_dir: str, rel_paths: Sequence[str]) -> str:
    return f"""
import hashlib, json, os
from pathlib import Path

preferred = Path({preferred_dir!r})
fallback = Path({fallback_dir!r})
dest = preferred
try:
    dest.mkdir(parents=True, exist_ok=True)
    probe = dest / ".write_probe"
    probe.write_text("ok")
    probe.unlink()
except Exception:
    dest = fallback
    dest.mkdir(parents=True, exist_ok=True)

hashes = {{}}
sizes = {{}}
for rp in {json.dumps(list(rel_paths))}:
    fp = dest / rp
    if fp.is_file():
        sizes[rp] = fp.stat().st_size
        h = hashlib.sha256()
        with fp.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(chunk)
        hashes[rp] = h.hexdigest()

mpath = dest / "manifests" / "manifest.json"
remote_manifest_sha = None
if mpath.is_file():
    try:
        remote_manifest_sha = json.loads(mpath.read_text()).get("manifest_sha256")
    except Exception:
        pass

print("__HUB_V2_JSON__" + json.dumps({{
    "dest_dir": str(dest),
    "remote_manifest_sha256": remote_manifest_sha,
    "hashes": hashes,
    "sizes": sizes,
}}))
"""


def _build_colab_mode_a_code(
    preferred_dir: str,
    fallback_dir: str,
    shards: Sequence[dict[str, Any]],
    manifest_json_str: str,
    access_token: str,
    max_workers: int,
    force: bool,
) -> str:
    # Encode token as base64 in transit payload only so it never appears verbatim in logs/tracebacks
    token_b64 = base64.b64encode(access_token.encode("utf-8")).decode("ascii")
    slim_shards = [
        {
            "rel_path": s["rel_path"],
            "size_bytes": int(s["size_bytes"]),
            "sha256": s["sha256"],
            "gdrive_file_id": s["gdrive_file_id"],
        }
        for s in shards
    ]
    return f"""
import base64, concurrent.futures, hashlib, json, os, time, urllib.request, urllib.error, uuid
from pathlib import Path

t0 = time.monotonic()
preferred = Path({preferred_dir!r})
fallback = Path({fallback_dir!r})
dest = preferred
try:
    dest.mkdir(parents=True, exist_ok=True)
    probe = dest / ".write_probe"
    probe.write_text("ok")
    probe.unlink()
except Exception:
    dest = fallback
    dest.mkdir(parents=True, exist_ok=True)

_tok = base64.b64decode({token_b64!r}).decode("utf-8")
_shards = {json.dumps(slim_shards)}
_force = {bool(force)!r}
_backoff = {DEFAULT_RATE_LIMIT_BACKOFF_SEC!r}

def _sha(path):
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def _pull_one(item):
    rp = item["rel_path"]
    exp_size = int(item["size_bytes"])
    exp_sha = item["sha256"]
    fid = item["gdrive_file_id"]
    target = dest / rp
    if not _force and target.is_file() and target.stat().st_size == exp_size:
        if _sha(target) == exp_sha:
            return ("skipped", rp, exp_size)
    target.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://www.googleapis.com/drive/v3/files/{{fid}}?alt=media"
    for attempt in range(len(_backoff) + 1):
        tmp = target.with_name(f".{{target.name}}.tmp.{{uuid.uuid4().hex[:8]}}")
        try:
            req = urllib.request.Request(url, headers={{"Authorization": "Bearer " + _tok}})
            h = hashlib.sha256()
            nbytes = 0
            with urllib.request.urlopen(req, timeout=300) as resp, tmp.open("wb") as fh:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    fh.write(chunk)
                    h.update(chunk)
                    nbytes += len(chunk)
            if nbytes != exp_size or h.hexdigest() != exp_sha:
                raise RuntimeError(f"Integrity mismatch on {{rp}}")
            os.replace(tmp, target)
            return ("downloaded", rp, nbytes)
        except urllib.error.HTTPError as exc:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            if exc.code in (403, 429, 500, 502, 503, 504) and attempt < len(_backoff):
                time.sleep(_backoff[attempt])
                continue
            raise RuntimeError(f"Drive HTTP {{exc.code}} on {{rp}}") from None
        except Exception as exc:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            if attempt < len(_backoff):
                time.sleep(_backoff[attempt])
                continue
            raise RuntimeError(f"Drive pull failed on {{rp}}: {{type(exc).__name__}}") from None

downloaded, skipped = [], []
bytes_dl, bytes_sk = 0, 0
workers = max(1, min({int(max_workers)}, len(_shards) or 1))
with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
    for status, rp, nb in pool.map(_pull_one, _shards):
        if status == "downloaded":
            downloaded.append(rp)
            bytes_dl += nb
        else:
            skipped.append(rp)
            bytes_sk += nb

mpath = dest / "manifests" / "manifest.json"
mpath.parent.mkdir(parents=True, exist_ok=True)
tmp_m = mpath.with_name(".manifest.json.tmp")
tmp_m.write_text({manifest_json_str!r}, encoding="utf-8")
os.replace(tmp_m, mpath)

elapsed = max(1e-6, time.monotonic() - t0)
print("__HUB_V2_JSON__" + json.dumps({{
    "dest_dir": str(dest),
    "downloaded": sorted(downloaded),
    "skipped": sorted(skipped),
    "bytes_downloaded": bytes_dl,
    "bytes_skipped": bytes_sk,
    "elapsed_sec": round(elapsed, 3),
    "throughput_mb_s": round((bytes_dl / (1024 * 1024)) / elapsed, 2),
}}))
"""


def _build_colab_commit_code(
    dest_dir: str,
    staging_abs_dir: str,
    staged_items: Sequence[dict[str, Any]],
    manifest_json_str: str,
) -> str:
    return f"""
import hashlib, json, os, shutil
from pathlib import Path

dest = Path({dest_dir!r})
staging = Path({staging_abs_dir!r})
dest.mkdir(parents=True, exist_ok=True)

verified = []
for item in {json.dumps(list(staged_items))}:
    src = staging / item["staged_name"]
    dst = dest / item["rel_path"]
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not src.is_file():
        raise FileNotFoundError(f"Missing staged shard: {{src}}")
    sz = src.stat().st_size
    if sz != int(item["size_bytes"]):
        raise RuntimeError(f"Size mismatch on {{item['rel_path']}}: {{sz}} != {{item['size_bytes']}}")
    h = hashlib.sha256()
    with src.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    actual_sha = h.hexdigest()
    if actual_sha != item["sha256"]:
        raise RuntimeError(f"SHA256 mismatch on {{item['rel_path']}}: {{actual_sha}} != {{item['sha256']}}")
    tmp_dst = dst.with_name(f".{{dst.name}}.tmp")
    shutil.move(str(src), str(tmp_dst))
    os.replace(tmp_dst, dst)
    verified.append(item["rel_path"])

shutil.rmtree(staging, ignore_errors=True)
mpath = dest / "manifests" / "manifest.json"
mpath.parent.mkdir(parents=True, exist_ok=True)
tmp_m = mpath.with_name(".manifest.json.tmp")
tmp_m.write_text({manifest_json_str!r}, encoding="utf-8")
os.replace(tmp_m, mpath)

print("__HUB_V2_JSON__" + json.dumps({{
    "dest_dir": str(dest),
    "verified": sorted(verified),
}}))
"""


def pull_into_colab(
    hub_root: Path | str = DEFAULT_HUB_ROOT,
    *,
    manifest_path: Path | str | None = None,
    colab_url: str | None = None,
    colab_token: str | None = None,
    drive_access_token: str | None = None,
    mode: str = "auto",
    remote_dir: str = DEFAULT_COLAB_SCRATCH_DIR,
    layers: Sequence[str] | None = None,
    groups: Sequence[str] | None = None,
    years: Sequence[int] | None = None,
    columns: Sequence[str] | None = None,
    max_workers: int = 4,
    chunk_mb: int = 16,
    force: bool = False,
    dry_run: bool = False,
    session_factory: Callable[[], requests.Session] | None = None,
    kernel_cls: type[_ColabKernelSession] = _ColabKernelSession,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Zero-popup dual-mode pull of ``hub_v2`` shards into a headless Colab runtime.

    - **Mode A (``mode="drive"`` or ``mode="auto"`` with ``drive_access_token``)**:
      Streams shards concurrently inside Colab directly from Google Drive v3
      ``alt=media`` over Google's internal backbone (150-300 MB/s) into
      ``/mnt/local-scratch/hub_v2/`` with exact SHA-256 verification.
    - **Mode B (``mode="delta"`` or fallback when no Drive token is available)**:
      Probes remote ``/mnt/local-scratch/hub_v2/`` SHA-256 hashes first, skips all
      already-synced cold shards, optionally column-prunes & Zstd-compresses requested
      columns, transfers ONLY missing/changed delta shards concurrently, and verifies
      exact byte size & SHA-256 on Colab disk.
    """
    t0 = time.monotonic()
    if mode not in ("auto", "drive", "delta"):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'auto', 'drive', or 'delta'")

    root = Path(hub_root).expanduser().resolve()
    mpath = manifest_path_for(root, manifest_path)
    manifest = load_manifest(mpath)
    eff_layers = DEFAULT_PULL_LAYERS if layers is None else layers
    shards = select_shards(manifest, layers=eff_layers, groups=groups, years=years)

    url = (colab_url or os.environ.get("COLAB_URL", "")).strip().rstrip("/")
    token = (colab_token or os.environ.get("COLAB_TOKEN", "")).strip()
    d_token = (drive_access_token or os.environ.get("GDRIVE_ACCESS_TOKEN", "")).strip()

    all_have_drive_ids = bool(shards) and all(bool(s.get("gdrive_file_id")) for s in shards)
    if mode == "drive":
        if not d_token:
            raise CloudSyncError("mode='drive' requires drive_access_token or GDRIVE_ACCESS_TOKEN")
        if not all_have_drive_ids:
            raise CloudSyncError("mode='drive' requires all selected shards to have gdrive_file_id")
        chosen_mode = "drive"
    elif mode == "delta":
        chosen_mode = "delta"
    else:
        chosen_mode = "drive" if (d_token and all_have_drive_ids and not columns) else "delta"

    if dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "mode": f"colab_{chosen_mode}",
            "remote_dir": remote_dir,
            "manifest_sha256": manifest.get("manifest_sha256"),
            "selected_shards": [s["rel_path"] for s in shards],
            "selected_bytes": sum(int(s["size_bytes"]) for s in shards),
            "columns": list(columns) if columns else None,
        }

    if not url or not token:
        raise CloudSyncError("Set COLAB_URL and COLAB_TOKEN environment variables for Colab pull")

    sess = session_factory() if session_factory else requests.Session()
    sess.headers.update(_colab_headers(token))
    manifest_json_str = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"

    # Mode A: Google Internal Backbone Drive v3 Concurrent Pull inside Colab
    if chosen_mode == "drive":
        if log_fn:
            log_fn(f"[colab] Mode A (Drive internal backbone) pulling {len(shards)} shards -> {remote_dir}")
        with kernel_cls(url, token, sess) as kernel:
            code = _build_colab_mode_a_code(
                preferred_dir=remote_dir,
                fallback_dir=FALLBACK_COLAB_DIR,
                shards=shards,
                manifest_json_str=manifest_json_str,
                access_token=d_token,
                max_workers=max(1, max_workers),
                force=force,
            )
            res = kernel.execute_json(code, timeout_sec=600)
        elapsed = max(1e-6, time.monotonic() - t0)
        return {
            "ok": True,
            "mode": "colab_drive",
            "remote_dir": res["dest_dir"],
            "manifest_sha256": manifest.get("manifest_sha256"),
            "downloaded": res["downloaded"],
            "skipped": res["skipped"],
            "bytes_transferred": int(res["bytes_downloaded"]),
            "bytes_skipped": int(res["bytes_skipped"]),
            "verified_sha256": True,
            "elapsed_sec": round(elapsed, 3),
            "remote_elapsed_sec": res.get("elapsed_sec"),
            "throughput_mb_s": res.get("throughput_mb_s"),
        }

    # Mode B: Zstd Delta Sync (SHA-256 skip + optional column projection + concurrent transfer)
    if log_fn:
        log_fn(f"[colab] Mode B (Zstd delta sync) inspecting {len(shards)} shards on {remote_dir}")

    prefix = _detect_colab_content_prefix(url, sess)
    staging_id = f".hub_v2_stage_{uuid.uuid4().hex[:8]}"
    staging_rel = f"{prefix}/{staging_id}" if prefix else staging_id
    staging_abs = f"/content/{staging_id}"

    with kernel_cls(url, token, sess) as kernel:
        probe_res = kernel.execute_json(
            _build_colab_probe_code(remote_dir, FALLBACK_COLAB_DIR, [s["rel_path"] for s in shards]),
            timeout_sec=180,
        )
        effective_remote_dir = str(probe_res["dest_dir"])
        remote_hashes: dict[str, str] = dict(probe_res.get("hashes", {}))

        skipped: list[str] = []
        bytes_skipped = 0
        to_transfer: list[tuple[dict[str, Any], Path, int, str]] = []

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            for idx, entry in enumerate(shards):
                rel_path = str(entry["rel_path"])
                local_src = root / rel_path
                if not local_src.is_file():
                    raise FileNotFoundError(f"Local shard missing for Colab sync: {local_src}")

                transfer_path = local_src
                expected_size = int(entry["size_bytes"])
                expected_sha = str(entry["sha256"])

                if columns and local_src.suffix == ".parquet":
                    proj_fp = td_path / f"proj_{idx}_{local_src.name}"
                    p_size, p_sha = _project_parquet_columns(local_src, proj_fp, columns)
                    if proj_fp.is_file():
                        transfer_path = proj_fp
                        expected_size = p_size
                        expected_sha = p_sha

                if not force and remote_hashes.get(rel_path) == expected_sha:
                    skipped.append(rel_path)
                    bytes_skipped += expected_size
                    continue

                to_transfer.append((entry, transfer_path, expected_size, expected_sha))

            downloaded: list[str] = []
            bytes_transferred = 0
            if to_transfer:
                _ensure_colab_dir(url, sess, staging_rel)
                chunk_bytes = max(1, int(chunk_mb)) * 1024 * 1024
                staged_items: list[dict[str, Any]] = []
                tls = threading.local()

                def _worker_sess() -> requests.Session:
                    s = getattr(tls, "sess", None)
                    if s is None:
                        s = session_factory() if session_factory else requests.Session()
                        s.headers.update(_colab_headers(token))
                        tls.sess = s
                    return s

                def _upload_one(
                    job: tuple[int, dict[str, Any], Path, int, str]
                ) -> dict[str, Any]:
                    idx, entry, fp, exp_size, exp_sha = job
                    staged_name = f"s{idx:04d}_{Path(entry['rel_path']).name}"
                    remote_staged_rel = f"{staging_rel}/{staged_name}"
                    _upload_file_to_colab_staging(
                        url,
                        _worker_sess(),
                        fp,
                        remote_staged_rel,
                        chunk_bytes=chunk_bytes,
                    )
                    return {
                        "rel_path": entry["rel_path"],
                        "staged_name": staged_name,
                        "size_bytes": exp_size,
                        "sha256": exp_sha,
                    }

                jobs = [
                    (i, entry, fp, exp_size, exp_sha)
                    for i, (entry, fp, exp_size, exp_sha) in enumerate(to_transfer)
                ]
                workers = max(1, min(int(max_workers), len(jobs)))
                if workers == 1:
                    staged_items = [_upload_one(j) for j in jobs]
                else:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                        staged_items = list(pool.map(_upload_one, jobs))

                commit_res = kernel.execute_json(
                    _build_colab_commit_code(
                        dest_dir=effective_remote_dir,
                        staging_abs_dir=staging_abs,
                        staged_items=staged_items,
                        manifest_json_str=manifest_json_str,
                    ),
                    timeout_sec=300,
                )
                downloaded = list(commit_res["verified"])
                bytes_transferred = sum(int(it["size_bytes"]) for it in staged_items)
            else:
                # Ensure remote manifest.json is up-to-date even on 100% skip
                kernel.execute_json(
                    _build_colab_commit_code(
                        dest_dir=effective_remote_dir,
                        staging_abs_dir=staging_abs,
                        staged_items=[],
                        manifest_json_str=manifest_json_str,
                    ),
                    timeout_sec=120,
                )

    elapsed = max(1e-6, time.monotonic() - t0)
    return {
        "ok": True,
        "mode": "colab_delta",
        "remote_dir": effective_remote_dir,
        "manifest_sha256": manifest.get("manifest_sha256"),
        "downloaded": sorted(downloaded),
        "skipped": sorted(skipped),
        "bytes_transferred": bytes_transferred,
        "bytes_skipped": bytes_skipped,
        "columns": list(columns) if columns else None,
        "verified_sha256": True,
        "elapsed_sec": round(elapsed, 3),
        "throughput_mb_s": round((bytes_transferred / (1024 * 1024)) / elapsed, 2),
    }


def verify_remote_colab(
    hub_root: Path | str = DEFAULT_HUB_ROOT,
    *,
    manifest_path: Path | str | None = None,
    colab_url: str | None = None,
    colab_token: str | None = None,
    remote_dir: str = DEFAULT_COLAB_SCRATCH_DIR,
    layers: Sequence[str] | None = None,
    groups: Sequence[str] | None = None,
    years: Sequence[int] | None = None,
    session_factory: Callable[[], requests.Session] | None = None,
    kernel_cls: type[_ColabKernelSession] = _ColabKernelSession,
) -> dict[str, Any]:
    """Verify remote Colab scratch dir SHA-256 parity against local ``manifest.json``."""
    root = Path(hub_root).expanduser().resolve()
    mpath = manifest_path_for(root, manifest_path)
    manifest = load_manifest(mpath)
    eff_layers = DEFAULT_PULL_LAYERS if layers is None else layers
    shards = select_shards(manifest, layers=eff_layers, groups=groups, years=years)

    url = (colab_url or os.environ.get("COLAB_URL", "")).strip().rstrip("/")
    token = (colab_token or os.environ.get("COLAB_TOKEN", "")).strip()
    if not url or not token:
        raise CloudSyncError("Set COLAB_URL and COLAB_TOKEN environment variables")

    sess = session_factory() if session_factory else requests.Session()
    sess.headers.update(_colab_headers(token))
    with kernel_cls(url, token, sess) as kernel:
        probe = kernel.execute_json(
            _build_colab_probe_code(remote_dir, FALLBACK_COLAB_DIR, [s["rel_path"] for s in shards]),
            timeout_sec=180,
        )

    remote_hashes = probe.get("hashes", {})
    matched: list[str] = []
    missing: list[str] = []
    mismatched: list[str] = []
    for s in shards:
        rp = str(s["rel_path"])
        if rp not in remote_hashes:
            missing.append(rp)
        elif remote_hashes[rp] == s["sha256"]:
            matched.append(rp)
        else:
            mismatched.append(rp)

    return {
        "ok": not missing and not mismatched,
        "remote_dir": probe.get("dest_dir"),
        "local_manifest_sha256": manifest.get("manifest_sha256"),
        "remote_manifest_sha256": probe.get("remote_manifest_sha256"),
        "matched_count": len(matched),
        "total_checked": len(shards),
        "missing": missing,
        "mismatched": mismatched,
    }


def collect_hub_status(
    hub_root: Path | str = DEFAULT_HUB_ROOT,
    *,
    manifest_path: Path | str | None = None,
) -> dict[str, Any]:
    """Inspect ``hub_root`` across Silver, Features, and Manifests for CLI ``status``."""
    root = Path(hub_root).expanduser().resolve()
    mpath = manifest_path_for(root, manifest_path)

    layers_summary: dict[str, dict[str, Any]] = {}
    for layer in SCAN_LAYERS:
        files = discover_hub_files(root, layers=(layer,))
        groups_info: dict[str, dict[str, Any]] = {}
        layer_bytes = 0
        for fp in files:
            rel_path = fp.relative_to(root).as_posix()
            _, grp = _derive_layer_and_group(rel_path)
            sz = int(fp.stat().st_size)
            layer_bytes += sz
            g = groups_info.setdefault(
                grp,
                {"shards": 0, "cold": 0, "hot": 0, "bytes": 0, "mb": 0.0},
            )
            g["shards"] += 1
            if classify_cold_or_hot(rel_path) == "cold":
                g["cold"] += 1
            else:
                g["hot"] += 1
            g["bytes"] += sz
        for g in groups_info.values():
            g["mb"] = round(g["bytes"] / (1024 * 1024), 2)
        layers_summary[layer] = {
            "shard_count": len(files),
            "total_bytes": layer_bytes,
            "total_mb": round(layer_bytes / (1024 * 1024), 2),
            "groups": groups_info,
        }

    manifest_info: dict[str, Any] = {"exists": mpath.is_file(), "path": str(mpath)}
    if mpath.is_file():
        m = load_json(mpath, default={})
        shards = m.get("shards", []) if isinstance(m, dict) else []
        synced = sum(
            1
            for s in shards
            if isinstance(s, dict)
            and s.get("gdrive_file_id")
            and s.get("gdrive_sha256") == s.get("sha256")
        )
        manifest_info.update(
            {
                "manifest_sha256": m.get("manifest_sha256"),
                "generated_at_utc": m.get("generated_at_utc"),
                "shard_count": len(shards),
                "cold_count": m.get("summary", {}).get("cold_count", 0),
                "hot_count": m.get("summary", {}).get("hot_count", 0),
                "synced_to_gdrive": synced,
                "gdrive_folder": m.get("gdrive", {}).get("folder_name"),
                "gdrive_root_folder_id": m.get("gdrive", {}).get("root_folder_id"),
            }
        )

    total_bytes = sum(v["total_bytes"] for v in layers_summary.values())
    return {
        "hub_root": str(root),
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "layers": layers_summary,
        "manifest": manifest_info,
    }
