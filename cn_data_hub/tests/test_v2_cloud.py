"""Offline pytest suite for cn_data_hub v2 Phase 3 (cloud.py, cli.py, __main__.py).

All Google Drive CLI calls, Drive v3 HTTP streams, and Colab Jupyter/WebSocket
interactions are mocked in-memory — zero network calls, zero production writes.
"""

from __future__ import annotations

import base64
import io
import json
import subprocess
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from cn_data_hub.v2 import cli as v2_cli
from cn_data_hub.v2 import cloud as v2_cloud
from cn_data_hub.v2.cloud import (
    CloudSyncError,
    GDriveAuthError,
    GDriveClient,
    GDriveRateLimitError,
    GDriveSecurityError,
    build_manifest,
    classify_cold_or_hot,
    collect_hub_status,
    compute_sha256,
    load_manifest,
    pull_from_gdrive_direct,
    pull_into_colab,
    push_to_gdrive,
    select_shards,
    verify_manifest,
    verify_remote_colab,
)


def _write_parquet(path: Path, df: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, path, compression="zstd", compression_level=6)
    return path


def _make_sample_hub(tmp_path: Path) -> Path:
    """Create a realistic mini ~/.qlib/hub_v2 tree with cold/hot silver & features shards."""
    hub = tmp_path / "hub_v2"

    # Silver cold + hot shards
    _write_parquet(
        hub / "silver" / "bars_1d" / "equities" / "year=2024.parquet",
        pd.DataFrame(
            {
                "date": ["2024-01-02", "2024-12-31"],
                "code": ["000001.SZ", "000001.SZ"],
                "raw_close": [10.0, 11.5],
            }
        ),
    )
    _write_parquet(
        hub / "silver" / "bars_1d" / "equities" / "year=2025.parquet",
        pd.DataFrame(
            {
                "date": ["2025-01-02", "2025-12-31"],
                "code": ["000001.SZ", "000001.SZ"],
                "raw_close": [11.6, 12.2],
            }
        ),
    )
    _write_parquet(
        hub / "silver" / "bars_1d" / "equities" / "year=2026_ytd.parquet",
        pd.DataFrame(
            {
                "date": ["2026-01-05", "2026-12-14"],
                "code": ["000001.SZ", "000001.SZ"],
                "raw_close": [12.3, 13.0],
            }
        ),
    )
    _write_parquet(
        hub / "silver" / "bars_1d" / "benchmarks.parquet",
        pd.DataFrame({"date": ["2024-01-02", "2026-12-14"], "csi300": [3400.0, 3900.0]}),
    )

    # Gold feature groups (cold + hot)
    _write_parquet(
        hub / "features" / "fg_price_vol" / "year=2025.parquet",
        pd.DataFrame(
            {
                "date": ["2025-01-02", "2025-12-31"],
                "code": ["000001.SZ", "000001.SZ"],
                "roc_5": [0.01, -0.02],
                "vol_20": [0.22, 0.19],
                "ma_bias_20": [0.03, -0.01],
            }
        ),
    )
    _write_parquet(
        hub / "features" / "fg_price_vol" / "year=2026_ytd.parquet",
        pd.DataFrame(
            {
                "date": ["2026-01-05", "2026-12-14"],
                "code": ["000001.SZ", "000001.SZ"],
                "roc_5": [0.02, 0.04],
                "vol_20": [0.18, 0.21],
                "ma_bias_20": [0.01, 0.02],
            }
        ),
    )
    _write_parquet(
        hub / "features" / "fg_micro_daily" / "year=2026_ytd.parquet",
        pd.DataFrame(
            {
                "date": ["2026-01-05", "2026-12-14"],
                "code": ["000001.SZ", "000001.SZ"],
                "overnight_ret": [0.005, -0.002],
                "intraday_ret": [0.01, 0.015],
            }
        ),
    )

    # Noise files that MUST be ignored
    (hub / "silver" / ".hidden.parquet").write_bytes(b"ignore")
    (hub / "features" / ".fg_price_vol.tmp.12345").write_bytes(b"ignore")
    (hub / ".cn_data_hub.lock").write_text("{}")

    return hub


# ---------------------------------------------------------------------------
# Fake In-Memory Google Drive Server for bare `gdrive` CLI simulation
# ---------------------------------------------------------------------------
class FakeGDriveRunner:
    """In-memory mock of bare `gdrive` CLI supporting search/ls/mkdir/upload/update/download."""

    def __init__(self, *, fail_first_n_rate_limit: int = 0) -> None:
        self.nodes: dict[str, dict[str, Any]] = {}
        self.blobs: dict[str, bytes] = {}
        self._seq = 0
        self.calls: list[list[str]] = []
        self.fail_remaining = fail_first_n_rate_limit

    def _next_id(self, prefix: str) -> str:
        self._seq += 1
        return f"{prefix}_{self._seq:04d}"

    def __call__(
        self,
        cmd: list[str],
        *,
        capture_output: bool = True,
        text: bool = True,
        timeout: int = 600,
        check: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        self.calls.append(list(cmd))
        assert cmd[0] == "gdrive", f"Must invoke bare gdrive, got {cmd[0]}"

        if self.fail_remaining > 0:
            self.fail_remaining -= 1
            return subprocess.CompletedProcess(
                cmd,
                1,
                stdout="",
                stderr=(
                    "searching: googleapi: Error 403: Quota exceeded for quota metric 'Queries' "
                    "(defaultPerMinutePerProject 12000), RATE_LIMIT_EXCEEDED, rateLimitExceeded"
                ),
            )

        ns, op = cmd[1], cmd[2]
        rest = [c for c in cmd[3:] if c != "--json"]

        if ns == "readonly" and op == "search":
            name_exact = rest[rest.index("--name-exact") + 1] if "--name-exact" in rest else None
            parent_id = rest[rest.index("--parent-id") + 1] if "--parent-id" in rest else None
            want_folder = "--type" in rest and rest[rest.index("--type") + 1] == "folder"
            matches = []
            for n in self.nodes.values():
                if name_exact and n["name"] != name_exact:
                    continue
                if parent_id and n.get("parent_id") != parent_id:
                    continue
                if want_folder and n["mimeType"] != "application/vnd.google-apps.folder":
                    continue
                matches.append(n)
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps({"files": matches}), stderr="")

        if ns == "readonly" and op == "ls":
            folder_id = rest[0]
            matches = [n for n in self.nodes.values() if n.get("parent_id") == folder_id]
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps({"files": matches}), stderr="")

        if ns == "readonly" and op == "download":
            file_id = rest[0]
            out_path = Path(rest[rest.index("--out") + 1])
            out_path.write_bytes(self.blobs[file_id])
            return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

        if ns == "mutate" and op == "mkdir":
            name = rest[0]
            parent_id = rest[rest.index("--parent") + 1] if "--parent" in rest else None
            fid = self._next_id("fld")
            node = {
                "id": fid,
                "name": name,
                "parent_id": parent_id,
                "mimeType": "application/vnd.google-apps.folder",
            }
            self.nodes[fid] = node
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(node), stderr="")

        if ns == "mutate" and op == "upload":
            local_fp = Path(rest[0])
            parent_id = rest[rest.index("--parent") + 1]
            fid = self._next_id("fil")
            node = {
                "id": fid,
                "name": local_fp.name,
                "parent_id": parent_id,
                "mimeType": "application/octet-stream",
            }
            self.nodes[fid] = node
            self.blobs[fid] = local_fp.read_bytes()
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(node), stderr="")

        if ns == "mutate" and op == "update":
            file_id = rest[0]
            local_fp = Path(rest[1])
            assert file_id in self.nodes, f"Unknown file_id {file_id}"
            self.blobs[file_id] = local_fp.read_bytes()
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(self.nodes[file_id]), stderr="")

        raise AssertionError(f"Unhandled mock gdrive command: {cmd}")


# ---------------------------------------------------------------------------
# 1. Manifest & Verification Tests
# ---------------------------------------------------------------------------
def test_classify_cold_or_hot() -> None:
    assert classify_cold_or_hot("silver/bars_1d/equities/year=2019.parquet") == "cold"
    assert classify_cold_or_hot("features/fg_price_vol/year=2025.parquet") == "cold"
    assert classify_cold_or_hot("features/fg_price_vol/year=2026_ytd.parquet") == "hot"
    assert classify_cold_or_hot("silver/bars_1d/benchmarks.parquet") == "hot"
    assert classify_cold_or_hot("silver/pit_ledger/fundamentals_yjbb.parquet") == "hot"
    assert classify_cold_or_hot("features/fg_price_vol/year=2025.parquet", hot_year=2025) == "hot"


def test_build_and_verify_manifest(tmp_path: Path) -> None:
    hub = _make_sample_hub(tmp_path)
    manifest = build_manifest(hub)

    assert manifest["summary"]["shard_count"] == 7
    assert manifest["summary"]["cold_count"] == 3
    assert manifest["summary"]["hot_count"] == 4
    assert len(manifest["manifest_sha256"]) == 64

    by_path = {s["rel_path"]: s for s in manifest["shards"]}
    eq_2024 = by_path["silver/bars_1d/equities/year=2024.parquet"]
    assert eq_2024["cold_or_hot"] == "cold"
    assert eq_2024["row_count"] == 2
    assert eq_2024["min_date"] == "2024-01-02"
    assert eq_2024["max_date"] == "2024-12-31"
    assert eq_2024["group"] == "bars_1d/equities"

    pv_ytd = by_path["features/fg_price_vol/year=2026_ytd.parquet"]
    assert pv_ytd["cold_or_hot"] == "hot"
    assert pv_ytd["group"] == "fg_price_vol"
    assert pv_ytd["year"] == 2026

    # Verify clean pass
    vres = verify_manifest(hub)
    assert vres["ok"] is True
    assert vres["verified_count"] == 7
    assert vres["missing"] == []
    assert vres["untracked"] == []

    # Same-size byte corruption MUST be caught by SHA-256 check
    target = hub / "features" / "fg_micro_daily" / "year=2026_ytd.parquet"
    raw = bytearray(target.read_bytes())
    raw[-1] ^= 0xFF
    target.write_bytes(bytes(raw))
    vres_corrupt = verify_manifest(hub)
    assert vres_corrupt["ok"] is False
    assert len(vres_corrupt["sha256_mismatch"]) == 1
    assert vres_corrupt["sha256_mismatch"][0]["rel_path"] == "features/fg_micro_daily/year=2026_ytd.parquet"

    # Untracked file detection
    _write_parquet(
        hub / "features" / "fg_micro_daily" / "year=2025.parquet",
        pd.DataFrame({"date": ["2025-01-02"], "code": ["000001.SZ"], "overnight_ret": [0.0]}),
    )
    vres_untracked = verify_manifest(hub)
    assert "features/fg_micro_daily/year=2025.parquet" in vres_untracked["untracked"]


# ---------------------------------------------------------------------------
# 2. GDriveClient Rate-Limit Backoff & Security Guardrails
# ---------------------------------------------------------------------------
def test_gdrive_rate_limit_backoff_and_jitter() -> None:
    runner = FakeGDriveRunner(fail_first_n_rate_limit=3)
    sleeps: list[float] = []
    client = GDriveClient(
        backoff_schedule=(5.0, 15.0, 35.0, 65.0),
        jitter_max_sec=2.0,
        min_interval_sec=0.0,
        runner=runner,
        sleep_fn=sleeps.append,
        rand_fn=lambda a, b: 1.5,
    )
    hits = client.search_folder("qlib_hub_v2")
    assert hits == []
    assert client.retry_count == 3
    assert sleeps == [6.5, 16.5, 36.5]


def test_gdrive_rate_limit_exhausted_raises() -> None:
    runner = FakeGDriveRunner(fail_first_n_rate_limit=10)
    sleeps: list[float] = []
    client = GDriveClient(
        backoff_schedule=(5.0, 15.0, 35.0, 65.0),
        jitter_max_sec=0.0,
        min_interval_sec=0.0,
        runner=runner,
        sleep_fn=sleeps.append,
    )
    with pytest.raises(GDriveRateLimitError):
        client.search_folder("qlib_hub_v2")
    assert sleeps == [5.0, 15.0, 35.0, 65.0]


def test_gdrive_auth_error_fails_fast_without_retry() -> None:
    calls = 0

    def _auth_fail(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        nonlocal calls
        calls += 1
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="needs authentication")

    client = GDriveClient(min_interval_sec=0.0, runner=_auth_fail, sleep_fn=lambda _: None)
    with pytest.raises(GDriveAuthError):
        client.search_folder("qlib_hub_v2")
    assert calls == 1


def test_gdrive_security_guardrails_block_share_and_trash() -> None:
    client = GDriveClient(min_interval_sec=0.0, runner=FakeGDriveRunner())
    with pytest.raises(GDriveSecurityError):
        client.run(["mutate", "share", "fil_0001", "--type", "anyone", "--role", "reader"])
    with pytest.raises(GDriveSecurityError):
        client.run(["mutate", "empty-trash", "--confirm"])
    with pytest.raises(GDriveSecurityError):
        client.run(["mutate", "trash", "fil_0001"])


# ---------------------------------------------------------------------------
# 3. Incremental Cold/Hot Google Drive Push
# ---------------------------------------------------------------------------
def test_push_to_gdrive_cold_skip_and_hot_inplace_update(tmp_path: Path) -> None:
    hub = _make_sample_hub(tmp_path)
    runner = FakeGDriveRunner(fail_first_n_rate_limit=1)
    client = GDriveClient(
        min_interval_sec=0.0,
        jitter_max_sec=0.0,
        runner=runner,
        sleep_fn=lambda _: None,
    )

    # Initial push: uploads all 7 shards + manifest.json
    res1 = push_to_gdrive(hub, client=client, use_lock=False)
    assert res1["ok"] is True
    assert len(res1["uploaded"]) == 7
    assert res1["updated"] == []
    assert res1["gdrive_retries"] == 1
    assert res1["root_folder_id"] is not None
    assert res1["manifest_file_id"] is not None

    m1 = load_manifest(hub / "manifests" / "manifest.json")
    hot_rel = "features/fg_price_vol/year=2026_ytd.parquet"
    cold_rel = "features/fg_price_vol/year=2025.parquet"
    orig_hot_id = {s["rel_path"]: s["gdrive_file_id"] for s in m1["shards"]}[hot_rel]
    orig_cold_id = {s["rel_path"]: s["gdrive_file_id"] for s in m1["shards"]}[cold_rel]

    # Second push with zero changes: 0ms skip, ZERO gdrive API calls!
    calls_before = len(runner.calls)
    res2 = push_to_gdrive(hub, client=client, use_lock=False)
    assert res2["uploaded"] == []
    assert res2["updated"] == []
    assert len(res2["skipped_cold"]) == 3
    assert len(res2["skipped_unchanged"]) == 4
    assert len(runner.calls) == calls_before

    # Daily hot update: modify ONLY year=2026_ytd.parquet
    _write_parquet(
        hub / hot_rel,
        pd.DataFrame(
            {
                "date": ["2026-01-05", "2026-12-14", "2026-12-15"],
                "code": ["000001.SZ", "000001.SZ", "000001.SZ"],
                "roc_5": [0.02, 0.04, 0.05],
                "vol_20": [0.18, 0.21, 0.20],
                "ma_bias_20": [0.01, 0.02, 0.03],
            }
        ),
    )
    calls_before_daily = len(runner.calls)
    res3 = push_to_gdrive(hub, client=client, use_lock=False)
    assert res3["uploaded"] == []
    assert res3["updated"] == [hot_rel]
    assert len(res3["skipped_cold"]) == 3
    assert len(res3["skipped_unchanged"]) == 3

    # Only 2 gdrive calls total for daily sync: update hot shard + update manifest.json!
    daily_cmds = runner.calls[calls_before_daily:]
    assert len(daily_cmds) == 2
    assert daily_cmds[0][:4] == ["gdrive", "mutate", "update", orig_hot_id]
    assert daily_cmds[1][:4] == ["gdrive", "mutate", "update", res1["manifest_file_id"]]

    # Verify cold ID unchanged & Drive blob matches updated hot file
    m3 = load_manifest(hub / "manifests" / "manifest.json")
    by_p3 = {s["rel_path"]: s for s in m3["shards"]}
    assert by_p3[cold_rel]["gdrive_file_id"] == orig_cold_id
    assert by_p3[hot_rel]["gdrive_file_id"] == orig_hot_id
    assert runner.blobs[orig_hot_id] == (hub / hot_rel).read_bytes()

    # Bootstrap recovery test: remove local manifest.json -> re-push adopts remote manifest & skips ALL!
    (hub / "manifests" / "manifest.json").unlink()
    res4 = push_to_gdrive(hub, client=client, use_lock=False)
    assert res4["uploaded"] == []
    assert res4["updated"] == []
    assert len(res4["skipped_cold"]) == 3
    assert len(res4["skipped_unchanged"]) == 4


def test_push_to_gdrive_dry_run_makes_no_mutations(tmp_path: Path) -> None:
    hub = _make_sample_hub(tmp_path)
    runner = FakeGDriveRunner()
    client = GDriveClient(min_interval_sec=0.0, runner=runner, sleep_fn=lambda _: None)

    res = push_to_gdrive(hub, client=client, dry_run=True, use_lock=False)
    assert res["dry_run"] is True
    assert len(res["uploaded"]) == 7
    assert not any(c[1] == "mutate" for c in runner.calls)


# ---------------------------------------------------------------------------
# 4. Colab Dual-Mode Pull Tests (Mode A Direct + Mode A Remote + Mode B Delta)
# ---------------------------------------------------------------------------
def test_select_shards_filters_layers_groups_years(tmp_path: Path) -> None:
    hub = _make_sample_hub(tmp_path)
    m = build_manifest(hub)

    f_only = select_shards(m, layers=["features"], groups=["fg_price_vol"], years=[2026])
    assert [s["rel_path"] for s in f_only] == ["features/fg_price_vol/year=2026_ytd.parquet"]

    # Unsharded auxiliary files (benchmarks.parquet) are retained when filtering silver by year
    s_2026 = select_shards(m, layers=["silver"], years=[2026])
    paths = [s["rel_path"] for s in s_2026]
    assert "silver/bars_1d/equities/year=2026_ytd.parquet" in paths
    assert "silver/bars_1d/benchmarks.parquet" in paths
    assert "silver/bars_1d/equities/year=2024.parquet" not in paths


class _FakeResponse:
    def __init__(self, status_code: int, body: bytes = b"", text: str = "") -> None:
        self.status_code = status_code
        self._body = body
        self.text = text

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def iter_content(self, chunk_size: int = 1024) -> Any:
        for i in range(0, len(self._body), chunk_size):
            yield self._body[i : i + chunk_size]


def test_pull_from_gdrive_direct_concurrent_and_integrity(tmp_path: Path) -> None:
    hub = _make_sample_hub(tmp_path)
    runner = FakeGDriveRunner()
    client = GDriveClient(min_interval_sec=0.0, runner=runner, sleep_fn=lambda _: None)
    push_to_gdrive(hub, client=client, use_lock=False)
    manifest = load_manifest(hub / "manifests" / "manifest.json")

    http_calls: list[str] = []
    fail_once = {"flag": True}

    class _FakeDriveSession:
        def __init__(self) -> None:
            self.headers: dict[str, str] = {}

        def get(self, url: str, stream: bool = True, timeout: Any = None) -> _FakeResponse:
            assert self.headers.get("Authorization") == "Bearer test-token-secret"
            http_calls.append(url)
            fid = url.split("/files/")[1].split("?")[0]
            if fail_once["flag"]:
                fail_once["flag"] = False
                return _FakeResponse(403, text="rateLimitExceeded")
            return _FakeResponse(200, body=runner.blobs[fid])

    dest = tmp_path / "colab_scratch"
    sleeps: list[float] = []
    res1 = pull_from_gdrive_direct(
        manifest,
        dest_dir=dest,
        access_token="test-token-secret",
        groups=["fg_price_vol"],
        max_workers=2,
        session_factory=_FakeDriveSession,  # type: ignore[arg-type]
        sleep_fn=sleeps.append,
    )
    assert res1["ok"] is True
    assert len(res1["downloaded"]) == 2
    assert res1["skipped"] == []
    assert sleeps == [v2_cloud.DEFAULT_RATE_LIMIT_BACKOFF_SEC[0]]
    assert (dest / "features" / "fg_price_vol" / "year=2025.parquet").is_file()

    # Second pull skips 100% with zero HTTP requests
    calls_before = len(http_calls)
    res2 = pull_from_gdrive_direct(
        manifest,
        dest_dir=dest,
        access_token="test-token-secret",
        groups=["fg_price_vol"],
        session_factory=_FakeDriveSession,  # type: ignore[arg-type]
        sleep_fn=sleeps.append,
    )
    assert res2["downloaded"] == []
    assert len(res2["skipped"]) == 2
    assert len(http_calls) == calls_before

    # Corrupted HTTP stream MUST fail SHA-256 verification and never overwrite target
    class _CorruptDriveSession(_FakeDriveSession):
        def get(self, url: str, stream: bool = True, timeout: Any = None) -> _FakeResponse:
            return _FakeResponse(200, body=b"corrupted-bytes")

    with pytest.raises(CloudSyncError, match="Integrity mismatch"):
        pull_from_gdrive_direct(
            manifest,
            dest_dir=tmp_path / "corrupt_dest",
            access_token="test-token-secret",
            groups=["fg_micro_daily"],
            session_factory=_CorruptDriveSession,  # type: ignore[arg-type]
        )


def test_pull_into_colab_mode_b_delta_and_column_projection(tmp_path: Path) -> None:
    hub = _make_sample_hub(tmp_path)
    build_manifest(hub)

    # Simulated remote Colab filesystem
    colab_fs = tmp_path / "sim_colab_root"
    colab_scratch = colab_fs / "scratch_hub"
    colab_content = colab_fs / "content"
    colab_content.mkdir(parents=True, exist_ok=True)

    # Pre-seed cold shard on Colab to verify 0-byte skip!
    cold_rel = "features/fg_price_vol/year=2025.parquet"
    hot_rel = "features/fg_price_vol/year=2026_ytd.parquet"
    preseeded = colab_scratch / cold_rel
    preseeded.parent.mkdir(parents=True, exist_ok=True)
    preseeded.write_bytes((hub / cold_rel).read_bytes())

    uploaded_paths: list[str] = []
    deleted_kernels: list[str] = []

    class _FakeColabSession:
        def __init__(self) -> None:
            self.headers: dict[str, str] = {}

        def _fs_path(self, url: str) -> Path:
            rel = url.split("/api/contents", 1)[1].split("?")[0].lstrip("/")
            if rel.startswith("content/"):
                rel = rel[len("content/") :]
            return colab_content / rel

        def get(self, url: str, timeout: int = 30) -> Any:
            if url.endswith("/api/contents"):
                return _JsonResp(200, {"content": [{"name": "content"}, {"name": "usr"}]})
            p = self._fs_path(url)
            if p.is_file():
                return _JsonResp(200, {"size": p.stat().st_size, "type": "file"})
            if p.is_dir():
                return _JsonResp(200, {"type": "directory"})
            return _JsonResp(404, {})

        def put(self, url: str, json: dict[str, Any], timeout: int = 300) -> Any:
            p = self._fs_path(url)
            if json.get("type") == "directory":
                p.mkdir(parents=True, exist_ok=True)
                return _JsonResp(201, {"type": "directory"})
            raw = base64.b64decode(json["content"])
            p.parent.mkdir(parents=True, exist_ok=True)
            chunk = json.get("chunk")
            if chunk is None or chunk == 1:
                p.write_bytes(raw)
            else:
                with p.open("ab") as fh:
                    fh.write(raw)
            uploaded_paths.append(p.name)
            return _JsonResp(200, {"size": p.stat().st_size})

        def post(self, url: str, json: dict[str, Any], timeout: int = 60) -> Any:
            return _JsonResp(201, {"id": "kern_test_1"})

        def delete(self, url: str, timeout: int = 30) -> Any:
            assert "/api/kernels/" in url, "Must only delete our own kernel, never runtime!"
            deleted_kernels.append(url.rsplit("/", 1)[-1])
            return _JsonResp(204, {})

    class _JsonResp:
        def __init__(self, status_code: int, data: dict[str, Any]) -> None:
            self.status_code = status_code
            self._data = data

        def json(self) -> dict[str, Any]:
            return self._data

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

    class _LocalExecKernel(v2_cloud._ColabKernelSession):
        """Runs generated Colab Python snippet locally against simulated colab_fs."""

        def execute_json(self, code: str, *, timeout_sec: int = 600) -> dict[str, Any]:
            # Redirect /content/<staging> to our temp colab_content dir
            patched = code.replace("'/content/", f"'{colab_content.as_posix()}/")
            buf = io.StringIO()
            ns: dict[str, Any] = {}
            import contextlib

            with contextlib.redirect_stdout(buf):
                exec(compile(patched, "<colab-sim>", "exec"), ns, ns)
            out = buf.getvalue()
            marker = "__HUB_V2_JSON__"
            return json.loads(out[out.rfind(marker) + len(marker) :].strip())

    # 1. Mode B delta sync: cold shard skipped, ONLY hot shard transferred & SHA256 verified!
    res = pull_into_colab(
        hub,
        colab_url="https://colab.example.test",
        colab_token="dummy-colab-token",
        mode="delta",
        remote_dir=str(colab_scratch),
        groups=["fg_price_vol"],
        max_workers=2,
        session_factory=_FakeColabSession,  # type: ignore[arg-type]
        kernel_cls=_LocalExecKernel,
    )
    assert res["ok"] is True
    assert res["mode"] == "colab_delta"
    assert res["skipped"] == [cold_rel]
    assert res["downloaded"] == [hot_rel]
    assert res["verified_sha256"] is True
    assert deleted_kernels == ["kern_test_1"]
    assert compute_sha256(colab_scratch / hot_rel) == compute_sha256(hub / hot_rel)

    # 2. Verify remote parity reports 2/2 matched
    vrem = verify_remote_colab(
        hub,
        colab_url="https://colab.example.test",
        colab_token="dummy-colab-token",
        remote_dir=str(colab_scratch),
        groups=["fg_price_vol"],
        session_factory=_FakeColabSession,  # type: ignore[arg-type]
        kernel_cls=_LocalExecKernel,
    )
    assert vrem["ok"] is True
    assert vrem["matched_count"] == 2

    # 3. Column-projected Mode B pull transfers ONLY requested columns + key columns
    proj_scratch = colab_fs / "scratch_projected"
    res_proj = pull_into_colab(
        hub,
        colab_url="https://colab.example.test",
        colab_token="dummy-colab-token",
        mode="delta",
        remote_dir=str(proj_scratch),
        groups=["fg_price_vol"],
        years=[2026],
        columns=["roc_5"],
        session_factory=_FakeColabSession,  # type: ignore[arg-type]
        kernel_cls=_LocalExecKernel,
    )
    assert res_proj["ok"] is True
    proj_cols = pq.ParquetFile(proj_scratch / hot_rel).schema_arrow.names
    assert proj_cols == ["date", "code", "roc_5"]
    assert "vol_20" not in proj_cols


def test_pull_into_colab_mode_a_auto_selection_and_token_masking(tmp_path: Path) -> None:
    hub = _make_sample_hub(tmp_path)
    runner = FakeGDriveRunner()
    client = GDriveClient(min_interval_sec=0.0, runner=runner, sleep_fn=lambda _: None)
    push_to_gdrive(hub, client=client, use_lock=False)

    captured_code: list[str] = []
    deleted_kernels: list[str] = []

    class _MiniSess:
        headers: dict[str, str] = {}

        def post(self, url: str, json: dict[str, Any], timeout: int = 60) -> Any:
            class _R:
                def raise_for_status(self) -> None:
                    pass

                def json(self) -> dict[str, Any]:
                    return {"id": "kern_mode_a"}

            return _R()

        def delete(self, url: str, timeout: int = 30) -> Any:
            deleted_kernels.append(url.rsplit("/", 1)[-1])
            return None

    class _CapturingKernel(v2_cloud._ColabKernelSession):
        def execute_json(self, code: str, *, timeout_sec: int = 600) -> dict[str, Any]:
            captured_code.append(code)
            return {
                "dest_dir": "/mnt/local-scratch/hub_v2",
                "downloaded": ["features/fg_micro_daily/year=2026_ytd.parquet"],
                "skipped": [],
                "bytes_downloaded": 2048,
                "bytes_skipped": 0,
                "elapsed_sec": 0.05,
                "throughput_mb_s": 210.5,
            }

    secret_token = "ya29.super-secret-oauth-token"
    res = pull_into_colab(
        hub,
        colab_url="https://colab.example.test",
        colab_token="dummy-colab-token",
        drive_access_token=secret_token,
        mode="auto",
        groups=["fg_micro_daily"],
        session_factory=_MiniSess,  # type: ignore[arg-type]
        kernel_cls=_CapturingKernel,
    )
    assert res["ok"] is True
    assert res["mode"] == "colab_drive"
    assert res["throughput_mb_s"] == 210.5
    assert deleted_kernels == ["kern_mode_a"]
    # Raw OAuth token must NOT appear verbatim in generated code
    assert secret_token not in captured_code[0]


# ---------------------------------------------------------------------------
# 5. Unified CLI Tests (python -m cn_data_hub.v2 ...)
# ---------------------------------------------------------------------------
def test_cli_manifest_status_verify_and_dry_runs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    hub = _make_sample_hub(tmp_path)

    # manifest
    rc = v2_cli.main(["--hub-root", str(hub), "manifest", "--json"])
    assert rc == 0
    m_out = json.loads(capsys.readouterr().out)
    assert m_out["ok"] is True
    assert m_out["summary"]["shard_count"] == 7

    # status (JSON & human)
    rc = v2_cli.main(["--hub-root", str(hub), "status", "--json"])
    assert rc == 0
    s_out = json.loads(capsys.readouterr().out)
    assert s_out["layers"]["silver"]["shard_count"] == 4
    assert s_out["layers"]["features"]["shard_count"] == 3
    assert s_out["manifest"]["exists"] is True

    rc = v2_cli.main(["--hub-root", str(hub), "status"])
    assert rc == 0
    assert "cn_data_hub v2 status" in capsys.readouterr().out

    # verify (pass)
    rc = v2_cli.main(["--hub-root", str(hub), "verify", "--json"])
    assert rc == 0
    v_out = json.loads(capsys.readouterr().out)
    assert v_out["ok"] is True

    # cloud pull --dry-run
    rc = v2_cli.main(
        [
            "--hub-root",
            str(hub),
            "cloud",
            "pull",
            "--groups",
            "fg_price_vol",
            "--years",
            "2025-2026",
            "--dry-run",
            "--json",
        ]
    )
    assert rc == 0
    p_out = json.loads(capsys.readouterr().out)
    assert p_out["dry_run"] is True
    assert len(p_out["selected_shards"]) == 2

    # verify fails with rc=1 when a shard is deleted
    (hub / "silver" / "bars_1d" / "benchmarks.parquet").unlink()
    rc = v2_cli.main(["--hub-root", str(hub), "verify", "--json"])
    assert rc == 1
    v_fail = json.loads(capsys.readouterr().out)
    assert v_fail["ok"] is False
    assert "silver/bars_1d/benchmarks.parquet" in v_fail["missing"]


def test_collect_hub_status_empty_root(tmp_path: Path) -> None:
    empty = tmp_path / "empty_hub"
    empty.mkdir()
    st = collect_hub_status(empty)
    assert st["total_bytes"] == 0
    assert st["manifest"]["exists"] is False


def test_manifest_roundtrip_with_contract_hub_manifest(tmp_path: Path) -> None:
    """Ensure cloud.py manifest.json is 100% bit-for-bit compatible with contract.HubManifest."""
    from cn_data_hub.v2.contract import HubManifest

    hub = _make_sample_hub(tmp_path)
    runner = FakeGDriveRunner()
    client = GDriveClient(min_interval_sec=0.0, runner=runner, sleep_fn=lambda _: None)
    push_to_gdrive(hub, client=client, use_lock=False)

    mpath = hub / "manifests" / "manifest.json"
    cloud_m = load_manifest(mpath)
    contract_m = HubManifest.load(mpath)

    assert contract_m.gdrive_folder_name == "qlib_hub_v2"
    assert contract_m.gdrive_folder_id == cloud_m["gdrive"]["root_folder_id"]
    assert len(contract_m.shards) == 7
    assert all(s.gdrive_file_id for s in contract_m.shards)
    # Exact SHA-256 fingerprint parity between cloud.py and contract.HubManifest
    expected_sha = contract_m.manifest_sha256
    recomputed = contract_m.compute_manifest_sha256()
    assert expected_sha == recomputed == cloud_m["manifest_sha256"]

    # Feature group short-name aliases resolve identically
    alias_shards = select_shards(cloud_m, groups=["price_vol"], years=[2026])
    assert [s["rel_path"] for s in alias_shards] == ["features/fg_price_vol/year=2026_ytd.parquet"]


def test_default_pull_layers_target_lossless_main_store_only(tmp_path: Path) -> None:
    """Default cloud pull targets ('silver', 'features'); features_u8 is strictly opt-in."""
    hub = _make_sample_hub(tmp_path)
    _write_parquet(
        hub / "features_u8" / "fg_price_vol" / "year=2026_ytd.parquet",
        pd.DataFrame({"date": ["2026-01-05"], "code": ["000001.SZ"], "roc_5": [128]}),
    )
    m = build_manifest(hub)
    assert m["summary"]["shard_count"] == 8
    assert verify_manifest(hub)["ok"] is True

    # Default pull excludes features_u8
    res_default = pull_into_colab(hub, dry_run=True)
    assert len(res_default["selected_shards"]) == 7
    assert not any(p.startswith("features_u8/") for p in res_default["selected_shards"])

    # Explicit opt-in selects features_u8
    res_u8 = pull_into_colab(hub, layers=["features_u8"], dry_run=True)
    assert res_u8["selected_shards"] == ["features_u8/fg_price_vol/year=2026_ytd.parquet"]


def test_sync_daily_chain_and_no_cloud_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify sync-daily chains silver -> features -> manifest verify -> hot cloud push."""
    hub = _make_sample_hub(tmp_path)
    calls: list[str] = []

    def _fake_silver(**kwargs: Any) -> dict[str, Any]:
        calls.append(f"silver:{kwargs.get('target_date')}")
        return {"ok": True, "target_date": kwargs.get("target_date") or "2026-12-15"}

    def _fake_features(**kwargs: Any) -> dict[str, Any]:
        calls.append(f"features:{kwargs.get('target_date')}:{kwargs.get('lookback_days')}")
        return {"ok": True, "target_date": kwargs.get("target_date")}

    runner = FakeGDriveRunner()
    client = GDriveClient(min_interval_sec=0.0, runner=runner, sleep_fn=lambda _: None)

    def _fake_push(root: Path, **kwargs: Any) -> dict[str, Any]:
        calls.append(f"cloud:layers={tuple(kwargs.get('layers', ()))}:hot_only={kwargs.get('hot_only')}")
        return push_to_gdrive(
            root,
            client=client,
            layers=kwargs.get("layers"),
            hot_only=bool(kwargs.get("hot_only")),
            use_lock=False,
        )

    res = v2_cli.run_sync_daily(
        hub,
        target_date="2026-12-15",
        lookback_days=140,
        no_cloud=False,
        silver_update_fn=_fake_silver,
        features_update_fn=_fake_features,
        cloud_push_fn=_fake_push,
    )
    assert res["ok"] is True
    assert calls == [
        "silver:2026-12-15",
        "features:2026-12-15:140",
        "cloud:layers=('silver', 'features'):hot_only=True",
    ]
    assert res["steps"]["verify"]["ok"] is True
    assert len(res["steps"]["cloud"]["uploaded"]) == 4  # 4 hot shards only

    # CLI entrypoint with --no-cloud skips cloud push
    monkeypatch.setattr(
        v2_cli,
        "_call_optional_module_fn",
        lambda mod, names, kw: {"ok": True, "mod": mod, "target_date": kw.get("target_date")},
    )
    rc = v2_cli.main(
        ["--hub-root", str(hub), "sync-daily", "--target-date", "2026-12-15", "--no-cloud", "--json"]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    assert out["steps"]["cloud"] is None
    assert out["steps"]["verify"]["ok"] is True


def test_sync_daily_default_target_date_multiday_and_noop_skip(tmp_path: Path) -> None:
    """Regression test for CR P0: target_date=None with real silver append_daily_equities return shape."""
    hub = _make_sample_hub(tmp_path)
    feat_calls: list[str] = []

    # 1) Multi-day append: loops update_daily_features over every date in sorted(appended_dates)
    res_multi = v2_cli.run_sync_daily(
        hub,
        target_date=None,
        no_cloud=True,
        silver_update_fn=lambda **kw: {
            "status": "appended",
            "last_date": "2026-12-17",
            "appended_dates": ["2026-12-17", "2026-12-16"],
        },
        features_update_fn=lambda **kw: (
            feat_calls.append(str(kw["target_date"])) or {"status": "ok", "target_date": kw["target_date"]}
        ),
    )
    assert res_multi["ok"] is True
    assert res_multi["target_date"] == "2026-12-17"
    assert feat_calls == ["2026-12-16", "2026-12-17"]
    assert res_multi["steps"]["features"]["updated_dates"] == ["2026-12-16", "2026-12-17"]

    # 2) Up-to-date weekend/no-op when features_meta.json date_range[1] >= last_date -> skip features update
    feat_calls.clear()
    (hub / "features" / "features_meta.json").write_text(
        json.dumps({"date_range": ["2019-01-02", "2026-12-17"]}), encoding="utf-8"
    )
    res_noop = v2_cli.run_sync_daily(
        hub,
        target_date=None,
        no_cloud=True,
        silver_update_fn=lambda **kw: {
            "status": "up_to_date",
            "last_date": "2026-12-17",
            "appended_dates": [],
        },
        features_update_fn=lambda **kw: feat_calls.append(str(kw["target_date"])),
    )
    assert res_noop["ok"] is True
    assert res_noop["target_date"] == "2026-12-17"
    assert feat_calls == []
    assert res_noop["steps"]["features"]["skipped"] is True

    # 3) Lag healing when Silver is up_to_date at 2026-12-18 but features_meta.json is still at 2026-12-17
    res_heal = v2_cli.run_sync_daily(
        hub,
        target_date=None,
        no_cloud=True,
        silver_update_fn=lambda **kw: {
            "status": "up_to_date",
            "last_date": "2026-12-18",
            "appended_dates": [],
        },
        features_update_fn=lambda **kw: (
            feat_calls.append(str(kw["target_date"])) or {"status": "ok", "target_date": kw["target_date"]}
        ),
    )
    assert res_heal["ok"] is True
    assert feat_calls == ["2026-12-18"]

    # 4) Multi-day lag healing: when real Silver equity parquet already contains 2026-12-18 & 2026-12-21
    #    while features_meta.json is still at 2026-12-17, run_sync_daily heals EVERY intermediate date!
    import pandas as pd

    feat_calls.clear()
    eq_shard = hub / "silver" / "bars_1d" / "equities" / "year=2026_ytd.parquet"
    pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-12-17", "2026-12-18", "2026-12-21"]),
            "code": ["SH600519", "SH600519", "SH600519"],
        }
    ).to_parquet(eq_shard, index=False)
    res_multi_heal = v2_cli.run_sync_daily(
        hub,
        target_date=None,
        no_cloud=True,
        silver_update_fn=lambda **kw: {
            "status": "up_to_date",
            "last_date": "2026-12-21",
            "appended_dates": [],
        },
        features_update_fn=lambda **kw: (
            feat_calls.append(str(kw["target_date"])) or {"status": "ok", "target_date": kw["target_date"]}
        ),
    )
    assert res_multi_heal["ok"] is True
    assert feat_calls == ["2026-12-18", "2026-12-21"]


def test_gdrive_auth_preflight_env_bridging_custom_bin_and_sync_daily_decoupling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify GCLI_ACCESS_TOKEN / GDRIVE_ACCESS_TOKEN / GDRIVE_BIN support & local/cloud decoupling."""
    # 1) Token bridging & probe_gdrive_auth fast-path (never exposes token secret)
    auth_env = v2_cloud.probe_gdrive_auth(env={"GDRIVE_ACCESS_TOKEN": "tok_secret_xyz", "PATH": ""})
    assert auth_env["ok"] is True
    assert auth_env["authenticated"] is True
    assert auth_env["source"] == "env_token"
    assert "tok_secret_xyz" not in json.dumps(auth_env)

    # 2) Unauthenticated bare gdrive auth status --json detection
    def _unauth_status_runner(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        assert cmd[1:3] == ["auth", "status"]
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=json.dumps({"authenticated": False, "token_file": "/tmp/fake_token.json"}),
            stderr="",
        )

    auth_unauth = v2_cloud.probe_gdrive_auth(
        gdrive_bin="/custom/bin/gdrive",
        env={"PATH": "/usr/bin"},
        runner=_unauth_status_runner,
    )
    assert auth_unauth["ok"] is False
    assert auth_unauth["authenticated"] is False
    assert auth_unauth["source"] == "unauthenticated"
    assert auth_unauth["gdrive_bin"] == "/custom/bin/gdrive"
    assert auth_unauth["token_file"] == "/tmp/fake_token.json"

    # 3) Custom GDRIVE_BIN & GDRIVE_ACCESS_TOKEN -> GCLI_ACCESS_TOKEN forwarding in GDriveClient
    seen_cmd_env: list[tuple[list[str], str]] = []

    def _env_checking_runner(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        run_env = kw.get("env") or {}
        seen_cmd_env.append((list(cmd), str(run_env.get("GCLI_ACCESS_TOKEN", ""))))
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps({"files": []}), stderr="")

    custom_client = GDriveClient(
        min_interval_sec=0.0,
        env={"GDRIVE_BIN": "/opt/custom/gdrive", "GDRIVE_ACCESS_TOKEN": "bridged_tok_123"},
        runner=_env_checking_runner,
    )
    assert custom_client.search_folder("qlib_hub_v2") == []
    assert seen_cmd_env[0][0][0] == "/opt/custom/gdrive"
    assert seen_cmd_env[0][1] == "bridged_tok_123"

    # 4) run_sync_daily decouples local Silver/Features/Manifest success from GDriveAuthError
    hub = _make_sample_hub(tmp_path)
    auth_calls = 0

    def _no_cred_push(_root: Path, **_kw: Any) -> dict[str, Any]:
        nonlocal auth_calls
        auth_calls += 1
        raise GDriveAuthError(
            "gdrive authentication error: no credentials found: run 'gdrive auth login' to log in, or set GCLI_ACCESS_TOKEN"
        )

    res_partial = v2_cli.run_sync_daily(
        hub,
        target_date="2026-12-16",
        no_cloud=False,
        silver_update_fn=lambda **kw: {"ok": True, "target_date": kw["target_date"]},
        features_update_fn=lambda **kw: {"ok": True, "target_date": kw["target_date"]},
        cloud_push_fn=_no_cred_push,
    )
    assert auth_calls == 1
    assert res_partial["ok"] is False
    assert res_partial["local_ok"] is True
    assert res_partial["cloud_ok"] is False
    assert res_partial["status"] == "cloud_auth_required"
    assert res_partial["target_date"] == "2026-12-16"
    assert res_partial["steps"]["verify"]["ok"] is True
    assert "gdrive auth login" in (res_partial["remediation"] or "")
    assert "no credentials found" in (res_partial["cloud_error"] or "")

    # 5) `cloud push --json` emits structured JSON (never empty stdout traceback) on GDriveAuthError
    monkeypatch.setattr(
        v2_cli,
        "push_to_gdrive",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            GDriveAuthError("gdrive authentication error: no credentials found")
        ),
    )
    rc = v2_cli.main(["--hub-root", str(hub), "cloud", "push", "--json"])
    assert rc == 1
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["ok"] is False
    assert cli_out["status"] == "cloud_auth_required"
    assert cli_out["auth_error"] is True
    assert "gdrive auth login" in cli_out["remediation"]


def test_gdrive_rate_limit_cross_minute_window_recovery_and_adaptive_pacing() -> None:
    """Verify default backoff crosses the 60s Drive API per-minute quota window and adapts request pacing."""
    assert v2_cloud.DEFAULT_RATE_LIMIT_BACKOFF_SEC == (8.0, 20.0, 45.0, 75.0, 125.0)
    assert sum(v2_cloud.DEFAULT_RATE_LIMIT_BACKOFF_SEC) > 60.0

    # Simulate 5 consecutive 403 rateLimitExceeded errors followed by success on attempt #6
    runner = FakeGDriveRunner(fail_first_n_rate_limit=5)
    sleeps: list[float] = []
    client = GDriveClient(
        jitter_max_sec=2.0,
        min_interval_sec=0.0,
        runner=runner,
        sleep_fn=sleeps.append,
        rand_fn=lambda a, b: 1.0,
    )
    hits = client.search_folder("qlib_hub_v2")
    assert hits == []
    assert client.retry_count == 5
    assert sleeps == [9.0, 21.0, 46.0, 76.0, 126.0]

    # Verify pacing between consecutive calls and adaptive slowdown after a 403 rate-limit event
    paced_sleeps: list[float] = []
    runner2 = FakeGDriveRunner(fail_first_n_rate_limit=1)
    paced_client = GDriveClient(
        jitter_max_sec=0.0,
        min_interval_sec=0.8,
        mutate_interval_sec=1.2,
        adaptive_pacing=True,
        runner=runner2,
        sleep_fn=paced_sleeps.append,
    )
    # 1st call fails with 403 -> sleeps backoff[0]=8.0 and elevates adaptive interval >= 2.0s;
    # retry call then triggers adaptive pacing sleep before running.
    paced_client.mkdir("sub_dir")
    assert paced_client.retry_count == 1
    assert paced_client._adaptive_interval_sec >= 2.0
    assert any(s >= 8.0 for s in paced_sleeps)
    # Subsequent call immediately after also respects elevated adaptive pacing
    before_n = len(paced_sleeps)
    paced_client.search_folder("sub_dir")
    assert len(paced_sleeps) > before_n
    assert paced_sleeps[-1] >= 1.5


def test_push_to_gdrive_persisted_cloud_cache_zero_rpc_after_manifest_rebuild(tmp_path: Path) -> None:
    """Verify `.cloud_pushed_manifest.json` guarantees zero RPC for unchanged shards even if manifest.json is lost."""
    hub = _make_sample_hub(tmp_path)
    runner = FakeGDriveRunner()
    client = GDriveClient(min_interval_sec=0.0, jitter_max_sec=0.0, runner=runner, sleep_fn=lambda _: None)

    res1 = push_to_gdrive(hub, client=client, use_lock=False)
    assert res1["ok"] is True
    state_path = hub / "manifests" / ".cloud_pushed_manifest.json"
    assert state_path.is_file()
    assert res1["cloud_state_path"] == str(state_path)

    # Delete manifest.json AND rewrite a fresh manifest without gdrive IDs:
    # persistent .cloud_pushed_manifest.json must still yield 0 gdrive RPC calls!
    mpath = hub / "manifests" / "manifest.json"
    mpath.unlink()
    calls_before = len(runner.calls)
    res_zero_rpc = push_to_gdrive(hub, client=client, use_lock=False)
    assert res_zero_rpc["uploaded"] == []
    assert res_zero_rpc["updated"] == []
    assert len(res_zero_rpc["skipped_cold"]) == 3
    assert len(res_zero_rpc["skipped_unchanged"]) == 4
    assert len(runner.calls) == calls_before

    # Modify ONLY one hot shard while wiping folder cache in manifest.json:
    # existing gdrive_file_id must bypass folder ls/search and execute strictly 2 update RPCs (shard + manifest.json)
    hot_rel = "features/fg_price_vol/year=2026_ytd.parquet"
    _write_parquet(
        hub / hot_rel,
        pd.DataFrame(
            {
                "date": ["2026-01-05", "2026-12-14", "2026-12-18"],
                "code": ["000001.SZ", "000001.SZ", "000001.SZ"],
                "roc_5": [0.02, 0.04, 0.06],
                "vol_20": [0.18, 0.21, 0.19],
                "ma_bias_20": [0.01, 0.02, 0.04],
            }
        ),
    )
    m_raw = json.loads(mpath.read_text(encoding="utf-8"))
    m_raw["gdrive"]["folders"] = {}
    mpath.write_text(json.dumps(m_raw), encoding="utf-8")

    calls_before_hot = len(runner.calls)
    res_hot = push_to_gdrive(hub, client=client, use_lock=False)
    hot_cmds = runner.calls[calls_before_hot:]
    assert res_hot["uploaded"] == []
    assert res_hot["updated"] == [hot_rel]
    assert len(hot_cmds) == 2
    assert all(c[:3] == ["gdrive", "mutate", "update"] for c in hot_cmds)

    # Full disaster recovery: delete BOTH manifest.json and .cloud_pushed_manifest.json ->
    # remote bootstrap adopts remote manifest.json, recreates .cloud_pushed_manifest.json, and uploads/updates 0 shards!
    mpath.unlink()
    state_path.unlink()
    res_boot = push_to_gdrive(hub, client=client, use_lock=False)
    assert res_boot["uploaded"] == []
    assert res_boot["updated"] == []
    assert len(res_boot["skipped_cold"]) == 3
    assert len(res_boot["skipped_unchanged"]) == 4
    assert state_path.is_file()


def test_run_sync_daily_heals_multi_day_feature_gap_even_when_appended_nonempty(tmp_path: Path) -> None:
    """P0-3: 当 features_meta 停在 T-3 且本次 Silver 仅新追加 T 时，仍须补齐中间 T-2、T-1 与 T 全部特征日。"""
    from cn_data_hub.v2.cli import run_sync_daily

    hub = tmp_path / "hub_v2"
    silver_eq = hub / "silver" / "bars_1d" / "equities"
    feat_dir = hub / "features"
    silver_eq.mkdir(parents=True, exist_ok=True)
    feat_dir.mkdir(parents=True, exist_ok=True)

    _write_parquet(
        silver_eq / "year=2026_ytd.parquet",
        pd.DataFrame(
            {
                "date": ["2026-12-23", "2026-12-24", "2026-12-25", "2026-12-28"],
                "code": ["000001.SZ"] * 4,
                "raw_close": [10.0, 10.1, 10.2, 10.3],
            }
        ),
    )
    (feat_dir / "features_meta.json").write_text(
        json.dumps({"date_range": ["2026-01-05", "2026-12-23"]}),
        encoding="utf-8",
    )

    updated_days: list[str] = []

    def _fake_silver(**_kwargs: Any) -> dict[str, Any]:
        # 模拟 Silver 此前已到 12-25，今日仅新追加 12-28
        return {"appended_dates": ["2026-12-28"], "last_date": "2026-12-28"}

    def _fake_features(*, target_date: str, **_kwargs: Any) -> dict[str, Any]:
        updated_days.append(target_date)
        return {"status": "ok", "target_date": target_date}

    res = run_sync_daily(
        hub_root=hub,
        target_date=None,
        no_cloud=True,
        silver_update_fn=_fake_silver,
        features_update_fn=_fake_features,
    )
    assert res["ok"] is True
    assert updated_days == ["2026-12-24", "2026-12-25", "2026-12-28"]







