"""Colab A100/GPU Orchestrator for SmallCap V2 GBDT + Deep Sequence Training.

Uploads small_cap_v2_dataset.parquet (chunked, double-append safe with post-upload size verification),
small_cap_v2_regime.parquet, small_cap_v2_meta.json, and training scripts to a live Colab runtime,
installs missing dependencies (catboost/lightgbm/pyarrow), executes GBDT and/or Deep training with
live WebSocket stdout streaming + disconnect-resilient HTTP status polling, and downloads OOF
prediction parquets & metrics JSONs back to ~/.qlib/small_cap_v2_cache/.

Security:
  COLAB_URL and COLAB_TOKEN are read STRICTLY from environment variables and are NEVER hardcoded.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import requests
import websocket

REMOTE_DATA_SUBDIR = "small_cap_v2_data"
REMOTE_OUT_SUBDIR = "small_cap_v2_out"


class _RestartUploadError(RuntimeError):
    """Internal signal to restart a chunked upload cleanly from chunk 1."""


def _headers(token: str) -> dict[str, str]:
    return {
        "X-Colab-Runtime-Proxy-Token": token,
        "X-Colab-Client-Agent": "vscode",
    }


def _detect_content_prefix(url: str, sess: requests.Session) -> str:
    """Return 'content' if Jupyter root is '/', or '' if Jupyter root is already '/content'."""
    r = sess.get(f"{url}/api/contents", timeout=30)
    r.raise_for_status()
    items = r.json().get("content", [])
    names = {it.get("name") for it in items if isinstance(it, dict)}
    if "content" in names and "usr" in names:
        return "content"
    return ""


def _ensure_dir(url: str, sess: requests.Session, rel_dir: str) -> None:
    parts = [p for p in rel_dir.strip("/").split("/") if p]
    cur = ""
    for p in parts:
        cur = f"{cur}/{p}" if cur else p
        r = sess.get(f"{url}/api/contents/{cur}?content=0", timeout=30)
        if r.status_code == 200:
            continue
        r2 = sess.put(f"{url}/api/contents/{cur}", json={"type": "directory"}, timeout=30)
        r2.raise_for_status()


def _remote_file_size(url: str, sess: requests.Session, remote_rel_path: str) -> int | None:
    """Return remote file size in bytes if present on Colab, else None."""
    r = sess.get(f"{url}/api/contents/{remote_rel_path}?content=0", timeout=30)
    if r.status_code == 200:
        sz = r.json().get("size")
        return int(sz) if sz is not None else None
    return None


def upload_file_chunked(
    url: str,
    sess: requests.Session,
    local_path: Path,
    remote_rel_path: str,
    chunk_bytes: int = 18 * 1024 * 1024,
    force: bool = False,
    retry_sleep_sec: float = 3.0,
) -> None:
    """Upload a local file to Colab via Jupyter /api/contents/ without double-append corruption.

    On chunk > 1 retry, checks remote file size before resending:
      - If remote_size == expected_after: chunk was already appended by server -> skip resend.
      - If remote_size == expected_before: safe to resend this chunk.
      - Otherwise: remote file size is inconsistent -> restart upload cleanly from chunk 1.
    Always verifies final remote_size == local_size after completion.
    """
    size = local_path.stat().st_size
    if not force:
        existing_size = _remote_file_size(url, sess, remote_rel_path)
        if existing_size == size:
            print(f"  [Upload] Skip {local_path.name} (already on Colab, {size / 1e6:.2f} MB)", flush=True)
            return

    t0 = time.time()
    n_chunks = max(1, (size + chunk_bytes - 1) // chunk_bytes)
    max_restarts = 3

    for restart in range(max_restarts):
        try:
            with local_path.open("rb") as f:
                if n_chunks == 1:
                    b64 = base64.b64encode(f.read()).decode("ascii")
                    payload = {"type": "file", "format": "base64", "content": b64}
                    for attempt in range(3):
                        try:
                            r = sess.put(f"{url}/api/contents/{remote_rel_path}", json=payload, timeout=180)
                            r.raise_for_status()
                            break
                        except Exception as exc:
                            if attempt == 2:
                                raise
                            print(f"    retry upload {local_path.name}: {exc}", flush=True)
                            if retry_sleep_sec > 0:
                                time.sleep(retry_sleep_sec)
                else:
                    for idx in range(n_chunks):
                        raw = f.read(chunk_bytes)
                        expected_before = idx * chunk_bytes
                        expected_after = expected_before + len(raw)
                        b64 = base64.b64encode(raw).decode("ascii")
                        chunk_num = -1 if idx == n_chunks - 1 else (idx + 1)
                        payload = {
                            "type": "file",
                            "format": "base64",
                            "content": b64,
                            "chunk": chunk_num,
                        }
                        chunk_done = False
                        for attempt in range(3):
                            if attempt > 0 and idx > 0:
                                cur_size = _remote_file_size(url, sess, remote_rel_path)
                                if cur_size == expected_after:
                                    print(
                                        f"    [Upload] chunk {idx + 1}/{n_chunks} already appended "
                                        f"(remote_size={cur_size}); skipping resend",
                                        flush=True,
                                    )
                                    chunk_done = True
                                    break
                                if cur_size != expected_before:
                                    raise _RestartUploadError(
                                        f"Inconsistent remote size before chunk {idx + 1}: "
                                        f"got {cur_size}, expected {expected_before}"
                                    )
                            try:
                                r = sess.put(f"{url}/api/contents/{remote_rel_path}", json=payload, timeout=300)
                                r.raise_for_status()
                                chunk_done = True
                                break
                            except Exception as exc:
                                if attempt == 2:
                                    if idx > 0 and _remote_file_size(url, sess, remote_rel_path) == expected_after:
                                        chunk_done = True
                                        break
                                    raise _RestartUploadError(f"Chunk {idx + 1}/{n_chunks} failed after 3 tries: {exc}") from exc
                                print(f"    retry chunk {idx + 1}/{n_chunks}: {exc}", flush=True)
                                if retry_sleep_sec > 0:
                                    time.sleep(retry_sleep_sec)
                        if not chunk_done:
                            raise _RestartUploadError(f"Chunk {idx + 1}/{n_chunks} did not complete")
                        print(
                            f"  [Upload] {local_path.name}: chunk {idx + 1}/{n_chunks} "
                            f"({expected_after / 1e6:.1f}/{size / 1e6:.1f} MB)",
                            flush=True,
                        )

            final_size = _remote_file_size(url, sess, remote_rel_path)
            if final_size != size:
                raise _RestartUploadError(
                    f"Post-upload size mismatch for {local_path.name}: remote={final_size}, local={size}"
                )
            print(
                f"  [Upload] Done {local_path.name} ({size / 1e6:.2f} MB, verified exact size) "
                f"in {time.time() - t0:.1f}s",
                flush=True,
            )
            return
        except _RestartUploadError as exc:
            if restart == max_restarts - 1:
                raise RuntimeError(f"Upload failed for {local_path.name} after {max_restarts} attempts: {exc}") from exc
            print(f"  [Upload] Restarting {local_path.name} from chunk 1 ({restart + 2}/{max_restarts}): {exc}", flush=True)
            if retry_sleep_sec > 0:
                time.sleep(retry_sleep_sec)


def _pick_or_create_kernel(url: str, sess: requests.Session) -> str:
    """Reuse an idle Python kernel if available; otherwise spawn a fresh kernel (never queue on a busy one)."""
    rk = sess.get(f"{url}/api/kernels", timeout=30)
    rk.raise_for_status()
    kernels = rk.json()
    for k in kernels:
        if isinstance(k, dict) and k.get("execution_state") == "idle" and k.get("id"):
            kernel_id = str(k["id"])
            print(f"  [Kernel] Reusing idle kernel {kernel_id}", flush=True)
            return kernel_id

    if kernels:
        states = [f"{k.get('id', '?')}:{k.get('execution_state', '?')}" for k in kernels if isinstance(k, dict)]
        print(f"  [Kernel] Existing kernels busy/unavailable ({states}); creating fresh kernel", flush=True)
    r_new = sess.post(f"{url}/api/kernels", json={"name": "python3"}, timeout=60)
    r_new.raise_for_status()
    kernel_id = str(r_new.json()["id"])
    print(f"  [Kernel] Created fresh kernel {kernel_id}", flush=True)
    return kernel_id


def _read_remote_json(url: str, sess: requests.Session, remote_rel_path: str) -> dict[str, Any] | None:
    r = sess.get(f"{url}/api/contents/{remote_rel_path}?content=1", timeout=30)
    if r.status_code != 200:
        return None
    body = r.json()
    raw_content = body.get("content")
    if raw_content is None:
        return None
    if body.get("format") == "base64":
        text = base64.b64decode(raw_content).decode("utf-8")
    else:
        text = str(raw_content)
    parsed = json.loads(text)
    return parsed if isinstance(parsed, dict) else None


def _poll_kernel_after_disconnect(
    url: str,
    sess: requests.Session,
    kernel_id: str,
    status_rel_path: str | None,
    deadline: float,
    poll_interval_sec: float = 20.0,
) -> int:
    """Poll remote status sentinel & kernel state over HTTP after a WebSocket drop."""
    consecutive_idle_without_status = 0
    while True:
        if time.time() > deadline:
            raise TimeoutError("Colab execution timed out while polling after WebSocket disconnect")

        if status_rel_path:
            try:
                status_obj = _read_remote_json(url, sess, status_rel_path)
                if status_obj is not None:
                    rc = int(status_obj.get("rc", 0 if status_obj.get("status") == "ok" else 1))
                    print(
                        f"  [Poll] Remote run finished: status={status_obj.get('status')}, rc={rc}",
                        flush=True,
                    )
                    if status_obj.get("error"):
                        print(f"  [Poll] Remote error: {status_obj['error']}", flush=True)
                    return 0 if rc == 0 else 1
            except Exception as exc:
                print(f"  [Poll] Transient status check error: {exc}", flush=True)

        try:
            rk = sess.get(f"{url}/api/kernels/{kernel_id}", timeout=30)
            if rk.status_code == 404:
                print(f"  [Poll] Kernel {kernel_id} no longer exists (404) and no success sentinel found", flush=True)
                return 1
            if rk.status_code == 200:
                state = rk.json().get("execution_state", "unknown")
                print(f"  [Poll] Kernel {kernel_id} state={state} (waiting for completion...)", flush=True)
                if state == "idle":
                    consecutive_idle_without_status += 1
                    if not status_rel_path:
                        return 0
                    if consecutive_idle_without_status >= 2:
                        print("  [Poll] Kernel returned idle without writing status sentinel; treating as failure", flush=True)
                        return 1
                else:
                    consecutive_idle_without_status = 0
        except Exception as exc:
            print(f"  [Poll] Transient kernel status error (retrying): {exc}", flush=True)

        if poll_interval_sec > 0:
            time.sleep(poll_interval_sec)


def execute_via_kernel(
    url: str,
    token: str,
    sess: requests.Session,
    code: str,
    timeout_sec: int = 7200,
    status_rel_path: str | None = None,
    poll_interval_sec: float = 20.0,
) -> int:
    """Select an idle (or new) Colab Python kernel and execute code over WebSocket.

    Streams stdout/stderr live; if the WebSocket drops mid-run (network hiccup, proxy idle close,
    empty frame), gracefully falls back to HTTP polling of the kernel & remote status sentinel
    instead of crashing while Colab training continues.
    """
    kernel_id = _pick_or_create_kernel(url, sess)

    ws_base = url.replace("https://", "wss://").replace("http://", "ws://")
    session_id = uuid.uuid4().hex
    ws_url = f"{ws_base}/api/kernels/{kernel_id}/channels?session_id={session_id}"
    ws_headers = [
        f"X-Colab-Runtime-Proxy-Token: {token}",
        "X-Colab-Client-Agent: vscode",
    ]

    ws = websocket.create_connection(ws_url, header=ws_headers, timeout=60)
    msg_id = uuid.uuid4().hex
    exec_msg = {
        "header": {
            "msg_id": msg_id,
            "username": "smallcap-v2-runner",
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

    deadline = time.time() + timeout_sec
    ws.settimeout(30)
    exit_ok = True
    got_reply = False
    got_idle = False
    disconnected = False
    try:
        while True:
            if time.time() > deadline:
                raise TimeoutError(f"Colab execution timed out after {timeout_sec}s")
            try:
                raw = ws.recv()
                if not raw:
                    raise websocket.WebSocketConnectionClosedException("Received empty WebSocket frame")
            except websocket.WebSocketTimeoutException:
                try:
                    ws.ping()
                    continue
                except (websocket.WebSocketException, OSError) as exc:
                    print(f"\n  [Kernel] WebSocket ping failed ({exc}); switching to HTTP polling", flush=True)
                    disconnected = True
                    break
            except (websocket.WebSocketConnectionClosedException, websocket.WebSocketException, OSError) as exc:
                print(f"\n  [Kernel] WebSocket disconnected ({exc}); switching to HTTP polling", flush=True)
                disconnected = True
                break

            msg = json.loads(raw)
            parent_id = msg.get("parent_header", {}).get("msg_id")
            if parent_id != msg_id:
                continue
            mtype = msg.get("msg_type")
            content = msg.get("content", {})
            if mtype == "stream":
                text = content.get("text", "")
                sys.stdout.write(text)
                sys.stdout.flush()
            elif mtype == "error":
                exit_ok = False
                tb = "\n".join(content.get("traceback", []))
                print(f"\n[Colab ERROR] {content.get('ename')}: {content.get('evalue')}\n{tb}", flush=True)
            elif mtype == "execute_reply":
                got_reply = True
                if content.get("status") != "ok":
                    exit_ok = False
            elif mtype == "status" and content.get("execution_state") == "idle":
                got_idle = True
            if got_reply and got_idle:
                break
    finally:
        try:
            ws.close()
        except Exception:
            pass

    if disconnected:
        return _poll_kernel_after_disconnect(
            url=url,
            sess=sess,
            kernel_id=kernel_id,
            status_rel_path=status_rel_path,
            deadline=deadline,
            poll_interval_sec=poll_interval_sec,
        )
    return 0 if exit_ok else 1


def download_file(url: str, sess: requests.Session, remote_rel_path: str, local_path: Path) -> None:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = local_path.with_suffix(local_path.suffix + ".tmp")

    # Try direct /files/ streaming endpoint first
    r = sess.get(f"{url}/files/{remote_rel_path}", stream=True, timeout=300)
    if r.status_code == 200:
        with tmp_path.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
        tmp_path.replace(local_path)
        print(f"  [Download] {local_path.name} ({local_path.stat().st_size / 1e6:.2f} MB) via /files/", flush=True)
        return

    # Fallback: /api/contents/ base64
    r2 = sess.get(f"{url}/api/contents/{remote_rel_path}?content=1&format=base64", timeout=300)
    r2.raise_for_status()
    data = base64.b64decode(r2.json()["content"])
    tmp_path.write_bytes(data)
    tmp_path.replace(local_path)
    print(f"  [Download] {local_path.name} ({local_path.stat().st_size / 1e6:.2f} MB) via /api/contents/", flush=True)


def build_execution_plan(args: argparse.Namespace) -> dict[str, Any]:
    """Build deterministic upload, command, and download plan for --mode gbdt|deep|both."""
    data_dir = Path(args.data_dir).expanduser()
    script_dir = Path(args.script_dir).expanduser() if args.script_dir else Path(__file__).resolve().parent
    local_out_dir = Path(args.local_out_dir).expanduser()

    remote_data_abs = f"/content/{REMOTE_DATA_SUBDIR}"
    remote_out_abs = f"/content/{REMOTE_OUT_SUBDIR}"

    # Upload artifacts: (local_path, remote_filename, force_overwrite)
    upload_specs: list[tuple[str, str, bool]] = []
    if args.mode in ("gbdt", "both"):
        upload_specs.append((str(script_dir / "train_gbdt.py"), "train_gbdt.py", True))
    if args.mode in ("deep", "both"):
        upload_specs.append((str(script_dir / "train_deep_colab.py"), "train_deep_colab.py", True))

    upload_specs.append((str(data_dir / "small_cap_v2_meta.json"), "small_cap_v2_meta.json", True))
    if args.mode in ("deep", "both") or (data_dir / "small_cap_v2_regime.parquet").is_file():
        upload_specs.append((str(data_dir / "small_cap_v2_regime.parquet"), "small_cap_v2_regime.parquet", False))
    upload_specs.append((str(data_dir / "small_cap_v2_dataset.parquet"), "small_cap_v2_dataset.parquet", False))

    download_files: list[str] = []
    if args.mode in ("gbdt", "both"):
        download_files.extend(["pred_gbdt_oof.parquet", "gbdt_metrics.json"])
    if args.mode in ("deep", "both"):
        download_files.extend(["pred_deep_oof.parquet", "deep_metrics.json"])

    required_pkgs = ["pyarrow", "scipy"]
    if args.mode in ("gbdt", "both"):
        required_pkgs.extend(["lightgbm", "catboost"])

    gbdt_cmd: list[str] = [
        "python3",
        "-u",
        f"{remote_data_abs}/train_gbdt.py",
        "--data-dir",
        remote_data_abs,
        "--out-dir",
        remote_out_abs,
        "--checkpoint-dir",
        f"{remote_out_abs}/gbdt_ckpt",
        "--n-jobs",
        str(args.gbdt_n_jobs),
    ]
    if args.gbdt_use_gpu:
        gbdt_cmd.append("--use-gpu")
    if args.skip_ablation:
        gbdt_cmd.append("--skip-ablation")
    if args.folds:
        gbdt_cmd.extend(["--folds", args.folds])
    if args.smoke:
        gbdt_cmd.append("--smoke")

    deep_cmd: list[str] = [
        "python3",
        "-u",
        f"{remote_data_abs}/train_deep_colab.py",
        "--data-dir",
        remote_data_abs,
        "--out-dir",
        remote_out_abs,
        "--checkpoint-dir",
        f"{remote_out_abs}/deep_ckpt",
        "--models",
        args.models,
        "--seeds",
        args.seeds,
        "--epochs",
        str(args.epochs),
        "--batch-days",
        str(args.batch_days),
        "--grad-accum",
        str(args.grad_accum),
        "--patience",
        str(args.patience),
        "--lr",
        str(args.lr),
    ]
    if args.folds:
        deep_cmd.extend(["--folds", args.folds])
    if args.smoke:
        deep_cmd.append("--smoke")

    return {
        "mode": args.mode,
        "data_dir": str(data_dir),
        "script_dir": str(script_dir),
        "local_out_dir": str(local_out_dir),
        "remote_data_abs": remote_data_abs,
        "remote_out_abs": remote_out_abs,
        "upload_specs": upload_specs,
        "download_files": download_files,
        "required_pkgs": required_pkgs,
        "gbdt_n_jobs": int(args.gbdt_n_jobs),
        "gbdt_cmd": gbdt_cmd if args.mode in ("gbdt", "both") else None,
        "deep_cmd": deep_cmd if args.mode in ("deep", "both") else None,
        "run_parallel": bool(args.mode == "both" and not args.gbdt_use_gpu),
    }


def build_remote_python_code(plan: dict[str, Any], status_filename: str = ".run_status.json") -> str:
    """Generate self-contained Python snippet to execute inside the Colab kernel.

    - Writes an atomic status sentinel JSON in `finally` so HTTP polling after any WebSocket
      disconnect can verify exact exit code (`0` vs `1`).
    - In parallel `--mode both`, caps GBDT CPU threads to `min(gbdt_n_jobs, max(1, cpu_count - 2))`
      to keep CPU headroom for PyTorch, wraps log handles in `try/finally`, and actively tails
      `gbdt_run.log` after Deep finishes so the WebSocket never sits silent.
    """
    remote_out = plan["remote_out_abs"]
    status_abs = f"{remote_out}/{status_filename}"
    pkgs_json = json.dumps(plan["required_pkgs"])
    gbdt_cmd = plan["gbdt_cmd"]
    deep_cmd = plan["deep_cmd"]
    mode = plan["mode"]
    run_parallel = plan["run_parallel"]
    gbdt_n_jobs = int(plan.get("gbdt_n_jobs", 8))

    gbdt_args_json = json.dumps(gbdt_cmd[1:] if gbdt_cmd else [])
    deep_args_json = json.dumps(deep_cmd[1:] if deep_cmd else [])

    if mode == "gbdt":
        inner_body = f"""
    cmd = [sys.executable, *{gbdt_args_json}]
    print('=== RUNNING GBDT ===', ' '.join(cmd), flush=True)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert p.stdout is not None
    for line in p.stdout:
        print(line, end='', flush=True)
    rc = p.wait()
    print(f'=== GBDT EXIT CODE: {{rc}} ===', flush=True)
    if rc != 0:
        raise RuntimeError(f'train_gbdt.py exited with code {{rc}}')
"""
    elif mode == "deep":
        inner_body = f"""
    cmd = [sys.executable, *{deep_args_json}]
    print('=== RUNNING DEEP ===', ' '.join(cmd), flush=True)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert p.stdout is not None
    for line in p.stdout:
        print(line, end='', flush=True)
    rc = p.wait()
    print(f'=== DEEP EXIT CODE: {{rc}} ===', flush=True)
    if rc != 0:
        raise RuntimeError(f'train_deep_colab.py exited with code {{rc}}')
"""
    elif run_parallel:
        inner_body = f"""
    gbdt_log_path = {remote_out!r} + '/gbdt_run.log'
    gbdt_args = list({gbdt_args_json})
    eff_gbdt_jobs = min({gbdt_n_jobs}, max(1, (os.cpu_count() or 4) - 2))
    if '--n-jobs' in gbdt_args:
        j_idx = gbdt_args.index('--n-jobs')
        if j_idx + 1 < len(gbdt_args):
            gbdt_args[j_idx + 1] = str(eff_gbdt_jobs)
    gbdt_cmd = [sys.executable, *gbdt_args]
    deep_cmd = [sys.executable, *{deep_args_json}]
    print(f'=== LAUNCHING PARALLEL GBDT (CPU n_jobs={{eff_gbdt_jobs}}) + DEEP (GPU) ===', flush=True)
    print('GBDT:', ' '.join(gbdt_cmd), flush=True)
    print('DEEP:', ' '.join(deep_cmd), flush=True)

    p_gbdt = None
    p_deep = None
    try:
        with open(gbdt_log_path, 'w', encoding='utf-8', buffering=1) as gbdt_log_f:
            p_gbdt = subprocess.Popen(gbdt_cmd, stdout=gbdt_log_f, stderr=subprocess.STDOUT, text=True)
            p_deep = subprocess.Popen(deep_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)

            gbdt_reported = False
            assert p_deep.stdout is not None
            for line in p_deep.stdout:
                print(line, end='', flush=True)
                if not gbdt_reported and p_gbdt.poll() is not None:
                    gbdt_reported = True
                    print(f'=== GBDT FINISHED (rc={{p_gbdt.returncode}}) ===', flush=True)

            rc_deep = p_deep.wait()
            print(f'=== DEEP FINISHED (rc={{rc_deep}}) ===', flush=True)

            if p_gbdt.poll() is None:
                print('=== DEEP DONE; STREAMING REMAINING GBDT LOG ===', flush=True)
                last_pos = 0
                last_emit = time.time()
                with open(gbdt_log_path, 'r', encoding='utf-8', errors='replace') as rf:
                    while True:
                        rf.seek(last_pos)
                        chunk = rf.read()
                        if chunk:
                            print(chunk, end='', flush=True)
                            last_pos = rf.tell()
                            last_emit = time.time()
                        elif time.time() - last_emit >= 30.0:
                            print('[GBDT still running...]', flush=True)
                            last_emit = time.time()
                        if p_gbdt.poll() is not None:
                            rf.seek(last_pos)
                            rem = rf.read()
                            if rem:
                                print(rem, end='', flush=True)
                            break
                        time.sleep(2.0)

            rc_gbdt = p_gbdt.wait()
            if not gbdt_reported:
                print(f'=== GBDT FINISHED (rc={{rc_gbdt}}) ===', flush=True)
    finally:
        if p_deep is not None and p_deep.poll() is None:
            p_deep.terminate()
        if p_gbdt is not None and p_gbdt.poll() is None:
            p_gbdt.terminate()

    if os.path.exists(gbdt_log_path):
        with open(gbdt_log_path, 'r', encoding='utf-8', errors='replace') as f:
            tail = f.read()[-2500:]
        print('=== GBDT LOG TAIL ===\\n' + tail, flush=True)
    if rc_deep != 0 or rc_gbdt != 0:
        raise RuntimeError(f'Training failed: rc_deep={{rc_deep}}, rc_gbdt={{rc_gbdt}}')
"""
    else:
        inner_body = f"""
    gbdt_cmd = [sys.executable, *{gbdt_args_json}]
    deep_cmd = [sys.executable, *{deep_args_json}]
    print('=== STEP 1/2: RUNNING GBDT (GPU) ===', ' '.join(gbdt_cmd), flush=True)
    p1 = subprocess.Popen(gbdt_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert p1.stdout is not None
    for line in p1.stdout:
        print(line, end='', flush=True)
    rc1 = p1.wait()
    print(f'=== GBDT EXIT CODE: {{rc1}} ===', flush=True)
    if rc1 != 0:
        raise RuntimeError(f'train_gbdt.py exited with code {{rc1}}')

    print('=== STEP 2/2: RUNNING DEEP (GPU) ===', ' '.join(deep_cmd), flush=True)
    p2 = subprocess.Popen(deep_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert p2.stdout is not None
    for line in p2.stdout:
        print(line, end='', flush=True)
    rc2 = p2.wait()
    print(f'=== DEEP EXIT CODE: {{rc2}} ===', flush=True)
    if rc2 != 0:
        raise RuntimeError(f'train_deep_colab.py exited with code {{rc2}}')
"""

    code = f"""
import importlib.util, json, os, subprocess, sys, time
os.makedirs({remote_out!r}, exist_ok=True)
_status_path = {status_abs!r}
if os.path.exists(_status_path):
    try:
        os.remove(_status_path)
    except OSError:
        pass
_run_status = {{'status': 'error', 'rc': 1, 'error': 'incomplete'}}
try:
    print('=== COLAB HARDWARE INFO ===', flush=True)
    subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,memory.free', '--format=csv,noheader'], check=False)
    print('CPUs:', os.cpu_count(), flush=True)

    missing_pkgs = [p for p in {pkgs_json} if importlib.util.find_spec(p) is None]
    if missing_pkgs:
        print('=== INSTALLING MISSING PACKAGES ===', missing_pkgs, flush=True)
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *missing_pkgs], check=True)
    else:
        print('=== ALL REQUIRED PACKAGES PRESENT ===', {pkgs_json}, flush=True)
{inner_body}
    _run_status = {{'status': 'ok', 'rc': 0, 'error': None}}
except BaseException as _exc:
    _run_status = {{'status': 'error', 'rc': 1, 'error': f'{{type(_exc).__name__}}: {{_exc}}'}}
    raise
finally:
    _run_status['finished_at'] = time.strftime('%Y-%m-%d %H:%M:%S')
    _tmp = _status_path + '.tmp'
    with open(_tmp, 'w', encoding='utf-8') as _sf:
        json.dump(_run_status, _sf, indent=2)
    os.replace(_tmp, _status_path)
"""
    return code


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SmallCap V2 GBDT / Deep / Both Training on Colab GPU")
    parser.add_argument("--mode", choices=["gbdt", "deep", "both"], default="both")
    parser.add_argument("--data-dir", default="~/.qlib/small_cap_v2_cache", help="Local dir with dataset/regime/meta")
    parser.add_argument("--local-out-dir", default="~/.qlib/small_cap_v2_cache", help="Local dir to save downloaded outputs")
    parser.add_argument("--script-dir", default="", help="Dir containing train_gbdt.py & train_deep_colab.py")

    # Deep trainer pass-through args
    parser.add_argument("--models", default="master,gru", help="Deep models: master,gru")
    parser.add_argument("--seeds", default="42,102,202", help="Deep seeds per fold")
    parser.add_argument("--folds", default="", help="Optional fold subset passed to trainers")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-days", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--smoke", action="store_true")

    # GBDT trainer pass-through args
    parser.add_argument("--gbdt-n-jobs", type=int, default=8)
    parser.add_argument("--gbdt-use-gpu", action="store_true", help="Pass --use-gpu to train_gbdt.py")
    parser.add_argument("--skip-ablation", action="store_true", help="Pass --skip-ablation to train_gbdt.py")

    # Transfer & execution controls
    parser.add_argument("--chunk-mb", type=int, default=18, help="Upload chunk size in MB")
    parser.add_argument("--timeout-sec", type=int, default=7200, help="Remote WebSocket execution timeout in seconds")
    parser.add_argument("--skip-upload", action="store_true")
    parser.add_argument("--only-download", action="store_true")
    parser.add_argument("--wait-and-download", action="store_true", help="Poll remote out_dir until outputs exist, then download")
    parser.add_argument("--dry-run-plan", action="store_true", help="Print resolved execution plan as JSON and exit")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    plan = build_execution_plan(args)

    if args.dry_run_plan:
        print(json.dumps(plan, indent=2), flush=True)
        return

    url = os.environ.get("COLAB_URL", "").rstrip("/")
    token = os.environ.get("COLAB_TOKEN", "").strip()
    if not url or not token:
        raise SystemExit("ERROR: Set COLAB_URL and COLAB_TOKEN environment variables.")

    sess = requests.Session()
    sess.headers.update(_headers(token))

    prefix = _detect_content_prefix(url, sess)
    remote_data_rel = f"{prefix}/{REMOTE_DATA_SUBDIR}" if prefix else REMOTE_DATA_SUBDIR
    remote_out_rel = f"{prefix}/{REMOTE_OUT_SUBDIR}" if prefix else REMOTE_OUT_SUBDIR
    print(f"[SmallCap-V2 Colab Runner mode={args.mode}] Connected to {url} (prefix={prefix!r})", flush=True)

    local_out_dir = Path(plan["local_out_dir"])
    download_files: list[str] = plan["download_files"]

    if args.wait_and_download:
        print(f"[Colab Runner] Polling for remote outputs {download_files} in {remote_out_rel} ...", flush=True)
        last_counts: dict[str, int] = {}
        downloaded: set[str] = set()
        while True:
            try:
                for ckpt_sub in ("deep_ckpt", "gbdt_ckpt"):
                    r_ckpt = sess.get(f"{url}/api/contents/{remote_out_rel}/{ckpt_sub}?content=1", timeout=60)
                    if r_ckpt.status_code == 200:
                        items = [it["name"] for it in r_ckpt.json().get("content", []) if it["name"].endswith(".parquet")]
                        if len(items) != last_counts.get(ckpt_sub, -1):
                            last_counts[ckpt_sub] = len(items)
                            latest = sorted(items)[-1] if items else "none"
                            print(f"  [Poll] {ckpt_sub}: {len(items)} checkpoints (latest: {latest})", flush=True)

                ready_all = True
                for fn in download_files:
                    r_f = sess.get(f"{url}/api/contents/{remote_out_rel}/{fn}?content=0", timeout=60)
                    if r_f.status_code == 200:
                        if fn not in downloaded:
                            download_file(url, sess, f"{remote_out_rel}/{fn}", local_out_dir / fn)
                            downloaded.add(fn)
                    else:
                        ready_all = False
                if ready_all:
                    print(f"  [Poll] All {len(download_files)} outputs downloaded!", flush=True)
                    break
            except Exception as exc:
                print(f"  [Poll] Transient error (retrying): {exc}", flush=True)
            time.sleep(45)
        print("[Colab Runner] ALL DONE!", flush=True)
        return

    if not args.only_download:
        _ensure_dir(url, sess, remote_data_rel)
        _ensure_dir(url, sess, remote_out_rel)
        if not args.skip_upload:
            chunk_bytes = max(1, args.chunk_mb) * 1024 * 1024
            for local_str, remote_name, force_ow in plan["upload_specs"]:
                src_path = Path(local_str)
                if not src_path.is_file():
                    raise FileNotFoundError(f"Required upload file not found: {src_path}")
                upload_file_chunked(
                    url,
                    sess,
                    src_path,
                    f"{remote_data_rel}/{remote_name}",
                    chunk_bytes=chunk_bytes,
                    force=force_ow,
                )

        status_filename = f".run_status_{uuid.uuid4().hex[:8]}.json"
        status_rel_path = f"{remote_out_rel}/{status_filename}"
        remote_code = build_remote_python_code(plan, status_filename=status_filename)
        rc = execute_via_kernel(
            url=url,
            token=token,
            sess=sess,
            code=remote_code,
            timeout_sec=args.timeout_sec,
            status_rel_path=status_rel_path,
        )
        if rc != 0:
            raise SystemExit(f"ERROR: Remote Colab execution failed (rc={rc})")

    for fn in download_files:
        download_file(url, sess, f"{remote_out_rel}/{fn}", local_out_dir / fn)
    print("[Colab Runner] ALL DONE!", flush=True)


if __name__ == "__main__":
    main()
