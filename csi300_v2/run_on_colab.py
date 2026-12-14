"""Local runner to upload CSI 300 V2 dataset, execute train_deep_colab.py on a live Colab GPU runtime,
and pull pred_deep_oof.parquet & deep_metrics.json back locally.

Credentials are NEVER hardcoded — pass COLAB_URL and COLAB_TOKEN via environment variables.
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


def upload_file_chunked(
    url: str,
    sess: requests.Session,
    local_path: Path,
    remote_rel_path: str,
    chunk_bytes: int = 18 * 1024 * 1024,
) -> None:
    size = local_path.stat().st_size
    # Check if already present with exact same size
    r_chk = sess.get(f"{url}/api/contents/{remote_rel_path}?content=0", timeout=30)
    if r_chk.status_code == 200 and r_chk.json().get("size") == size:
        print(f"  [Upload] Skip {local_path.name} (already on Colab, {size / 1e6:.2f} MB)", flush=True)
        return

    t0 = time.time()
    n_chunks = max(1, (size + chunk_bytes - 1) // chunk_bytes)
    with local_path.open("rb") as f:
        if n_chunks == 1:
            b64 = base64.b64encode(f.read()).decode("ascii")
            payload = {"type": "file", "format": "base64", "content": b64}
            r = sess.put(f"{url}/api/contents/{remote_rel_path}", json=payload, timeout=180)
            r.raise_for_status()
        else:
            for idx in range(n_chunks):
                raw = f.read(chunk_bytes)
                b64 = base64.b64encode(raw).decode("ascii")
                chunk_num = -1 if idx == n_chunks - 1 else (idx + 1)
                payload = {
                    "type": "file",
                    "format": "base64",
                    "content": b64,
                    "chunk": chunk_num,
                }
                for attempt in range(3):
                    try:
                        r = sess.put(f"{url}/api/contents/{remote_rel_path}", json=payload, timeout=300)
                        r.raise_for_status()
                        break
                    except Exception as e:
                        if attempt == 2:
                            raise
                        print(f"    retry chunk {idx + 1}/{n_chunks}: {e}", flush=True)
                        time.sleep(3)
                print(
                    f"  [Upload] {local_path.name}: chunk {idx + 1}/{n_chunks} "
                    f"({min((idx + 1) * chunk_bytes, size) / 1e6:.1f}/{size / 1e6:.1f} MB)",
                    flush=True,
                )
    print(f"  [Upload] Done {local_path.name} ({size / 1e6:.2f} MB) in {time.time() - t0:.1f}s", flush=True)


def execute_via_kernel(url: str, token: str, sess: requests.Session, code: str, timeout_sec: int = 3300) -> int:
    """Create or reuse a Colab Python kernel and execute code over WebSocket, streaming stdout/stderr."""
    rk = sess.get(f"{url}/api/kernels", timeout=30)
    rk.raise_for_status()
    kernels = rk.json()
    if kernels:
        kernel_id = kernels[0]["id"]
        print(f"  [Kernel] Reusing kernel {kernel_id}", flush=True)
    else:
        r_new = sess.post(f"{url}/api/kernels", json={"name": "python3"}, timeout=60)
        r_new.raise_for_status()
        kernel_id = r_new.json()["id"]
        print(f"  [Kernel] Created kernel {kernel_id}", flush=True)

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
            "username": "colab-trainer",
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

    t0 = time.time()
    ws.settimeout(30)
    exit_ok = True
    got_reply = False
    got_idle = False
    try:
        while True:
            if time.time() - t0 > timeout_sec:
                raise TimeoutError(f"Colab execution timed out after {timeout_sec}s")
            try:
                raw = ws.recv()
            except websocket.WebSocketTimeoutException:
                # Send lightweight ping to keep connection alive
                ws.ping()
                continue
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
        ws.close()
    return 0 if exit_ok else 1


def download_file(url: str, sess: requests.Session, remote_rel_path: str, local_path: Path) -> None:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = local_path.with_suffix(local_path.suffix + ".tmp")

    # Try direct /files/ endpoint first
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


def _resolve_upload_file(fname: str, upload_dir: Path, local_out_dir: Path) -> Path:
    """Resolve an upload artifact across upload_dir, script directory, and local cache dir."""
    candidates = [
        upload_dir / fname,
        Path(__file__).resolve().parent / fname,
        local_out_dir / fname,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"Upload file '{fname}' not found; searched: {searched}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CSI 300 V2/V3 Deep (+ optional V3 GBDT) Training on Colab GPU")
    parser.add_argument("--mode", choices=["v2", "v3", "v3-all"], default="v2")
    parser.add_argument("--upload-dir", default="")
    parser.add_argument("--local-out-dir", default="~/.qlib/csi300_v2_cache")
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--patience", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--seeds", default="42,102,202")
    parser.add_argument("--gbdt-n-jobs", type=int, default=6)
    parser.add_argument("--skip-upload", action="store_true")
    parser.add_argument("--only-download", action="store_true")
    parser.add_argument("--wait-and-download", action="store_true", help="Poll remote out_dir until outputs exist, then download")
    args = parser.parse_args()

    if args.mode in ("v3", "v3-all"):
        upload_dir = Path(args.upload_dir or "/tmp/csi300_v3_upload").expanduser()
        epochs = args.epochs or 22
        patience = args.patience or 5
        batch_size = args.batch_size or 32
        data_sub = "csi300_v3_data"
        out_sub = "csi300_v3_out"
        script_name = "train_deep_v3_colab.py"
        upload_files = [
            "train_deep_v3_colab.py",
            "csi300_v3_bundle_meta.json",
            "benchmark_regime.parquet",
            "csi300_v3_merged.parquet",
        ]
        download_files = ["pred_deep_v3_oof.parquet", "deep_v3_metrics.json"]
        if args.mode == "v3-all":
            upload_files.insert(1, "train_gbdt_v3_short.py")
            download_files.extend(["pred_gbdt_v3_oof.parquet", "gbdt_v3_metrics.json"])
    else:
        upload_dir = Path(args.upload_dir or "/tmp/csi300_v2_upload").expanduser()
        epochs = args.epochs or 28
        patience = args.patience or 7
        batch_size = args.batch_size or 16
        data_sub = "csi300_v2_data"
        out_sub = "csi300_v2_out"
        script_name = "train_deep_colab.py"
        upload_files = [
            "train_deep_colab.py",
            "csi300_v2_meta.json",
            "benchmark_regime.parquet",
            "csi300_v2_dataset.parquet",
        ]
        download_files = ["pred_deep_oof.parquet", "deep_metrics.json"]

    url = os.environ.get("COLAB_URL", "").rstrip("/")
    token = os.environ.get("COLAB_TOKEN", "").strip()
    if not url or not token:
        raise SystemExit("ERROR: Set COLAB_URL and COLAB_TOKEN environment variables.")

    sess = requests.Session()
    sess.headers.update(_headers(token))

    prefix = _detect_content_prefix(url, sess)
    remote_data_rel = f"{prefix}/{data_sub}" if prefix else data_sub
    remote_out_rel = f"{prefix}/{out_sub}" if prefix else out_sub
    print(f"[Colab Runner mode={args.mode}] Connected to {url} (prefix={prefix!r})", flush=True)

    local_out_dir = Path(args.local_out_dir).expanduser()

    if args.wait_and_download:
        print(f"[Colab Runner] Waiting for remote outputs {download_files} in {remote_out_rel} ...", flush=True)
        last_n = -1
        downloaded_early: set[str] = set()
        while True:
            try:
                r_ckpt = sess.get(f"{url}/api/contents/{remote_out_rel}/ckpt?content=1", timeout=60)
                if r_ckpt.status_code == 200:
                    items = [it["name"] for it in r_ckpt.json().get("content", []) if it["name"].endswith(".parquet")]
                    if len(items) != last_n:
                        last_n = len(items)
                        print(f"  [Poll] Checkpointed deep folds: {last_n}/14 ({sorted(items)[-1] if items else 'none'})", flush=True)
                ready_all = True
                for fn in download_files:
                    r_f = sess.get(f"{url}/api/contents/{remote_out_rel}/{fn}?content=0", timeout=60)
                    if r_f.status_code == 200:
                        if fn not in downloaded_early:
                            download_file(url, sess, f"{remote_out_rel}/{fn}", local_out_dir / fn)
                            downloaded_early.add(fn)
                    else:
                        ready_all = False
                if ready_all:
                    print(f"  [Poll] All {len(download_files)} outputs downloaded!", flush=True)
                    break
            except Exception as e:
                print(f"  [Poll] Transient error (retrying): {e}", flush=True)
            time.sleep(45)
        print("[Colab Runner] ALL DONE!", flush=True)
        return
    elif not args.only_download:
        if not args.skip_upload:
            _ensure_dir(url, sess, remote_data_rel)
            _ensure_dir(url, sess, remote_out_rel)
            for fname in upload_files:
                src_path = _resolve_upload_file(fname, upload_dir, local_out_dir)
                upload_file_chunked(url, sess, src_path, f"{remote_data_rel}/{fname}")

        if args.mode == "v3-all":
            remote_code = f"""
import os, subprocess, sys, time
os.makedirs('/content/{out_sub}', exist_ok=True)
print('=== GPU & CPU INFO ===', flush=True)
subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,memory.free', '--format=csv,noheader'], check=False)
print('CPUs:', os.cpu_count(), flush=True)

print('=== INSTALLING GBDT DEPS ===', flush=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'catboost', 'lightgbm', 'pyarrow'], check=True)

gbdt_log_path = '/content/{out_sub}/gbdt_v3.log'
gbdt_cmd = [
    sys.executable, '-u', '/content/{data_sub}/train_gbdt_v3_short.py',
    '--data-dir', '/content/{data_sub}',
    '--out-dir', '/content/{out_sub}',
    '--n-jobs', '{args.gbdt_n_jobs}',
]
deep_cmd = [
    sys.executable, '-u', '/content/{data_sub}/{script_name}',
    '--data-dir', '/content/{data_sub}',
    '--out-dir', '/content/{out_sub}',
    '--checkpoint-dir', '/content/{out_sub}/ckpt',
    '--epochs', '{epochs}',
    '--patience', '{patience}',
    '--batch-size', '{batch_size}',
    '--seeds', '{args.seeds}',
]
print('=== LAUNCHING PARALLEL GBDT (CPU) + DEEP (GPU) ===', flush=True)
print('GBDT:', ' '.join(gbdt_cmd), flush=True)
print('DEEP:', ' '.join(deep_cmd), flush=True)

gbdt_log_f = open(gbdt_log_path, 'w')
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
rc_gbdt = p_gbdt.wait()
gbdt_log_f.close()
if not gbdt_reported:
    print(f'=== GBDT FINISHED (rc={{rc_gbdt}}) ===', flush=True)
with open(gbdt_log_path) as f:
    tail = f.read()[-2500:]
print('=== GBDT LOG TAIL ===\\n' + tail, flush=True)
if rc_deep != 0 or rc_gbdt != 0:
    raise RuntimeError(f'Training failed: rc_deep={{rc_deep}}, rc_gbdt={{rc_gbdt}}')
"""
        else:
            remote_code = f"""
import os, subprocess, sys
os.makedirs('/content/{out_sub}', exist_ok=True)
print('=== GPU INFO ===', flush=True)
subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,memory.free', '--format=csv,noheader'], check=False)
cmd = [
    sys.executable, '-u', '/content/{data_sub}/{script_name}',
    '--data-dir', '/content/{data_sub}',
    '--out-dir', '/content/{out_sub}',
    '--checkpoint-dir', '/content/{out_sub}/ckpt',
    '--epochs', '{epochs}',
    '--patience', '{patience}',
    '--batch-size', '{batch_size}',
    '--seeds', '{args.seeds}',
]
print('=== RUNNING ===', ' '.join(cmd), flush=True)
p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
assert p.stdout is not None
for line in p.stdout:
    print(line, end='', flush=True)
rc = p.wait()
print(f'=== EXIT CODE: {{rc}} ===', flush=True)
if rc != 0:
    raise RuntimeError(f'{script_name} exited with code {{rc}}')
"""
        rc = execute_via_kernel(url, token, sess, remote_code, timeout_sec=3300)
        if rc != 0:
            raise SystemExit(f"ERROR: Remote Colab execution failed (rc={rc})")

    for fn in download_files:
        download_file(url, sess, f"{remote_out_rel}/{fn}", local_out_dir / fn)
    print("[Colab Runner] ALL DONE!", flush=True)


if __name__ == "__main__":
    main()
