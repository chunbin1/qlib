"""Isolated-Kernel Colab GPU Runner for Catalyst 14-Fold Walk-Forward Training.

Fast Parallel Part-Upload Architecture:
  - Splits large parquet into small `2.5 MB` independent binary parts (`part_0000.bin .. part_NNNN.bin`)
    uploaded concurrently across 8 HTTP sessions (`O(N)` zero-append-rewrite overhead, zero proxy body choke!),
    then concatenates & verifies exact byte size on the dedicated Colab Python kernel before training!
  - Always creates its OWN dedicated Python kernel (`POST /api/kernels`) and deletes ONLY that kernel
    (`DELETE /api/kernels/<id>`) in `finally:` — NEVER touches any other worker's kernel or calls runtime delete!
  - NEVER prints or logs `COLAB_URL` or `COLAB_TOKEN`.
"""
from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import time
import uuid

import requests
import websocket

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from small_cap_v2.run_on_colab import (
    _detect_content_prefix,
    _ensure_dir,
    _headers,
    _poll_kernel_after_disconnect,
    _remote_file_size,
    download_file,
    upload_file_chunked,
)

ENV_FILES = [
    Path("/Users/lee/.qlib/cn_limit_lab_cache/.colab_runtime_l4.env"),
    Path("/Users/lee/.qlib/cn_limit_lab_cache/.colab_runtime.env"),
]
LOCAL_CACHE = Path("/Users/lee/.qlib/cn_limit_lab_cache/catalyst")
THIS_DIR = Path(__file__).resolve().parent


def load_colab_creds() -> tuple[str, str]:
    url = os.environ.get("COLAB_URL", "").strip()
    tok = os.environ.get("COLAB_TOKEN", "").strip()
    for ef in ENV_FILES:
        if url and tok:
            break
        if ef.is_file():
            for line in ef.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if not s or s.startswith("#") or "=" not in s:
                    continue
                if s.startswith("export "):
                    s = s[7:].strip()
                k, _, v = s.partition("=")
                v = v.strip().strip("'\"")
                if k.strip() == "COLAB_URL" and not url:
                    url = v
                elif k.strip() == "COLAB_TOKEN" and not tok:
                    tok = v
    if not url or not tok:
        raise RuntimeError("COLAB_URL / COLAB_TOKEN not configured")
    return url.rstrip("/"), tok


def upload_parallel_parts(
    url: str,
    token: str,
    sess: requests.Session,
    local_path: Path,
    remote_parts_dir: str,
    remote_final_rel: str,
    part_bytes: int = 2_500_000,
    max_workers: int = 2,
) -> tuple[int, int]:
    """Upload `local_path` as parallel 2.5 MB part files, skipping already-uploaded parts via single dir listing."""
    total_size = local_path.stat().st_size
    for att in range(4):
        try:
            existing = _remote_file_size(url, sess, remote_final_rel)
            break
        except Exception:
            existing = None
            time.sleep(1.5 * (att + 1))
    if existing == total_size:
        print(f"  [Upload] Skip {local_path.name} (exact {total_size / 1e6:.2f} MB already on Colab)", flush=True)
        return 0, total_size

    for att in range(4):
        try:
            _ensure_dir(url, sess, remote_parts_dir)
            break
        except Exception:
            time.sleep(1.5 * (att + 1))

    existing_parts: dict[str, int] = {}
    for att in range(4):
        try:
            rd = sess.get(f"{url}/api/contents/{remote_parts_dir}?content=1", timeout=30)
            if rd.status_code == 200:
                for it in rd.json().get("content", []) or []:
                    if isinstance(it, dict) and it.get("name"):
                        existing_parts[str(it["name"])] = int(it.get("size") or 0)
            break
        except Exception:
            time.sleep(1.5 * (att + 1))

    raw_bytes = local_path.read_bytes()
    n_parts = (total_size + part_bytes - 1) // part_bytes
    t0 = time.time()

    todo_idxs: list[int] = []
    already_bytes = 0
    for idx in range(n_parts):
        chunk_len = min(total_size, (idx + 1) * part_bytes) - idx * part_bytes
        pname = f"part_{idx:04d}.bin"
        if existing_parts.get(pname) == chunk_len:
            already_bytes += chunk_len
        else:
            todo_idxs.append(idx)

    print(
        f"  [Upload] {local_path.name}: {n_parts - len(todo_idxs)}/{n_parts} parts ({already_bytes / 1e6:.1f} MB) cached; "
        f"uploading remaining {len(todo_idxs)} parts ({(total_size - already_bytes) / 1e6:.1f} MB) ...",
        flush=True,
    )
    if not todo_idxs:
        return n_parts, total_size

    def _put_part(idx: int) -> int:
        chunk = raw_bytes[idx * part_bytes : min(total_size, (idx + 1) * part_bytes)]
        rel_p = f"{remote_parts_dir}/part_{idx:04d}.bin"
        payload = {"type": "file", "format": "base64", "content": base64.b64encode(chunk).decode("ascii")}
        for att in range(6):
            try:
                s_w = requests.Session()
                s_w.headers.update(_headers(token))
                r = s_w.put(f"{url}/api/contents/{rel_p}", json=payload, timeout=90)
                r.raise_for_status()
                s_w.close()
                return len(chunk)
            except Exception as exc:
                if att == 5:
                    raise
                print(f"    retry part_{idx:04d}: {type(exc).__name__}", flush=True)
                time.sleep(2.0 * (att + 1))
        return len(chunk)

    done_bytes = already_bytes
    done_cnt = n_parts - len(todo_idxs)
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_put_part, i) for i in todo_idxs]
        for fut in as_completed(futs):
            done_bytes += fut.result()
            done_cnt += 1
            print(f"    parts {done_cnt}/{n_parts} ({done_bytes / 1e6:.1f}/{total_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s", flush=True)
    return n_parts, total_size


def run_in_dedicated_kernel(url: str, token: str, sess: requests.Session, code: str, status_rel_path: str | None) -> int:
    r_new = sess.post(f"{url}/api/kernels", json={"name": "python3"}, timeout=60)
    r_new.raise_for_status()
    kernel_id = str(r_new.json()["id"])
    print(f"  [Colab] Created isolated catalyst kernel {kernel_id}", flush=True)
    try:
        ws_base = url.replace("https://", "wss://").replace("http://", "ws://")
        session_id = uuid.uuid4().hex
        ws_url = f"{ws_base}/api/kernels/{kernel_id}/channels?session_id={session_id}"
        ws_headers = [f"X-Colab-Runtime-Proxy-Token: {token}", "X-Colab-Client-Agent: vscode"]
        ws = websocket.create_connection(ws_url, header=ws_headers, timeout=60)
        msg_id = uuid.uuid4().hex
        ws.send(
            json.dumps(
                {
                    "header": {
                        "msg_id": msg_id,
                        "username": "catalyst-worker",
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
            )
        )
        deadline = time.time() + 3600
        ws.settimeout(30)
        exit_ok = True
        got_reply = False
        got_idle = False
        disconnected = False
        try:
            while True:
                if time.time() > deadline:
                    raise TimeoutError("Colab training timed out")
                try:
                    raw = ws.recv()
                    if not raw:
                        raise websocket.WebSocketConnectionClosedException("empty frame")
                except websocket.WebSocketTimeoutException:
                    try:
                        ws.ping()
                        continue
                    except Exception:
                        disconnected = True
                        break
                except Exception:
                    disconnected = True
                    break

                msg = json.loads(raw)
                if msg.get("parent_header", {}).get("msg_id") != msg_id:
                    continue
                mtype = msg.get("msg_type")
                content = msg.get("content", {})
                if mtype == "stream":
                    sys.stdout.write(content.get("text", ""))
                    sys.stdout.flush()
                elif mtype == "error":
                    exit_ok = False
                    print(f"\n[Colab ERROR] {content.get('ename')}: {content.get('evalue')}", flush=True)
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
            return _poll_kernel_after_disconnect(url, sess, kernel_id, status_rel_path, deadline, 15.0)
        return 0 if exit_ok else 1
    finally:
        try:
            sess.delete(f"{url}/api/kernels/{kernel_id}", timeout=30)
            print(f"  [Colab] Deleted isolated catalyst kernel {kernel_id}", flush=True)
        except Exception:
            pass


def main() -> None:
    url, token = load_colab_creds()
    sess = requests.Session()
    sess.headers.update(_headers(token))

    prefix = _detect_content_prefix(url, sess)
    rel_data = f"{prefix}/catalyst_lab_data".strip("/")
    rel_parts = f"{prefix}/catalyst_lab_parts".strip("/")
    rel_out = f"{prefix}/catalyst_lab_out".strip("/")
    _ensure_dir(url, sess, rel_data)
    _ensure_dir(url, sess, rel_out)
    sess.delete(f"{url}/api/contents/{rel_out}/status.json", timeout=20)

    u8_pq = LOCAL_CACHE / "catalyst_ml_slim_u8.parquet"
    meta_u8_path = LOCAL_CACHE / "catalyst_ml_slim_meta.json"

    def _put_small(local_p: Path, remote_rel: str) -> None:
        b64 = base64.b64encode(local_p.read_bytes()).decode("ascii")
        payload = {"type": "file", "format": "base64", "content": b64}
        for att in range(4):
            try:
                r = sess.put(f"{url}/api/contents/{remote_rel}", json=payload, timeout=90)
                r.raise_for_status()
                print(f"  [Upload] {local_p.name} ({local_p.stat().st_size / 1e3:.1f} KB) ok", flush=True)
                return
            except Exception as exc:
                if att == 3:
                    raise
                print(f"    retry {local_p.name}: {type(exc).__name__}", flush=True)
                time.sleep(2.0 * (att + 1))

    print("[1/3] Uploading trainer, metadata & parallel 2.5MB dataset parts to Colab L4 GPU ...", flush=True)
    _put_small(THIS_DIR / "train_catalyst_colab.py", f"{rel_data}/train_catalyst_colab.py")
    _put_small(meta_u8_path, f"{rel_data}/catalyst_ml_meta.json")
    n_parts, expected_bytes = upload_parallel_parts(
        url, token, sess, u8_pq, rel_parts, f"{rel_data}/catalyst_ml_dataset.parquet", part_bytes=2_500_000, max_workers=4
    )

    remote_code = f"""
import glob, os, shutil, subprocess, sys
data_dir = "/content/catalyst_lab_data" if os.path.isdir("/content/catalyst_lab_data") else os.path.abspath("catalyst_lab_data")
parts_dir = "/content/catalyst_lab_parts" if os.path.isdir("/content/catalyst_lab_parts") else os.path.abspath("catalyst_lab_parts")
out_dir = "/content/catalyst_lab_out" if os.path.isdir("/content/catalyst_lab_out") else os.path.abspath("catalyst_lab_out")
dst_pq = os.path.join(data_dir, "catalyst_ml_dataset.parquet")
expected_sz = {expected_bytes}
if not (os.path.isfile(dst_pq) and os.path.getsize(dst_pq) == expected_sz):
    parts = sorted(glob.glob(os.path.join(parts_dir, "part_*.bin")))
    assert len(parts) == {n_parts}, f"Expected {n_parts} parts, found {{len(parts)}}"
    with open(dst_pq, "wb") as out_f:
        for pp in parts:
            with open(pp, "rb") as in_f:
                shutil.copyfileobj(in_f, out_f)
    actual_sz = os.path.getsize(dst_pq)
    assert actual_sz == expected_sz, f"Size mismatch: {{actual_sz}} != {{expected_sz}}"
    shutil.rmtree(parts_dir, ignore_errors=True)
    print(f"[Colab] Reassembled dataset: {{actual_sz / 1e6:.2f}} MB verified!", flush=True)

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "catboost", "lightgbm", "pyarrow"])
rc = subprocess.call([
    sys.executable, "-u", f"{{data_dir}}/train_catalyst_colab.py",
    "--data-dir", data_dir,
    "--out-dir", out_dir,
])
if rc != 0:
    raise RuntimeError(f"train_catalyst_colab exited with {{rc}}")
"""
    print("[2/3] Reassembling & running 14-fold GPU CatBoost + LightGBM Huber + PyTorch ResGatedMLP on Colab GPU ...", flush=True)
    rc = run_in_dedicated_kernel(url, token, sess, remote_code, f"{rel_out}/status.json")
    if rc != 0:
        raise RuntimeError(f"Colab kernel execution failed (rc={rc})")

    print("[3/3] Downloading OOF predictions & metrics back to local cache ...", flush=True)
    for r_rel, l_dst in [
        (f"{rel_out}/pred_catalyst_colab_oof.parquet", LOCAL_CACHE / "pred_catalyst_colab_oof.parquet"),
        (f"{rel_out}/catalyst_colab_metrics.json", LOCAL_CACHE / "catalyst_colab_metrics.json"),
    ]:
        for att in range(5):
            try:
                s_dl = requests.Session()
                s_dl.headers.update(_headers(token))
                download_file(url, s_dl, r_rel, l_dst)
                s_dl.close()
                break
            except Exception as exc:
                if att == 4:
                    raise
                print(f"  retry download {l_dst.name}: {type(exc).__name__}", flush=True)
                time.sleep(2.0 * (att + 1))
    print("[DONE] Colab Catalyst OOF training & download complete!", flush=True)


if __name__ == "__main__":
    main()
