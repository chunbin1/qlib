"""Colab A100 调度器：通过 Jupyter REST + WebSocket 上传、启动、监控并拉回推理结果。"""
from __future__ import annotations

import argparse
import base64
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import requests
import websocket

EXP_DIR = Path("~/.qlib/us_apex_exp/exp_b").expanduser()
SCRIPT_PATH = Path(__file__).resolve().parent / "colab_qwen_run.py"


def _headers(token: str) -> dict[str, str]:
    return {"X-Colab-Runtime-Proxy-Token": token}


def _put_dir(url: str, token: str, remote_path: str) -> None:
    r = requests.put(
        f"{url}/api/contents/{remote_path}",
        headers=_headers(token),
        json={"type": "directory"},
        timeout=30,
    )
    if r.status_code not in (200, 201):
        raise RuntimeError(f"mkdir {remote_path} failed: {r.status_code} {r.text[:200]}")


def _put_file(url: str, token: str, remote_path: str, local_path: Path, is_binary: bool) -> None:
    if is_binary:
        payload = {
            "type": "file",
            "format": "base64",
            "content": base64.b64encode(local_path.read_bytes()).decode("ascii"),
        }
    else:
        payload = {
            "type": "file",
            "format": "text",
            "content": local_path.read_text(encoding="utf-8"),
        }
    r = requests.put(
        f"{url}/api/contents/{remote_path}",
        headers=_headers(token),
        json=payload,
        timeout=120,
    )
    if r.status_code not in (200, 201):
        raise RuntimeError(f"upload {remote_path} failed: {r.status_code} {r.text[:200]}")
    print(f"[Upload] {local_path.name} -> {remote_path} ({local_path.stat().st_size/1e6:.2f} MB) OK", flush=True)


def _exec_ws(url: str, token: str, code: str) -> str:
    h = _headers(token)
    r = requests.get(f"{url}/api/kernels", headers=h, timeout=30)
    kernels = r.json() if r.ok else []
    if kernels:
        kid = kernels[0]["id"]
    else:
        cr = requests.post(f"{url}/api/kernels", headers=h, json={"name": "python3"}, timeout=30)
        cr.raise_for_status()
        kid = cr.json()["id"]

    session_id = str(uuid.uuid4())
    ws_url = url.replace("https://", "wss://") + f"/api/kernels/{kid}/channels?session_id={session_id}"
    last_err = None
    for _attempt in range(3):
        try:
            ws = websocket.create_connection(
                ws_url,
                header=[f"X-Colab-Runtime-Proxy-Token: {token}"],
                timeout=30,
            )
            msg_id = str(uuid.uuid4())
            req = {
                "header": {
                    "msg_id": msg_id,
                    "username": "agy-colab-panel",
                    "session": session_id,
                    "date": datetime.now(timezone.utc).isoformat(),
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
                    "stop_on_error": False,
                },
                "channel": "shell",
            }
            ws.send(json.dumps(req))
            out_chunks = []
            t0 = time.time()
            while time.time() - t0 < 60:
                raw = ws.recv()
                msg = json.loads(raw)
                if msg.get("parent_header", {}).get("msg_id") != msg_id:
                    continue
                mtype = msg.get("msg_type")
                if mtype == "stream":
                    out_chunks.append(msg["content"].get("text", ""))
                elif mtype == "error":
                    out_chunks.append("\n".join(msg["content"].get("traceback", [])))
                elif mtype == "execute_reply":
                    break
            ws.close()
            return "".join(out_chunks)
        except Exception as e:
            last_err = e
            time.sleep(2)
    raise RuntimeError(f"WS failed after 3 attempts: {last_err}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--action", choices=["launch", "status", "download"], required=True)
    p.add_argument("--url", required=True)
    p.add_argument("--token", required=True)
    p.add_argument("--skip-upload", action="store_true")
    args = p.parse_args()
    url = args.url.rstrip("/")

    if args.action == "launch":
        if not args.skip_upload:
            _put_dir(url, args.token, "content/us_apex_exp")
            _put_file(url, args.token, "content/us_apex_exp/co_map.json", EXP_DIR / "co_map.json", is_binary=False)
            _put_file(url, args.token, "content/us_apex_exp/colab_qwen_run.py", SCRIPT_PATH, is_binary=False)
            _put_file(url, args.token, "content/us_apex_exp/news_2014_2024.parquet", EXP_DIR / "news_2014_2024.parquet", is_binary=True)

        launch_code = """
import subprocess, torch
print("GPU:", torch.cuda.get_device_name(0), "VRAM:", round(torch.cuda.get_device_properties(0).total_memory/1e9, 1), "GB")
proc = subprocess.Popen(
    ["python3", "-u", "/content/us_apex_exp/colab_qwen_run.py"],
    stdout=open("/content/us_apex_exp/run.log", "w"),
    stderr=subprocess.STDOUT,
    start_new_session=True,
)
print("Started PID:", proc.pid)
"""
        print(_exec_ws(url, args.token, launch_code))

    elif args.action == "status":
        r = requests.get(f"{url}/files/content/us_apex_exp/run.log", headers=_headers(args.token), timeout=15)
        if r.ok:
            lines = r.text.strip().splitlines()
            print("\n".join(lines[-20:]))
        else:
            print("run.log status:", r.status_code)
        d = requests.get(f"{url}/files/content/us_apex_exp/DONE.flag", headers=_headers(args.token), timeout=10)
        print("DONE:", d.text.strip() if d.ok else "NO")

    elif args.action == "download":
        r = requests.get(f"{url}/files/content/us_apex_exp/qwen_2014_2024.parquet", headers=_headers(args.token), timeout=180)
        r.raise_for_status()
        out_p = EXP_DIR / "qwen_2014_2024.parquet"
        out_p.write_bytes(r.content)
        print(f"[Download] Saved {out_p} ({len(r.content)/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
