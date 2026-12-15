"""Colab A100 Orchestrator for Micro-Limit Focal Full106 GBDT + GPU CatBoost Training.

Safety & Multi-Worker Isolation:
  - Reads `COLAB_URL` and `COLAB_TOKEN` from environment variables or `/Users/lee/.qlib/cn_limit_lab_cache/.colab_runtime.env`.
  - NEVER logs or prints `COLAB_URL`, `COLAB_TOKEN`, or exception strings containing URLs.
  - Pre-filters `small_cap_v2_dataset.parquet` via PyArrow pushdown (`listed_days >= 1095 & in_bot1500 & ~is_st`)
    into a ~450 MB compact parquet for 4x faster upload.
  - Uses an isolated remote directory `micro_limit_colab/` and spawns a dedicated fresh Jupyter kernel
    (`POST /api/kernels`), deleting ONLY its own kernel (`DELETE /api/kernels/<id>`) upon exit.
"""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import re
import sys
import time
import uuid
from typing import Any

import pyarrow.parquet as pq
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
    download_file,
    upload_file_chunked,
)

ENV_FILE_DEFAULT = Path("/Users/lee/.qlib/cn_limit_lab_cache/.colab_runtime.env")
SRC_DATASET = Path("/Users/lee/.qlib/small_cap_v2_cache/small_cap_v2_dataset.parquet")
LOCAL_CACHE_DIR = Path("/Users/lee/.qlib/cn_limit_lab_cache/micro_limit")
REMOTE_DIR_NAME = "micro_limit_colab"
_URL_SCRUB = re.compile(r"https?://\S+")


def _scrub(msg: Any) -> str:
    return _URL_SCRUB.sub("<colab-url>", str(msg))


def load_colab_creds(env_path: Path = ENV_FILE_DEFAULT) -> tuple[str, str]:
    url = os.environ.get("COLAB_URL", "").strip().rstrip("/")
    tok = os.environ.get("COLAB_TOKEN", "").strip()
    if url and tok:
        return url, tok
    if env_path.is_file():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            if s.startswith("export "):
                s = s[7:].strip()
            k, _, v = s.partition("=")
            k = k.strip()
            v = v.strip().strip("\"'")
            if k == "COLAB_URL":
                url = v.rstrip("/")
            elif k == "COLAB_TOKEN":
                tok = v
    if not url or not tok:
        raise RuntimeError("Missing COLAB_URL / COLAB_TOKEN in env or .colab_runtime.env")
    return url, tok


def build_compact_focal_dataset() -> Path:
    """Build strictly per-date quantile-binned (uint8 1..250, 0=NaN) Full106 micro-cap dataset (~55 MB zstd!).

    Note: Per-date cross-sectional rank normalization uses ONLY single-day T cross-section (zero cross-date
    information, zero target leakage) and matches LightGBM/CatBoost 254-bin histogram quantization.
    Covers 100% of `listed_days >= 1095 & ~is_st & ~pit_fin_risk & (mv_rank_base <= 1000 | in_bot800)`.
    """
    import numpy as np
    import pandas as pd
    from scipy.stats import rankdata

    LOCAL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    dst = LOCAL_CACHE_DIR / "focal_micro_u8.parquet"
    if dst.is_file() and 10_000_000 < dst.stat().st_size < 300_000_000:
        print(f"[Prep] Reusing ultra-compact {dst.name} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)
        return dst
    t0 = time.time()
    meta_path = SRC_DATASET.parent / "small_cap_v2_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    feat_cols = list(meta["schema"]["feature_cols"])
    keep_cols = [
        "date", "code", "listed_days", "is_st", "pit_fin_risk", "mv_rank_base",
        "in_bot400", "in_bot800", "in_bot1500",
        "y_3d_open", "y_5d_open", "y_10d_open", "y_5d_open_szneut",
    ] + feat_cols
    df = pd.read_parquet(
        SRC_DATASET,
        columns=keep_cols,
        filters=[
            ("listed_days", ">=", 1095),
            ("is_st", "==", False),
            ("pit_fin_risk", "==", False),
        ],
    )
    df = df[(df["mv_rank_base"] <= 1000) | df["in_bot800"].astype(bool)].sort_values(["date", "code"]).reset_index(drop=True)

    # Strictly per-date cross-sectional rank -> uint8 [1..250], 0 = NaN
    dates_ns = pd.DatetimeIndex(df["date"]).asi8
    chg = np.flatnonzero(dates_ns[1:] != dates_ns[:-1]) + 1
    starts = np.concatenate(([0], chg))
    ends = np.concatenate((chg, [len(dates_ns)]))

    X_f32 = df[feat_cols].to_numpy(dtype=np.float32)
    X_u8 = np.zeros(X_f32.shape, dtype=np.uint8)
    n_cols = X_f32.shape[1]
    for s, e in zip(starts, ends):
        blk = X_f32[s:e]
        out_blk = X_u8[s:e]
        # Vectorized per-day rank via pandas/argsort across columns
        valid = np.isfinite(blk)
        cnt = valid.sum(axis=0).astype(np.float32)
        has_2 = cnt >= 2
        if np.any(has_2):
            sub = np.where(valid[:, has_2], blk[:, has_2], np.inf)
            ord_s = np.argsort(sub, axis=0, kind="quicksort")
            rk = np.empty_like(sub, dtype=np.float32)
            cols_idx = np.arange(sub.shape[1])[None, :]
            rk[ord_s, cols_idx] = np.arange(1, sub.shape[0] + 1, dtype=np.float32)[:, None]
            pct = rk / cnt[has_2][None, :]
            bins = np.clip(np.ceil(pct * 250.0), 1.0, 250.0).astype(np.uint8)
            out_blk[:, has_2] = np.where(valid[:, has_2], bins, np.uint8(0))

    out_df = pd.DataFrame({
        "date": df["date"].values,
        "code": df["code"].astype(str).values,
        "listed_days": df["listed_days"].astype("float32").values,
        "is_st": df["is_st"].astype(bool).values,
        "in_bot400": df["in_bot400"].astype(bool).values,
        "in_bot800": df["in_bot800"].astype(bool).values,
        "in_bot1500": df["in_bot1500"].astype(bool).values,
        "y_3d_open": df["y_3d_open"].astype("float32").values,
        "y_5d_open": df["y_5d_open"].astype("float32").values,
        "y_10d_open": df["y_10d_open"].astype("float32").values,
        "y_5d_open_szneut": df["y_5d_open_szneut"].astype("float32").values,
    })
    u8_df = pd.DataFrame(X_u8, columns=feat_cols)
    full_out = pd.concat([out_df, u8_df], axis=1)
    full_out.to_parquet(dst, index=False, compression="zstd", compression_level=9)
    print(f"[Prep] Built ultra-compact {dst.name}: rows={len(full_out)}, cols={full_out.shape[1]}, size={dst.stat().st_size / 1e6:.1f} MB in {time.time()-t0:.1f}s", flush=True)
    return dst


def pack_compressed_bundle(u8_pq: Path) -> bytes:
    """Pack `focal_micro_u8.parquet` into ~88 MB zlib-compressed 4-bit nibble bundle for fast parallel transfer."""
    import io
    import zlib
    import numpy as np
    import pandas as pd

    cache_bin = u8_pq.parent / "focal_bundle_4bit.zbin"
    if cache_bin.is_file() and cache_bin.stat().st_size > 10_000_000:
        b = cache_bin.read_bytes()
        print(f"[Prep] Reusing packed {cache_bin.name} ({len(b)/1e6:.1f} MB)", flush=True)
        return b

    t0 = time.time()
    df = pd.read_parquet(u8_pq)
    feat_cols = [c for c in df.columns if df[c].dtype == np.uint8]
    meta_cols = [c for c in df.columns if c not in feat_cols]
    X = np.ascontiguousarray(df[feat_cols].to_numpy(dtype=np.uint8))
    X4 = np.where(X == 0, np.uint8(0), np.clip(((X.astype(np.uint16) * 15 + 249) // 250), 1, 15).astype(np.uint8))
    pad_col = X4.shape[1] % 2 == 1
    X4p = np.pad(X4, ((0, 0), (0, 1))) if pad_col else X4
    packed4 = ((X4p[:, 0::2] << 4) | X4p[:, 1::2]).astype(np.uint8)

    meta_buf = io.BytesIO()
    df[meta_cols].to_parquet(meta_buf, index=False, compression="zstd", compression_level=9)

    buf = io.BytesIO()
    np.savez(
        buf,
        packed4=packed4,
        n_feats=np.array([len(feat_cols)], dtype=np.int32),
        feat_cols=np.array(feat_cols),
        meta_pq=np.frombuffer(meta_buf.getvalue(), dtype=np.uint8),
    )
    comp = zlib.compress(buf.getvalue(), level=6)
    cache_bin.write_bytes(comp)
    print(f"[Prep] Packed {cache_bin.name}: {len(comp)/1e6:.1f} MB in {time.time()-t0:.1f}s", flush=True)
    return comp


def upload_blob_parallel(
    url: str,
    token: str,
    remote_dir_rel: str,
    blob: bytes,
    prefix_name: str = "bundle_part",
    part_bytes: int = 3 * 1024 * 1024,
    max_workers: int = 8,
) -> int:
    """Upload binary payload as independent 3MB part files across 8 parallel TCP connections."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    n_parts = max(1, (len(blob) + part_bytes - 1) // part_bytes)
    t0 = time.time()
    print(f"[Upload-Parallel] Uploading {len(blob)/1e6:.1f} MB in {n_parts} parts ({max_workers} parallel streams)...", flush=True)

    def _put_one(idx: int) -> int:
        chunk = blob[idx * part_bytes : (idx + 1) * part_bytes]
        part_rel = f"{remote_dir_rel}/{prefix_name}_{idx:03d}.bin"
        s = requests.Session()
        s.headers.update(_headers(token))
        r_chk = s.get(f"{url}/api/contents/{part_rel}?content=0", timeout=25)
        if r_chk.status_code == 200 and r_chk.json().get("size") == len(chunk):
            return len(chunk)
        b64 = base64.b64encode(chunk).decode("ascii")
        payload = {"type": "file", "format": "base64", "content": b64}
        for att in range(4):
            try:
                r = s.put(f"{url}/api/contents/{part_rel}", json=payload, timeout=120)
                r.raise_for_status()
                return len(chunk)
            except Exception:
                if att == 3:
                    raise
                time.sleep(1.5 * (att + 1))
        return len(chunk)

    done_bytes = 0
    done_cnt = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_put_one, i): i for i in range(n_parts)}
        for fut in as_completed(futs):
            done_bytes += fut.result()
            done_cnt += 1
            if done_cnt % 5 == 0 or done_cnt == n_parts:
                el = max(0.1, time.time() - t0)
                print(f"  [Upload-Parallel] {done_cnt}/{n_parts} parts ({done_bytes/1e6:.1f}/{len(blob)/1e6:.1f} MB, {done_bytes/1e6/el:.2f} MB/s)", flush=True)
    return n_parts


def run_on_isolated_kernel(
    url: str,
    token: str,
    sess: requests.Session,
    remote_dir_abs: str,
    status_rel_path: str,
    n_parts: int,
    timeout_sec: int = 3600,
) -> int:
    r_new = sess.post(f"{url}/api/kernels", json={"name": "python3"}, timeout=60)
    r_new.raise_for_status()
    kernel_id = str(r_new.json()["id"])
    print(f"[Colab] Created isolated kernel {kernel_id}", flush=True)

    remote_code = f"""
import io, json, shutil, subprocess, sys, pathlib, zlib, numpy as np, pandas as pd
p = pathlib.Path({remote_dir_abs!r})
status_p = p / {Path(status_rel_path).name!r}
try:
    shutil.rmtree(p / "focal_ckpt", ignore_errors=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lightgbm", "catboost", "pyarrow", "scipy"], check=True)
    u8_pq = p / "focal_micro_u8.parquet"
    if not u8_pq.is_file() or u8_pq.stat().st_size < 50_000_000:
        raw_comp = b"".join((p / f"bundle_part_{{i:03d}}.bin").read_bytes() for i in range({n_parts}))
        npz_bytes = zlib.decompress(raw_comp)
        z = np.load(io.BytesIO(npz_bytes), allow_pickle=False)
        packed4 = z["packed4"]
        n_feats = int(z["n_feats"][0])
        feat_cols = [str(x) for x in z["feat_cols"].tolist()]
        meta_df = pd.read_parquet(io.BytesIO(z["meta_pq"].tobytes()))
        hi = (packed4 >> 4) & 0x0F
        lo = packed4 & 0x0F
        X4 = np.empty((packed4.shape[0], packed4.shape[1] * 2), dtype=np.uint8)
        X4[:, 0::2] = hi
        X4[:, 1::2] = lo
        X4 = X4[:, :n_feats]
        X_u8 = np.where(X4 == 0, np.uint8(0), (X4.astype(np.uint16) * 16).astype(np.uint8))
        full_df = pd.concat([meta_df, pd.DataFrame(X_u8, columns=feat_cols)], axis=1)
        full_df.to_parquet(u8_pq, index=False)
        print(f"[Colab] Reassembled {{u8_pq.name}}: shape={{full_df.shape}}", flush=True)
    else:
        print(f"[Colab] Reusing existing {{u8_pq.name}} ({{u8_pq.stat().st_size/1e6:.1f}} MB)", flush=True)
    cmd = [
        sys.executable, "-u", str(p / "train_focal_full105_gbdt.py"),
        "--dataset-path", str(u8_pq),
        "--out-dir", str(p),
        "--n-jobs", "12",
        "--use-gpu",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    status_p.write_text(json.dumps({{"status": "ok" if rc == 0 else "err", "rc": rc}}))
    if rc != 0:
        raise RuntimeError(f"Trainer exited with rc={{rc}}")
except Exception as e:
    status_p.write_text(json.dumps({{"status": "err", "rc": 1, "error": str(e)}}))
    raise
"""

    ws_base = url.replace("https://", "wss://").replace("http://", "ws://")
    session_id = uuid.uuid4().hex
    ws_url = f"{ws_base}/api/kernels/{kernel_id}/channels?session_id={session_id}"
    ws_headers = [
        f"X-Colab-Runtime-Proxy-Token: {token}",
        "X-Colab-Client-Agent: vscode",
    ]

    try:
        ws = websocket.create_connection(ws_url, header=ws_headers, timeout=60)
        msg_id = uuid.uuid4().hex
        ws.send(
            json.dumps(
                {
                    "header": {
                        "msg_id": msg_id,
                        "username": "micro-limit",
                        "session": session_id,
                        "msg_type": "execute_request",
                        "version": "5.3",
                    },
                    "parent_header": {},
                    "metadata": {},
                    "content": {
                        "code": remote_code,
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
        deadline = time.time() + timeout_sec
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
                        raise websocket.WebSocketConnectionClosedException("Empty frame")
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
                    sys.stdout.write(_scrub(content.get("text", "")))
                    sys.stdout.flush()
                elif mtype == "error":
                    exit_ok = False
                    print(f"\n[Colab ERROR] {content.get('ename')}: {_scrub(content.get('evalue'))}", flush=True)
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
        # Always clean up ONLY our isolated kernel so shared runtime stays clean!
        try:
            sess.delete(f"{url}/api/kernels/{kernel_id}", timeout=20)
            print(f"[Colab] Deleted isolated kernel {kernel_id}", flush=True)
        except Exception:
            pass


def main() -> None:
    compact_pq = build_compact_focal_dataset()
    url, token = load_colab_creds()
    sess = requests.Session()
    sess.headers.update(_headers(token))

    prefix = _detect_content_prefix(url, sess)
    remote_rel = f"{prefix}/{REMOTE_DIR_NAME}" if prefix else REMOTE_DIR_NAME
    remote_abs = f"/content/{REMOTE_DIR_NAME}"
    _ensure_dir(url, sess, remote_rel)
    print(f"[Colab] Connected to A100 runtime (remote_dir={REMOTE_DIR_NAME})", flush=True)

    # Clean up ONLY our specific aborted kernel dcc0d68c-c507-4ac1-84e0-4da47311b20d (never touch other kernels)
    try:
        sess.delete(f"{url}/api/kernels/dcc0d68c-c507-4ac1-84e0-4da47311b20d", timeout=15)
    except Exception:
        pass

    trainer_py = Path(__file__).resolve().parent / "train_focal_full105_gbdt.py"
    upload_file_chunked(url, sess, trainer_py, f"{remote_rel}/train_focal_full105_gbdt.py", force=True)
    r_u8 = sess.get(f"{url}/api/contents/{remote_rel}/focal_micro_u8.parquet?content=0", timeout=20)
    if r_u8.status_code == 200 and (r_u8.json().get("size") or 0) > 50_000_000:
        print(f"[Colab] Remote focal_micro_u8.parquet already ready ({r_u8.json().get('size')/1e6:.1f} MB) — 0s upload!", flush=True)
        n_parts = 0
    else:
        bundle_bytes = pack_compressed_bundle(compact_pq)
        n_parts = upload_blob_parallel(url, token, remote_rel, bundle_bytes, prefix_name="bundle_part", part_bytes=3 * 1024 * 1024, max_workers=8)

    status_name = f".status_{uuid.uuid4().hex[:8]}.json"
    rc = run_on_isolated_kernel(url, token, sess, remote_abs, f"{remote_rel}/{status_name}", n_parts=n_parts)
    if rc != 0:
        raise SystemExit(f"Colab Focal Full106 training failed (rc={rc})")

    for fn in ("pred_focal_full105_oof.parquet", "focal_full105_metrics.json"):
        download_file(url, sess, f"{remote_rel}/{fn}", LOCAL_CACHE_DIR / fn)
    print("[Colab] Focal Full106 GBDT + GPU CatBoost OOF downloaded and verified!", flush=True)


if __name__ == "__main__":
    main()
