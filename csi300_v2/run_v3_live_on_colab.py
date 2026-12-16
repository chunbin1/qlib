"""Unattended Colab GPU runner for CSI 300 V3 Live Fold (`export_v3_live.py --train-live-fold`).

Packages the 5 `csi300_v2_cache` files + `csi300_v2/*.py` source modules into a single
compressed tarball, provisions a Colab GPU (`L4 -> T4 -> A100`) via `ColabAutoRuntime`,
runs `export_v3_live.py --train-live-fold` on Colab CUDA, verifies & downloads
`v3_live_meta.json` + all model weights into `$MODELS_DIR`, and guarantees Colab runtime
deletion in `finally:` (0 leaked CU).
"""
from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
import uuid
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cn_data_hub.v2.colab_auto_runtime import (
    ColabAutoRuntime,
    DEFAULT_GPU_FALLBACK_ORDER,
    colab_detect_prefix,
    colab_download_file,
    colab_ensure_dir,
    colab_run_kernel_code,
    colab_upload_bytes_parallel,
)

REQUIRED_CACHE_FILES: tuple[str, ...] = (
    "csi300_v2_dataset.parquet",
    "csi300_v2_meta.json",
    "csi300_v3_extra_features.parquet",
    "csi300_v3_meta.json",
    "benchmark_regime.parquet",
)

_COLAB_V3_RUNNER_CODE = r'''
import json, pathlib, subprocess, sys, tarfile, time

p = pathlib.Path(__REMOTE_DIR_ABS__)
status_p = p / __STATUS_NAME__
try:
    t0 = time.time()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyarrow", "scipy"], check=True)
    raw = b"".join((p / f"v3_bundle_part_{i:03d}.bin").read_bytes() for i in range(__N_PARTS__))
    bundle_tar = p / "v3_bundle.tar.gz"
    bundle_tar.write_bytes(raw)
    work_dir = p / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(bundle_tar, "r:gz") as tf:
        tf.extractall(work_dir)
    out_dir = p / "out_models"
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        "-u",
        str(work_dir / "code" / "csi300_v2" / "export_v3_live.py"),
        "--train-live-fold",
        "--cache-dir",
        str(work_dir / "data"),
        "--models-dir",
        str(out_dir),
        *__EXTRA_ARGS__,
    ]
    print("[Colab-V3] Running:", " ".join(cmd), flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=str(work_dir / "code"),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"export_v3_live.py exited with code {rc}")
    meta_p = out_dir / "v3_live_meta.json"
    if not meta_p.is_file():
        raise FileNotFoundError("Missing v3_live_meta.json after Colab training")

    out_tar = p / "v3_live_models.tar.gz"
    with tarfile.open(out_tar, "w:gz") as tf:
        for item in sorted(out_dir.iterdir()):
            tf.add(item, arcname=item.name)
    status_p.write_text(json.dumps({"status": "ok", "rc": 0, "elapsed_sec": round(time.time() - t0, 2)}))
    print(f"[Colab-V3] Packed models in {time.time()-t0:.1f}s", flush=True)
except Exception as e:
    status_p.write_text(json.dumps({"status": "err", "rc": 1, "error": str(e)}))
    raise
'''


def build_v3_colab_tarball(data_dir: Path, code_dir: Path) -> bytes:
    """Pack the 5 required `csi300_v2_cache` files and `csi300_v2/*.py` modules into a `.tar.gz`."""
    for fn in REQUIRED_CACHE_FILES:
        fp = data_dir / fn
        if not fp.is_file():
            raise FileNotFoundError(f"Missing required CSI300 V3 cache file: {fp}")

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=5) as tf:
        for fn in REQUIRED_CACHE_FILES:
            tf.add(data_dir / fn, arcname=f"data/{fn}")
        for py_file in sorted(code_dir.glob("*.py")):
            tf.add(py_file, arcname=f"code/csi300_v2/{py_file.name}")
    return buf.getvalue()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run CSI 300 V3 live-fold training on auto-provisioned Colab GPU")
    ap.add_argument("--cache-dir", default=str(Path.home() / ".qlib" / "csi300_v2_cache"))
    ap.add_argument("--models-dir", default=str(Path.home() / ".qlib" / "csi300_v2_models"))
    ap.add_argument("--gpu-order", default=",".join(DEFAULT_GPU_FALLBACK_ORDER))
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_known_args(list(argv) if argv is not None else None)[0]


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run CSI 300 V3 live-fold training on auto-provisioned Colab GPU")
    ap.add_argument("--cache-dir", default=str(Path.home() / ".qlib" / "csi300_v2_cache"))
    ap.add_argument("--models-dir", default=str(Path.home() / ".qlib" / "csi300_v2_models"))
    ap.add_argument("--gpu-order", default=",".join(DEFAULT_GPU_FALLBACK_ORDER))
    ap.add_argument("--dry-run", action="store_true")
    args, extra_args = ap.parse_known_args(list(argv) if argv is not None else None)

    data_dir = Path(args.cache_dir).expanduser()
    models_dir = Path(args.models_dir).expanduser()
    code_dir = Path(__file__).resolve().parent

    if args.dry_run:
        present = {fn: (data_dir / fn).is_file() for fn in REQUIRED_CACHE_FILES}
        print(
            json.dumps(
                {
                    "ok": all(present.values()),
                    "dry_run": True,
                    "cache_dir": str(data_dir),
                    "models_dir": str(models_dir),
                    "gpu_order": [g.strip() for g in args.gpu_order.split(",") if g.strip()],
                    "required_files": present,
                },
                indent=2,
            ),
            flush=True,
        )
        return 0

    blob = build_v3_colab_tarball(data_dir, code_dir)
    print(f"[V3-Colab] Packed V3 cache + code tarball ({len(blob)/1e6:.2f} MB)", flush=True)
    gpu_order = [g.strip() for g in args.gpu_order.split(",") if g.strip()]
    remote_dir_name = "csi300_v3_live_colab"

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        out_tar_local = td_path / "v3_live_models.tar.gz"
        with ColabAutoRuntime(gpu_order=gpu_order) as rt:
            sess = rt.session()
            prefix = colab_detect_prefix(rt, sess)
            remote_rel = f"{prefix}/{remote_dir_name}" if prefix else remote_dir_name
            remote_abs = f"/content/{remote_dir_name}"
            colab_ensure_dir(rt, sess, remote_rel)

            n_parts = colab_upload_bytes_parallel(
                rt,
                remote_rel,
                blob,
                prefix_name="v3_bundle_part",
                part_bytes=3 * 1024 * 1024,
                max_workers=6,
            )
            status_name = f".status_v3_{uuid.uuid4().hex[:8]}.json"
            code = (
                _COLAB_V3_RUNNER_CODE
                .replace("__REMOTE_DIR_ABS__", repr(remote_abs))
                .replace("__STATUS_NAME__", repr(status_name))
                .replace("__N_PARTS__", str(n_parts))
                .replace("__EXTRA_ARGS__", repr(list(extra_args)))
            )
            rc = colab_run_kernel_code(
                rt,
                sess,
                code,
                status_rel_path=f"{remote_rel}/{status_name}",
                timeout_sec=3600,
            )
            if rc != 0:
                raise SystemExit(f"Colab V3 live fold training failed (rc={rc})")

            colab_download_file(rt, sess, f"{remote_rel}/v3_live_models.tar.gz", out_tar_local)

        extracted = td_path / "extracted"
        extracted.mkdir(parents=True, exist_ok=True)
        with tarfile.open(out_tar_local, "r:gz") as tf:
            tf.extractall(extracted)
        meta_path = extracted / "v3_live_meta.json"
        if not meta_path.is_file():
            raise SystemExit("ERROR: Missing v3_live_meta.json in Colab output tarball")

        # Stamp backend='colab-gpu' into v3_live_meta.json
        meta_obj = json.loads(meta_path.read_text(encoding="utf-8"))
        if isinstance(meta_obj, dict):
            meta_obj["backend"] = "colab-gpu"
            meta_path.write_text(json.dumps(meta_obj, ensure_ascii=False, indent=2), encoding="utf-8")

        models_dir.mkdir(parents=True, exist_ok=True)
        for item in extracted.iterdir():
            dst = models_dir / item.name
            if item.is_dir():
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.copytree(item, dst)
            else:
                shutil.copy2(item, dst)

    print(f"[V3-Colab] Verified & installed new V3 weights into {models_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
