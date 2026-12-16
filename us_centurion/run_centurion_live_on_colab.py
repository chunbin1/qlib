"""Unattended Colab GPU runner for US Centurion live fold (`02_train_centurion_colab.py --only-live-fold`).

Packages `intraday_event_panel.parquet`, `daily_short_horizon_panel.parquet`, and
`02_train_centurion_colab.py`, provisions a Colab GPU (`L4 -> T4 -> A100`) via
`ColabAutoRuntime`, runs `--only-live-fold --dynamic-live-cutoff --backend-label colab-gpu`,
stages & verifies all 5 weights + `centurion_live_meta.json` into a temporary directory before
atomic installation into `$MODELS_DIR`, and guarantees Colab runtime deletion in `finally:`.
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
from typing import Sequence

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

REQUIRED_DATA_FILES: tuple[str, ...] = (
    "intraday_event_panel.parquet",
    "daily_short_horizon_panel.parquet",
)
EXPECTED_ARTIFACTS: tuple[str, ...] = (
    "cat_0940.cbm",
    "lgb_0940.txt",
    "gate_0940_5s.pt",
    "cat_h5.cbm",
    "lgb_h5.txt",
    "centurion_live_meta.json",
)

_COLAB_CENTURION_CODE = r'''
import json, pathlib, subprocess, sys, tarfile, time

p = pathlib.Path(__REMOTE_DIR_ABS__)
status_p = p / __STATUS_NAME__
try:
    t0 = time.time()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lightgbm", "catboost", "pyarrow"], check=True)
    raw = b"".join((p / f"cent_bundle_part_{i:03d}.bin").read_bytes() for i in range(__N_PARTS__))
    bundle_tar = p / "cent_bundle.tar.gz"
    bundle_tar.write_bytes(raw)
    work = p / "work"
    work.mkdir(parents=True, exist_ok=True)
    with tarfile.open(bundle_tar, "r:gz") as tf:
        tf.extractall(work)
    out_dir = p / "out_models"
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable, "-u", str(work / "02_train_centurion_colab.py"),
        "--data-dir", str(work / "data"),
        "--out-dir", str(work / "data"),
        "--models-dir", str(out_dir),
        "--only-live-fold",
        "--dynamic-live-cutoff",
        "--backend-label", "colab-gpu",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"02_train_centurion_colab.py exited {rc}")

    out_tar = p / "centurion_models.tar.gz"
    with tarfile.open(out_tar, "w:gz") as tf:
        for item in sorted(out_dir.iterdir()):
            tf.add(item, arcname=item.name)
    status_p.write_text(json.dumps({"status": "ok", "rc": 0, "elapsed_sec": round(time.time() - t0, 2)}))
except Exception as e:
    status_p.write_text(json.dumps({"status": "err", "rc": 1, "error": str(e)}))
    raise
'''


def resolve_centurion_data_dir(cache_dir: Path, hub_root: Path) -> Path:
    """Pick fresher of `us_hub_v1/gold/us_centurion` vs `cache_dir` (tie -> `us_hub_v1`)."""
    hub_dir = hub_root / "gold" / "us_centurion"
    hub_ok = all((hub_dir / fn).is_file() for fn in REQUIRED_DATA_FILES)
    cache_ok = all((cache_dir / fn).is_file() for fn in REQUIRED_DATA_FILES)
    if hub_ok and cache_ok:
        if any((cache_dir / fn).stat().st_mtime > (hub_dir / fn).stat().st_mtime for fn in REQUIRED_DATA_FILES):
            return cache_dir
        return hub_dir
    if hub_ok:
        return hub_dir
    return cache_dir


def build_centurion_tarball(data_dir: Path, trainer_script: Path) -> bytes:
    for fn in REQUIRED_DATA_FILES:
        if not (data_dir / fn).is_file():
            raise FileNotFoundError(f"Missing required US Centurion panel: {data_dir / fn}")
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=5) as tf:
        for fn in REQUIRED_DATA_FILES:
            tf.add(data_dir / fn, arcname=f"data/{fn}")
        tf.add(trainer_script, arcname="02_train_centurion_colab.py")
    return buf.getvalue()


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run US Centurion live-fold training on auto-provisioned Colab GPU")
    ap.add_argument("--cache-dir", default=str(Path.home() / ".qlib" / "us_centurion_cache"))
    ap.add_argument("--hub-root", default=str(Path.home() / ".qlib" / "us_hub_v1"))
    ap.add_argument("--models-dir", default=str(Path.home() / ".qlib" / "us_centurion_models"))
    ap.add_argument("--gpu-order", default=",".join(DEFAULT_GPU_FALLBACK_ORDER))
    ap.add_argument("--build-bundle-only", default="")
    args = ap.parse_args(list(argv) if argv is not None else None)

    data_dir = resolve_centurion_data_dir(
        Path(args.cache_dir).expanduser(),
        Path(args.hub_root).expanduser(),
    )
    models_dir = Path(args.models_dir).expanduser()
    trainer_script = Path(__file__).resolve().parent / "02_train_centurion_colab.py"

    blob = build_centurion_tarball(data_dir, trainer_script)
    if args.build_bundle_only:
        dst = Path(args.build_bundle_only).expanduser()
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(blob)
        return 0

    print(f"[US-Centurion-Colab] Packed compact bundle ({len(blob)/1e6:.2f} MB) from {data_dir}", flush=True)
    gpu_order = [g.strip() for g in args.gpu_order.split(",") if g.strip()]
    remote_dir_name = "us_centurion_live_colab"

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        out_tar = td_path / "centurion_models.tar.gz"
        with ColabAutoRuntime(gpu_order=gpu_order) as rt:
            sess = rt.session()
            prefix = colab_detect_prefix(rt, sess)
            remote_rel = f"{prefix}/{remote_dir_name}" if prefix else remote_dir_name
            remote_abs = f"/content/{remote_dir_name}"
            colab_ensure_dir(rt, sess, remote_rel)

            n_parts = colab_upload_bytes_parallel(
                rt, remote_rel, blob, prefix_name="cent_bundle_part", part_bytes=3 * 1024 * 1024, max_workers=6,
            )
            status_name = f".status_cent_{uuid.uuid4().hex[:8]}.json"
            code = (
                _COLAB_CENTURION_CODE
                .replace("__REMOTE_DIR_ABS__", repr(remote_abs))
                .replace("__STATUS_NAME__", repr(status_name))
                .replace("__N_PARTS__", str(n_parts))
            )
            rc = colab_run_kernel_code(rt, sess, code, status_rel_path=f"{remote_rel}/{status_name}", timeout_sec=1800)
            if rc != 0:
                raise SystemExit(f"Colab US Centurion training failed (rc={rc})")
            colab_download_file(rt, sess, f"{remote_rel}/centurion_models.tar.gz", out_tar)

        extracted = td_path / "extracted"
        extracted.mkdir(parents=True, exist_ok=True)
        with tarfile.open(out_tar, "r:gz") as tf:
            tf.extractall(extracted)

        for req in EXPECTED_ARTIFACTS:
            fp = extracted / req
            if not fp.is_file() or fp.stat().st_size == 0:
                raise RuntimeError(f"Missing or empty US Centurion artifact from Colab: {req}")

        models_dir.mkdir(parents=True, exist_ok=True)
        weight_files = [fn for fn in EXPECTED_ARTIFACTS if fn != "centurion_live_meta.json"]
        install_order = [
            *(extracted / fn for fn in weight_files),
            *(item for item in sorted(extracted.iterdir()) if item.is_file() and item.name not in EXPECTED_ARTIFACTS),
            extracted / "centurion_live_meta.json",
        ]
        for item in install_order:
            tmp_dst = models_dir / f".{item.name}.tmp.{os.getpid()}"
            shutil.copy2(item, tmp_dst)
            os.replace(tmp_dst, models_dir / item.name)

    print(f"[US-Centurion-Colab] Verified & installed live weights into {models_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
