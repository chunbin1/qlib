"""Atomic store I/O primitives, qlib bin helpers and the per-store ``StoreLock``.

Every write goes ``tmp (same dir) -> fsync -> os.replace`` so a crash never leaves a half-written file.
"""

from __future__ import annotations

import errno
import fcntl
import json
import os
import pickle
import socket
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

CALENDAR_REL = Path("calendars") / "day.txt"
TMP_MARK = ".tmp."


class StoreLockTimeout(RuntimeError):
    """Raised when the store lock cannot be acquired in time; ``holder`` carries the holder info (if any)."""

    def __init__(self, message: str, holder: dict[str, Any] | None = None):
        super().__init__(message)
        self.holder = holder or {}


# --------------------------------------------------------------------------------------
# atomic writers
# --------------------------------------------------------------------------------------
def _tmp_path(path: Path) -> Path:
    return path.with_name(f".{path.name}{TMP_MARK}{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}")


def _fsync_dir(dir_path: Path) -> None:
    try:
        fd = os.open(str(dir_path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _atomic_write(path: Path | str, writer: Callable[[Any], None], mode: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path(path)
    try:
        with open(tmp, mode) as fh:
            writer(fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass
        raise
    _fsync_dir(path.parent)


def write_bytes_atomic(path: Path | str, data: bytes) -> None:
    _atomic_write(path, lambda fh: fh.write(data), "wb")


def write_text_atomic(path: Path | str, text: str) -> None:
    _atomic_write(path, lambda fh: fh.write(text.encode("utf-8")), "wb")


def write_parquet_atomic(df_or_table: Any, path: Path | str, **kwargs: Any) -> None:
    """Atomically write a pandas DataFrame or pyarrow Table to Parquet (pid.tid.uuid tmp -> fsync -> os.replace)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path(p)
    try:
        if hasattr(df_or_table, "to_parquet"):
            df_or_table.to_parquet(tmp, **kwargs)
        else:
            import pyarrow.parquet as pq

            pq.write_table(df_or_table, tmp, **kwargs)
        fd = os.open(str(tmp), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp, p)
    except BaseException:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass
        raise
    _fsync_dir(p.parent)


def write_csv_atomic(path: Path | str, df: pd.DataFrame, **to_csv_kwargs: Any) -> None:
    to_csv_kwargs.setdefault("index", False)
    _atomic_write(path, lambda fh: df.to_csv(fh, **to_csv_kwargs), "w")


def save_json_atomic(path: Path | str, obj: Any, *, indent: int = 2) -> None:
    write_text_atomic(path, json.dumps(obj, ensure_ascii=False, indent=indent) + "\n")


def load_json(path: Path | str, default: Any = None) -> Any:
    """Load JSON; returns ``default`` (or ``{}``) ONLY when missing. Raises on corrupt JSON (Fail-Closed)."""
    p = Path(path)
    try:
        raw = p.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {} if default is None else default
    return json.loads(raw)


class NumpyCompatUnpickler(pickle.Unpickler):
    """Bidirectional pickle Unpickler bridging NumPy 2.x ``numpy._core.*`` and NumPy 1.x ``numpy.core.*``."""

    def find_class(self, module: str, name: str) -> Any:
        if module == "numpy._core" or module.startswith("numpy._core."):
            try:
                return super().find_class(module, name)
            except ModuleNotFoundError:
                mapped = "numpy.core" + module[len("numpy._core") :]
                return super().find_class(mapped, name)
        if module == "numpy.core" or module.startswith("numpy.core."):
            try:
                return super().find_class(module, name)
            except ModuleNotFoundError:
                mapped = "numpy._core" + module[len("numpy.core") :]
                return super().find_class(mapped, name)
        return super().find_class(module, name)


def read_pickle_compat(path: Path | str) -> Any:
    """Read a pandas/Python ``.pkl`` file transparently across NumPy 1.x and NumPy 2.x runtimes."""
    p = Path(path)
    try:
        return pd.read_pickle(p)
    except ModuleNotFoundError as exc:
        msg = str(exc)
        if "numpy._core" not in msg and "numpy.core" not in msg:
            raise
        with p.open("rb") as fh:
            return NumpyCompatUnpickler(fh).load()


# --------------------------------------------------------------------------------------
# qlib bin / calendar / instruments
# --------------------------------------------------------------------------------------
def read_bin(path: Path | str) -> tuple[int, np.ndarray] | None:
    """Read a qlib ``.day.bin``: returns ``(start_idx, float32 values)`` or None when absent/empty."""
    p = Path(path)
    if not p.is_file() or p.stat().st_size < 4:
        return None
    arr = np.fromfile(p, dtype="<f")
    if arr.size < 1 or not np.isfinite(arr[0]):
        return None
    return int(round(float(arr[0]))), arr[1:].astype(np.float32, copy=True)


def write_bin_atomic(path: Path | str, start_idx: int, values: np.ndarray) -> None:
    payload = np.empty(len(values) + 1, dtype="<f")
    payload[0] = np.float32(start_idx)
    payload[1:] = np.asarray(values, dtype="<f")
    _atomic_write(path, lambda fh: fh.write(payload.tobytes()), "wb")


def read_calendar(qlib_dir: Path | str) -> list[str]:
    p = Path(qlib_dir) / CALENDAR_REL
    if not p.is_file():
        return []
    return [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def write_calendar(qlib_dir: Path | str, cal: list[str]) -> None:
    write_text_atomic(Path(qlib_dir) / CALENDAR_REL, "\n".join(cal) + ("\n" if cal else ""))


def read_instruments(path: Path | str) -> list[tuple[str, str, str]]:
    p = Path(path)
    if not p.is_file():
        return []
    rows: list[tuple[str, str, str]] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split("\t")
        if len(parts) == 3:
            rows.append((parts[0].strip().upper(), parts[1].strip(), parts[2].strip()))
    return rows


def write_instruments(path: Path | str, rows: list[tuple[str, str, str]]) -> None:
    lines = [f"{code}\t{s_dt}\t{e_dt}" for code, s_dt, e_dt in rows]
    write_text_atomic(path, "\n".join(lines) + ("\n" if lines else ""))


# --------------------------------------------------------------------------------------
# stale tmp cleanup & lock
# --------------------------------------------------------------------------------------
def cleanup_stale_tmp(root: Path | str, max_age_sec: float = 3600.0) -> list[Path]:
    """Remove leftover ``.<name>.tmp.<pid>`` files older than ``max_age_sec`` below ``root``."""
    removed: list[Path] = []
    now = time.time()
    for dirpath, _dirs, files in os.walk(root):
        for fn in files:
            if not fn.startswith(".") or TMP_MARK not in fn:
                continue
            fp = Path(dirpath) / fn
            try:
                if now - fp.stat().st_mtime > max_age_sec:
                    fp.unlink()
                    removed.append(fp)
            except OSError:
                continue
    return removed


class StoreLock:
    """Exclusive advisory ``flock`` on ``root/name`` with holder JSON ``{pid, host, argv0, started_at}``."""

    def __init__(
        self,
        root: Path,
        *,
        name: str = ".cn_data_hub.lock",
        timeout_sec: float = 900,
        poll_sec: float = 1.0,
    ):
        self.root = Path(root)
        self.path = self.root / name
        self.timeout_sec = float(timeout_sec)
        self.poll_sec = float(poll_sec)
        self._fh: Any = None

    def _read_holder(self) -> dict[str, Any]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def acquire(self) -> "StoreLock":
        self.root.mkdir(parents=True, exist_ok=True)
        fh = open(self.path, "a+")
        deadline = time.monotonic() + self.timeout_sec
        while True:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as exc:
                if exc.errno not in (errno.EAGAIN, errno.EACCES, errno.EWOULDBLOCK):
                    fh.close()
                    raise
                if time.monotonic() >= deadline:
                    holder = self._read_holder()
                    fh.close()
                    raise StoreLockTimeout(
                        f"timeout after {self.timeout_sec:g}s waiting for {self.path}; holder={holder or 'unknown'}",
                        holder,
                    ) from None
                time.sleep(min(self.poll_sec, max(0.01, deadline - time.monotonic())))
        holder = {
            "pid": os.getpid(),
            "host": socket.gethostname(),
            "argv0": (sys.argv[0] if sys.argv else ""),
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        fh.seek(0)
        fh.truncate()
        fh.write(json.dumps(holder))
        fh.flush()
        self._fh = fh
        try:
            cleanup_stale_tmp(self.root)
        except OSError as exc:
            print(f"[cn_data_hub][WARN] cleanup_stale_tmp skipped for {self.root}: {exc}", file=sys.stderr)
        return self

    def release(self) -> None:
        fh, self._fh = self._fh, None
        if fh is None:
            return
        try:
            fh.seek(0)
            fh.truncate()
            fh.flush()
        except OSError:
            pass
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        finally:
            fh.close()

    def __enter__(self) -> "StoreLock":
        return self.acquire()

    def __exit__(self, *exc: Any) -> None:
        self.release()
