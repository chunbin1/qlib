import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cn_data_hub import io as hio

REPO = Path(__file__).resolve().parents[2]


def test_bin_roundtrip_is_bit_identical(tmp_path):
    vals = np.array([1.0, 2.5, np.nan, 3.14159274, 1e-8, 123456.789], dtype=np.float32)
    p = tmp_path / "f" / "close.day.bin"
    hio.write_bin_atomic(p, 7, vals)
    start, back = hio.read_bin(p)
    assert start == 7
    assert back.dtype == np.float32
    assert back.tobytes() == vals.tobytes()
    raw = np.fromfile(p, dtype="<f")
    assert raw[0] == 7.0 and raw.size == vals.size + 1


def test_read_bin_missing_or_empty(tmp_path):
    assert hio.read_bin(tmp_path / "nope.bin") is None
    (tmp_path / "e.bin").write_bytes(b"\x00\x00")
    assert hio.read_bin(tmp_path / "e.bin") is None


def test_atomic_write_leaves_no_tmp_on_success(tmp_path):
    hio.write_text_atomic(tmp_path / "a" / "x.txt", "hello\n")
    hio.save_json_atomic(tmp_path / "m.json", {"a": 1, "中": "文"})
    hio.write_csv_atomic(tmp_path / "d.csv", pd.DataFrame({"a": [1, 2]}))
    hio.write_bin_atomic(tmp_path / "b.bin", 0, np.array([1.0], dtype=np.float32))
    assert (tmp_path / "a" / "x.txt").read_text() == "hello\n"
    assert json.loads((tmp_path / "m.json").read_text()) == {"a": 1, "中": "文"}
    assert (tmp_path / "d.csv").read_text().splitlines() == ["a", "1", "2"]
    leftovers = [p for p in tmp_path.rglob("*") if ".tmp." in p.name]
    assert leftovers == []


def test_atomic_write_exception_keeps_old_content_and_no_tmp(tmp_path):
    p = tmp_path / "x.csv"
    hio.write_text_atomic(p, "old")

    class Boom(pd.DataFrame):
        def to_csv(self, *a, **k):
            raise RuntimeError("disk full")

    with pytest.raises(RuntimeError):
        hio.write_csv_atomic(p, Boom({"a": [1]}))
    assert p.read_text() == "old"
    assert [q for q in tmp_path.iterdir() if ".tmp." in q.name] == []


def test_calendar_and_instruments_roundtrip(tmp_path):
    assert hio.read_calendar(tmp_path) == []
    hio.write_calendar(tmp_path, ["2026-12-10", "2026-12-11"])
    assert hio.read_calendar(tmp_path) == ["2026-12-10", "2026-12-11"]
    rows = [("SH688617", "2020-01-01", "2026-12-11"), ("SH688001", "2019-07-22", "2026-12-11")]
    hio.write_instruments(tmp_path / "instruments" / "star_market.txt", rows)
    assert hio.read_instruments(tmp_path / "instruments" / "star_market.txt") == rows
    assert hio.read_instruments(tmp_path / "missing.txt") == []


def test_load_json_default_on_corrupt(tmp_path):
    import json

    p = tmp_path / "m.json"
    assert hio.load_json(p) == {}
    assert hio.load_json(p, default={"x": 1}) == {"x": 1}
    p.write_text("{not json")
    with pytest.raises(json.JSONDecodeError):
        hio.load_json(p)
    with pytest.raises(json.JSONDecodeError):
        hio.load_json(p, default={"x": 1})


def test_cleanup_stale_tmp(tmp_path):
    old = tmp_path / "d" / ".close.day.bin.tmp.123"
    new = tmp_path / "d" / ".open.day.bin.tmp.124"
    keep = tmp_path / "d" / "close.day.bin"
    old.parent.mkdir()
    for p in (old, new, keep):
        p.write_bytes(b"x")
    past = time.time() - 7200
    os.utime(old, (past, past))
    removed = hio.cleanup_stale_tmp(tmp_path, max_age_sec=3600)
    assert removed == [old]
    assert not old.exists() and new.exists() and keep.exists()


def test_lock_basic_and_holder_info(tmp_path):
    with hio.StoreLock(tmp_path, timeout_sec=1) as lk:
        holder = json.loads((tmp_path / ".cn_data_hub.lock").read_text())
        assert holder["pid"] == os.getpid() and {"host", "argv0", "started_at"} <= set(holder)
        assert lk.path.name == ".cn_data_hub.lock"
    # released -> re-acquirable
    with hio.StoreLock(tmp_path, timeout_sec=1):
        pass


def test_lock_cleans_stale_tmp_on_acquire(tmp_path):
    stale = tmp_path / ".x.json.tmp.99"
    stale.write_text("x")
    past = time.time() - 7200
    os.utime(stale, (past, past))
    with hio.StoreLock(tmp_path, timeout_sec=1):
        assert not stale.exists()


def test_lock_contention_across_processes(tmp_path):
    code = (
        "import sys,time\n"
        "from pathlib import Path\n"
        "from cn_data_hub.io import StoreLock\n"
        f"lk=StoreLock(Path({str(tmp_path)!r}),timeout_sec=5).acquire()\n"
        "print('ready',flush=True)\n"
        "sys.stdin.readline()\n"
        "lk.release()\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", code],
        cwd=REPO,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env={**os.environ, "PYTHONPATH": str(REPO)},
    )
    try:
        assert proc.stdout.readline().strip() == "ready"
        t0 = time.monotonic()
        with pytest.raises(hio.StoreLockTimeout) as ei:
            with hio.StoreLock(tmp_path, timeout_sec=0.6, poll_sec=0.1):
                pass
        assert time.monotonic() - t0 >= 0.5
        assert ei.value.holder.get("pid") == proc.pid
        assert str(proc.pid) in str(ei.value)
        proc.stdin.write("\n")
        proc.stdin.flush()
        proc.wait(timeout=10)
        with hio.StoreLock(tmp_path, timeout_sec=2):  # released by the other process
            pass
    finally:
        if proc.poll() is None:
            proc.kill()
