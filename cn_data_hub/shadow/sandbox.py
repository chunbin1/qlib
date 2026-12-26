"""Read-only copy & rewind utilities for isolated cn_data_hub shadow sandboxes.

Strictly prevents any write into live production directories. All shadow artefacts
live inside `~/.qlib/cn_data_hub_shadow/<run_id>/` or a pytest `tmp_path`.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from cn_data_hub import codes as hub_codes
from cn_data_hub import io as hub_io
from cn_data_hub.pipelines.star_full import (
    ALL_INSTRUMENTS_REL,
    CALENDAR_REL,
    META_FILENAME,
    NAMES_FILENAME,
    STAR_INSTRUMENTS_REL,
)

DEFAULT_SHADOW_ROOT = Path("~/.qlib/cn_data_hub_shadow").expanduser()
DEFAULT_PROD_FULL_DIR = Path("~/.qlib/qlib_data/cn_data_full").expanduser()
DEFAULT_PROD_CSI300_CSV_DIR = Path("~/.qlib/stock_data/baostock_csi300").expanduser()
DEFAULT_PROD_CSI300_QLIB_DIR = Path("~/.qlib/qlib_data/cn_data_csi300").expanduser()

_PROTECTED_PROD_DIRS: tuple[Path, ...] = (
    DEFAULT_PROD_FULL_DIR.resolve(),
    DEFAULT_PROD_CSI300_QLIB_DIR.resolve(),
    DEFAULT_PROD_CSI300_CSV_DIR.resolve(),
    (DEFAULT_PROD_FULL_DIR / "small_cap_cache").resolve(),
    (Path(os.environ.get("CBQ_ROOT", str(Path.home() / "code" / "cb-quant"))).expanduser() / "data").resolve(),
)


def _assert_safe_target(path: Path) -> None:
    resolved = path.expanduser().resolve()
    for protected in _PROTECTED_PROD_DIRS:
        if resolved == protected or protected in resolved.parents:
            raise ValueError(f"Refusing to write inside protected production directory: {resolved}")


def _copy_file_if_exists(src: Path, dst: Path) -> bool:
    if not src.is_file():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def build_sandbox(
    shadow_dir: Path,
    *,
    stores: Sequence[str] = ("star", "csi300"),
    prod_full_dir: Path = DEFAULT_PROD_FULL_DIR,
    prod_csi300_csv_dir: Path = DEFAULT_PROD_CSI300_CSV_DIR,
    prod_csi300_qlib_dir: Path = DEFAULT_PROD_CSI300_QLIB_DIR,
    star_codes: Sequence[str] | None = None,
    csi300_codes: Sequence[str] | None = None,
) -> dict[str, Path]:
    """Copy production stores read-only into an isolated `shadow_dir` using `shutil.copy2`."""
    shadow_dir = Path(shadow_dir).expanduser()
    _assert_safe_target(shadow_dir)
    shadow_dir.mkdir(parents=True, exist_ok=True)

    result: dict[str, Path] = {"shadow_dir": shadow_dir}
    stores_norm = {s.strip().lower() for s in stores}

    if "star" in stores_norm:
        prod_full = Path(prod_full_dir).expanduser()
        sb_full = shadow_dir / "cn_data_full"
        _assert_safe_target(sb_full)
        (sb_full / "calendars").mkdir(parents=True, exist_ok=True)
        (sb_full / "instruments").mkdir(parents=True, exist_ok=True)
        (sb_full / "features").mkdir(parents=True, exist_ok=True)

        _copy_file_if_exists(prod_full / CALENDAR_REL, sb_full / CALENDAR_REL)
        _copy_file_if_exists(prod_full / STAR_INSTRUMENTS_REL, sb_full / STAR_INSTRUMENTS_REL)
        _copy_file_if_exists(prod_full / ALL_INSTRUMENTS_REL, sb_full / ALL_INSTRUMENTS_REL)
        _copy_file_if_exists(prod_full / NAMES_FILENAME, sb_full / NAMES_FILENAME)
        _copy_file_if_exists(prod_full / META_FILENAME, sb_full / META_FILENAME)

        wanted_star = {c.strip().upper() for c in star_codes} if star_codes is not None else None
        if wanted_star is not None:
            # Restrict star_market.txt and STAR rows in all.txt so mini sandboxes only replay requested codes
            star_rows = hub_io.read_instruments(sb_full / STAR_INSTRUMENTS_REL)
            hub_io.write_instruments(sb_full / STAR_INSTRUMENTS_REL, [r for r in star_rows if r[0] in wanted_star])
            all_path = sb_full / ALL_INSTRUMENTS_REL
            if all_path.is_file():
                all_rows = hub_io.read_instruments(all_path)
                hub_io.write_instruments(
                    all_path,
                    [r for r in all_rows if (not hub_codes.is_star(r[0])) or r[0] in wanted_star],
                )

        prod_feat = prod_full / "features"
        if prod_feat.is_dir():
            for child in sorted(prod_feat.iterdir()):
                if not child.is_dir():
                    continue
                qcode = child.name.upper()
                if not hub_codes.is_star(qcode):
                    continue
                if wanted_star is not None and qcode not in wanted_star:
                    continue
                dst_feat = sb_full / "features" / child.name
                dst_feat.mkdir(parents=True, exist_ok=True)
                for bin_file in sorted(child.glob("*.day.bin")):
                    shutil.copy2(bin_file, dst_feat / bin_file.name)

        result["full_dir"] = sb_full

    if "csi300" in stores_norm:
        prod_csv = Path(prod_csi300_csv_dir).expanduser()
        prod_qlib = Path(prod_csi300_qlib_dir).expanduser()
        sb_csv = shadow_dir / "baostock_csi300"
        sb_qlib = shadow_dir / "cn_data_csi300"
        _assert_safe_target(sb_csv)
        _assert_safe_target(sb_qlib)
        sb_csv.mkdir(parents=True, exist_ok=True)
        (sb_qlib / "instruments").mkdir(parents=True, exist_ok=True)
        (sb_qlib / "calendars").mkdir(parents=True, exist_ok=True)

        wanted_csi = (
            ({"SH000300"} | {c.strip().upper() for c in csi300_codes})
            if csi300_codes is not None
            else None
        )
        if prod_csv.is_dir():
            for csv_file in sorted(prod_csv.glob("*.csv")):
                if wanted_csi is not None and csv_file.stem.upper() not in wanted_csi:
                    continue
                shutil.copy2(csv_file, sb_csv / csv_file.name)
            _copy_file_if_exists(prod_csv / ".tencent_patched.json", sb_csv / ".tencent_patched.json")

        if (prod_qlib / "instruments").is_dir():
            for inst_file in sorted((prod_qlib / "instruments").glob("*.txt")):
                shutil.copy2(inst_file, sb_qlib / "instruments" / inst_file.name)
        if wanted_csi is not None and (sb_qlib / "instruments" / "csi300.txt").is_file():
            rows = hub_io.read_instruments(sb_qlib / "instruments" / "csi300.txt")
            hub_io.write_instruments(
                sb_qlib / "instruments" / "csi300.txt",
                [r for r in rows if r[0] in wanted_csi],
            )
        _copy_file_if_exists(prod_qlib / CALENDAR_REL, sb_qlib / CALENDAR_REL)
        _copy_file_if_exists(prod_qlib / "stock_names.json", sb_qlib / "stock_names.json")

        result["csi300_csv_dir"] = sb_csv
        result["csi300_qlib_dir"] = sb_qlib

    return result


def rewind_full_store(sandbox_full_dir: Path, anchor_date: str) -> dict[str, Any]:
    """Rewind a sandbox `cn_data_full` store cleanly to `<= anchor_date`."""
    sb_dir = Path(sandbox_full_dir).expanduser()
    _assert_safe_target(sb_dir)

    cal = hub_io.read_calendar(sb_dir)
    rewound_cal = [d for d in cal if d <= anchor_date]
    if not rewound_cal:
        raise ValueError(f"No calendar dates <= {anchor_date} in {sb_dir}")
    actual_anchor = rewound_cal[-1]
    anchor_idx = len(rewound_cal) - 1
    hub_io.write_calendar(sb_dir, rewound_cal)

    rewound_stocks = 0
    feat_root = sb_dir / "features"
    if feat_root.is_dir():
        for child in sorted(feat_root.iterdir()):
            if not child.is_dir() or not hub_codes.is_star(child.name.upper()):
                continue
            kept_any = False
            for bin_file in sorted(child.glob("*.day.bin")):
                res = hub_io.read_bin(bin_file)
                if res is None:
                    continue
                s_idx, vals = res
                if s_idx > anchor_idx:
                    bin_file.unlink()
                    continue
                keep_len = min(len(vals), anchor_idx - s_idx + 1)
                hub_io.write_bin_atomic(bin_file, s_idx, vals[:keep_len])
                kept_any = True
            if kept_any:
                rewound_stocks += 1
            else:
                shutil.rmtree(child, ignore_errors=True)

    # Slice instruments/star_market.txt and detect pending IPOs (all_start <= anchor < star_start)
    star_path = sb_dir / STAR_INSTRUMENTS_REL
    star_rows = hub_io.read_instruments(star_path) if star_path.is_file() else []
    star_start_map = {code: s_dt for code, s_dt, _ in star_rows}
    if star_path.is_file():
        new_star = [
            (code, s_dt, min(e_dt, actual_anchor))
            for code, s_dt, e_dt in star_rows
            if s_dt <= actual_anchor
        ]
        hub_io.write_instruments(star_path, new_star)

    # Slice STAR rows in instruments/all.txt (keep non-STAR rows intact)
    all_path = sb_dir / ALL_INSTRUMENTS_REL
    pending_ipos: dict[str, str] = {}
    if all_path.is_file():
        all_rows = hub_io.read_instruments(all_path)
        new_all: list[tuple[str, str, str]] = []
        for code, s_dt, e_dt in all_rows:
            if hub_codes.is_star(code):
                if s_dt <= actual_anchor:
                    new_all.append((code, s_dt, min(e_dt, actual_anchor)))
                    # Register in pending_ipos if active at anchor but not yet in star_market.txt at anchor
                    if e_dt >= actual_anchor and (
                        code not in star_start_map or star_start_map[code] > actual_anchor
                    ):
                        pending_ipos[code] = s_dt
            else:
                new_all.append((code, s_dt, e_dt))
        hub_io.write_instruments(all_path, new_all)

    # Reset updater metadata to clean anchor (clamp last_discovery_date <= anchor, preserve pending_ipos)
    meta_path = sb_dir / META_FILENAME
    meta = hub_io.load_json(meta_path, default={})
    if not isinstance(meta, dict):
        meta = {}
    meta.pop("commit_in_progress", None)
    meta["official_end_date"] = actual_anchor
    meta["patched_dates"] = []
    meta["failed_codes"] = []
    meta["pending_ipos"] = dict(sorted(pending_ipos.items()))
    last_disc = meta.get("last_discovery_date")
    if last_disc and str(last_disc) > actual_anchor:
        meta["last_discovery_date"] = actual_anchor
    hub_io.save_json_atomic(meta_path, meta)

    return {
        "anchor_date": actual_anchor,
        "anchor_idx": anchor_idx,
        "rewound_stocks": rewound_stocks,
        "pending_ipos": pending_ipos,
    }


def rewind_csi300_store(
    sandbox_csv_dir: Path,
    sandbox_qlib_dir: Path,
    anchor_date: str,
) -> dict[str, Any]:
    """Rewind sandbox CSI300 CSV & Qlib metadata cleanly to `<= anchor_date`."""
    sb_csv = Path(sandbox_csv_dir).expanduser()
    sb_qlib = Path(sandbox_qlib_dir).expanduser()
    _assert_safe_target(sb_csv)
    _assert_safe_target(sb_qlib)

    rewound_csvs = 0
    actual_anchor = anchor_date
    for csv_file in sorted(sb_csv.glob("*.csv")):
        df = pd.read_csv(csv_file)
        if df.empty or "date" not in df.columns:
            csv_file.unlink()
            continue
        sliced = df[df["date"].astype(str) <= anchor_date].copy()
        if sliced.empty:
            csv_file.unlink()
            continue
        if csv_file.stem.upper() == "SH000300":
            actual_anchor = str(sliced["date"].iloc[-1])
        hub_io.write_csv_atomic(csv_file, sliced)
        rewound_csvs += 1

    hub_io.save_json_atomic(sb_csv / ".tencent_patched.json", {"dates": []})

    cal_path = sb_qlib / CALENDAR_REL
    if cal_path.is_file():
        cal = hub_io.read_calendar(sb_qlib)
        rewound_cal = [d for d in cal if d <= actual_anchor]
        if rewound_cal:
            actual_anchor = rewound_cal[-1]
            hub_io.write_calendar(sb_qlib, rewound_cal)

    inst_path = sb_qlib / "instruments" / "csi300.txt"
    if inst_path.is_file():
        rows = hub_io.read_instruments(inst_path)
        new_rows = [
            (code, s_dt, min(e_dt, actual_anchor))
            for code, s_dt, e_dt in rows
            if s_dt <= actual_anchor
        ]
        hub_io.write_instruments(inst_path, new_rows)

    return {
        "anchor_date": actual_anchor,
        "rewound_csvs": rewound_csvs,
    }
