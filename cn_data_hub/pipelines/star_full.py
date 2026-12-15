"""Incremental daily STAR Market (`SH688*` / `SH689*`) pipeline for Qlib `cn_data_full`.

Maintains exact `cn_data_full` 10-field `.day.bin` conventions while preserving all
non-STAR stocks and historical bars `<= anchor_idx` bit-for-bit.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cn_data_hub import __version__ as HUB_VERSION
from cn_data_hub import adjust, codes, io as hub_io
from cn_data_hub.calendar import cn_now
from cn_data_hub.chain import ProviderChain
from cn_data_hub.schema import RAW_BAR_COLUMNS, Snapshot

QLIB_DATA_DIR = Path("~/.qlib/qlib_data/cn_data_full").expanduser()
BIN_FIELDS: tuple[str, ...] = (
    "open",
    "high",
    "low",
    "close",
    "vwap",
    "volume",
    "amount",
    "factor",
    "adjclose",
    "change",
)
META_FILENAME = ".star_updater_meta.json"
STAR_INSTRUMENTS_REL = Path("instruments") / "star_market.txt"
ALL_INSTRUMENTS_REL = Path("instruments") / "all.txt"
CALENDAR_REL = Path("calendars") / "day.txt"
NAMES_FILENAME = "star_stock_names.json"
IPO_SKIP_DAYS = 5
DISCOVERY_INTERVAL_DAYS = 7
MAX_META_WARNINGS = 50
ANCHOR_TOLERANCE = 0.002  # 0.2% per design §4.4 I6
CONTINUITY_TOLERANCE = 0.005  # 0.5% for provisional snapshot pre_close check


class CalendarGapError(RuntimeError):
    """Raised when a confirmed trading date would be inserted inside an existing calendar."""


def _validate_volume_post_condition(df: pd.DataFrame, *, code: str) -> tuple[bool, str]:
    """Verify §4.3 post-condition: low*0.99 <= amount/volume <= high*1.01 on every bar."""
    if df is None or df.empty:
        return True, ""
    for row in df.itertuples(index=False):
        vol = float(row.volume) if pd.notna(row.volume) else 0.0
        amt = float(row.amount) if pd.notna(row.amount) else 0.0
        low = float(row.low) if pd.notna(row.low) else 0.0
        high = float(row.high) if pd.notna(row.high) else 0.0
        if vol <= 0 or amt <= 0 or low <= 0 or high <= 0 or high < low:
            continue
        vwap = amt / vol
        if not (low * 0.99 <= vwap <= high * 1.01):
            return (
                False,
                f"{code}@{row.date} vwap={vwap:.4f} outside [0.99*low={low*0.99:.4f}, 1.01*high={high*1.01:.4f}]",
            )
    return True, ""


def read_stock_anchor(
    feat_dir: Path,
    cal: list[str],
    max_cal_idx: int,
) -> tuple[int, dict[str, Any]] | None:
    """Read existing stock's anchor `(anchor_cal_idx, anchor_dict)` at or before `max_cal_idx`."""
    close_bin = hub_io.read_bin(feat_dir / "close.day.bin")
    factor_bin = hub_io.read_bin(feat_dir / "factor.day.bin")
    if close_bin is None or factor_bin is None:
        return None
    c_start, c_vals = close_bin
    f_start, f_vals = factor_bin
    adj_bin = hub_io.read_bin(feat_dir / "adjclose.day.bin")

    last_possible_idx = min(max_cal_idx, c_start + len(c_vals) - 1, f_start + len(f_vals) - 1)
    for cal_idx in range(last_possible_idx, max(c_start, f_start) - 1, -1):
        c_v = float(c_vals[cal_idx - c_start])
        f_v = float(f_vals[cal_idx - f_start])
        if math.isfinite(c_v) and c_v > 0 and math.isfinite(f_v) and f_v > 0:
            raw_close = c_v / f_v
            if adj_bin is not None:
                a_start, a_vals = adj_bin
                a_pos = cal_idx - a_start
                if (
                    0 <= a_pos < len(a_vals)
                    and math.isfinite(float(a_vals[a_pos]))
                    and float(a_vals[a_pos]) > 0
                ):
                    adj_scale = float(a_vals[a_pos]) / c_v
                else:
                    adj_scale = raw_close / c_v
            else:
                adj_scale = raw_close / c_v
            return cal_idx, {
                "date": cal[cal_idx],
                "raw_close": raw_close,
                "factor": f_v,
                "adj_scale": adj_scale,
            }
    return None


_read_stock_anchor = read_stock_anchor


def merge_stock_bins(
    feat_dir: Path,
    date_to_idx: dict[str, int],
    norm_bars: dict[str, dict[str, float]],
    *,
    anchor_cal_idx: int | None,
    truncate_after_anchor: bool,
    pad_to_idx: int | None = None,
) -> tuple[int, int] | None:
    """Write normalized bars into calendar-aligned `.day.bin` files atomically.

    Preserves all historical values `<= anchor_cal_idx` bit-for-bit (float32), pads
    suspended trading days with `NaN`, and optionally clears previously patched slots
    `> anchor_cal_idx`. Returns `(start_idx, end_idx)` or `None` if nothing written.
    """
    valid_items = [(date_to_idx[d], vals) for d, vals in norm_bars.items() if d in date_to_idx]
    valid_items.sort(key=lambda x: x[0])

    existing_bins: dict[str, tuple[int, np.ndarray] | None] = {
        field: hub_io.read_bin(feat_dir / f"{field}.day.bin") for field in BIN_FIELDS
    }
    close_existing = existing_bins["close"]

    if not valid_items:
        if close_existing is None or pad_to_idx is None:
            return None
        start_idx = close_existing[0]
        old_end_idx = start_idx + len(close_existing[1]) - 1
        if truncate_after_anchor and anchor_cal_idx is not None:
            keep_end_idx = min(old_end_idx, anchor_cal_idx)
        else:
            keep_end_idx = old_end_idx
        new_end_idx = max(keep_end_idx, pad_to_idx)
        if not truncate_after_anchor and new_end_idx <= old_end_idx:
            return start_idx, old_end_idx
        new_len = new_end_idx - start_idx + 1
    elif close_existing is not None:
        max_new_idx = valid_items[-1][0]
        start_idx = close_existing[0]
        old_end_idx = start_idx + len(close_existing[1]) - 1
        if truncate_after_anchor and anchor_cal_idx is not None:
            keep_end_idx = min(old_end_idx, anchor_cal_idx)
        else:
            keep_end_idx = old_end_idx
        target_end = max(max_new_idx, pad_to_idx) if pad_to_idx is not None else max_new_idx
        new_end_idx = max(keep_end_idx, target_end)
        new_len = new_end_idx - start_idx + 1
    else:
        min_new_idx = valid_items[0][0]
        max_new_idx = valid_items[-1][0]
        start_idx = min_new_idx
        new_end_idx = max(max_new_idx, pad_to_idx) if pad_to_idx is not None else max_new_idx
        new_len = new_end_idx - start_idx + 1
        keep_end_idx = start_idx - 1

    feat_dir.mkdir(parents=True, exist_ok=True)
    for field in BIN_FIELDS:
        buf = np.full(new_len, np.nan, dtype=np.float32)
        ex = existing_bins[field]
        if ex is not None and keep_end_idx >= start_idx:
            ex_start, ex_vals = ex
            ex_end = ex_start + len(ex_vals) - 1
            copy_s = max(start_idx, ex_start)
            copy_e = min(keep_end_idx, ex_end)
            if copy_e >= copy_s:
                buf[copy_s - start_idx : copy_e - start_idx + 1] = ex_vals[
                    copy_s - ex_start : copy_e - ex_start + 1
                ]
        for bar_idx, vals in valid_items:
            pos = bar_idx - start_idx
            if 0 <= pos < new_len:
                buf[pos] = np.float32(vals[field])
        hub_io.write_bin_atomic(feat_dir / f"{field}.day.bin", start_idx, buf)

    return start_idx, new_end_idx


def update_instruments(
    qlib_dir: Path,
    star_rows: list[tuple[str, str, str]],
    updated_star_end: dict[str, str],
    new_star_entries: dict[str, tuple[str, str]],
    new_all_entries: dict[str, tuple[str, str]],
) -> None:
    """Update `instruments/star_market.txt` and STAR rows in `instruments/all.txt` atomically."""
    seen_star: set[str] = set()
    next_star: list[tuple[str, str, str]] = []
    for code, s_dt, e_dt in star_rows:
        seen_star.add(code)
        new_e = updated_star_end.get(code, e_dt)
        next_star.append((code, s_dt, max(e_dt, new_e)))
    for code, (s_dt, e_dt) in sorted(new_star_entries.items()):
        if code not in seen_star:
            next_star.append((code, s_dt, e_dt))
    next_star.sort(key=lambda x: (x[0], x[1]))
    hub_io.write_instruments(qlib_dir / STAR_INSTRUMENTS_REL, next_star)

    all_path = qlib_dir / ALL_INSTRUMENTS_REL
    if all_path.is_file():
        all_rows = hub_io.read_instruments(all_path)
        seen_all: set[str] = set()
        next_all: list[tuple[str, str, str]] = []
        for code, s_dt, e_dt in all_rows:
            seen_all.add(code)
            if code in updated_star_end:
                next_all.append((code, s_dt, max(e_dt, updated_star_end[code])))
            elif code in new_all_entries:
                next_all.append((code, s_dt, max(e_dt, new_all_entries[code][1])))
            else:
                next_all.append((code, s_dt, e_dt))
        for code, (s_dt, e_dt) in sorted(new_all_entries.items()):
            if code not in seen_all:
                next_all.append((code, s_dt, e_dt))
        next_all.sort(key=lambda x: (x[0], x[1]))
        hub_io.write_instruments(all_path, next_all)


_update_instruments_files = update_instruments


def _snapshot_to_raw_df(snap: Snapshot) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "date": snap.date,
                "open": float(snap.open),
                "high": float(snap.high),
                "low": float(snap.low),
                "close": float(snap.close),
                "preclose": float(snap.preclose),
                "volume": float(snap.volume),
                "amount": float(snap.amount),
                "pctChg": float(snap.pct_chg),
                "source": "snapshot",
                "preclose_source": "exchange",
                "is_final": False,
            }
        ],
        columns=list(RAW_BAR_COLUMNS),
    )


def _anchor_from_norm_bars(
    norm_bars: dict[str, dict[str, float]],
    date_to_idx: dict[str, int],
    before_date: str,
) -> tuple[int, dict[str, Any]] | None:
    """Derive an anchor dict from the last staged normalized bar strictly before `before_date`."""
    candidates = sorted(d for d in norm_bars if d < before_date and d in date_to_idx)
    if not candidates:
        return None
    last_d = candidates[-1]
    vals = norm_bars[last_d]
    c_v = float(vals["close"])
    f_v = float(vals["factor"])
    a_v = float(vals["adjclose"])
    if not (math.isfinite(c_v) and c_v > 0 and math.isfinite(f_v) and f_v > 0):
        return None
    raw_close = c_v / f_v
    adj_scale = (a_v / c_v) if (math.isfinite(a_v) and a_v > 0) else (raw_close / c_v)
    return date_to_idx[last_d], {
        "date": last_d,
        "raw_close": raw_close,
        "factor": f_v,
        "adj_scale": adj_scale,
    }


def _check_calendar_append_only(existing_cal: list[str], confirmed_dates: list[str]) -> None:
    if not existing_cal or not confirmed_dates:
        return
    cal_set = set(existing_cal)
    first_d = existing_cal[0]
    last_d = existing_cal[-1]
    for d in confirmed_dates:
        if d not in cal_set and first_d < d < last_d:
            raise CalendarGapError(
                f"Confirmed trading date {d} would be inserted inside existing calendar [{first_d}..{last_d}]"
            )


def update_star_market(
    target_date: str | None = None,
    qlib_dir: Path | str = QLIB_DATA_DIR,
    *,
    chain: ProviderChain | None = None,
    allow_snapshot_patch: bool = True,
    discover_new: bool = False,
    max_stocks: int | None = None,
    lock_timeout_sec: float = 900,
) -> dict[str, Any]:
    """Incrementally update STAR Market (`SH688*`/`SH689*`) bins, calendar & instruments.

    Implements fetch-then-commit under `StoreLock`, exact `cn_data_full` factor continuity,
    multi-day gap healing, fixed continuity anchor (`cal[-1]` / last written bar), and
    crash recovery via `meta.commit_in_progress`.
    """
    t0 = time.time()
    qdir = Path(qlib_dir).expanduser()
    now_dt = cn_now()
    target_dt = target_date or now_dt.date().isoformat()

    with hub_io.StoreLock(qdir, timeout_sec=lock_timeout_sec):
        cal = hub_io.read_calendar(qdir)
        if not cal:
            raise FileNotFoundError(f"Missing or empty Qlib calendar: {qdir / CALENDAR_REL}")
        star_rows = hub_io.read_instruments(qdir / STAR_INSTRUMENTS_REL)
        if not star_rows:
            raise FileNotFoundError(f"Missing or empty STAR instruments file: {qdir / STAR_INSTRUMENTS_REL}")

        meta_path = qdir / META_FILENAME
        meta = hub_io.load_json(meta_path, default={})
        if not isinstance(meta, dict):
            meta = {}

        run_warnings: list[str] = []
        recovering = bool(meta.get("commit_in_progress"))
        if recovering:
            msg = f"Recovering from interrupted commit: {meta.get('commit_in_progress')}"
            run_warnings.append(msg)
            print(f"[STAR Hub][警告] {msg}", file=sys.stderr, flush=True)

        patched_dates: set[str] = set(meta.get("patched_dates") or [])
        official_cal = [d for d in cal if d not in patched_dates]
        prev_official_date = str(meta.get("official_end_date") or (official_cal[-1] if official_cal else cal[-1]))
        if prev_official_date not in cal:
            prev_official_date = official_cal[-1] if official_cal else cal[-1]

        prev_failed_codes: set[str] = {str(c).upper() for c in (meta.get("failed_codes") or [])}
        pending_ipos: dict[str, str] = {
            str(k).upper(): str(v) for k, v in (meta.get("pending_ipos") or {}).items()
        }

        known_star_codes = {code for code, _, _ in star_rows}
        prev_max_star_end = max(e_dt for _, _, e_dt in star_rows)
        active_star_codes = sorted(
            {code for code, _, e_dt in star_rows if e_dt >= prev_max_star_end}
            | (prev_failed_codes & known_star_codes)
        )
        if max_stocks is not None and max_stocks > 0:
            active_star_codes = active_star_codes[:max_stocks]

        names_path = qdir / NAMES_FILENAME
        stock_names: dict[str, str] = hub_io.load_json(names_path, default={})
        if not isinstance(stock_names, dict):
            stock_names = {}
        staged_stock_names = dict(stock_names)
        names_dirty = False

        hub_chain = chain if chain is not None else ProviderChain.default()
        providers_list = hub_chain.describe()
        chain_warn_start = len(hub_chain.warnings)

        # ------------------------------------------------------------------
        # Phase A: Fetch final bars & trading calendar (strictly in-memory)
        # ------------------------------------------------------------------
        bars_available = False
        bars_error = ""
        confirmed_dates: list[str] = []
        official_latest_date = prev_official_date
        new_official_dates: list[str] = []

        probe_start = (dt.date.fromisoformat(prev_official_date) - dt.timedelta(days=14)).isoformat()
        try:
            confirmed_dates = sorted(set(hub_chain.trading_days(probe_start, target_dt)))
            if confirmed_dates:
                _check_calendar_append_only(cal, confirmed_dates)
                bars_available = True
                official_latest_date = max(prev_official_date, confirmed_dates[-1])
                new_official_dates = [d for d in confirmed_dates if prev_official_date < d <= target_dt]
            else:
                bars_error = "no confirmed trading days returned"
        except CalendarGapError:
            raise
        except Exception as exc:
            bars_available = False
            bars_error = str(exc)
            run_warnings.append(f"bars_calendar_unavailable: {bars_error}")
            print(
                f"[STAR Hub][警告] 日线数据源不可用（{bars_error}），尝试保留本地数据并视情况用收盘快照补齐。",
                file=sys.stderr,
                flush=True,
            )

        need_official_sync = bars_available and (
            bool(new_official_dates)
            or any(d <= official_latest_date for d in patched_dates)
            or bool(prev_failed_codes)
            or bool(pending_ipos)
            or recovering
            or discover_new
        )

        cal_set = set(cal)
        added_cal = [d for d in new_official_dates if d not in cal_set] if need_official_sync else []
        staged_cal = cal + sorted(added_cal)
        staged_date_to_idx = {d: i for i, d in enumerate(staged_cal)}
        prev_official_idx = staged_date_to_idx[prev_official_date]
        official_latest_idx = staged_date_to_idx[official_latest_date]

        # Staged mutations (nothing written to disk until Phase C)
        staged_writes: dict[str, dict[str, Any]] = {}
        updated_star_end: dict[str, str] = {}
        new_star_entries: dict[str, tuple[str, str]] = {}
        new_all_entries: dict[str, tuple[str, str]] = {}
        failed_codes: set[str] = set(prev_failed_codes)
        sources_by_date: dict[str, str] = {}
        sources_used_set: set[str] = set()
        official_updated_stocks = 0
        new_stocks_added = 0
        staged_last_discovery_date = meta.get("last_discovery_date")
        staged_active_codes = list(active_star_codes)

        if need_official_sync:
            # Optional weekly discovery of newly listed SH688* / SH689* stocks
            last_disc = meta.get("last_discovery_date")
            should_discover = discover_new or (
                max_stocks is None
                and (
                    not last_disc
                    or (dt.date.fromisoformat(official_latest_date) - dt.date.fromisoformat(str(last_disc))).days
                    >= DISCOVERY_INTERVAL_DAYS
                )
            )
            new_ipo_codes: list[str] = []
            ipo_list_dates: dict[str, str] = {}
            if should_discover:
                try:
                    universe_map = hub_chain.star_universe()
                    if universe_map:
                        for c, info in universe_map.items():
                            if codes.is_star(c) and info.name:
                                staged_stock_names[c] = info.name
                                names_dirty = True
                            if codes.is_star(c) and info.list_date:
                                ipo_list_dates[c] = info.list_date
                        new_ipo_codes = sorted(
                            c
                            for c in universe_map
                            if codes.is_star(c) and c not in known_star_codes and c not in pending_ipos
                        )
                        staged_last_discovery_date = official_latest_date
                        print(
                            f"[STAR Hub] 发现科创板活跃标的 {len(universe_map)} 只（新上市候选 {len(new_ipo_codes)} 只）。",
                            file=sys.stderr,
                            flush=True,
                        )
                except Exception as exc:
                    run_warnings.append(f"star_universe_discovery_failed: {exc}")
                    print(f"[STAR Hub][警告] 新股发现失败（跳过）：{exc}", file=sys.stderr, flush=True)

            # Read anchors for active stocks
            anchors: dict[str, tuple[int, dict[str, Any]]] = {}
            for qcode in active_star_codes:
                feat_dir = qdir / "features" / qcode.lower()
                anchor_res = read_stock_anchor(feat_dir, staged_cal, prev_official_idx)
                if anchor_res is None:
                    failed_codes.add(qcode)
                    run_warnings.append(f"missing_anchor:{qcode}")
                    print(
                        f"[STAR Hub][警告] 读取 {qcode} 锚点失败（保持原结束日期，下次重试）。",
                        file=sys.stderr,
                        flush=True,
                    )
                    continue
                anchors[qcode] = anchor_res

            # Fetch final bars in batch (separate long-suspended stocks so main batch stays compact)
            if anchors:
                main_codes: list[str] = []
                old_anchor_codes: dict[str, list[str]] = {}
                for qcode, (_, a_info) in anchors.items():
                    a_dt = str(a_info["date"])
                    if a_dt >= probe_start:
                        main_codes.append(qcode)
                    else:
                        old_anchor_codes.setdefault(a_dt, []).append(qcode)

                all_bars: dict[str, pd.DataFrame] = {}
                all_failed: dict[str, str] = {}
                all_sources: dict[str, str] = {}

                if main_codes:
                    # Include prev_official_date (and anchor dates) for I6 overlap check & preclose derivation
                    min_main_anchor = min(str(anchors[c][1]["date"]) for c in main_codes)
                    batch_start = min(min_main_anchor, prev_official_date)
                    res = hub_chain.daily_bars(main_codes, batch_start, official_latest_date)
                    all_bars.update(res.bars)
                    all_failed.update(res.failed)
                    all_sources.update(res.source_by_code)

                for old_dt, old_codes in sorted(old_anchor_codes.items()):
                    res_old = hub_chain.daily_bars(old_codes, old_dt, official_latest_date)
                    all_bars.update(res_old.bars)
                    all_failed.update(res_old.failed)
                    all_sources.update(res_old.source_by_code)

                truncate_flag = bool(patched_dates) or recovering
                for qcode, (anchor_idx, anchor_info) in anchors.items():
                    anchor_date = str(anchor_info["date"])
                    if qcode in all_failed:
                        failed_codes.add(qcode)
                        run_warnings.append(f"fetch_failed:{qcode}:{all_failed[qcode]}")
                        continue

                    df_raw = all_bars.get(qcode)
                    if df_raw is None:
                        df_raw = pd.DataFrame(columns=list(RAW_BAR_COLUMNS))

                    # I6: anchor sanity check — require anchor_date overlap whenever new rows > anchor exist,
                    # and verify raw close matches store anchor within 0.2%
                    new_rows_df = df_raw[df_raw["date"] > anchor_date] if not df_raw.empty else df_raw
                    if not df_raw.empty:
                        overlap = df_raw[df_raw["date"] == anchor_date]
                        if overlap.empty and not new_rows_df.empty:
                            failed_codes.add(qcode)
                            msg = (
                                f"anchor_missing:{qcode}@{anchor_date} "
                                f"(provider returned {len(new_rows_df)} rows > anchor without anchor_date)"
                            )
                            run_warnings.append(msg)
                            print(f"[STAR Hub][警告] {msg}", file=sys.stderr, flush=True)
                            continue
                        if not overlap.empty:
                            prov_px = float(overlap.iloc[0]["close"])
                            qlib_px = float(anchor_info["raw_close"])
                            if qlib_px > 0 and abs(prov_px - qlib_px) / qlib_px > ANCHOR_TOLERANCE:
                                failed_codes.add(qcode)
                                msg = (
                                    f"anchor_mismatch:{qcode}@{anchor_date} "
                                    f"provider={prov_px:.4f} vs store={qlib_px:.4f}"
                                )
                                run_warnings.append(msg)
                                print(f"[STAR Hub][警告] {msg}", file=sys.stderr, flush=True)
                                continue

                    # §4.3 post-condition on new rows (> anchor_date)
                    vol_ok, vol_err = _validate_volume_post_condition(new_rows_df, code=qcode)
                    if not vol_ok:
                        failed_codes.add(qcode)
                        run_warnings.append(f"volume_postcondition_failed:{vol_err}")
                        print(f"[STAR Hub][警告] {vol_err}", file=sys.stderr, flush=True)
                        continue

                    # I5: unannotated split guard (ProviderChain also enforces this; double-check directly)
                    if not new_rows_df.empty:
                        split_dates = adjust.detect_unannotated_split(df_raw, qcode)
                        if split_dates:
                            bad_splits = [d for d in split_dates if d > anchor_date]
                            if bad_splits:
                                failed_codes.add(qcode)
                                run_warnings.append(f"unannotated_split:{qcode}:{bad_splits}")
                                continue

                    norm_bars = adjust.compute_full_normalized_bars(df_raw, anchor_info)
                    staged_writes[qcode] = {
                        "feat_dir": qdir / "features" / qcode.lower(),
                        "norm_bars": norm_bars,
                        "anchor_cal_idx": anchor_idx,
                        "truncate_after_anchor": truncate_flag,
                        "pad_to_idx": official_latest_idx,
                    }
                    failed_codes.discard(qcode)
                    updated_star_end[qcode] = official_latest_date
                    official_updated_stocks += 1

                    src_name = all_sources.get(qcode)
                    if src_name:
                        sources_used_set.add(src_name)
                        for d in norm_bars:
                            sources_by_date[d] = src_name

            # Initialize & update pending / newly discovered IPO stocks
            ipo_candidates = sorted((set(pending_ipos.keys()) | set(new_ipo_codes)) - known_star_codes)
            if ipo_candidates:
                default_ipo_start = (dt.date.fromisoformat(official_latest_date) - dt.timedelta(days=365)).isoformat()
                for qcode in ipo_candidates:
                    ipo_probe_start = pending_ipos.get(qcode) or ipo_list_dates.get(qcode) or default_ipo_start
                    try:
                        ipo_res = hub_chain.daily_bars([qcode], ipo_probe_start, official_latest_date)
                    except Exception as exc:
                        failed_codes.add(qcode)
                        pending_ipos.setdefault(qcode, ipo_probe_start)
                        run_warnings.append(f"ipo_fetch_failed:{qcode}:{exc}")
                        continue
                    if qcode in ipo_res.failed:
                        failed_codes.add(qcode)
                        pending_ipos.setdefault(qcode, ipo_probe_start)
                        run_warnings.append(f"ipo_fetch_failed:{qcode}:{ipo_res.failed[qcode]}")
                        continue
                    failed_codes.discard(qcode)
                    df_ipo = ipo_res.bars.get(qcode)
                    if df_ipo is None or df_ipo.empty:
                        continue
                    vol_ok, vol_err = _validate_volume_post_condition(df_ipo, code=qcode)
                    if not vol_ok:
                        failed_codes.add(qcode)
                        pending_ipos.setdefault(qcode, ipo_probe_start)
                        run_warnings.append(f"ipo_volume_failed:{vol_err}")
                        continue
                    feat_dir = qdir / "features" / qcode.lower()
                    existing_anchor = read_stock_anchor(feat_dir, staged_cal, prev_official_idx)
                    if existing_anchor is not None:
                        ex_a_idx, ex_a_info = existing_anchor
                        norm_bars = adjust.compute_full_normalized_bars(df_ipo, anchor=ex_a_info)
                        ex_c_bin = hub_io.read_bin(feat_dir / "close.day.bin")
                        existing_dates: set[str] = set()
                        if ex_c_bin is not None:
                            c_s, c_v = ex_c_bin
                            for pos, val in enumerate(c_v):
                                ci = c_s + pos
                                if ci <= ex_a_idx and ci < len(staged_cal) and math.isfinite(float(val)):
                                    existing_dates.add(staged_cal[ci])
                        new_bar_dates = {d for d in norm_bars if d in staged_date_to_idx}
                        bar_dates = sorted(existing_dates | new_bar_dates)
                        if not bar_dates:
                            continue
                        staged_writes[qcode] = {
                            "feat_dir": feat_dir,
                            "norm_bars": norm_bars,
                            "anchor_cal_idx": ex_a_idx,
                            "truncate_after_anchor": bool(patched_dates) or recovering,
                            "pad_to_idx": official_latest_idx,
                        }
                    else:
                        norm_bars = adjust.compute_full_normalized_bars(df_ipo, anchor=None)
                        if not norm_bars:
                            continue
                        bar_dates = sorted(d for d in norm_bars if d in staged_date_to_idx)
                        if not bar_dates:
                            continue
                        staged_writes[qcode] = {
                            "feat_dir": feat_dir,
                            "norm_bars": norm_bars,
                            "anchor_cal_idx": None,
                            "truncate_after_anchor": False,
                            "pad_to_idx": official_latest_idx,
                        }
                    src_name = ipo_res.source_by_code.get(qcode)
                    if src_name:
                        sources_used_set.add(src_name)
                    new_all_entries[qcode] = (bar_dates[0], official_latest_date)
                    if len(bar_dates) > IPO_SKIP_DAYS:
                        new_star_entries[qcode] = (bar_dates[IPO_SKIP_DAYS], official_latest_date)
                        pending_ipos.pop(qcode, None)
                        new_stocks_added += 1
                        staged_active_codes.append(qcode)
                    else:
                        pending_ipos[qcode] = bar_dates[0]

        # ------------------------------------------------------------------
        # Phase B: Optional provisional snapshot patch (anchored on last written bar!)
        # ------------------------------------------------------------------
        snapshot_patched_today = False
        snapshot_patched_stocks = 0
        snapshot_error = ""
        provisional_official_end = (
            official_latest_date if (need_official_sync and not failed_codes) else prev_official_date
        )

        if allow_snapshot_patch and target_dt > provisional_official_end:
            try:
                snaps = hub_chain.snapshots(["SH000300"] + sorted(set(staged_active_codes)))
            except Exception as exc:
                snaps = {}
                snapshot_error = str(exc)
                run_warnings.append(f"snapshot_fetch_failed:{snapshot_error}")
                print(
                    f"[STAR Hub][警告] 盘后快照拉取失败（{snapshot_error}），使用最新官方数据至 {provisional_official_end}。",
                    file=sys.stderr,
                    flush=True,
                )

            if snaps:
                # Calendar confirmation via SH000300 snapshot (§4.5) when target_dt not yet in calendar
                idx_snap = snaps.get("SH000300")
                idx_confirmed = (
                    target_dt in staged_date_to_idx
                    or (
                        idx_snap is not None
                        and idx_snap.date == target_dt
                        and idx_snap.is_post_close
                        and idx_snap.volume > 0
                    )
                )
                if not idx_confirmed:
                    snapshot_error = (
                        f"SH000300 snapshot not confirmed for {target_dt} "
                        f"(date={getattr(idx_snap, 'date', None)}, post_close={getattr(idx_snap, 'is_post_close', None)})"
                    )
                    run_warnings.append(f"snapshot_index_unconfirmed:{snapshot_error}")
                else:
                    today_snaps = {
                        code: s
                        for code, s in snaps.items()
                        if code != "SH000300"
                        and code in set(staged_active_codes)
                        and s.date == target_dt
                        and s.is_post_close
                        and s.close > 0
                        and s.volume > 0
                        and s.preclose > 0
                    }
                    min_required = max(1, min(10, len(staged_active_codes) // 2))
                    if len(today_snaps) < min_required:
                        snapshot_error = (
                            f"insufficient post-close snapshots for {target_dt} "
                            f"({len(today_snaps)}/{min_required})"
                        )
                        run_warnings.append(f"snapshot_insufficient:{snapshot_error}")
                    else:
                        # CRITICAL FIX (§1.2 & §4.6): Anchor on the LAST WRITTEN BAR strictly before target_dt
                        # (final OR provisional), NEVER on official_end_date when later dates exist.
                        prev_bar_indices = [i for i, d in enumerate(staged_cal) if d < target_dt]
                        prev_bar_max_idx = prev_bar_indices[-1] if prev_bar_indices else -1
                        last_written_date = staged_cal[prev_bar_max_idx] if prev_bar_max_idx >= 0 else ""

                        def _get_last_written_anchor(qcode: str) -> tuple[int, dict[str, Any]] | None:
                            sw = staged_writes.get(qcode)
                            if sw is not None and sw["norm_bars"]:
                                res_a = _anchor_from_norm_bars(sw["norm_bars"], staged_date_to_idx, target_dt)
                                if res_a is not None:
                                    return res_a
                            if prev_bar_max_idx < 0:
                                return None
                            return read_stock_anchor(
                                qdir / "features" / qcode.lower(),
                                staged_cal,
                                prev_bar_max_idx,
                            )

                        # Continuity check on up to 5 active stocks
                        checked = 0
                        matched = 0
                        for qcode in staged_active_codes:
                            if qcode not in today_snaps:
                                continue
                            a_res = _get_last_written_anchor(qcode)
                            if a_res is None:
                                continue
                            _, a_info = a_res
                            checked += 1
                            q_pre = float(today_snaps[qcode].preclose)
                            prev_px = float(a_info["raw_close"])
                            if prev_px > 0 and abs(q_pre - prev_px) / prev_px <= CONTINUITY_TOLERANCE:
                                matched += 1
                            if checked >= 5:
                                break

                        if checked > 0 and matched >= max(1, (checked + 1) // 2):
                            if target_dt not in staged_date_to_idx:
                                _check_calendar_append_only(staged_cal, [target_dt])
                                staged_cal = staged_cal + [target_dt]
                                staged_date_to_idx = {d: i for i, d in enumerate(staged_cal)}
                            target_idx = staged_date_to_idx[target_dt]

                            tx_updated_end: dict[str, str] = {}
                            for qcode, snap in today_snaps.items():
                                bar_df = _snapshot_to_raw_df(snap)
                                vol_ok, vol_err = _validate_volume_post_condition(bar_df, code=qcode)
                                if not vol_ok:
                                    run_warnings.append(f"snapshot_volume_failed:{vol_err}")
                                    continue
                                a_res = _get_last_written_anchor(qcode)
                                if a_res is None:
                                    continue
                                a_idx, a_info = a_res
                                norm_bars = adjust.compute_full_normalized_bars(bar_df, a_info)
                                if not norm_bars:
                                    continue
                                if qcode in staged_writes:
                                    staged_writes[qcode]["norm_bars"].update(norm_bars)
                                    prev_pad = staged_writes[qcode]["pad_to_idx"]
                                    staged_writes[qcode]["pad_to_idx"] = (
                                        max(prev_pad, target_idx) if prev_pad is not None else target_idx
                                    )
                                else:
                                    staged_writes[qcode] = {
                                        "feat_dir": qdir / "features" / qcode.lower(),
                                        "norm_bars": norm_bars,
                                        "anchor_cal_idx": a_idx,
                                        "truncate_after_anchor": False,
                                        "pad_to_idx": target_idx,
                                    }
                                snapshot_patched_stocks += 1
                                tx_updated_end[qcode] = target_dt

                            if snapshot_patched_stocks > 0:
                                snapshot_patched_today = True
                                patched_dates.add(target_dt)
                                sources_by_date[target_dt] = "snapshot"
                                sources_used_set.add("snapshot")
                                for qcode in staged_active_codes:
                                    if qcode not in tx_updated_end and qcode not in failed_codes:
                                        tx_updated_end[qcode] = target_dt
                                updated_star_end.update(tx_updated_end)
                                print(
                                    f"[STAR Hub] 盘后快照补齐 {target_dt} 完成：{snapshot_patched_stocks} 只"
                                    f"（锚定 {last_written_date}）。",
                                    file=sys.stderr,
                                    flush=True,
                                )
                        else:
                            snapshot_error = (
                                f"continuity check failed ({matched}/{checked}) against last written bar {last_written_date}"
                            )
                            run_warnings.append(f"snapshot_continuity_failed:{snapshot_error}")
                            print(
                                f"[STAR Hub][警告] 盘后快照昨收与本地 {last_written_date} 收盘价连续性校验未通过"
                                f"（{matched}/{checked}），跳过今日补齐。",
                                file=sys.stderr,
                                flush=True,
                            )

        # ------------------------------------------------------------------
        # Phase C: Atomic commit (meta marker -> calendar -> bins -> instruments -> names -> meta finalize)
        # ------------------------------------------------------------------
        new_chain_warnings = hub_chain.warnings[chain_warn_start:]
        all_run_warnings = list(new_chain_warnings) + run_warnings

        has_changes = bool(
            staged_writes
            or staged_cal != cal
            or updated_star_end
            or new_star_entries
            or new_all_entries
            or names_dirty
            or need_official_sync
            or snapshot_patched_today
            or recovering
        )

        final_official_end = prev_official_date
        if has_changes:
            commit_dates = sorted(
                set(added_cal) | ({target_dt} if snapshot_patched_today else set())
            )
            meta["commit_in_progress"] = {
                "target": target_dt,
                "started_at": cn_now().isoformat(timespec="seconds"),
                "dates": commit_dates,
            }
            hub_io.save_json_atomic(meta_path, meta)

            if staged_cal != cal and staged_writes:
                hub_io.write_calendar(qdir, staged_cal)

            for qcode, sw in staged_writes.items():
                merge_stock_bins(
                    sw["feat_dir"],
                    staged_date_to_idx,
                    sw["norm_bars"],
                    anchor_cal_idx=sw["anchor_cal_idx"],
                    truncate_after_anchor=sw["truncate_after_anchor"],
                    pad_to_idx=sw["pad_to_idx"],
                )

            if updated_star_end or new_star_entries or new_all_entries:
                update_instruments(qdir, star_rows, updated_star_end, new_star_entries, new_all_entries)

            if names_dirty and staged_stock_names:
                hub_io.save_json_atomic(names_path, staged_stock_names)

            if need_official_sync and not failed_codes:
                patched_dates = {d for d in patched_dates if d > official_latest_date}
                final_official_end = official_latest_date

            meta.pop("commit_in_progress", None)
            meta["official_end_date"] = final_official_end
            meta["patched_dates"] = sorted(patched_dates)
            meta["failed_codes"] = sorted(failed_codes)
            meta["pending_ipos"] = dict(sorted(pending_ipos.items()))
            if staged_last_discovery_date:
                meta["last_discovery_date"] = staged_last_discovery_date
            meta["hub_version"] = HUB_VERSION
            existing_sources = dict(meta.get("sources") or {})
            existing_sources.update(sources_by_date)
            meta["sources"] = existing_sources
            existing_warnings = list(meta.get("warnings") or [])
            meta["warnings"] = (existing_warnings + all_run_warnings)[-MAX_META_WARNINGS:]
            meta["last_run"] = cn_now().isoformat(timespec="seconds")
            hub_io.save_json_atomic(meta_path, meta)

        cal_final = hub_io.read_calendar(qdir)
        latest_date = cal_final[-1] if cal_final else final_official_end

        # Error condition per §5.2: raise RuntimeError only when local tail < last confirmed trading day <= target
        # (or bar sources unavailable and target not reached) and nothing could be written.
        if not bars_available and not snapshot_patched_today and latest_date < target_dt:
            raise RuntimeError(
                f"数据源不可用且盘后快照未能补齐今日({target_dt})科创板数据"
                f"（本地最新={latest_date}，Bars={bars_error}，Snapshot={snapshot_error or '无有效收盘快照'}）"
            )
        if bars_available and confirmed_dates:
            last_confirmed = max(d for d in confirmed_dates if d <= target_dt)
            if latest_date < last_confirmed and official_updated_stocks == 0 and not snapshot_patched_today:
                raise RuntimeError(
                    f"科创板数据未能更新至最新确认交易日 {last_confirmed}"
                    f"（本地最新={latest_date}，failed_codes={len(failed_codes)}）"
                )

        elapsed = round(time.time() - t0, 2)
        return {
            "latest_date": latest_date,
            "official_end_date": final_official_end,
            "official_updated_stocks": official_updated_stocks,
            "new_stocks_added": new_stocks_added,
            "snapshot_patched_today": snapshot_patched_today,
            "snapshot_patched_stocks": snapshot_patched_stocks,
            "tencent_patched_today": snapshot_patched_today,
            "tencent_patched_stocks": snapshot_patched_stocks,
            "baostock_latest_date": final_official_end,
            "baostock_available": False,
            "providers": providers_list,
            "sources_used": sorted(sources_used_set),
            "failed_codes": sorted(failed_codes),
            "warnings": all_run_warnings,
            "elapsed_sec": elapsed,
        }
