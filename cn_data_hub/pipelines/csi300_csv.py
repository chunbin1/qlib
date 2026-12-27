"""Incremental CSI300 CSV + Qlib bin pipeline built on cn_data_hub.

Key invariants (per design §1.3, §4.4, §6.2):
  - OHLC are hfq post-adjusted (`hfq[t] = hfq[t-1] * close[t] / preclose[t]`) for stocks,
    and raw unadjusted for `SH000300`.
  - `volume` is raw unadjusted shares; `factor = 1.0`.
  - `vwap` is RAW (`amount_yuan / volume_shares`) on EVERY row (both final bars and
    provisional snapshots) — fixing the latent hfq-scaled vwap production defect.
  - Historical CSV rows `<= anchor_date` are preserved untouched (I1).
  - Fetch-then-commit under `StoreLock` with atomic file writes and crash recovery.
"""
from __future__ import annotations

import datetime as dt
import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from cn_data_hub import __version__ as HUB_VERSION
from cn_data_hub import adjust, io as hub_io
from cn_data_hub.calendar import cn_now
from cn_data_hub.chain import ProviderChain
from cn_data_hub.schema import RAW_BAR_COLUMNS, Snapshot

CSI300_CSV_COLUMNS: list[str] = ["date", "open", "high", "low", "close", "volume", "vwap", "factor"]
PATCH_META_FILENAME = ".tencent_patched.json"
MAX_META_WARNINGS = 50
ANCHOR_TOLERANCE = 0.002  # 0.2% per design §4.4 I6
INDEX_CONTINUITY_TOLERANCE = 0.005  # 0.5% for provisional snapshot check


def load_local_active_constituents(qlib_dir: Path) -> list[str]:
    """Read currently active CSI300 constituents from local `instruments/csi300.txt`."""
    inst_file = qlib_dir / "instruments" / "csi300.txt"
    rows = hub_io.read_instruments(inst_file)
    if not rows:
        return []
    max_end = max(end_dt for _, _, end_dt in rows)
    return sorted({code for code, _, end_dt in rows if end_dt >= max_end})


def _validate_volume_post_condition(df: pd.DataFrame, *, code: str, is_index: bool) -> tuple[bool, str]:
    if is_index or df is None or df.empty:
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


def _check_csi300_anchor_sanity(
    qcode: str,
    official_existing: pd.DataFrame,
    df_raw: pd.DataFrame,
    *,
    is_index: bool,
) -> tuple[bool, str]:
    """I6 anchor sanity check for CSI300 CSV store (§4.4)."""
    if official_existing.empty or df_raw.empty:
        return True, ""
    anchor_row = official_existing.iloc[-1]
    anchor_date = str(anchor_row["date"])
    new_rows = df_raw[df_raw["date"] > anchor_date]
    overlap = df_raw[df_raw["date"] == anchor_date]
    if overlap.empty:
        if not new_rows.empty:
            return (
                False,
                f"anchor_missing:{qcode}@{anchor_date} "
                f"(provider returned {len(new_rows)} rows > anchor without anchor_date)",
            )
        return True, ""
    prov_close = float(overlap.iloc[0]["close"])

    if is_index:
        stored_close = float(anchor_row["close"])
        if stored_close > 0 and abs(prov_close - stored_close) / stored_close > ANCHOR_TOLERANCE:
            return (
                False,
                f"anchor_mismatch:{qcode}@{anchor_date} provider={prov_close:.4f} vs store={stored_close:.4f}",
            )
        return True, ""

    # For hfq stock CSV: verify daily return at anchor against previous stored row when available
    if len(official_existing) >= 2:
        prev_row = official_existing.iloc[-2]
        prev_stored_close = float(prev_row["close"])
        stored_close = float(anchor_row["close"])
        prov_pre = float(overlap.iloc[0]["preclose"]) if pd.notna(overlap.iloc[0]["preclose"]) else 0.0
        if prev_stored_close > 0 and stored_close > 0 and prov_pre > 0 and prov_close > 0:
            stored_ret = stored_close / prev_stored_close
            prov_ret = prov_close / prov_pre
            if abs(prov_ret - stored_ret) / stored_ret > ANCHOR_TOLERANCE:
                return (
                    False,
                    f"anchor_return_mismatch:{qcode}@{anchor_date} "
                    f"provider_ret={prov_ret:.6f} vs store_ret={stored_ret:.6f}",
                )
    return True, ""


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


def _update_csi300_instruments(
    qlib_dir: Path,
    csv_dir: Path,
    active_set: set[str],
    latest_cal_date: str,
) -> None:
    """Extend active constituents' end_date in `instruments/csi300.txt` atomically."""
    inst_file = qlib_dir / "instruments" / "csi300.txt"
    existing_intervals = hub_io.read_instruments(inst_file)
    prev_max_end = max((e for _, _, e in existing_intervals), default="")

    seen_active: set[str] = set()
    updated_intervals: list[tuple[str, str, str]] = []
    for code, s_dt, e_dt in existing_intervals:
        if code in active_set and e_dt >= prev_max_end:
            updated_intervals.append((code, s_dt, max(e_dt, latest_cal_date)))
            seen_active.add(code)
        else:
            updated_intervals.append((code, s_dt, e_dt))

    for code in sorted(active_set - seen_active):
        csv_path = csv_dir / f"{code}.csv"
        if csv_path.exists():
            dates_col = pd.read_csv(csv_path, usecols=["date"])["date"]
            if not dates_col.empty:
                first_dt = str(dates_col.iloc[0])
                updated_intervals.append((code, max(first_dt, prev_max_end or latest_cal_date), latest_cal_date))

    updated_intervals.sort()
    hub_io.write_instruments(inst_file, updated_intervals)


def _resolve_code_vwap_mode(anchor_row: dict[str, Any] | None, *, vwap_mode: str, is_index: bool) -> str:
    """Resolve effective vwap_mode ('raw' or 'hfq') preserving anchor continuity when vwap_mode='auto'."""
    if is_index:
        return "raw"
    if vwap_mode in ("raw", "hfq"):
        return vwap_mode
    if anchor_row is None:
        return "raw"
    a_close = float(anchor_row.get("close", 0.0) or 0.0)
    a_vwap = float(anchor_row.get("vwap", 0.0) or 0.0)
    a_raw = float(anchor_row.get("raw_close", 0.0) or 0.0)
    if a_close > 0 and a_vwap > 0:
        if a_raw > 0 and abs(a_close / a_raw - 1.0) > 0.25:
            # Disambiguate when hfq close diverges meaningfully from raw close
            return "hfq" if abs(a_vwap / a_close - 1.0) < abs(a_vwap / a_raw - 1.0) else "raw"
        if 0.85 <= (a_vwap / a_close) <= 1.15:
            return "raw"
    return "raw"


def update_csi300_store(
    target_date: str,
    csv_dir: Path,
    qlib_dir: Path,
    repo_root: Path,
    *,
    chain: ProviderChain | None = None,
    start_history: str = "2015-01-01",
    allow_snapshot_patch: bool = True,
    run_dump: bool = True,
    lock_timeout_sec: float = 900,
    vwap_mode: str = "auto",
) -> dict[str, Any]:
    """Incrementally update CSI300 CSVs via cn_data_hub and rebuild Qlib bins."""
    csv_dir = Path(csv_dir).expanduser()
    qlib_dir = Path(qlib_dir).expanduser()
    repo_root = Path(repo_root).expanduser()
    csv_dir.mkdir(parents=True, exist_ok=True)
    qlib_dir.mkdir(parents=True, exist_ok=True)

    with hub_io.StoreLock(csv_dir, timeout_sec=lock_timeout_sec):
        patch_meta_path = csv_dir / PATCH_META_FILENAME
        meta = hub_io.load_json(patch_meta_path, default={})
        if not isinstance(meta, dict):
            meta = {}

        run_warnings: list[str] = []
        recovering = bool(meta.get("commit_in_progress"))
        if recovering:
            msg = f"Recovering CSI300 store from interrupted commit: {meta.get('commit_in_progress')}"
            run_warnings.append(msg)
            print(f"[CSI300 Hub][警告] {msg}", file=sys.stderr, flush=True)

        patched_set: set[str] = set(meta.get("dates") or [])

        names_path = qlib_dir / "stock_names.json"
        stock_names: dict[str, str] = hub_io.load_json(names_path, default={})
        if not isinstance(stock_names, dict):
            stock_names = {}

        hub_chain = chain if chain is not None else ProviderChain.default()
        providers_list = hub_chain.describe()
        chain_warn_start = len(hub_chain.warnings)

        # 1. Resolve CSI300 constituents (csindex primary -> local fallback with stale=True)
        local_codes = load_local_active_constituents(qlib_dir)
        constituents = hub_chain.csi300_constituents(local_fallback=local_codes)
        if not constituents.codes:
            raise RuntimeError("Empty CSI300 constituent list (both live and local fallback failed)")
        current_qcodes = list(constituents.codes)
        if constituents.names:
            stock_names.update(constituents.names)
        if constituents.stale:
            run_warnings.append("csi300_constituents_stale")

        # 2. Determine local official anchor for SH000300 and confirmed final trading days
        idx_csv = csv_dir / "SH000300.csv"
        prev_official_index_date = ""
        if idx_csv.exists() and idx_csv.stat().st_size > 0:
            idx_local = pd.read_csv(idx_csv)
            if not idx_local.empty:
                official_idx = idx_local[~idx_local["date"].isin(patched_set)]
                if not official_idx.empty:
                    prev_official_index_date = str(official_idx["date"].iloc[-1])
                else:
                    prev_official_index_date = str(idx_local["date"].iloc[-1])

        probe_anchor = prev_official_index_date or target_date
        probe_start = (dt.date.fromisoformat(probe_anchor) - dt.timedelta(days=14)).isoformat()

        bars_available = False
        bars_error = ""
        official_latest_date = prev_official_index_date
        try:
            confirmed_dates = sorted(set(hub_chain.trading_days(probe_start, target_date)))
            if confirmed_dates:
                bars_available = True
                official_latest_date = max(prev_official_index_date, confirmed_dates[-1])
            else:
                bars_error = "no confirmed trading days returned"
        except Exception as exc:
            bars_available = False
            bars_error = str(exc)
            run_warnings.append(f"bars_calendar_unavailable:{bars_error}")
            print(
                f"[CSI300 Hub][警告] 日线数据源不可用（{bars_error}），保留本地历史并视情况用收盘快照补齐。",
                file=sys.stderr,
                flush=True,
            )

        codes_to_update = ["SH000300"] + sorted(set(current_qcodes))

        # 3. Inspect local CSVs (propagate local IO/corrupt-CSV errors directly — never remap to fallback!)
        existing_official_frames: dict[str, pd.DataFrame] = {}
        anchor_dates: dict[str, str] = {}
        needs_seed: list[str] = []
        inc_codes: list[str] = []

        if bars_available:
            for qcode in codes_to_update:
                out_csv = csv_dir / f"{qcode}.csv"
                if not out_csv.exists() or out_csv.stat().st_size == 0:
                    needs_seed.append(qcode)
                    continue
                existing = pd.read_csv(out_csv)
                if existing.empty:
                    needs_seed.append(qcode)
                    continue
                official_existing = existing[~existing["date"].isin(patched_set)].copy()
                if official_existing.empty:
                    needs_seed.append(qcode)
                    continue
                last_official_date = str(official_existing["date"].iloc[-1])
                if (
                    official_latest_date
                    and last_official_date >= official_latest_date
                    and len(official_existing) == len(existing)
                    and not recovering
                ):
                    continue
                existing_official_frames[qcode] = official_existing
                anchor_dates[qcode] = last_official_date
                inc_codes.append(qcode)

        # 4. Fetch final bars and stage CSV frames in memory (fetch-then-commit)
        staged_csvs: dict[str, pd.DataFrame] = {}
        inc_updated_count = 0
        full_refetch_count = 0
        seeded_codes: list[str] = []
        failed_codes: set[str] = set()
        sources_by_date: dict[str, str] = {}

        if bars_available and inc_codes:
            main_inc: list[str] = []
            old_inc: dict[str, list[str]] = {}
            for qcode in inc_codes:
                a_dt = anchor_dates[qcode]
                if a_dt >= probe_start:
                    main_inc.append(qcode)
                else:
                    old_inc.setdefault(a_dt, []).append(qcode)

            all_bars: dict[str, pd.DataFrame] = {}
            all_failed: dict[str, str] = {}
            all_sources: dict[str, str] = {}

            if main_inc:
                batch_start = min(anchor_dates[c] for c in main_inc)
                res = hub_chain.daily_bars(main_inc, batch_start, official_latest_date)
                all_bars.update(res.bars)
                all_failed.update(res.failed)
                all_sources.update(res.source_by_code)

            for old_dt, old_group in sorted(old_inc.items()):
                res_old = hub_chain.daily_bars(old_group, old_dt, official_latest_date)
                all_bars.update(res_old.bars)
                all_failed.update(res_old.failed)
                all_sources.update(res_old.source_by_code)

            for qcode in inc_codes:
                if qcode in all_failed:
                    failed_codes.add(qcode)
                    run_warnings.append(f"fetch_failed:{qcode}:{all_failed[qcode]}")
                    continue
                df_raw = all_bars.get(qcode)
                if df_raw is None or df_raw.empty:
                    # Stock might be suspended over the window; if patched rows existed, restore official_existing
                    official_existing = existing_official_frames[qcode]
                    staged_csvs[qcode] = official_existing
                    continue

                is_index = qcode == "SH000300"
                official_existing = existing_official_frames[qcode]
                anchor_date = anchor_dates[qcode]

                ok_anchor, anchor_err = _check_csi300_anchor_sanity(
                    qcode, official_existing, df_raw, is_index=is_index
                )
                if not ok_anchor:
                    failed_codes.add(qcode)
                    run_warnings.append(anchor_err)
                    print(f"[CSI300 Hub][警告] {anchor_err}", file=sys.stderr, flush=True)
                    continue

                new_raw = df_raw[df_raw["date"] > anchor_date]
                vol_ok, vol_err = _validate_volume_post_condition(new_raw, code=qcode, is_index=is_index)
                if not vol_ok:
                    failed_codes.add(qcode)
                    run_warnings.append(f"volume_postcondition_failed:{vol_err}")
                    print(f"[CSI300 Hub][警告] {vol_err}", file=sys.stderr, flush=True)
                    continue

                anchor_row = official_existing.iloc[-1].to_dict()
                overlap_anchor = df_raw[df_raw["date"] == anchor_date]
                if not overlap_anchor.empty:
                    anchor_row["raw_close"] = float(overlap_anchor.iloc[0]["close"])
                eff_vm = _resolve_code_vwap_mode(anchor_row, vwap_mode=vwap_mode, is_index=is_index)
                new_hfq = adjust.extend_hfq_rows(df_raw, anchor_row, is_index=is_index, vwap_mode=eff_vm)
                if new_hfq.empty:
                    staged_csvs[qcode] = official_existing
                else:
                    merged = pd.concat([official_existing, new_hfq], ignore_index=True)
                    merged = merged.drop_duplicates(subset=["date"], keep="last").sort_values("date")
                    staged_csvs[qcode] = merged[CSI300_CSV_COLUMNS].reset_index(drop=True)
                    inc_updated_count += 1
                    src = all_sources.get(qcode)
                    if src:
                        for d in new_hfq["date"].astype(str):
                            sources_by_date[d] = src

        if bars_available and needs_seed:
            seed_res = hub_chain.daily_bars(needs_seed, start_history, official_latest_date or target_date)
            for qcode in needs_seed:
                if qcode in seed_res.failed:
                    failed_codes.add(qcode)
                    run_warnings.append(f"seed_failed:{qcode}:{seed_res.failed[qcode]}")
                    continue
                df_raw = seed_res.bars.get(qcode)
                if df_raw is None or df_raw.empty:
                    continue
                is_index = qcode == "SH000300"
                vol_ok, vol_err = _validate_volume_post_condition(df_raw, code=qcode, is_index=is_index)
                if not vol_ok:
                    failed_codes.add(qcode)
                    run_warnings.append(f"seed_volume_failed:{vol_err}")
                    continue
                eff_vm = "hfq" if (vwap_mode == "hfq" and not is_index) else "raw"
                seeded_df = adjust.extend_hfq_rows(df_raw, anchor_row=None, is_index=is_index, vwap_mode=eff_vm)
                if not seeded_df.empty:
                    staged_csvs[qcode] = seeded_df[CSI300_CSV_COLUMNS].reset_index(drop=True)
                    full_refetch_count += 1
                    seeded_codes.append(qcode)

        # 5. Snapshots (for latest_quotes + optional same-day provisional patch with RAW vwap!)
        remaining_patched: set[str] = (
            {d for d in patched_set if d > official_latest_date}
            if (bars_available and not failed_codes)
            else set(patched_set)
        )
        tencent_patched_today = False
        tencent_patched_stocks = 0
        latest_quotes: dict[str, dict[str, Any]] = {}
        idx_snap: Snapshot | None = None
        snapshot_error = ""

        if allow_snapshot_patch:
            try:
                snaps = hub_chain.snapshots(codes_to_update)
            except Exception as exc:
                snaps = {}
                snapshot_error = str(exc)
                run_warnings.append(f"snapshot_fetch_failed:{snapshot_error}")
            latest_quotes = {c: s.to_legacy_quote() for c, s in snaps.items()}
            idx_snap = snaps.get("SH000300")

            if (
                idx_snap is not None
                and idx_snap.date == target_date
                and idx_snap.is_post_close
                and idx_snap.volume > 0
                and idx_snap.close > 0
                and idx_snap.preclose > 0
                and official_latest_date < target_date
            ):
                # Anchor index continuity on last written bar strictly < target_date
                idx_hist = staged_csvs.get("SH000300")
                if idx_hist is None and idx_csv.exists():
                    idx_hist = pd.read_csv(idx_csv)
                if idx_hist is not None and not idx_hist.empty:
                    prev_idx_rows = idx_hist[idx_hist["date"] < target_date]
                    if not prev_idx_rows.empty:
                        prev_idx_close = float(prev_idx_rows["close"].iloc[-1])
                        if (
                            abs(prev_idx_close - idx_snap.preclose) / max(prev_idx_close, 1e-6)
                            > INDEX_CONTINUITY_TOLERANCE
                        ):
                            snapshot_error = (
                                f"SH000300 continuity mismatch: store={prev_idx_close:.2f} vs "
                                f"snapshot preclose={idx_snap.preclose:.2f}"
                            )
                            run_warnings.append(f"snapshot_continuity_failed:{snapshot_error}")
                            print(
                                f"[CSI300 Hub][警告] 沪深300 上一收盘价 ({prev_idx_close:.2f}) 与快照昨收 "
                                f"({idx_snap.preclose:.2f}) 偏差较大，暂跳过当日补齐。",
                                file=sys.stderr,
                            )
                        else:
                            for qcode in codes_to_update:
                                snap = snaps.get(qcode)
                                if (
                                    snap is None
                                    or snap.date != target_date
                                    or not snap.is_post_close
                                    or snap.volume <= 0
                                    or snap.close <= 0
                                    or snap.preclose <= 0
                                ):
                                    continue
                                hist = staged_csvs.get(qcode)
                                if hist is None:
                                    out_csv = csv_dir / f"{qcode}.csv"
                                    if not out_csv.exists():
                                        continue
                                    hist = pd.read_csv(out_csv)
                                prev_rows = hist[hist["date"] < target_date]
                                if prev_rows.empty:
                                    continue
                                bar_df = _snapshot_to_raw_df(snap)
                                is_index = qcode == "SH000300"
                                vol_ok, vol_err = _validate_volume_post_condition(
                                    bar_df, code=qcode, is_index=is_index
                                )
                                if not vol_ok:
                                    run_warnings.append(f"snapshot_volume_failed:{vol_err}")
                                    continue
                                anchor_row = prev_rows.iloc[-1].to_dict()
                                anchor_row["raw_close"] = float(snap.preclose)
                                eff_vm = _resolve_code_vwap_mode(anchor_row, vwap_mode=vwap_mode, is_index=is_index)
                                new_row = adjust.extend_hfq_rows(bar_df, anchor_row, is_index=is_index, vwap_mode=eff_vm)
                                if new_row.empty:
                                    continue
                                merged = pd.concat([prev_rows, new_row], ignore_index=True)
                                merged = merged.drop_duplicates(subset=["date"], keep="last").sort_values("date")
                                staged_csvs[qcode] = merged[CSI300_CSV_COLUMNS].reset_index(drop=True)
                                tencent_patched_stocks += 1

                            if tencent_patched_stocks > 0:
                                tencent_patched_today = True
                                remaining_patched.add(target_date)
                                sources_by_date[target_date] = "snapshot"

        if not bars_available:
            idx_cur = staged_csvs.get("SH000300")
            if idx_cur is None and idx_csv.exists():
                idx_cur = pd.read_csv(idx_csv)
            idx_local_latest = str(idx_cur["date"].iloc[-1]) if (idx_cur is not None and not idx_cur.empty) else ""
            if idx_local_latest < target_date and not tencent_patched_today:
                snap_date = idx_snap.date if idx_snap is not None else None
                raise RuntimeError(
                    f"数据源不可用且快照行情未能补齐今日({target_date})数据"
                    f"（快照指数日期={snap_date or '空'}，本地最新={idx_local_latest}，"
                    f"Bars={bars_error}，Snapshot={snapshot_error or '无有效收盘快照'}）"
                )

        # 6. Atomic commit (meta marker -> CSVs -> dump_all -> instruments -> names -> meta finalize)
        new_chain_warnings = hub_chain.warnings[chain_warn_start:]
        all_run_warnings = list(new_chain_warnings) + run_warnings

        meta["commit_in_progress"] = {
            "target": target_date,
            "started_at": cn_now().isoformat(timespec="seconds"),
            "codes": len(staged_csvs),
        }
        hub_io.save_json_atomic(patch_meta_path, meta)

        for qcode, df_out in staged_csvs.items():
            hub_io.write_csv_atomic(csv_dir / f"{qcode}.csv", df_out)

        if run_dump:
            dump_script = repo_root / "scripts" / "dump_bin.py"
            subprocess.run(
                [
                    sys.executable,
                    str(dump_script),
                    "dump_all",
                    "--data_path",
                    str(csv_dir),
                    "--qlib_dir",
                    str(qlib_dir),
                    "--freq",
                    "day",
                    "--date_field_name",
                    "date",
                    "--include_fields",
                    "open,high,low,close,volume,vwap,factor",
                ],
                check=True,
                timeout=600,
                stdout=subprocess.DEVNULL,
            )

        if run_dump:
            cal_dates = hub_io.read_calendar(qlib_dir)
            latest_cal_date = cal_dates[-1] if cal_dates else official_latest_date
        else:
            idx_final_df = staged_csvs.get("SH000300")
            if idx_final_df is None and idx_csv.exists():
                idx_final_df = pd.read_csv(idx_csv)
            if idx_final_df is not None and not idx_final_df.empty:
                idx_dates = idx_final_df["date"].astype(str).tolist()
                latest_cal_date = idx_dates[-1]
                hub_io.write_calendar(qlib_dir, idx_dates)
            else:
                cal_dates = hub_io.read_calendar(qlib_dir)
                latest_cal_date = cal_dates[-1] if cal_dates else official_latest_date

        active_set = set(current_qcodes)
        _update_csi300_instruments(qlib_dir, csv_dir, active_set, latest_cal_date)
        hub_io.save_json_atomic(names_path, stock_names)

        final_official_end = official_latest_date if (bars_available and not failed_codes) else prev_official_index_date
        meta.pop("commit_in_progress", None)
        meta["dates"] = sorted(remaining_patched)
        meta["hub_version"] = HUB_VERSION
        existing_sources = dict(meta.get("sources") or {})
        existing_sources.update(sources_by_date)
        meta["sources"] = existing_sources
        existing_warnings = list(meta.get("warnings") or [])
        meta["warnings"] = (existing_warnings + all_run_warnings)[-MAX_META_WARNINGS:]
        meta["last_run"] = cn_now().isoformat(timespec="seconds")
        existing_seeded = list(meta.get("seeded_codes") or [])
        meta["seeded_codes"] = sorted(set(existing_seeded) | set(seeded_codes))
        meta["constituents_asof"] = constituents.asof
        hub_io.save_json_atomic(patch_meta_path, meta)

        return {
            "latest_date": latest_cal_date,
            "official_end_date": final_official_end,
            "baostock_latest_date": final_official_end,
            "tencent_patched_today": tencent_patched_today,
            "tencent_patched_stocks": tencent_patched_stocks,
            "inc_updated_count": inc_updated_count,
            "full_refetch_count": full_refetch_count,
            "active_count": len(active_set),
            "latest_quotes": latest_quotes,
            "constituents_source": constituents.source,
            "constituents_asof": constituents.asof,
            "constituents_stale": constituents.stale,
            "providers": providers_list,
            "warnings": all_run_warnings,
        }
