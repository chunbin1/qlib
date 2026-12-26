"""Bitemporal Point-In-Time (PIT) anti-leakage engine for ``cn_data_hub`` v2.

Enforces three physical anti-cheat invariants:
  1. **Strict NextOpen Event Causality**: ``pit_asof_join(..., strict_lt=True)`` guarantees
     ``first_notice_ts < trade_date`` (zero ``NOTICE_DATE >= trade_date`` same-day or future leakage)
     while preserving historical disclosures across later restatements (zero restatement overwrite).
  2. **Bitemporal Interval Membership**: ``resolve_interval_membership`` resolves ``(code, valid_from,
     valid_to, known_from)`` intervals at any historical ``(trade_date, as_of)``.
  3. **Static-Snapshot Guard**: ``guard_static_snapshot`` / ``query_static_snapshot`` immediately
     raises :class:`LookAheadLeakError` whenever a static snapshot tagged ``valid_from = D`` is
     queried at ``as_of < D`` (or over a window starting before ``D``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from cn_data_hub import io as hub_io
from .contract import LookAheadLeakError


# ---------------------------------------------------------------------------
# Timestamp & Statutory Disclosure Helpers
# ---------------------------------------------------------------------------
def normalize_pit_timestamp(val: Any) -> pd.Timestamp:
    """Convert date/timestamp input to timezone-naive ``pd.Timestamp``."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        raise ValueError(f"Invalid null PIT timestamp: {val!r}")
    ts = pd.Timestamp(val)
    if pd.isna(ts):
        raise ValueError(f"Invalid NaT PIT timestamp: {val!r}")
    if ts.tzinfo is not None:
        ts = ts.tz_localize(None)
    return ts


def statutory_pit_deadline(quarter_or_report_date: Any) -> pd.Timestamp:
    """Return statutory A-share financial report disclosure deadline for ``YYYYMMDD`` or report date.

    - Q1 (``03-31``): ``YYYY-05-01``
    - Q2 (``06-30``): ``YYYY-09-01``
    - Q3 (``09-30``): ``YYYY-11-01``
    - Q4 / Annual (``12-31``): ``(YYYY+1)-05-01``
    """
    s = str(quarter_or_report_date).strip()
    digits = "".join(ch for ch in s[:10] if ch.isdigit())
    if len(digits) < 8:
        ts = normalize_pit_timestamp(quarter_or_report_date)
        digits = ts.strftime("%Y%m%d")
    yr = int(digits[:4])
    mmdd = digits[4:8]
    if mmdd == "0331":
        return pd.Timestamp(f"{yr}-05-01")
    if mmdd == "0630":
        return pd.Timestamp(f"{yr}-09-01")
    if mmdd == "0930":
        return pd.Timestamp(f"{yr}-11-01")
    if mmdd == "1231":
        return pd.Timestamp(f"{yr + 1}-05-01")
    raise ValueError(f"Unrecognized fiscal quarter end {quarter_or_report_date!r}")


# ---------------------------------------------------------------------------
# Static-Snapshot Anti-Leakage Guard
# ---------------------------------------------------------------------------
def guard_static_snapshot(
    as_of: Any,
    valid_from: Any,
    *,
    dataset_name: str = "static_snapshot",
) -> None:
    """Raise :class:`LookAheadLeakError` if ``as_of < valid_from`` on a static snapshot."""
    vf_ts = normalize_pit_timestamp(valid_from)
    if as_of is None:
        raise LookAheadLeakError(
            f"Look-ahead leak blocked on {dataset_name!r}: static snapshot tagged "
            f"valid_from={vf_ts.strftime('%Y-%m-%d')} cannot be queried without an explicit as_of >= valid_from",
            dataset=dataset_name,
            as_of=None,
            valid_from=vf_ts.strftime("%Y-%m-%d"),
        )
    ao_ts = normalize_pit_timestamp(as_of)
    if ao_ts < vf_ts:
        raise LookAheadLeakError(
            f"Look-ahead leak blocked on {dataset_name!r}: queried at as_of={ao_ts.strftime('%Y-%m-%d')} "
            f"before static snapshot valid_from={vf_ts.strftime('%Y-%m-%d')}",
            dataset=dataset_name,
            as_of=ao_ts.strftime("%Y-%m-%d"),
            valid_from=vf_ts.strftime("%Y-%m-%d"),
        )


def guard_query_window(
    *,
    valid_from: Any,
    start: Any = None,
    end: Any = None,
    as_of: Any = None,
    dataset_name: str = "static_snapshot",
) -> None:
    """Validate a query range ``[start, end]`` and/or ``as_of`` against a static snapshot's ``valid_from``."""
    vf_ts = normalize_pit_timestamp(valid_from)
    if start is None and end is None and as_of is None:
        raise LookAheadLeakError(
            f"Look-ahead leak blocked on {dataset_name!r}: unbounded historical query against "
            f"static snapshot valid_from={vf_ts.strftime('%Y-%m-%d')}",
            dataset=dataset_name,
            as_of=None,
            valid_from=vf_ts.strftime("%Y-%m-%d"),
        )
    for label, bound in (("as_of", as_of), ("start", start), ("end", end)):
        if bound is not None:
            b_ts = normalize_pit_timestamp(bound)
            if b_ts < vf_ts:
                raise LookAheadLeakError(
                    f"Look-ahead leak blocked on {dataset_name!r}: query {label}={b_ts.strftime('%Y-%m-%d')} "
                    f"is earlier than static snapshot valid_from={vf_ts.strftime('%Y-%m-%d')}",
                    dataset=dataset_name,
                    as_of=b_ts.strftime("%Y-%m-%d"),
                    valid_from=vf_ts.strftime("%Y-%m-%d"),
                )


def tag_static_snapshot(
    df: pd.DataFrame,
    *,
    valid_from: Any,
    dataset_name: str = "static_snapshot",
) -> pd.DataFrame:
    """Attach static-snapshot ``valid_from`` metadata to ``df.attrs`` for downstream PIT guards."""
    vf_ts = normalize_pit_timestamp(valid_from)
    out = df.copy()
    out.attrs["is_static_snapshot"] = True
    out.attrs["valid_from"] = vf_ts.strftime("%Y-%m-%d")
    out.attrs["dataset_name"] = str(dataset_name)
    return out


def query_static_snapshot(
    df: pd.DataFrame,
    *,
    as_of: Any = None,
    start: Any = None,
    end: Any = None,
    valid_from: Any = None,
    dataset_name: str | None = None,
) -> pd.DataFrame:
    """Return ``df`` only if ``as_of`` / ``[start, end]`` satisfies the static snapshot's ``valid_from``."""
    eff_name = dataset_name or str(df.attrs.get("dataset_name") or "static_snapshot")
    eff_vf = valid_from
    if eff_vf is None:
        eff_vf = df.attrs.get("valid_from")
    if eff_vf is None and "valid_from" in df.columns and len(df) > 0:
        if "is_static_snapshot" in df.columns and bool(df["is_static_snapshot"].any()):
            eff_vf = df["valid_from"].max()
        elif df.attrs.get("is_static_snapshot"):
            eff_vf = df["valid_from"].max()
    if eff_vf is None:
        raise ValueError(f"Static snapshot {eff_name!r} has no valid_from metadata")

    if start is not None or end is not None:
        guard_query_window(valid_from=eff_vf, start=start, end=end, as_of=as_of, dataset_name=eff_name)
    else:
        guard_static_snapshot(as_of, eff_vf, dataset_name=eff_name)
    return df.copy()


def check_registered_static_snapshot(
    dataset_name: str,
    *,
    meta_path: Path | str,
    as_of: Any = None,
    start: Any = None,
    end: Any = None,
) -> None:
    """Check ``static_snapshots_meta.json`` registry; raise :class:`LookAheadLeakError` if violated."""
    reg = hub_io.load_json(meta_path, default={})
    datasets = reg.get("datasets", reg) if isinstance(reg, dict) else {}
    entry = datasets.get(dataset_name) if isinstance(datasets, dict) else None
    if not isinstance(entry, Mapping):
        return
    if not entry.get("is_static_snapshot", True):
        return
    vf = entry.get("valid_from")
    if vf is None:
        return
    if start is not None or end is not None:
        guard_query_window(valid_from=vf, start=start, end=end, as_of=as_of, dataset_name=dataset_name)
    else:
        guard_static_snapshot(as_of, vf, dataset_name=dataset_name)


# ---------------------------------------------------------------------------
# Strictly Causal Bitemporal PIT ASOF Join (Zero Restatement Overwrite)
# ---------------------------------------------------------------------------
def _build_code_causal_frontier(
    know_ns: np.ndarray,
    period_ns: np.ndarray | None,
    row_indices: np.ndarray,
    *,
    allow_restatement: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Build monotonically ordered ``(frontier_know_ns, winning_event_row_idx)`` for one instrument.

    Events are processed in chronological ``know_ns`` order. When ``period_ns`` is supplied
    (e.g. ``report_date``), only events for ``period >= best_period_so_far`` can advance the
    active snapshot, preventing late old-year annual filings from clobbering an already-disclosed
    newer Q1 report while keeping pre-restatement dates strictly mapped to the initial disclosure.
    """
    if period_ns is not None:
        order = np.lexsort((period_ns, know_ns))
    else:
        order = np.argsort(know_ns, kind="mergesort")

    s_know = know_ns[order]
    s_rows = row_indices[order]
    s_period = period_ns[order] if period_ns is not None else None

    f_know: list[int] = []
    f_idx: list[int] = []

    best_period = np.iinfo(np.int64).min
    best_row = -1
    n = len(s_know)
    i = 0
    while i < n:
        kt = int(s_know[i])
        j = i
        while j < n and int(s_know[j]) == kt:
            r_idx = int(s_rows[j])
            if s_period is not None:
                pv = int(s_period[j])
                if pv > best_period:
                    best_period = pv
                    best_row = r_idx
                elif pv == best_period and allow_restatement:
                    best_row = r_idx
            else:
                best_row = r_idx
            j += 1
        if best_row >= 0:
            if not f_idx or f_idx[-1] != best_row:
                f_know.append(kt)
                f_idx.append(best_row)
        i = j

    return np.asarray(f_know, dtype=np.int64), np.asarray(f_idx, dtype=np.int64)


def pit_asof_join(
    events_df: pd.DataFrame,
    calendar_dates: Sequence[Any] | pd.DatetimeIndex | pd.Series | pd.DataFrame,
    know_col: str = "first_notice_ts_safe",
    strict_lt: bool = True,
    *,
    code_col: str = "code",
    period_col: str | None = "report_date",
    allow_restatement: bool = True,
    codes: Sequence[str] | None = None,
    value_cols: Sequence[str] | None = None,
    exec_timing: str | None = None,
) -> pd.DataFrame:
    """Strictly causal bitemporal ASOF join from ``events_df`` onto trading ``calendar_dates``.

    Parameters
    ----------
    events_df:
        Bitemporal event ledger containing at least ``code_col`` and ``know_col``.
        If ``events_df`` is tagged as a static snapshot, raises :class:`LookAheadLeakError`
        when queried before its ``valid_from``.
    calendar_dates:
        Either a 1D sequence / ``DatetimeIndex`` of trade dates (producing a Cartesian
        ``(date, code)`` frame sorted by ``(date, code)``) OR a left ``DataFrame`` containing
        ``date`` (and optionally ``code_col``), preserving left-frame rows and columns.
    know_col:
        Column recording when each event version first became known to the market
        (default ``"first_notice_ts"``).
    strict_lt:
        When ``True`` (default, mandatory for ``exec_timing="next_open"``), enforces
        ``know_ts < trade_date`` so any filing with ``NOTICE_DATE >= trade_date`` is
        strictly excluded on ``trade_date``.
    period_col:
        Optional fiscal period column (default ``"report_date"`` when present). Ensures
        out-of-order filings (e.g. Q1 filed before prior Q4) never regress to an older period.
    allow_restatement:
        When ``True`` (default bitemporal behavior), a restatement for the active period
        takes effect strictly after its own ``know_col`` while all earlier dates preserve
        the original pre-restatement values. When ``False``, even dates after the restatement
        keep the initial ``revision_seq == 0`` disclosure for that period.
    """
    if events_df is None:
        raise ValueError("events_df cannot be None")

    if exec_timing is not None and str(exec_timing).strip().lower() == "next_open":
        strict_lt = True

    if know_col not in events_df.columns:
        if know_col == "first_notice_ts_safe" and "first_notice_ts" in events_df.columns:
            know_col = "first_notice_ts"
        else:
            raise KeyError(f"events_df missing required knowledge timestamp column {know_col!r}")
    if code_col not in events_df.columns:
        raise KeyError(f"events_df missing required instrument column {code_col!r}")

    # Build left query table (track original index when left is a DataFrame with code_col)
    orig_left_index: pd.Index | None = None
    left_is_df = isinstance(calendar_dates, pd.DataFrame)
    if left_is_df:
        left_df = calendar_dates.copy()
        if "date" not in left_df.columns:
            raise KeyError("calendar_dates DataFrame must contain a 'date' column")
        left_df["date"] = pd.to_datetime(left_df["date"], errors="coerce").dt.tz_localize(None)
        if code_col not in left_df.columns:
            uniq_dates = pd.DatetimeIndex(sorted(left_df["date"].dropna().unique()))
            left_is_df = False
        else:
            orig_left_index = left_df.index
            left_df = left_df.reset_index(drop=True)
    if not left_is_df:
        if isinstance(calendar_dates, pd.DataFrame):
            raw_dates = calendar_dates["date"]
        else:
            raw_dates = calendar_dates
        uniq_dates = pd.DatetimeIndex(pd.to_datetime(list(raw_dates))).tz_localize(None)
        uniq_dates = uniq_dates.dropna().unique().sort_values()

    # Enforce static-snapshot guard if events_df carries static valid_from metadata
    if events_df.attrs.get("is_static_snapshot") and events_df.attrs.get("valid_from") is not None:
        q_dates = left_df["date"].dropna() if left_is_df else uniq_dates
        if len(q_dates) > 0:
            guard_query_window(
                valid_from=events_df.attrs["valid_from"],
                start=q_dates.min(),
                end=q_dates.max(),
                dataset_name=str(events_df.attrs.get("dataset_name") or "events_df"),
            )

    use_period = period_col if (period_col is not None and period_col in events_df.columns) else None
    if value_cols is not None:
        out_ev_cols = [c for c in value_cols if c in events_df.columns and c != code_col]
    else:
        out_ev_cols = [c for c in events_df.columns if c != code_col]

    # Prepare clean event table
    ev = events_df.copy()
    ev[know_col] = pd.to_datetime(ev[know_col], errors="coerce").dt.tz_localize(None)
    ev = ev.dropna(subset=[code_col, know_col]).reset_index(drop=True)
    ev[code_col] = ev[code_col].astype(str)
    if use_period is not None:
        ev[use_period] = pd.to_datetime(ev[use_period], errors="coerce").dt.tz_localize(None)

    if not left_is_df:
        if codes is not None:
            target_codes = [str(c) for c in codes]
        else:
            target_codes = sorted(ev[code_col].unique().tolist())
        n_d, n_c = len(uniq_dates), len(target_codes)
        if n_d == 0 or n_c == 0:
            empty_cols = ["date", code_col] + [c for c in out_ev_cols if c != "date"]
            return pd.DataFrame(columns=empty_cols)
        left_df = pd.DataFrame(
            {
                "date": np.repeat(uniq_dates.values, n_c),
                code_col: np.tile(np.asarray(target_codes, dtype=object), n_d),
            }
        )

    n_out = len(left_df)
    if n_out == 0 or ev.empty:
        out = left_df.copy()
        for c in out_ev_cols:
            if c not in out.columns:
                out[c] = pd.Series([np.nan] * n_out, dtype=events_df[c].dtype if c in events_df.columns else "float64")
        if orig_left_index is not None:
            out.index = orig_left_index
        return out

    know_ns_all = ev[know_col].values.astype("datetime64[ns]").astype(np.int64)
    if use_period is not None:
        # Replace NaT period with int64 min so valid report_dates always take precedence
        p_raw = ev[use_period].values.astype("datetime64[ns]").astype(np.int64)
        period_ns_all: np.ndarray | None = p_raw
    else:
        period_ns_all = None

    # Build per-code frontiers once (use .indices for positional 0-based arrays)
    frontiers: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for code_val, grp_pos in ev.groupby(code_col, sort=False).indices.items():
        idx_arr = np.asarray(grp_pos, dtype=np.int64)
        p_sub = period_ns_all[idx_arr] if period_ns_all is not None else None
        fk, fi = _build_code_causal_frontier(
            know_ns_all[idx_arr],
            p_sub,
            idx_arr,
            allow_restatement=allow_restatement,
        )
        if len(fk) > 0:
            frontiers[str(code_val)] = (fk, fi)

    # Match every left row in O(log K) vectorized per code (use .indices for positional indices)
    matched_idx = np.full(n_out, -1, dtype=np.int64)
    q_date_valid = left_df["date"].notna().values
    q_date_ns = left_df["date"].values.astype("datetime64[ns]").astype(np.int64)
    side = "left" if strict_lt else "right"

    for code_val, q_pos in left_df.groupby(code_col, sort=False).indices.items():
        fr = frontiers.get(str(code_val))
        if fr is None:
            continue
        fk, fi = fr
        pos_arr = np.asarray(q_pos, dtype=np.int64)
        pos_arr = pos_arr[q_date_valid[pos_arr]]
        if len(pos_arr) == 0:
            continue
        step = np.searchsorted(fk, q_date_ns[pos_arr], side=side) - 1
        valid = step >= 0
        if np.any(valid):
            matched_idx[pos_arr[valid]] = fi[step[valid]]

    out = left_df.copy()
    has_match = matched_idx >= 0
    safe_idx = np.where(has_match, matched_idx, 0)

    for col in out_ev_cols:
        if col == "date" and "date" in out.columns:
            continue
        src = ev[col]
        dt = src.dtype
        gathered = src.values[safe_idx]
        if pd.api.types.is_datetime64_any_dtype(dt):
            arr = gathered.astype("datetime64[ns]").copy()
            arr[~has_match] = np.datetime64("NaT")
            out[col] = arr
        elif pd.api.types.is_float_dtype(dt):
            arr = gathered.astype(dt, copy=True)
            arr[~has_match] = np.nan
            out[col] = arr
        elif pd.api.types.is_integer_dtype(dt) or pd.api.types.is_bool_dtype(dt):
            ser = pd.Series(gathered, index=out.index)
            out[col] = ser.where(has_match, np.nan)
        else:
            arr = gathered.astype(object, copy=True)
            arr[~has_match] = None
            out[col] = arr

    if orig_left_index is not None:
        out.index = orig_left_index
    return out


# ---------------------------------------------------------------------------
# Append-Only Bitemporal Fundamental Ledger Maintenance
# ---------------------------------------------------------------------------
def append_bitemporal_events(
    existing_ledger: pd.DataFrame | None,
    incoming_events: pd.DataFrame,
    *,
    key_cols: Sequence[str] = ("code", "quarter"),
    know_col: str = "first_notice_ts",
    compare_cols: Sequence[str] = ("eps", "rev", "np", "bps", "roe", "ocf_ps", "gross_margin"),
    rel_tol: float = 1e-5,
) -> pd.DataFrame:
    """Append incoming disclosures to the bitemporal ledger with ZERO history overwrite.

    - Brand-new ``(code, quarter)`` keys are inserted with ``revision_seq = 0, is_restatement = False``.
    - Existing ``(code, quarter)`` keys NEVER have their ``revision_seq = 0`` row modified or
      their ``first_notice_ts`` overwritten by upstream ``UPDATE_DATE`` drift (+1yr comparative refresh).
    - Only if an incoming row has a strictly later ``know_col`` AND at least one ``compare_cols``
      metric genuinely changed beyond ``rel_tol`` is a new restatement row appended with
      ``revision_seq = prev_max + 1, is_restatement = True``.
    """
    if incoming_events is None or incoming_events.empty:
        return existing_ledger.copy() if existing_ledger is not None else pd.DataFrame()

    inc = incoming_events.copy()
    inc[know_col] = pd.to_datetime(inc[know_col], errors="coerce").dt.tz_localize(None)
    inc = inc.dropna(subset=list(key_cols) + [know_col]).reset_index(drop=True)

    if existing_ledger is None or existing_ledger.empty:
        if "revision_seq" not in inc.columns:
            inc["revision_seq"] = np.int16(0)
        if "is_restatement" not in inc.columns:
            inc["is_restatement"] = False
        return inc.sort_values(list(key_cols) + ["revision_seq", know_col]).reset_index(drop=True)

    base = existing_ledger.copy()
    base[know_col] = pd.to_datetime(base[know_col], errors="coerce").dt.tz_localize(None)
    if "revision_seq" not in base.columns:
        base["revision_seq"] = np.int16(0)
    if "is_restatement" not in base.columns:
        base["is_restatement"] = base["revision_seq"] > 0

    check_cols = [c for c in compare_cols if c in base.columns and c in inc.columns]

    # Index latest revision per key in existing ledger
    base_sorted = base.sort_values(list(key_cols) + ["revision_seq", know_col], kind="mergesort")
    latest_by_key: dict[tuple[Any, ...], pd.Series] = {}
    for _, row in base_sorted.iterrows():
        k = tuple(row[c] for c in key_cols)
        latest_by_key[k] = row

    new_rows: list[dict[str, Any]] = []
    for _, row in inc.iterrows():
        k = tuple(row[c] for c in key_cols)
        prev = latest_by_key.get(k)
        if prev is None:
            rec = row.to_dict()
            rec["revision_seq"] = np.int16(0)
            rec["is_restatement"] = False
            new_rows.append(rec)
            latest_by_key[k] = pd.Series(rec)
            continue

        inc_ts = row[know_col]
        prev_ts = prev[know_col]
        if pd.isna(inc_ts) or (pd.notna(prev_ts) and inc_ts <= prev_ts):
            # Never back-date or overwrite existing disclosure
            continue

        # Check if any financial value actually changed (vs EastMoney +1yr comparative UPDATE_DATE bump)
        changed = False
        for c in check_cols:
            v_old = prev.get(c)
            v_new = row.get(c)
            old_na = pd.isna(v_old)
            new_na = pd.isna(v_new)
            if old_na and new_na:
                continue
            if old_na != new_na:
                if not new_na:
                    changed = True
                    break
                continue
            f_old, f_new = float(v_old), float(v_new)
            scale = max(abs(f_old), abs(f_new), 1.0)
            if abs(f_new - f_old) / scale > rel_tol:
                changed = True
                break

        if changed:
            rec = row.to_dict()
            rec["revision_seq"] = np.int16(int(prev["revision_seq"]) + 1)
            rec["is_restatement"] = True
            new_rows.append(rec)
            latest_by_key[k] = pd.Series(rec)

    if not new_rows:
        return base

    add_df = pd.DataFrame(new_rows)
    for col in base.columns:
        if col not in add_df.columns:
            add_df[col] = np.nan
    merged = pd.concat([base, add_df[base.columns]], ignore_index=True)
    merged["revision_seq"] = merged["revision_seq"].astype(np.int16)
    merged["is_restatement"] = merged["is_restatement"].astype(bool)
    return merged.sort_values(list(key_cols) + ["revision_seq", know_col], kind="mergesort").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Bitemporal Interval Membership Resolver: (code, valid_from, valid_to, known_from)
# ---------------------------------------------------------------------------
def resolve_interval_membership(
    intervals_df: pd.DataFrame,
    query_dates: Sequence[Any] | pd.DatetimeIndex | pd.Series,
    *,
    as_of: Any = None,
    codes: Sequence[str] | None = None,
    strict_know_lt: bool = False,
    return_panel: bool = False,
) -> pd.DataFrame:
    """Resolve active ``(code, valid_from, valid_to, known_from)`` memberships at ``query_dates``.

    - If ``intervals_df`` is tagged as a static snapshot, checks :func:`guard_query_window` first
      and raises :class:`LookAheadLeakError` if any queried date precedes ``valid_from``.
    - An interval is active on ``trade_date`` (observed at ``eff_as_of = as_of or trade_date``) iff:
      ``valid_from <= trade_date <= valid_to`` (open-ended when ``valid_to`` is NaT) AND
      ``known_from < eff_as_of`` (when ``strict_know_lt=True``) or ``known_from <= eff_as_of``.
    """
    required = {"code", "valid_from"}
    missing = required - set(intervals_df.columns)
    if missing:
        raise KeyError(f"intervals_df missing required columns: {sorted(missing)}")

    q_idx = pd.DatetimeIndex(pd.to_datetime(list(query_dates))).tz_localize(None)
    q_idx = q_idx.dropna().unique().sort_values()

    if intervals_df.attrs.get("is_static_snapshot") and intervals_df.attrs.get("valid_from") is not None:
        guard_query_window(
            valid_from=intervals_df.attrs["valid_from"],
            start=(q_idx.min() if len(q_idx) else None),
            end=(q_idx.max() if len(q_idx) else None),
            as_of=as_of,
            dataset_name=str(intervals_df.attrs.get("dataset_name") or "static_intervals"),
        )

    if len(q_idx) == 0 or intervals_df.empty:
        if return_panel:
            cols = list(codes) if codes is not None else []
            return pd.DataFrame(False, index=q_idx, columns=cols, dtype=bool)
        return pd.DataFrame(columns=["date", "code"])

    iv = intervals_df.copy()
    iv["code"] = iv["code"].astype(str)
    if codes is not None:
        code_set = {str(c) for c in codes}
        iv = iv[iv["code"].isin(code_set)]

    vf = pd.to_datetime(iv["valid_from"], errors="coerce").dt.tz_localize(None)
    if "valid_to" in iv.columns:
        vt = pd.to_datetime(iv["valid_to"], errors="coerce").dt.tz_localize(None)
    else:
        vt = pd.Series(pd.NaT, index=iv.index, dtype="datetime64[ns]")
    if "known_from" in iv.columns:
        kf = pd.to_datetime(iv["known_from"], errors="coerce").dt.tz_localize(None).fillna(vf)
    else:
        kf = vf.copy()

    valid_rows = vf.notna()
    iv = iv.loc[valid_rows].reset_index(drop=True)
    vf_ns = vf.loc[valid_rows].values.astype("datetime64[ns]").astype(np.int64)
    vt_raw = vt.loc[valid_rows]
    vt_ns = np.where(
        vt_raw.notna().values,
        vt_raw.fillna(pd.Timestamp("2262-04-11")).values.astype("datetime64[ns]").astype(np.int64),
        np.iinfo(np.int64).max,
    )
    kf_ns = kf.loc[valid_rows].values.astype("datetime64[ns]").astype(np.int64)
    iv_codes = iv["code"].values

    q_ns = q_idx.values.astype("datetime64[ns]").astype(np.int64)
    if as_of is not None:
        ao_ns_scalar = normalize_pit_timestamp(as_of).to_datetime64().astype("datetime64[ns]").astype(np.int64)
        ao_ns = np.full(len(q_ns), ao_ns_scalar, dtype=np.int64)
    else:
        ao_ns = q_ns

    # Broadcast [n_dates, n_intervals] — fast & exact for ~1k-10k intervals
    active = (vf_ns[None, :] <= q_ns[:, None]) & (q_ns[:, None] <= vt_ns[None, :])
    if strict_know_lt:
        known_ok = kf_ns[None, :] < ao_ns[:, None]
    else:
        known_ok = kf_ns[None, :] <= ao_ns[:, None]
    mask = active & known_ok

    if return_panel:
        panel_codes = [str(c) for c in codes] if codes is not None else sorted(pd.unique(iv_codes).tolist())
        code_to_col = {c: j for j, c in enumerate(panel_codes)}
        panel = np.zeros((len(q_idx), len(panel_codes)), dtype=bool)
        d_idx, i_idx = np.where(mask)
        for d_i, iv_i in zip(d_idx, i_idx):
            c_j = code_to_col.get(str(iv_codes[iv_i]))
            if c_j is not None:
                panel[d_i, c_j] = True
        out_panel = pd.DataFrame(panel, index=q_idx, columns=panel_codes, dtype=bool)
        out_panel.index.name = "date"
        return out_panel

    d_idx, i_idx = np.where(mask)
    if len(d_idx) == 0:
        return pd.DataFrame({"date": pd.Series(dtype="datetime64[ns]"), "code": pd.Series(dtype="object")})
    out = pd.DataFrame(
        {
            "date": q_idx.values[d_idx],
            "code": iv_codes[i_idx],
        }
    )
    return out.drop_duplicates(subset=["date", "code"]).sort_values(["date", "code"]).reset_index(drop=True)


def codes_active_on(
    intervals_df: pd.DataFrame,
    trade_date: Any,
    *,
    as_of: Any = None,
    strict_know_lt: bool = False,
) -> list[str]:
    """Return sorted list of instrument codes active in ``intervals_df`` on ``trade_date``."""
    df = resolve_interval_membership(
        intervals_df,
        [trade_date],
        as_of=as_of,
        strict_know_lt=strict_know_lt,
        return_panel=False,
    )
    return sorted(df["code"].astype(str).unique().tolist()) if not df.empty else []
