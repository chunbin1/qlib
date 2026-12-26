"""Price-adjustment math: ex-rights reference price, legacy-identical qlib normalisation, hfq chain.

Invariants (see design §4.4): multiplicative continuity, no history rewrite, raw vwap for csi300.
"""

from __future__ import annotations

import math
from decimal import ROUND_HALF_UP, Decimal
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

from .codes import board, is_index, limit_pct

HFQ_COLUMNS = ("date", "open", "high", "low", "close", "volume", "vwap", "factor")
_CORP_PRECLOSE_SOURCES = ("exchange", "corp_action", "qfq_fallback")


def round_half_up(x: float, nd: int = 2) -> float:
    """Exchange-style half-up rounding (``round_half_up(0.125, 2) == 0.13``)."""
    q = Decimal(1).scaleb(-nd)
    return float(Decimal(repr(float(x))).quantize(q, rounding=ROUND_HALF_UP))


def ex_rights_preclose(
    prev_close: float,
    div_ps: float = 0.0,
    bonus_ps: float = 0.0,
    rights_ps: float = 0.0,
    rights_px: float = 0.0,
) -> float | None:
    """Ex-rights reference price: ``(prev - div + rights_px*rights_ps) / (1 + bonus + rights)`` half-up 0.01."""
    try:
        pc = float(prev_close)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(pc) and pc > 0):
        return None
    div_ps, bonus_ps = float(div_ps or 0.0), float(bonus_ps or 0.0)
    rights_ps, rights_px = float(rights_ps or 0.0), float(rights_px or 0.0)
    denom = 1.0 + bonus_ps + rights_ps
    if denom <= 0:
        return None
    pre = (pc - div_ps + rights_px * rights_ps) / denom
    if not (math.isfinite(pre) and pre > 0):
        return None
    out = round_half_up(pre, 2)
    return out if out > 0 else None


def _actions_by_date(actions: Any) -> dict[str, dict[str, float]]:
    """Normalise actions to ``{ex_date: {div_ps, bonus_ps, rights_ps, rights_px}}`` summing same-date events.

    Accepted keys per event: ``ex_date``; ``div_ps|div_per_share|dividend_per_share``;
    ``bonus_ps|bonus_per_share|per_share_bonus``; ``rights_ps|rights_per_share|allotment_ratio``;
    ``rights_px|rights_price|allotment_price`` (rights price of summed events: ratio-weighted).
    """
    if actions is None:
        return {}
    if isinstance(actions, pd.DataFrame):
        events: Iterable[Mapping[str, Any]] = actions.to_dict("records")
    else:
        events = actions

    def pick(ev: Mapping[str, Any], *names: str) -> float:
        for n in names:
            v = ev.get(n)
            if v is None:
                continue
            try:
                f = float(v)
            except (TypeError, ValueError):
                continue
            if math.isfinite(f):
                return f
        return 0.0

    acc: dict[str, dict[str, float]] = {}
    for ev in events:
        d = str(ev.get("ex_date", "")).strip()
        if not d:
            continue
        a = acc.setdefault(d, {"div_ps": 0.0, "bonus_ps": 0.0, "rights_ps": 0.0, "_rights_notional": 0.0})
        r_ps = pick(ev, "rights_ps", "rights_per_share", "allotment_ratio")
        r_px = pick(ev, "rights_px", "rights_price", "allotment_price")
        a["div_ps"] += pick(ev, "div_ps", "div_per_share", "dividend_per_share")
        a["bonus_ps"] += pick(ev, "bonus_ps", "bonus_per_share", "per_share_bonus")
        a["rights_ps"] += r_ps
        a["_rights_notional"] += r_ps * r_px
    out: dict[str, dict[str, float]] = {}
    for d, a in acc.items():
        rps = a["rights_ps"]
        out[d] = {
            "div_ps": a["div_ps"],
            "bonus_ps": a["bonus_ps"],
            "rights_ps": rps,
            "rights_px": (a["_rights_notional"] / rps) if rps > 0 else 0.0,
        }
    return out


def derive_preclose(
    rows: pd.DataFrame,
    actions: Any = None,
    *,
    prev_close_seed: float | None = None,
) -> pd.DataFrame:
    """Fill missing ``preclose`` / ``preclose_source`` of raw bars (sorted by date).

    Rows that already carry a finite ``preclose`` are kept as-is. For others: ``prev_close`` is the
    previous row's close (``prev_close_seed`` for the first row). If a corporate action has an ex-date on the
    first trading row ``>= ex_date`` whose predecessor is ``< ex_date``, the ex-rights formula is applied
    (``corp_action``); otherwise ``prev_close``. The first row without any predecessor is ``NaN``/``ipo``.
    Raises ``ValueError`` when an action cannot produce a valid price (never guesses a factor).
    """
    out = rows.sort_values("date").reset_index(drop=True).copy()
    if out.empty:
        return out
    if "preclose" not in out.columns:
        out["preclose"] = np.nan
    if "preclose_source" not in out.columns:
        out["preclose_source"] = ""
    out["preclose"] = out["preclose"].astype("float64")
    out["preclose_source"] = out["preclose_source"].astype(object)

    by_date = _actions_by_date(actions)
    ex_dates = sorted(by_date)
    dates = out["date"].tolist()
    closes = out["close"].astype(float).tolist()

    # map each action to the first row date >= ex_date, requiring predecessor < ex_date
    row_action: dict[int, dict[str, float]] = {}
    for ex in ex_dates:
        idx = next((i for i, d in enumerate(dates) if d >= ex), None)
        if idx is None:
            continue
        prev_date_ok = (idx > 0 and dates[idx - 1] < ex) or (idx == 0 and prev_close_seed is not None and dates[0] == ex)
        if not prev_date_ok:
            continue
        cur = row_action.get(idx)
        if cur is None:
            row_action[idx] = dict(by_date[ex])
        else:  # two ex-dates mapping onto same resume row: sum
            for k in ("div_ps", "bonus_ps", "rights_ps"):
                cur[k] += by_date[ex][k]
            cur["rights_px"] = cur["rights_px"] or by_date[ex]["rights_px"]

    for i in range(len(out)):
        existing = out.at[i, "preclose"]
        if pd.notna(existing) and float(existing) > 0:
            if not str(out.at[i, "preclose_source"]):
                out.at[i, "preclose_source"] = "exchange"
            continue
        prev = closes[i - 1] if i > 0 else (float(prev_close_seed) if prev_close_seed is not None else None)
        if prev is None or not (math.isfinite(prev) and prev > 0):
            out.at[i, "preclose"] = np.nan
            out.at[i, "preclose_source"] = "ipo"
            continue
        act = row_action.get(i)
        if act is not None:
            pre = ex_rights_preclose(prev, act["div_ps"], act["bonus_ps"], act["rights_ps"], act["rights_px"])
            if pre is None:
                raise ValueError(f"unresolved corporate action on {dates[i]} (prev_close={prev})")
            out.at[i, "preclose"] = pre
            out.at[i, "preclose_source"] = "corp_action"
        else:
            out.at[i, "preclose"] = prev
            out.at[i, "preclose_source"] = "prev_close"
    if "pctChg" in out.columns:
        derived = (out["close"] / out["preclose"] - 1.0) * 100.0
        out["pctChg"] = out["pctChg"].where(out["pctChg"].notna(), derived.where(np.isfinite(derived)))
    return out


def detect_unannotated_split(
    bars: pd.DataFrame,
    code: str,
    *,
    ipo_skip_days: int = 5,
    margin: float = 0.02,
) -> list[str]:
    """Return dates whose move vs the reference price exceeds the board limit (+margin) with no explanation.

    Reference = ``preclose`` when finite, else previous close. Because a correctly derived ex-rights
    ``preclose`` already absorbs a split/bonus, only unannotated ones (preclose == prev_close) get flagged.
    The first ``ipo_skip_days`` bars of a frame starting on an IPO day (preclose source ``ipo``) are skipped.
    Indices are never flagged. Uses the non-ST limit, so ST names are never falsely flagged.
    """
    if bars is None or bars.empty or is_index(code):
        return []
    lim = limit_pct(code, is_st=False) / 100.0
    if board(code) == "bj":
        lim = 0.30
    lo, hi = 1.0 - lim - margin, 1.0 + lim + margin
    df = bars.sort_values("date").reset_index(drop=True)
    closes = df["close"].astype(float).tolist()
    dates = df["date"].tolist()
    pre = df["preclose"].astype(float).tolist() if "preclose" in df.columns else [np.nan] * len(df)
    src = df["preclose_source"].tolist() if "preclose_source" in df.columns else [""] * len(df)
    ipo_start = 0 if (len(df) and (src[0] == "ipo" or not math.isfinite(pre[0]))) else None
    flagged: list[str] = []
    for i in range(len(df)):
        if ipo_start is not None and i < ipo_skip_days:
            continue
        ref = pre[i] if (math.isfinite(pre[i]) and pre[i] > 0) else (closes[i - 1] if i > 0 else float("nan"))
        if not (math.isfinite(ref) and ref > 0):
            continue
        ratio = closes[i] / ref
        if ratio < lo or ratio > hi:
            flagged.append(str(dates[i]))
    return flagged


def compute_full_normalized_bars(
    raw_bars: pd.DataFrame,
    anchor: dict[str, Any] | None,
) -> dict[str, dict[str, float]]:
    """Convert raw unadjusted bars into exact ``cn_data_full`` 10-field normalized bars (legacy-identical).

    ``raw_bars``: chronological frame with ``date, open, high, low, close, preclose, volume, amount, pctChg``
    (``volume`` shares, ``amount`` yuan). ``anchor``: ``{"date", "raw_close", "factor", "adj_scale"}`` of the last
    stored bar; ``None`` initialises a brand-new stock (``factor0 = 1/first_close``, ``adj_scale = first_close``).
    """
    if raw_bars is None or raw_bars.empty:
        return {}

    bars = raw_bars.sort_values("date").reset_index(drop=True)
    if anchor is not None:
        anchor_date = str(anchor["date"])
        prev_raw_close = float(anchor["raw_close"])
        prev_factor = float(anchor["factor"])
        adj_scale = float(anchor["adj_scale"])
        bars = bars[bars["date"] > anchor_date]
        if bars.empty:
            return {}
    else:
        first_close = float(bars.iloc[0]["close"])
        if not (math.isfinite(first_close) and first_close > 0):
            return {}
        prev_raw_close = 0.0
        prev_factor = 1.0 / first_close
        adj_scale = first_close

    out: dict[str, dict[str, float]] = {}
    for row in bars.itertuples(index=False):
        d = str(row.date).strip()
        raw_open = float(row.open)
        raw_high = float(row.high)
        raw_low = float(row.low)
        raw_close = float(row.close)
        vol_shares = float(row.volume)
        amt_yuan = float(row.amount) if pd.notna(row.amount) and float(row.amount) > 0 else raw_close * vol_shares
        preclose = float(row.preclose) if hasattr(row, "preclose") and pd.notna(row.preclose) else np.nan
        pct_chg = float(row.pctChg) if hasattr(row, "pctChg") and pd.notna(row.pctChg) else np.nan

        if not (math.isfinite(raw_close) and raw_close > 0 and math.isfinite(vol_shares) and vol_shares > 0):
            continue

        # Preserve continuous post-adjusted price series across ex-dividend / split dates.
        if prev_raw_close > 0 and math.isfinite(preclose) and preclose > 0:
            if abs(preclose - prev_raw_close) / prev_raw_close > 1e-4:
                cur_factor = prev_factor * (prev_raw_close / preclose)
            else:
                cur_factor = prev_factor
        else:
            cur_factor = prev_factor

        raw_vwap = (amt_yuan / vol_shares) if (vol_shares > 0 and amt_yuan > 0) else raw_close
        open_norm = raw_open * cur_factor
        high_norm = raw_high * cur_factor
        low_norm = raw_low * cur_factor
        close_norm = raw_close * cur_factor
        vwap_norm = raw_vwap * cur_factor
        vol_norm = (vol_shares / 100.0) / cur_factor  # adjusted 100-share lots
        amt_k = amt_yuan / 1000.0  # raw turnover in 千元
        adjclose_val = close_norm * adj_scale
        if prev_raw_close > 0:
            change_val = raw_close / prev_raw_close - 1.0
        elif math.isfinite(pct_chg):
            change_val = pct_chg / 100.0
        else:
            change_val = 0.0

        out[d] = {
            "open": open_norm,
            "high": high_norm,
            "low": low_norm,
            "close": close_norm,
            "vwap": vwap_norm,
            "volume": vol_norm,
            "amount": amt_k,
            "factor": cur_factor,
            "adjclose": adjclose_val,
            "change": change_val,
        }
        prev_raw_close = raw_close
        prev_factor = cur_factor

    return out


def extend_hfq_rows(
    raw_bars: pd.DataFrame,
    anchor_row: dict[str, Any] | None,
    *,
    is_index: bool,
    vwap_mode: str = "raw",
) -> pd.DataFrame:
    """Extend the csi300 CSV (hfq) series from raw bars.

    ``vwap_mode="raw"`` (legacy default matching existing ``cn_data_csi300`` stores) writes unadjusted
    ``amount/volume``; ``vwap_mode="hfq"`` scales ``vwap = (amount/volume) * s`` to align 1:1 with
    post-adjusted OHLC (so ``VWAP0 = $vwap/$close`` stays ~1.0 with zero scale jumps).
    """
    if vwap_mode not in ("raw", "hfq"):
        raise ValueError(f"Unsupported vwap_mode={vwap_mode!r}; expected 'raw' or 'hfq'")
    cols = list(HFQ_COLUMNS)
    if raw_bars is None or raw_bars.empty:
        return pd.DataFrame(columns=cols)
    bars = raw_bars.sort_values("date").reset_index(drop=True)

    prev_hfq: float | None = None
    prev_raw: float | None = None
    if anchor_row is not None:
        anchor_date = str(anchor_row["date"])
        prev_hfq = float(anchor_row["close"])
        rc = anchor_row.get("raw_close")
        prev_raw = float(rc) if rc is not None and math.isfinite(float(rc)) and float(rc) > 0 else None
        bars = bars[bars["date"] > anchor_date]
        if bars.empty:
            return pd.DataFrame(columns=cols)

    records: list[dict[str, Any]] = []
    for row in bars.itertuples(index=False):
        raw_close = float(row.close)
        vol = float(row.volume)
        if not (math.isfinite(raw_close) and raw_close > 0 and math.isfinite(vol) and vol > 0):
            continue
        amount = float(row.amount) if hasattr(row, "amount") and pd.notna(row.amount) else float("nan")
        pre = float(row.preclose) if hasattr(row, "preclose") and pd.notna(row.preclose) else float("nan")

        if is_index:
            hfq = raw_close
        elif prev_hfq is None:
            hfq = raw_close  # seed
        else:
            ref = pre if (math.isfinite(pre) and pre > 0) else prev_raw
            if ref is None or not (math.isfinite(ref) and ref > 0):
                raise ValueError(f"missing preclose for {row.date}: cannot chain hfq without a reference price")
            hfq = prev_hfq * raw_close / ref
        s = hfq / raw_close
        raw_vwap = (amount / vol) if (math.isfinite(amount) and amount > 0) else raw_close
        vwap = (raw_vwap * s) if (vwap_mode == "hfq" and not is_index) else raw_vwap
        records.append(
            {
                "date": str(row.date),
                "open": float(row.open) * s,
                "high": float(row.high) * s,
                "low": float(row.low) * s,
                "close": hfq,
                "volume": vol,
                "vwap": vwap,
                "factor": 1.0,
            }
        )
        prev_hfq, prev_raw = hfq, raw_close
    return pd.DataFrame(records, columns=cols)
