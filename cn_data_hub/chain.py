"""``ProviderChain``: ordered failover over providers + cross-validation + tail-fill (design §3.2, §5.1)."""

from __future__ import annotations

import math
import re
from datetime import datetime
from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from .adjust import detect_unannotated_split
from .calendar import CN_TZ, cn_now, is_bar_final
from .codes import board as board_of
from .codes import is_index
from .providers.base import (
    Capability,
    NotSupported,
    Provider,
    ProviderAuthError,
    ProviderError,
    ProviderNotReady,
)
from .schema import BarsResult, Constituents, InstrumentInfo, Snapshot, empty_bars
from .universe import is_st_name

INDEX_CODE = "SH000300"
CLOSE_REL_TOL = 1e-4
VOLUME_REL_TOL = 1e-3
DISAGREEMENT_RATIO = 0.10
MAX_WARNINGS = 200
_URL_RE = re.compile(r"https?://\S+")
_CORP_SOURCES = ("corp_action", "qfq_fallback", "exchange")

# capability -> provider name sorted first / last (stable otherwise)
_CAP_FIRST: dict[Capability, str] = {Capability.SNAPSHOT: "tencent", Capability.CONSTITUENTS: "csindex"}
_CAP_LAST: dict[Capability, str] = {Capability.UNIVERSE: "csindex"}


def _safe_text(exc: BaseException, limit: int = 200) -> str:
    return f"{type(exc).__name__}: {_URL_RE.sub('<url>', str(exc))[:limit]}"


class ProviderChain:
    def __init__(
        self,
        providers: Sequence[Provider],
        *,
        cross_check_sample: int = 20,
        now_fn: Callable[[], datetime] | None = None,
    ):
        self.providers: list[Provider] = list(providers)
        self.cross_check_sample = int(cross_check_sample)
        self._now_fn = now_fn
        self.warnings: list[str] = []
        self._unhealthy: dict[str, str] = {}

    # ------------------------------------------------------------------ construction
    @classmethod
    def default(cls, env: Mapping[str, str] | None = None) -> "ProviderChain":
        from .providers import build_default_providers

        return cls(build_default_providers(env))

    # ------------------------------------------------------------------ helpers
    def _now(self) -> datetime:
        return self._now_fn() if self._now_fn is not None else cn_now()

    def _warn(self, msg: str) -> None:
        if msg not in self.warnings and len(self.warnings) < MAX_WARNINGS:
            self.warnings.append(msg)

    def describe(self) -> list[str]:
        """Names of available providers in order (bars providers first, for reports)."""
        return [p.name for p in self.providers if p.available()]

    def _active(self, cap: Capability, exclude: Sequence[str] = ()) -> list[Provider]:
        out = [
            p
            for p in self.providers
            if cap in p.capabilities and p.name not in self._unhealthy and p.name not in exclude and p.available()
        ]
        first, last = _CAP_FIRST.get(cap), _CAP_LAST.get(cap)
        if first or last:
            out.sort(key=lambda p: (p.name == last, p.name != first))
        return out

    def _mark_unhealthy(self, p: Provider, exc: BaseException) -> None:
        self._unhealthy[p.name] = _safe_text(exc)
        kind = "auth_error" if isinstance(exc, ProviderAuthError) else "unhealthy"
        self._warn(f"provider_{kind}:{p.name}: {_safe_text(exc)}")

    # ------------------------------------------------------------------ bars
    def _call_bars(
        self, p: Provider, codes: Sequence[str], start: str, end: str, now: datetime
    ) -> BarsResult | None:
        try:
            res = p.fetch_bars(list(codes), start, end, now=now)
        except NotSupported:
            return None
        except ProviderNotReady as exc:
            self._warn(f"provider_not_ready:{p.name}: {_safe_text(exc)}")
            return BarsResult(failed={c: f"{p.name}: not ready" for c in codes})
        except Exception as exc:  # noqa: BLE001 - any provider failure triggers failover
            self._mark_unhealthy(p, exc)
            return None
        return res

    @staticmethod
    def _final_only(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
        if df is None or df.empty:
            return empty_bars()
        m = (df["date"] >= start) & (df["date"] <= end)
        if "is_final" in df.columns:
            m &= df["is_final"].astype(bool)
        return df[m].sort_values("date").reset_index(drop=True)

    def _fetch_pass(
        self,
        codes: Sequence[str],
        start: str,
        end: str,
        now: datetime,
        providers: Sequence[Provider],
    ) -> tuple[dict[str, pd.DataFrame], dict[str, str], dict[str, str], dict[str, str]]:
        """Sequential per-code failover. Returns ``(frames, source_by_code, failed, provider_name_by_code)``."""
        frames: dict[str, pd.DataFrame] = {}
        src: dict[str, str] = {}
        prov: dict[str, str] = {}
        errs: dict[str, list[str]] = {}
        clean: set[str] = set()
        pending = list(codes)
        for p in providers:
            if not pending:
                break
            res = self._call_bars(p, pending, start, end, now)
            if res is None:
                for c in pending:
                    errs.setdefault(c, []).append(f"{p.name}: unavailable")
                continue
            still: list[str] = []
            for c in pending:
                if c in res.failed:
                    errs.setdefault(c, []).append(f"{p.name}: {_URL_RE.sub('<url>', str(res.failed[c]))[:200]}")
                    still.append(c)
                    continue
                clean.add(c)
                df = self._final_only(res.bars.get(c), start, end)
                if df.empty:
                    still.append(c)
                    continue
                frames[c] = df
                src[c] = res.source_by_code.get(c, p.name)
                prov[c] = p.name
            pending = still
        failed: dict[str, str] = {}
        for c in pending:
            if c in clean:
                frames[c] = empty_bars()  # answered cleanly with no rows -> suspended / not listed
            else:
                failed[c] = "; ".join(errs.get(c, ["no provider available"]))
        return frames, src, failed, prov

    def _pick_sample(self, frames: Mapping[str, pd.DataFrame], served: Sequence[str], start: str) -> list[str]:
        n = max(0, self.cross_check_sample)
        served = sorted(served)
        if n == 0 or not served:
            return []
        if len(served) <= n:
            return list(served)
        chosen: list[str] = []
        if INDEX_CODE in served:
            chosen.append(INDEX_CODE)
        for c in served:
            if len(chosen) >= n:
                break
            df = frames[c]
            if c not in chosen and (
                (df["preclose_source"].isin(("corp_action", "qfq_fallback"))) & (df["date"] >= start)
            ).any():
                chosen.append(c)
        rest = [c for c in served if c not in chosen]
        need = n - len(chosen)
        if need > 0 and rest:
            step = len(rest) / need
            for i in range(need):
                c = rest[min(len(rest) - 1, int(i * step))]
                if c not in chosen:
                    chosen.append(c)
        return chosen[:n]

    def _cross_check(
        self,
        frames: dict[str, pd.DataFrame],
        prov: dict[str, str],
        start: str,
        end: str,
        now: datetime,
        providers: Sequence[Provider],
    ) -> str | None:
        """Re-fetch a sample from the secondary; return the primary's name when it disagrees, else None."""
        if len(providers) < 2:
            return None
        primary = providers[0]
        served = [c for c, s in prov.items() if s == primary.name and not frames[c].empty]
        sample = self._pick_sample(frames, served, start)
        if not sample:
            return None
        for secondary in providers[1:]:
            res = self._call_bars(secondary, sample, start, end, now)
            if res is None:
                continue
            bad = total = 0
            for c in sample:
                a = frames[c]
                b = self._final_only(res.bars.get(c), start, end) if c not in res.failed else empty_bars()
                if b.empty:
                    continue
                m = a.merge(b, on="date", suffixes=("_a", "_b"))
                if m.empty:
                    continue
                dc = (m["close_a"] - m["close_b"]).abs() / m["close_a"].abs()
                dv = (m["volume_a"] - m["volume_b"]).abs() / m["volume_a"].abs()
                bad += int((dc > CLOSE_REL_TOL).sum()) + int((dv > VOLUME_REL_TOL).sum())
                total += 2 * len(m)
            if total == 0:
                self._warn(f"cross_check_no_overlap:{primary.name}-{secondary.name}")
                return None
            if bad / total > DISAGREEMENT_RATIO:
                self._warn(
                    f"provider_disagreement:{primary.name} vs {secondary.name} bad_cells={bad}/{total}"
                )
                return primary.name
            return None
        self._warn(f"cross_check_unavailable:{primary.name}")
        return None

    def _tail_fill(
        self,
        frames: dict[str, pd.DataFrame],
        src: dict[str, str],
        prov: dict[str, str],
        expected_last: str,
        end: str,
        now: datetime,
    ) -> None:
        stale = [c for c, df in frames.items() if not df.empty and df["date"].iloc[-1] < expected_last]
        if not stale:
            return
        tried: dict[str, set[str]] = {c: {prov.get(c, "")} for c in stale}
        confirmed_empty: set[str] = set()  # another provider answered cleanly with no later rows (suspended)
        for p in self._active(Capability.BARS):
            todo = [c for c in stale if p.name not in tried[c] and frames[c]["date"].iloc[-1] < expected_last]
            if not todo:
                continue
            groups: dict[str, list[str]] = {}
            for c in todo:
                groups.setdefault(frames[c]["date"].iloc[-1], []).append(c)
            for last, cs in sorted(groups.items()):
                res = self._call_bars(p, cs, last, expected_last, now)
                for c in cs:
                    tried[c].add(p.name)
                if res is None:
                    continue
                for c in cs:
                    if c in res.failed:
                        continue
                    tail = self._final_only(res.bars.get(c), last, expected_last)
                    tail = tail[tail["date"] > last].reset_index(drop=True)
                    if tail.empty:
                        confirmed_empty.add(c)
                        continue
                    prev_close = float(frames[c]["close"].iloc[-1])
                    if str(tail.at[0, "preclose_source"]) in ("prev_close", "ipo", "") or not math.isfinite(
                        float(tail.at[0, "preclose"])
                    ):
                        tail.at[0, "preclose"] = prev_close
                        tail.at[0, "preclose_source"] = "prev_close"
                    frames[c] = pd.concat([frames[c], tail], ignore_index=True)
                    tail_src = str(tail["source"].iloc[0]) if "source" in tail.columns and len(tail) else p.name
                    src[c] = f"{src.get(c, p.name)}+{tail_src or p.name}"
        still = [c for c in stale if frames[c]["date"].iloc[-1] < expected_last and c not in confirmed_empty]
        if still:
            self._warn(f"tail_unverified: {len(still)} codes end before {expected_last} (e.g. {sorted(still)[:3]})")

    def _head_fill(
        self,
        frames: dict[str, pd.DataFrame],
        src: dict[str, str],
        prov: dict[str, str],
        first_day: str,
        start: str,
        now: datetime,
    ) -> None:
        """Guard against a provider silently dropping the head of the window.

        A frame whose first row is later than the first confirmed session ``>= start`` is either legitimately
        short (IPO inside the window / suspended at the head) or truncated. Ask the other providers for the
        missing head: rows found are prepended (seam ``preclose`` re-derived); a clean empty answer confirms the
        short frame; if nobody can answer a ``head_unverified`` warning is raised.
        """
        short = [c for c, df in frames.items() if not df.empty and df["date"].iloc[0] > first_day]
        if not short:
            return
        tried: dict[str, set[str]] = {c: {prov.get(c, "")} for c in short}
        confirmed: set[str] = set()
        for p in self._active(Capability.BARS):
            todo = [c for c in short if p.name not in tried[c] and c not in confirmed]
            if not todo:
                continue
            groups: dict[str, list[str]] = {}
            for c in todo:
                groups.setdefault(frames[c]["date"].iloc[0], []).append(c)
            for first, cs in sorted(groups.items()):
                res = self._call_bars(p, cs, start, first, now)
                for c in cs:
                    tried[c].add(p.name)
                if res is None:
                    continue
                for c in cs:
                    if c in res.failed:
                        continue
                    head = self._final_only(res.bars.get(c), start, first)
                    head = head[head["date"] < first].reset_index(drop=True)
                    if head.empty:
                        confirmed.add(c)
                        continue
                    cur = frames[c].copy()
                    if str(cur.at[0, "preclose_source"]) in ("ipo", "prev_close", "") or not math.isfinite(
                        float(cur.at[0, "preclose"])
                    ):
                        cur.at[0, "preclose"] = float(head["close"].iloc[-1])
                        cur.at[0, "preclose_source"] = "prev_close"
                    frames[c] = pd.concat([head, cur], ignore_index=True)
                    head_src = str(head["source"].iloc[0]) if "source" in head.columns else p.name
                    src[c] = f"{head_src or p.name}+{src.get(c, prov.get(c, ''))}"
                    confirmed.add(c)
                    self._warn(f"head_filled:{p.name}: {len(head)} rows before {first} (first session {first_day})")
        unverified = [c for c in short if c not in confirmed]
        if unverified:
            self._warn(
                f"head_unverified: {len(unverified)} codes start after {first_day} (e.g. {sorted(unverified)[:3]})"
            )

    def _guard_splits(
        self,
        frames: dict[str, pd.DataFrame],
        src: dict[str, str],
        prov: dict[str, str],
        failed: dict[str, str],
        start: str,
        end: str,
        now: datetime,
    ) -> None:
        flagged: dict[str, list[str]] = {}
        for c, df in frames.items():
            if df.empty or is_index(c):
                continue
            d = detect_unannotated_split(df, c)
            if d:
                flagged[c] = d
        if not flagged:
            return
        for c, dates in flagged.items():
            served_by = prov.get(c, "")
            resolved = False
            for p in self._active(Capability.BARS, exclude=(served_by,)):
                res = self._call_bars(p, [c], start, end, now)
                if res is None or c in res.failed:
                    continue
                other = self._final_only(res.bars.get(c), start, end).set_index("date")
                df = frames[c].copy()
                ok = True
                for d in dates:
                    if d not in other.index:
                        ok = False
                        break
                    o = other.loc[d]
                    pre = float(o["preclose"])
                    close = float(df.loc[df["date"] == d, "close"].iloc[0])
                    prev_row = other["close"].shift(1).get(d, np.nan)
                    differs = math.isfinite(pre) and math.isfinite(float(prev_row)) and abs(pre - float(prev_row)) / float(prev_row) > 1e-4
                    if not (str(o["preclose_source"]) != "prev_close" and differs and 0.5 < close / pre < 2.0):
                        ok = False
                        break
                    df.loc[df["date"] == d, "preclose"] = pre
                    df.loc[df["date"] == d, "preclose_source"] = str(o["preclose_source"])
                if ok:
                    frames[c] = df
                    resolved = True
                    break
            if not resolved:
                failed[c] = f"unannotated_split on {dates[0]} (no corporate action found)"
        for c in failed:
            frames.pop(c, None)
            src.pop(c, None)

    def daily_bars(self, codes: Sequence[str], start: str, end: str) -> BarsResult:
        """Final raw bars with per-code failover, cross-check, tail-fill and split guard."""
        codes = list(dict.fromkeys(codes))
        now = self._now()
        if not codes:
            return BarsResult()
        providers = self._active(Capability.BARS)
        if not providers:
            return BarsResult(failed={c: "no bars provider available" for c in codes})

        frames, src, failed, prov = self._fetch_pass(codes, start, end, now, providers)

        distrusted = self._cross_check(frames, prov, start, end, now, providers)
        if distrusted:
            self._unhealthy[distrusted] = "cross-check disagreement"
            rest = self._active(Capability.BARS)
            frames, src, failed, prov = self._fetch_pass(codes, start, end, now, rest)

        days = self.trading_days(start, end)
        if days:
            self._head_fill(frames, src, prov, days[0], start, now)
            self._tail_fill(frames, src, prov, days[-1], end, now)
        elif any(not df.empty for df in frames.values()):
            self._warn("tail_fill_skipped: trading days unavailable")

        self._guard_splits(frames, src, prov, failed, start, end, now)

        n_qfq = sum(1 for df in frames.values() if (df["preclose_source"] == "qfq_fallback").any())
        if n_qfq:
            self._warn(f"qfq_fallback_used: {n_qfq} codes (rounded 2-dec preclose)")

        bars = {c: frames[c] for c in codes if c in frames and c not in failed}
        return BarsResult(
            bars=bars,
            failed={c: failed[c] for c in codes if c in failed},
            source_by_code={c: src[c] for c in codes if c in src and c in bars},
        )

    # ------------------------------------------------------------------ calendar
    def trading_days(self, start: str, end: str) -> list[str]:
        """Final trading dates in ``[start, end]`` derived from ``SH000300`` bars (union over providers)."""
        now = self._now()
        days: set[str] = set()
        answered = False
        for p in self._active(Capability.BARS):
            res = self._call_bars(p, [INDEX_CODE], start, end, now)
            if res is None or INDEX_CODE in res.failed:
                continue
            df = self._final_only(res.bars.get(INDEX_CODE), start, end)
            answered = answered or INDEX_CODE in res.bars
            days.update(df["date"].tolist())
        if days:
            return sorted(days)
        today = (now.astimezone(CN_TZ) if now.tzinfo is not None else now).strftime("%Y-%m-%d")
        for p in self._active(Capability.CALENDAR):
            try:
                sched = p.fetch_trading_days(start, end)
            except NotSupported:
                continue
            except ProviderNotReady:
                continue
            except Exception as exc:  # noqa: BLE001
                self._mark_unhealthy(p, exc)
                continue
            fin = [d for d in sched if d < today and is_bar_final(d, now, True)]
            if fin:
                return sorted(fin)
        if not answered:
            self._warn("trading_days_unavailable")
        return []

    def schedule_days(self, start: str, end: str) -> list[str]:
        """Scheduled sessions in ``[start, end]`` (may include today; NOT a finality confirmation)."""
        for p in self._active(Capability.CALENDAR):
            try:
                sched = p.fetch_trading_days(start, end)
            except NotSupported:
                continue
            except Exception as exc:  # noqa: BLE001
                self._mark_unhealthy(p, exc)
                continue
            if sched:
                return sorted(sched)
        return []

    # ------------------------------------------------------------------ snapshots / universe / constituents
    def snapshots(self, codes: Sequence[str]) -> dict[str, Snapshot]:
        out: dict[str, Snapshot] = {}
        pending = list(dict.fromkeys(codes))
        for p in self._active(Capability.SNAPSHOT):
            if not pending:
                break
            try:
                got = p.fetch_snapshots(pending)
            except NotSupported:
                continue
            except Exception as exc:  # noqa: BLE001
                self._mark_unhealthy(p, exc)
                continue
            out.update(got)
            pending = [c for c in pending if c not in got]
        return out

    def star_universe(self) -> dict[str, InstrumentInfo]:
        for p in self._active(Capability.UNIVERSE):
            try:
                uni = p.fetch_universe("star")
            except NotSupported:
                continue
            except Exception as exc:  # noqa: BLE001
                self._mark_unhealthy(p, exc)
                continue
            if uni:
                return dict(uni)
        self._warn("universe_unavailable")
        return {}

    def all_universe(
        self,
        *,
        include_bj: bool = False,
        fallback_codes: Sequence[str] = (),
    ) -> dict[str, InstrumentInfo]:
        """Full A-share universe (Main ``SH60/SZ00``, ChiNext ``SZ30``, STAR ``SH68``; optionally ``BJ``).

        Queries ``Capability.UNIVERSE`` providers with ``board="all"`` (Hithink primary); if no universe
        provider supports ``"all"`` or all fail, falls back to ``snapshots(fallback_codes)`` (Tencent
        ``qt.gtimg.cn``) when ``fallback_codes`` is supplied.
        """
        for p in self._active(Capability.UNIVERSE):
            try:
                uni = p.fetch_universe("all")
            except NotSupported:
                continue
            except Exception as exc:  # noqa: BLE001
                self._mark_unhealthy(p, exc)
                continue
            if uni:
                filtered = {
                    c: info
                    for c, info in sorted(uni.items())
                    if info.board != "index" and (include_bj or info.board != "bj")
                }
                if filtered:
                    return filtered

        if fallback_codes:
            snaps = self.snapshots(fallback_codes)
            if snaps:
                out: dict[str, InstrumentInfo] = {}
                for c, s in sorted(snaps.items()):
                    b = board_of(c)
                    if b == "index" or (not include_bj and b == "bj"):
                        continue
                    if not s.name:
                        continue
                    out[c] = InstrumentInfo(
                        code=c,
                        name=s.name,
                        list_date=None,
                        is_st=is_st_name(s.name),
                        board=b,
                    )
                if out:
                    self._warn("all_universe_snapshot_fallback")
                    return out

        self._warn("all_universe_unavailable")
        return {}

    def csi300_constituents(self, local_fallback: Sequence[str] = ()) -> Constituents:
        for p in self._active(Capability.CONSTITUENTS):
            try:
                cons = p.fetch_constituents("csi300")
            except NotSupported:
                continue
            except Exception as exc:  # noqa: BLE001
                self._mark_unhealthy(p, exc)
                continue
            if cons.codes:
                return cons
        local = tuple(dict.fromkeys(str(c).strip().upper() for c in local_fallback if str(c).strip()))
        if not local:
            raise ProviderError("csi300 constituents unavailable from all providers and no local fallback")
        self._warn("constituents_stale: using local fallback")
        return Constituents(codes=local, names={}, asof=None, source="local", stale=True)
