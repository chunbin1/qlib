"""SmallCap V2 Realistic A-Share Backtest Engine, Portfolio Builders & Track B Overlays.

Strictly causal execution (signal computed at close of day T -> executed at day T+1):
  1. Weight-level realistic simulator (`run_weight_backtest`):
     - `NextOpen` (Primary): T close signal -> T+1 open execution using `adj_open` with strict
       open-price limit-up / limit-down / suspension locks, exact overnight + intraday MTM,
       delisting force-close (`delist_haircut`), and defensive sleeve rotation.
     - `NextClose` (Parity): exact parity with `small_cap/engine.py` (T close -> T+1 close).
  2. Exact RMB integer-lot cash simulator (`run_cash_lot_backtest`):
     - Simulates actual RMB cash + holdings (e.g. 250,000 / 500,000 RMB) under `NextOpen` or `NextClose`.
     - Main (`SH60`/`SZ00`) & ChiNext (`SZ30`): 100-share lots.
     - STAR (`SH68`): 200-share minimum + 1-share increment; skips to next ranked candidate if
       slot budget < 200 * price (+ fees).
     - Exact A-share fee math: buy `max(min_comm, amt * 0.00011)` + one-way slippage;
       sell `max(min_comm, amt * 0.00011) + amt * 0.0005` (stamp duty) + one-way slippage.
  3. Portfolio builders:
     - Cascade TopK / DropN / HoldThresh (strictly capped at TopK slots, skipping hold-locked
       positions to next oldest unlocked worst-ranked holding, daily signal reaction).
     - Weekly / Periodic Buffer (TopK / HoldBuffer / RebalFreq).
  4. Track B anti-stampede exposure overlays (all strictly causal at T close, applied at T+1):
     - Legacy SlowMA60/120
     - Fast Asymmetric Micro-Crash Brake (10d drawdown / limit-down surge / breadth collapse + fast V-reentry)
     - Vol-Targeting + Bot400 Turnover-Share Crowding Gate
     - Composite Brake + Trend
     - Defensive sleeves: Cash 2% MMF / CSI300 Index / CSI300 V3+V1 Alpha NAV.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

RAW_CACHE_DIR = Path("/Users/lee/.qlib/qlib_data/cn_data_full/small_cap_cache")
V2_CACHE_DIR = Path("/Users/lee/.qlib/small_cap_v2_cache")
CHINEXT_20PCT_DATE = pd.Timestamp("2020-08-24")
ANCHOR_DATE = pd.Timestamp("2019-01-02")

ExecMode = Literal["NextOpen", "NextClose"]
SleeveType = Literal["cash_mmf", "csi300_index", "csi300_v3v1"]


# ---------------------------------------------------------------------------
# Configuration Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class V2PanelStore:
    cal: pd.DatetimeIndex
    codes: list[str]
    raw_open: pd.DataFrame
    raw_close: pd.DataFrame
    raw_high: pd.DataFrame
    raw_low: pd.DataFrame
    adj_open: pd.DataFrame
    adj_close: pd.DataFrame
    adj_ret: pd.DataFrame
    vol_shares: pd.DataFrame
    turn_pct: pd.DataFrame
    amount_yuan: pd.DataFrame
    circ_mv: pd.DataFrame
    is_st: pd.DataFrame
    limit_up_close: pd.DataFrame
    limit_down_close: pd.DataFrame
    limit_up_open: pd.DataFrame
    limit_down_open: pd.DataFrame
    listed_days: pd.DataFrame
    pit_fin_risk: pd.DataFrame
    benchmarks: pd.DataFrame
    pit_bps: pd.DataFrame | None = None
    pit_roe: pd.DataFrame | None = None
    pit_ann_rev: pd.DataFrame | None = None
    pit_ann_np: pd.DataFrame | None = None
    industry_map: pd.DataFrame | None = None
    regime: pd.DataFrame | None = None
    # Cached arrays for fast simulation
    _last_valid_idx: np.ndarray | None = field(default=None, repr=False)

    def get_last_valid_idx(self) -> np.ndarray:
        if self._last_valid_idx is None:
            adj_c = self.adj_close.to_numpy(dtype=np.float64, copy=False)
            amt = self.amount_yuan.to_numpy(dtype=np.float64, copy=False)
            valid = np.isfinite(adj_c) & (adj_c > 0.0) & np.isfinite(amt) & (amt > 0.0)
            n_days, n_stocks = valid.shape
            # Vectorized last True index per column (-1 if none)
            any_valid = valid.any(axis=0)
            rev_first = np.argmax(valid[::-1, :], axis=0)
            lvi = np.where(any_valid, n_days - 1 - rev_first, -1).astype(np.int32)
            self._last_valid_idx = lvi
        return self._last_valid_idx


@dataclass(frozen=True)
class WeightSimConfig:
    exec_mode: ExecMode = "NextOpen"
    start_date: str = "2020-01-02"
    end_date: str = "2026-12-14"
    slip_rt_bps: float = 30.0
    buy_comm_rate: float = 0.00011
    sell_comm_rate: float = 0.00011
    stamp_duty: float = 0.0005
    delist_haircut: float = 0.0
    defensive_cost: float = 0.0005
    cash_yield_annual: float = 0.0
    delist_tail_guard: int = 5  # Deprecated/unused: retained only for backward-compatible signature
    max_consec_halted_days: int = 45


@dataclass(frozen=True)
class CashLotSimConfig:
    capital: float = 500_000.0
    exec_mode: ExecMode = "NextOpen"
    start_date: str = "2020-01-02"
    end_date: str = "2026-12-14"
    slip_rt_bps: float = 30.0
    buy_comm_rate: float = 0.00011
    sell_comm_rate: float = 0.00011
    min_comm: float = 0.0  # 0.0 for 免5, 5.0 for standard ¥5 min
    stamp_duty: float = 0.0005
    delist_haircut: float = 0.0
    defensive_cost: float = 0.0005
    cash_yield_annual: float = 0.0
    risk_degree: float = 1.0
    exposure_deadband: float = 0.05
    delist_tail_guard: int = 5  # Deprecated/unused: retained only for backward-compatible signature
    max_consec_halted_days: int = 45


@dataclass(frozen=True)
class CascadeConfig:
    top_k: int = 20
    n_drop: int = 2
    hold_thresh: int = 5
    force_exit_ineligible: bool = True


@dataclass(frozen=True)
class BufferConfig:
    top_k: int = 20
    hold_buffer: int = 60
    rebal_freq: int = 5


# ---------------------------------------------------------------------------
# Panel Derivation & Loading Helpers
# ---------------------------------------------------------------------------


def derive_adj_open(
    raw_open: pd.DataFrame,
    raw_close: pd.DataFrame,
    adj_close: pd.DataFrame,
) -> pd.DataFrame:
    """Compute backward-adjusted open = raw_open * (adj_close / raw_close) safely."""
    valid = (raw_open > 0) & (raw_close > 0) & (adj_close > 0) & raw_open.notna() & raw_close.notna() & adj_close.notna()
    factor = (adj_close / raw_close).where(valid)
    return (raw_open * factor).astype("float32")


def derive_open_limit_masks(
    raw_open: pd.DataFrame,
    raw_close: pd.DataFrame,
    is_st: pd.DataFrame,
    cal: pd.DatetimeIndex,
    codes: list[str],
    eps: float = 0.002,
    *,
    adj_open: pd.DataFrame | None = None,
    adj_close: pd.DataFrame | None = None,
    amount_yuan: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute board-aware open-price limit-up / limit-down lock masks.

    Main Board (SH60/SZ00): 10% (ST: 5%)
    ChiNext (SZ30): 10% before 2020-08-24, 20% on/after 2020-08-24
    STAR (SH68): 20%
    Uses previous valid raw_close (`raw_close.ffill().shift(1)`) so resumption days are handled,
    and switches to `adj_open` vs `prev_adj_close` on ex-dividend / split dates
    (`|af_t / af_{t-1} - 1| >= 0.005`) when `adj_open` and `adj_close` are provided.
    """
    lim_pct = pd.DataFrame(0.10, index=cal, columns=codes, dtype="float32")
    star_cols = [c for c in codes if c.startswith("SH68")]
    chinext_cols = [c for c in codes if c.startswith("SZ30")]
    main_cols = [c for c in codes if c.startswith(("SH60", "SZ00"))]

    if star_cols:
        lim_pct[star_cols] = 0.20
    if chinext_cols:
        lim_pct.loc[cal >= CHINEXT_20PCT_DATE, chinext_cols] = 0.20
    if main_cols:
        main_st = pd.DataFrame(False, index=cal, columns=codes)
        main_st[main_cols] = is_st[main_cols].fillna(False).astype(bool)
        lim_pct = lim_pct.where(~main_st, 0.05)

    prev_raw_close = raw_close.ffill().shift(1)
    valid = prev_raw_close.notna() & (prev_raw_close > 0) & raw_open.notna() & (raw_open > 0)
    if amount_yuan is not None:
        valid = valid & (amount_yuan > 0)

    up_raw = raw_open >= prev_raw_close * (1.0 + lim_pct - eps)
    dn_raw = raw_open <= prev_raw_close * (1.0 - lim_pct + eps)

    if adj_open is not None and adj_close is not None:
        prev_ac = adj_close.ffill().shift(1)
        adj_factor = (adj_close / raw_close.where(raw_close > 0)).replace([np.inf, -np.inf], np.nan)
        prev_af = adj_factor.ffill().shift(1)
        af_chg = (adj_factor / prev_af.where(prev_af > 0) - 1.0).abs()
        is_corp_action = (af_chg >= 0.005).fillna(False)

        up_adj = (adj_open > 0) & (prev_ac > 0) & (adj_open >= prev_ac * (1.0 + lim_pct - eps))
        dn_adj = (adj_open > 0) & (prev_ac > 0) & (adj_open <= prev_ac * (1.0 - lim_pct + eps))
        limit_up_open = (valid & up_raw.where(~is_corp_action, up_adj)).fillna(False).astype(bool)
        limit_down_open = (valid & dn_raw.where(~is_corp_action, dn_adj)).fillna(False).astype(bool)
    else:
        limit_up_open = (valid & up_raw).fillna(False).astype(bool)
        limit_down_open = (valid & dn_raw).fillna(False).astype(bool)
    return limit_up_open, limit_down_open


def load_v2_panels(
    raw_cache_dir: Path | str | None = None,
    v2_cache_dir: Path | str | None = None,
) -> V2PanelStore:
    """Load full-universe small_cap_cache panels overlaid with small_cap_v2 exec_aux_panels."""
    rdir = Path(raw_cache_dir).expanduser() if raw_cache_dir is not None else RAW_CACHE_DIR
    v2dir = Path(v2_cache_dir).expanduser() if v2_cache_dir is not None else V2_CACHE_DIR
    pdir = rdir / "panels"
    aux_dir = v2dir / "exec_aux_panels"

    adj_close = pd.read_parquet(pdir / "adj_close.parquet")
    cal = pd.DatetimeIndex(adj_close.index)
    codes = list(adj_close.columns)

    raw_open = pd.read_parquet(pdir / "raw_open.parquet").reindex(index=cal, columns=codes)
    raw_close = pd.read_parquet(pdir / "raw_close.parquet").reindex(index=cal, columns=codes)
    raw_high = pd.read_parquet(pdir / "raw_high.parquet").reindex(index=cal, columns=codes)
    raw_low = pd.read_parquet(pdir / "raw_low.parquet").reindex(index=cal, columns=codes)
    vol_shares = pd.read_parquet(pdir / "vol_shares.parquet").reindex(index=cal, columns=codes)
    turn_pct = pd.read_parquet(pdir / "turn_pct.parquet").reindex(index=cal, columns=codes)
    amount_yuan = pd.read_parquet(pdir / "amount_yuan.parquet").reindex(index=cal, columns=codes)
    circ_mv = pd.read_parquet(pdir / "circ_mv.parquet").reindex(index=cal, columns=codes)
    is_st = pd.read_parquet(pdir / "is_st.parquet").reindex(index=cal, columns=codes).fillna(False).astype(bool)
    limit_up_close = pd.read_parquet(pdir / "limit_up.parquet").reindex(index=cal, columns=codes).fillna(False).astype(bool)
    limit_down_close = pd.read_parquet(pdir / "limit_down.parquet").reindex(index=cal, columns=codes).fillna(False).astype(bool)
    listed_days = pd.read_parquet(pdir / "listed_days.parquet").reindex(index=cal, columns=codes)

    def _read_raw_opt(path: Path) -> pd.DataFrame | None:
        if path.is_file():
            df = pd.read_parquet(path)
            df.index = pd.to_datetime(df.index).tz_localize(None)
            return df
        return None

    def _opt_panel(path: Path) -> pd.DataFrame | None:
        raw = _read_raw_opt(path)
        return raw.reindex(index=cal, columns=codes) if raw is not None else None

    def _overlay_aux_with_tail_fallback(
        raw_aux: pd.DataFrame | None,
        fallback_fn,
        *,
        dtype: str,
        fill_bool: bool = False,
    ) -> pd.DataFrame:
        if raw_aux is None or len(raw_aux) == 0:
            res = fallback_fn()
            return res.eq(True).astype(dtype) if fill_bool else res.astype(dtype)
        missing_dts = cal.difference(raw_aux.index)
        missing_cols = pd.Index(codes).difference(raw_aux.columns)
        if fill_bool:
            aligned = raw_aux.reindex(index=cal, columns=codes, fill_value=False).eq(True).astype(bool)
        else:
            aligned = raw_aux.reindex(index=cal, columns=codes)
        if len(missing_dts) > 0 or len(missing_cols) > 0:
            fb = fallback_fn().reindex(index=cal, columns=codes)
            if fill_bool:
                fb = fb.eq(True).astype(bool)
            if len(missing_dts) > 0:
                aligned.loc[missing_dts] = fb.loc[missing_dts]
            if len(missing_cols) > 0:
                aligned[missing_cols] = fb[missing_cols]
        return aligned.astype(dtype)

    pit_bps = _opt_panel(pdir / "pit_bps.parquet")
    pit_roe = _opt_panel(pdir / "pit_roe.parquet")
    pit_ann_rev = _opt_panel(pdir / "pit_ann_rev.parquet")
    pit_ann_np = _opt_panel(pdir / "pit_ann_np.parquet")

    # Prefer exact PIT fin risk from exec_aux_panels; only backfill missing tail dates/columns from panels/pit_fin_risk
    raw_exact_pfr = _read_raw_opt(aux_dir / "exact_pit_fin_risk.parquet")
    pit_fin_risk = _overlay_aux_with_tail_fallback(
        raw_exact_pfr,
        lambda: pd.read_parquet(pdir / "pit_fin_risk.parquet").reindex(index=cal, columns=codes).fillna(False).astype(bool),
        dtype="bool",
        fill_bool=True,
    )

    # Prefer adj_open & open limit masks from exec_aux_panels; seamlessly derive missing tail rows/columns
    raw_adj_open = _read_raw_opt(aux_dir / "adj_open.parquet")
    adj_open = _overlay_aux_with_tail_fallback(
        raw_adj_open,
        lambda: derive_adj_open(raw_open, raw_close, adj_close),
        dtype="float32",
    )

    raw_luo = _read_raw_opt(aux_dir / "limit_up_open.parquet")
    raw_ldo = _read_raw_opt(aux_dir / "limit_down_open.parquet")
    _derived_open_limits: tuple[pd.DataFrame, pd.DataFrame] | None = None

    def _get_derived_open_limits() -> tuple[pd.DataFrame, pd.DataFrame]:
        nonlocal _derived_open_limits
        if _derived_open_limits is None:
            _derived_open_limits = derive_open_limit_masks(
                raw_open,
                raw_close,
                is_st,
                cal,
                codes,
                adj_open=adj_open,
                adj_close=adj_close,
                amount_yuan=amount_yuan,
            )
        return _derived_open_limits

    if raw_luo is not None and raw_ldo is not None:
        limit_up_open = _overlay_aux_with_tail_fallback(
            raw_luo, lambda: _get_derived_open_limits()[0], dtype="bool", fill_bool=True
        )
        limit_down_open = _overlay_aux_with_tail_fallback(
            raw_ldo, lambda: _get_derived_open_limits()[1], dtype="bool", fill_bool=True
        )
    else:
        limit_up_open, limit_down_open = _get_derived_open_limits()

    industry_map = _opt_panel(aux_dir / "industry_map.parquet")

    bench_raw = pd.read_parquet(rdir / "benchmarks.parquet")
    bench_raw["date"] = pd.to_datetime(bench_raw["date"])
    bench_piv = bench_raw.pivot(index="date", columns="code", values="close").reindex(cal).ffill()

    regime_df: pd.DataFrame | None = None
    regime_path = v2dir / "small_cap_v2_regime.parquet"
    if regime_path.is_file():
        rdf = pd.read_parquet(regime_path)
        if not isinstance(rdf.index, pd.DatetimeIndex):
            for c in ("date", "datetime"):
                if c in rdf.columns:
                    rdf = rdf.set_index(pd.to_datetime(rdf[c]))
                    break
        regime_df = rdf.sort_index().reindex(cal)

    adj_ret = adj_close.pct_change(fill_method=None)

    return V2PanelStore(
        cal=cal,
        codes=codes,
        raw_open=raw_open,
        raw_close=raw_close,
        raw_high=raw_high,
        raw_low=raw_low,
        adj_open=adj_open,
        adj_close=adj_close,
        adj_ret=adj_ret,
        vol_shares=vol_shares,
        turn_pct=turn_pct,
        amount_yuan=amount_yuan,
        circ_mv=circ_mv,
        is_st=is_st,
        limit_up_close=limit_up_close,
        limit_down_close=limit_down_close,
        limit_up_open=limit_up_open,
        limit_down_open=limit_down_open,
        listed_days=listed_days,
        pit_fin_risk=pit_fin_risk,
        benchmarks=bench_piv,
        pit_bps=pit_bps,
        pit_roe=pit_roe,
        pit_ann_rev=pit_ann_rev,
        pit_ann_np=pit_ann_np,
        industry_map=industry_map,
        regime=regime_df,
    )


# ---------------------------------------------------------------------------
# Cross-Sectional Signal & Eligibility Utilities (Strictly Per-Date Causal)
# ---------------------------------------------------------------------------


def cs_rank_pct(df: pd.DataFrame, mask: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional percentile rank in (0, 1] strictly inside `mask`."""
    return df.where(mask).rank(axis=1, pct=True, method="average")


def cs_zscore_panel(df: pd.DataFrame, mask: pd.DataFrame | None = None, clip: float = 3.0) -> pd.DataFrame:
    """Per-date cross-sectional z-score clipped to [-clip, clip], zero cross-date leakage."""
    sub = df.where(mask) if mask is not None else df
    mu = sub.mean(axis=1)
    sd = sub.std(axis=1).replace(0.0, np.nan)
    z = sub.sub(mu, axis=0).div(sd, axis=0)
    if clip is not None and clip > 0:
        z = z.clip(-clip, clip)
    return z


def pivot_flat_predictions(
    df: pd.DataFrame,
    col: str,
    cal: pd.DatetimeIndex,
    codes: list[str],
) -> pd.DataFrame:
    """Pivot flat [date, code, col] (or MultiIndex) prediction table to wide (cal x codes) panel."""
    if isinstance(df.index, pd.MultiIndex):
        tmp = df[[col]].reset_index()
        date_col, code_col = tmp.columns[0], tmp.columns[1]
    else:
        date_col = "date" if "date" in df.columns else "datetime"
        code_col = "code" if "code" in df.columns else "instrument"
        tmp = df[[date_col, code_col, col]].copy()
    tmp[date_col] = pd.to_datetime(tmp[date_col])
    piv = tmp.pivot_table(index=date_col, columns=code_col, values=col, aggfunc="last")
    return piv.reindex(index=cal, columns=codes).astype("float32")


def compute_eligibility_masks(
    panels: V2PanelStore,
    min_listed_days: int = 1095,
    min_price: float = 2.0,
    min_amt_med20: float = 2e7,
) -> dict[str, pd.DataFrame]:
    """Build strictly causal eligibility & market-cap pool masks at close of day T."""
    cal = panels.cal
    codes = panels.codes

    tradable = (
        (panels.amount_yuan > 0)
        & panels.circ_mv.notna()
        & (panels.circ_mv > 0)
        & panels.adj_close.notna()
        & (panels.adj_close > 0)
        & panels.raw_close.notna()
        & (panels.raw_close > 0)
    )
    amt_med20 = panels.amount_yuan.rolling(20, min_periods=5).median()
    elig_safe = (
        tradable
        & (~panels.is_st)
        & (panels.listed_days >= min_listed_days)
        & (panels.raw_close >= min_price)
        & (amt_med20 >= min_amt_med20)
        & (~panels.pit_fin_risk)
    ).fillna(False)

    mc_cols = [c for c in codes if c.startswith(("SH60", "SZ00", "SZ30"))]
    mc_mask = pd.DataFrame(False, index=cal, columns=codes)
    if mc_cols:
        mc_mask[mc_cols] = True
    elig_safe_mc = (elig_safe & mc_mask).fillna(False)

    mv_rank_all = panels.circ_mv.where(elig_safe).rank(axis=1, ascending=True, method="first")
    mv_rank_mc = panels.circ_mv.where(elig_safe_mc).rank(axis=1, ascending=True, method="first")

    # Hard risk-free hold mask (allows a held stock to drift slightly past Bot400/800 without panic-selling,
    # while still forcing exit on ST / PIT financial risk / price collapse)
    hold_safe = (tradable & (~panels.is_st) & (~panels.pit_fin_risk)).fillna(False)
    hold_safe_mc = (hold_safe & mc_mask).fillna(False)

    return {
        "tradable": tradable,
        "elig_safe": elig_safe,
        "elig_safe_mc": elig_safe_mc,
        "hold_safe": hold_safe,
        "hold_safe_mc": hold_safe_mc,
        "mc_mask": mc_mask,
        "mv_rank_safe": mv_rank_all,
        "pool_bot400": (elig_safe & (mv_rank_all <= 400)).fillna(False),
        "pool_bot800": (elig_safe & (mv_rank_all <= 800)).fillna(False),
        "pool_bot1500": (elig_safe & (mv_rank_all <= 1500)).fillna(False),
        "pool_bot400_mc": (elig_safe_mc & (mv_rank_mc <= 400)).fillna(False),
        "pool_bot800_mc": (elig_safe_mc & (mv_rank_mc <= 800)).fillna(False),
        "pool_bot1500_mc": (elig_safe_mc & (mv_rank_mc <= 1500)).fillna(False),
    }


# ---------------------------------------------------------------------------
# Portfolio Builders (Strictly Causal at Day T Close)
# ---------------------------------------------------------------------------


def _rank_desc_indices(indices: list[int], scores: np.ndarray, codes: list[str]) -> list[int]:
    """Sort indices by score descending (NaN last), tie-breaking deterministically by ticker ascending."""
    return sorted(
        indices,
        key=lambda j: (0, -float(scores[j]), codes[j]) if np.isfinite(scores[j]) else (1, 0.0, codes[j]),
    )


def _rank_worst_unlocked(
    indices: list[int],
    scores: np.ndarray,
    hold_days: np.ndarray,
    codes: list[str],
) -> list[int]:
    """Sort unlocked holdings worst-ranked first; ties broken by oldest holding (`hold_days` desc), then code."""
    return sorted(
        indices,
        key=lambda j: (
            (0, float(scores[j]), -int(hold_days[j]), codes[j])
            if np.isfinite(scores[j])
            else (-1, 0.0, -int(hold_days[j]), codes[j])
        ),
    )


def cascade_step_decision(
    held_idxs: list[int],
    hold_days: np.ndarray,
    scores: np.ndarray,
    buy_elig: np.ndarray,
    hold_elig: np.ndarray | None,
    codes: list[str],
    cfg: CascadeConfig,
) -> tuple[list[int], list[int]]:
    """Core Cascade TopK / DropN / HoldThresh single-day selection decision.

    Guarantees:
      - Strictly capped at `cfg.top_k` target slots.
      - Never voluntarily sells a holding with `hold_days[j] < cfg.hold_thresh`.
      - Skips hold-locked holdings to the next worst-ranked (and oldest if tied) unlocked holding!
      - Only swaps an unlocked holding if a strictly higher-scoring unheld candidate exists.

    Returns:
      (sell_list, ranked_unheld_candidates)
        - `sell_list`: ordered list of currently held indices marked to sell.
        - `ranked_unheld_candidates`: all eligible unheld candidates sorted best-first, so the
          caller can fill `max(0, top_k - remaining_held)` slots while skipping limit-up / STAR lot blocks.
    """
    held_set = set(held_idxs)
    buy_cands = [int(j) for j in np.where(buy_elig & np.isfinite(scores))[0] if int(j) not in held_set]
    unheld_ranked = _rank_desc_indices(buy_cands, scores, codes)

    # 1) Partition held positions into forced exits vs valid holdings
    forced_sells: list[int] = []
    held_valid: list[int] = []
    for j in held_idxs:
        is_missing = not np.isfinite(scores[j])
        is_inelig = (hold_elig is not None) and (not bool(hold_elig[j]))
        if cfg.force_exit_ineligible and (is_missing or is_inelig):
            forced_sells.append(j)
        else:
            held_valid.append(j)

    locked_set = {j for j in held_valid if int(hold_days[j]) < cfg.hold_thresh}
    unlocked_pool = [j for j in held_valid if j not in locked_set]
    unlocked_worst_first = _rank_worst_unlocked(unlocked_pool, scores, hold_days, codes)

    sell_list: list[int] = list(forced_sells)
    sell_set: set[int] = set(sell_list)

    # 2) Enforce strict TopK slot cap if valid holdings somehow exceed top_k
    held_pool_count = len(held_valid)
    if held_pool_count > cfg.top_k:
        excess = held_pool_count - cfg.top_k
        excess_drops = unlocked_worst_first[:excess]
        sell_list.extend(excess_drops)
        sell_set.update(excess_drops)
        unlocked_worst_first = unlocked_worst_first[excess:]
        held_pool_count -= len(excess_drops)

    # 3) Voluntary Cascade DropN swaps (skipping locked holdings to worst/oldest unlocked holdings)
    rem_swap_cap = max(0, cfg.n_drop - len(sell_list))
    open_slots = max(0, cfg.top_k - held_pool_count)
    if rem_swap_cap > 0 and unlocked_worst_first and len(unheld_ranked) > open_slots:
        swap_cands = unheld_ranked[open_slots : open_slots + rem_swap_cap]
        max_pairs = min(rem_swap_cap, len(unlocked_worst_first), len(swap_cands))
        for p_i in range(max_pairs):
            u_idx = unlocked_worst_first[p_i]
            c_idx = swap_cands[p_i]
            u_sc = float(scores[u_idx]) if np.isfinite(scores[u_idx]) else -np.inf
            c_sc = float(scores[c_idx])
            if c_sc > u_sc:
                sell_list.append(u_idx)
                sell_set.add(u_idx)
            else:
                break

    return sell_list, unheld_ranked


def build_buffer_weights(
    score_df: pd.DataFrame,
    elig_df: pd.DataFrame,
    top_k: int = 20,
    hold_buffer: int = 60,
    rebal_freq: int = 5,
    exposure_s: pd.Series | None = None,
    start_date: str = "2019-12-20",
    end_date: str = "2026-12-31",
) -> pd.DataFrame:
    """Build strictly causal target weights with rank-buffer & periodic rebalance.

    On rebalance days:
      - Keep existing holdings that remain eligible AND rank <= hold_buffer.
      - Fill remaining slots up to top_k with highest-scoring eligible candidates.
      - Equal-weight target among selected holdings.
    Every day:
      - Scale base equal weights by causal `exposure_s[t]` (so Track B overlays react daily).
    """
    cal = score_df.index
    codes = list(score_df.columns)
    n_days, n_stocks = score_df.shape

    score_np = score_df.to_numpy(dtype=np.float64, copy=False)
    elig_np = elig_df.reindex(index=cal, columns=codes).fillna(False).to_numpy(dtype=bool, copy=False)
    exp_np = (
        exposure_s.reindex(cal).fillna(1.0).clip(0.0, 1.0).to_numpy(dtype=np.float64)
        if exposure_s is not None
        else np.ones(n_days, dtype=np.float64)
    )

    w_mat = np.zeros((n_days, n_stocks), dtype=np.float32)
    mask = (cal >= pd.Timestamp(start_date)) & (cal <= pd.Timestamp(end_date))
    active_indices = np.where(mask)[0]

    held: set[int] = set()
    base_w = np.zeros(n_stocks, dtype=np.float32)
    step_i = 0

    for t in active_indices:
        elig_idx = np.where(elig_np[t] & np.isfinite(score_np[t]))[0]
        if len(elig_idx) == 0:
            # Skip warmup days before first valid predictions without advancing rebalance cadence
            if not held:
                continue
            held = set()
            base_w = np.zeros(n_stocks, dtype=np.float32)
            w_mat[t] = 0.0
            step_i += 1
            continue

        if step_i % rebal_freq == 0:
            sc = score_np[t, elig_idx]
            # Deterministic sort: score desc, then stock index asc (codes sorted)
            order = elig_idx[np.lexsort((elig_idx, -sc))]
            rank_map = {int(idx): r + 1 for r, idx in enumerate(order)}

            kept = [idx for idx in held if rank_map.get(idx, 10**9) <= hold_buffer]
            kept_set = set(kept)
            needed = max(0, top_k - len(kept))
            adds = [int(idx) for idx in order if int(idx) not in kept_set][:needed]
            sel = kept + adds
            # Strict cap at top_k
            if len(sel) > top_k:
                sel = sorted(sel, key=lambda idx: rank_map.get(idx, 10**9))[:top_k]
            held = set(sel)
            base_w = np.zeros(n_stocks, dtype=np.float32)
            if sel:
                base_w[sel] = np.float32(1.0 / len(sel))

        w_mat[t] = base_w * np.float32(exp_np[t])
        step_i += 1

    return pd.DataFrame(w_mat, index=cal, columns=codes)


def build_cascade_weights(
    score_df: pd.DataFrame,
    elig_df: pd.DataFrame,
    top_k: int = 20,
    n_drop: int = 2,
    hold_thresh: int = 5,
    exposure_s: pd.Series | None = None,
    hold_elig_df: pd.DataFrame | None = None,
    force_exit_ineligible: bool = True,
    start_date: str = "2019-12-20",
    end_date: str = "2026-12-31",
) -> pd.DataFrame:
    """Build strictly causal daily Cascade TopK / DropN / HoldThresh target weights.

    Holding-day semantics (aligned 100% with T+1 execution):
      - A stock added at day `t` close enters on `t+1` -> assigned `hold_days = 0` at day `t` close.
      - At start of each subsequent day `t+1`, all held stocks increment `hold_days += 1`.
      - Thus on `t+1` close `hold_days == 1` (locked if `hold_thresh > 1`), ...,
        on `t + hold_thresh` close `hold_days == hold_thresh` (unlocked to sell on `t + hold_thresh + 1`).
    """
    cal = score_df.index
    codes = list(score_df.columns)
    n_days, n_stocks = score_df.shape

    score_np = score_df.to_numpy(dtype=np.float64, copy=False)
    elig_np = elig_df.reindex(index=cal, columns=codes).fillna(False).to_numpy(dtype=bool, copy=False)
    hold_elig_np = (
        hold_elig_df.reindex(index=cal, columns=codes).fillna(False).to_numpy(dtype=bool, copy=False)
        if hold_elig_df is not None
        else elig_np
    )
    exp_np = (
        exposure_s.reindex(cal).fillna(1.0).clip(0.0, 1.0).to_numpy(dtype=np.float64)
        if exposure_s is not None
        else np.ones(n_days, dtype=np.float64)
    )

    cfg = CascadeConfig(
        top_k=top_k,
        n_drop=n_drop,
        hold_thresh=hold_thresh,
        force_exit_ineligible=force_exit_ineligible,
    )

    w_mat = np.zeros((n_days, n_stocks), dtype=np.float32)
    mask = (cal >= pd.Timestamp(start_date)) & (cal <= pd.Timestamp(end_date))
    active_indices = np.where(mask)[0]

    held_idxs: list[int] = []
    hold_days = np.zeros(n_stocks, dtype=np.int32)

    for t in active_indices:
        # Increment holding days for existing holdings (since they were held through day t)
        for j in held_idxs:
            hold_days[j] += 1

        has_cands = bool(np.any(elig_np[t] & np.isfinite(score_np[t])))
        if not has_cands and not held_idxs:
            continue

        sell_list, unheld_ranked = cascade_step_decision(
            held_idxs=held_idxs,
            hold_days=hold_days,
            scores=score_np[t],
            buy_elig=elig_np[t],
            hold_elig=hold_elig_np[t],
            codes=codes,
            cfg=cfg,
        )

        sell_set = set(sell_list)
        kept = [j for j in held_idxs if j not in sell_set]
        for j in sell_set:
            hold_days[j] = 0

        buy_slots = max(0, top_k - len(kept))
        adds = unheld_ranked[:buy_slots]
        for j in adds:
            hold_days[j] = 0

        held_idxs = kept + adds
        if held_idxs:
            w_val = np.float32(exp_np[t] / len(held_idxs))
            w_mat[t, held_idxs] = w_val

    return pd.DataFrame(w_mat, index=cal, columns=codes)


# ---------------------------------------------------------------------------
# Track B: Strictly Causal Regime Features & Anti-Stampede Overlays
# ---------------------------------------------------------------------------


def build_causal_regime_frame(
    panels: V2PanelStore,
    pool_bot400: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build strictly causal daily micro-cap regime & stress indicators (row T uses data <= T close ONLY).

    Merges precomputed `panels.regime` columns when available and fills any missing standard
    columns causally from `panels` so overlays never suffer from schema mismatch.
    """
    cal = panels.cal
    if pool_bot400 is None:
        masks = compute_eligibility_masks(panels)
        pool_bot400 = masks["pool_bot400"]

    # Strictly causal EW index: membership determined at T-1 close (`pool_bot400.shift(1)`) earns day T return
    p400_prev = pool_bot400.shift(1, fill_value=False).astype(bool)
    ew_ret = panels.adj_ret.where(p400_prev).mean(axis=1).fillna(0.0)
    micro_ew = (1.0 + ew_ret).cumprod()

    df = pd.DataFrame(index=cal)
    df["micro_ew"] = micro_ew
    df["micro_ret_1d"] = ew_ret
    df["micro_ret_5d"] = micro_ew / micro_ew.shift(5) - 1.0
    df["micro_ret_10d"] = micro_ew / micro_ew.shift(10) - 1.0
    df["micro_ret_20d"] = micro_ew / micro_ew.shift(20) - 1.0
    df["micro_dd_10d"] = micro_ew / micro_ew.rolling(10, min_periods=2).max() - 1.0
    df["micro_dd_60d"] = micro_ew / micro_ew.rolling(60, min_periods=5).max() - 1.0
    df["micro_ma10"] = micro_ew.rolling(10, min_periods=10).mean()
    df["micro_ma20"] = micro_ew.rolling(20, min_periods=20).mean()
    df["micro_ma60"] = micro_ew.rolling(60, min_periods=60).mean()
    df["micro_ma120"] = micro_ew.rolling(120, min_periods=120).mean()
    df["micro_vol20"] = ew_ret.rolling(20, min_periods=10).std() * math.sqrt(252.0)

    # Breadth: % of Bot400 stocks above 20d / 60d MA at day T close
    ma20_px = panels.adj_close.rolling(20, min_periods=10).mean()
    ma60_px = panels.adj_close.rolling(60, min_periods=30).mean()
    df["bot400_breadth_ma20"] = (panels.adj_close > ma20_px).astype(float).where(pool_bot400).mean(axis=1).fillna(0.5)
    df["bot400_breadth_ma60"] = (panels.adj_close > ma60_px).astype(float).where(pool_bot400).mean(axis=1).fillna(0.5)

    # Limit-down / limit-up stress ratio inside Bot400 at day T close
    df["bot400_limdn_ratio"] = panels.limit_down_close.astype(float).where(pool_bot400).mean(axis=1).fillna(0.0)
    df["bot400_limdn_ma3"] = df["bot400_limdn_ratio"].rolling(3, min_periods=1).mean()
    df["bot400_limup_ratio"] = panels.limit_up_close.astype(float).where(pool_bot400).mean(axis=1).fillna(0.0)

    # Bot400 turnover-share crowding z-score (60d trailing)
    tot_amt = panels.amount_yuan.where(panels.amount_yuan > 0).sum(axis=1).replace(0.0, np.nan)
    b400_amt = panels.amount_yuan.where(pool_bot400 & (panels.amount_yuan > 0)).sum(axis=1)
    amt_share = (b400_amt / tot_amt).fillna(0.0)
    sh_mu = amt_share.rolling(60, min_periods=20).mean()
    sh_sd = amt_share.rolling(60, min_periods=20).std().replace(0.0, np.nan)
    df["bot400_amt_share"] = amt_share
    df["bot400_amt_share_z60"] = ((amt_share - sh_mu) / sh_sd).clip(-5.0, 5.0).fillna(0.0)

    # Overlay precomputed regime columns if present in panels.regime
    if panels.regime is not None:
        ext = panels.regime.reindex(cal)
        for col in ("bot400_breadth_ma20", "bot400_breadth_ma60", "bot400_limdn_ratio", "bot400_limup_ratio", "bot400_amt_share_z60"):
            if col in ext.columns:
                df[col] = ext[col].astype(float).combine_first(df[col])
        df["bot400_limdn_ma3"] = df["bot400_limdn_ratio"].rolling(3, min_periods=1).mean()

    return df


def _slow_ma_sample_mask(
    index: pd.DatetimeIndex,
    rebal_freq: int,
    anchor_date: pd.Timestamp = ANCHOR_DATE,
) -> np.ndarray:
    """Anchor periodic sampling to fixed `ANCHOR_DATE` so slicing start date never shifts phase."""
    n = len(index)
    if n == 0 or rebal_freq <= 1:
        return np.ones(n, dtype=bool)
    idx = pd.DatetimeIndex(index)
    if idx[0] <= anchor_date <= idx[-1]:
        anchor_pos = int(idx.searchsorted(anchor_date))
        offsets = np.arange(n, dtype=np.int64) - anchor_pos
    elif idx[0] > anchor_date:
        base_offset = int(np.busday_count(anchor_date.date(), idx[0].date()))
        offsets = base_offset + np.arange(n, dtype=np.int64)
    else:
        base_offset = -int(np.busday_count(idx[0].date(), anchor_date.date()))
        offsets = base_offset + np.arange(n, dtype=np.int64)
    return (offsets % rebal_freq) == 0


def overlay_legacy_slow_ma(
    regime_df: pd.DataFrame,
    ma_fast: int = 60,
    ma_slow: int = 120,
    rebal_freq: int = 5,
    mid_exp: float = 0.70,
    bear_exp: float = 0.35,
) -> pd.Series:
    """Legacy SlowMA60/120 weekly-checked partial de-risking (parity with V1 `exp_slow_trend`)."""
    micro_ew = regime_df["micro_ew"]
    f = micro_ew.rolling(ma_fast, min_periods=ma_fast).mean()
    s = micro_ew.rolling(ma_slow, min_periods=ma_slow).mean()
    raw = pd.Series(mid_exp, index=micro_ew.index, dtype="float64")
    raw[micro_ew > f] = 1.0
    raw[micro_ew <= s] = bear_exp
    # Warmup stays 1.0
    raw[s.isna()] = 1.0
    if rebal_freq > 1:
        sample_mask = _slow_ma_sample_mask(pd.DatetimeIndex(micro_ew.index), rebal_freq)
        sampled = pd.Series(np.nan, index=micro_ew.index, dtype="float64")
        sampled.loc[sample_mask] = raw.loc[sample_mask]
        return sampled.ffill().fillna(1.0)
    return raw.fillna(1.0)


def overlay_fast_crash_brake(
    regime_df: pd.DataFrame,
    brake_exp: float = 0.25,
    dd10_thresh: float = -0.09,
    limdn_thresh: float = 0.08,
    limdn_ma3_thresh: float = 0.05,
    breadth_low: float = 0.15,
    reentry_ret5: float = 0.045,
    breadth_reentry: float = 0.35,
    min_brake_days: int = 2,
) -> pd.Series:
    """Fast Asymmetric Micro-Crash Brake with rapid V-reentry.

    Strictly causal state machine evaluated at close of day T (applied at T+1):
      - Default: 1.0 (full invested to avoid alpha bleed in normal regimes).
      - Trigger -> `brake_exp` if ANY acute stampede condition hits:
          (a) 10d drawdown/return < dd10_thresh AND micro_ew < MA20, OR
          (b) Bot400 limit-down ratio >= limdn_thresh (or 3d MA >= limdn_ma3_thresh), OR
          (c) Bot400 breadth (< MA20) <= breadth_low AND micro_ew < MA20.
      - Fast V-Reentry -> 1.0 (after `min_brake_days`) when:
          (a) micro_ew > MA10 (and limit-down ratio < 0.04), OR
          (b) 5d rebound >= reentry_ret5 AND limit-down ratio < 0.03, OR
          (c) Bot400 breadth >= breadth_reentry AND limit-down ratio < 0.03.
    """
    ew = regime_df["micro_ew"].to_numpy(dtype=np.float64)
    ma10 = regime_df["micro_ma10"].to_numpy(dtype=np.float64)
    ma20 = regime_df["micro_ma20"].to_numpy(dtype=np.float64)
    r5 = regime_df["micro_ret_5d"].to_numpy(dtype=np.float64)
    r10 = regime_df["micro_ret_10d"].to_numpy(dtype=np.float64)
    dd10 = regime_df["micro_dd_10d"].to_numpy(dtype=np.float64)
    br20 = regime_df["bot400_breadth_ma20"].to_numpy(dtype=np.float64)
    ld = regime_df["bot400_limdn_ratio"].to_numpy(dtype=np.float64)
    ld3 = regime_df["bot400_limdn_ma3"].to_numpy(dtype=np.float64)

    n = len(ew)
    out = np.ones(n, dtype=np.float64)
    braked = False
    days_in_brake = 0

    for i in range(n):
        below_ma20 = np.isfinite(ma20[i]) and (ew[i] < ma20[i])
        dd_hit = (
            ((np.isfinite(dd10[i]) and dd10[i] < dd10_thresh) or (np.isfinite(r10[i]) and r10[i] < dd10_thresh))
            and below_ma20
        )
        limdn_hit = (np.isfinite(ld[i]) and ld[i] >= limdn_thresh) or (np.isfinite(ld3[i]) and ld3[i] >= limdn_ma3_thresh)
        breadth_hit = np.isfinite(br20[i]) and (br20[i] <= breadth_low) and below_ma20

        if not braked:
            if dd_hit or limdn_hit or breadth_hit:
                braked = True
                days_in_brake = 1
                out[i] = brake_exp
            else:
                out[i] = 1.0
        else:
            calm_limdn = (not np.isfinite(ld[i])) or (ld[i] < 0.03)
            reclaim_ma10 = np.isfinite(ma10[i]) and (ew[i] > ma10[i]) and ((not np.isfinite(ld[i])) or ld[i] < 0.04)
            v_rebound = np.isfinite(r5[i]) and (r5[i] >= reentry_ret5) and calm_limdn
            breadth_ok = np.isfinite(br20[i]) and (br20[i] >= breadth_reentry) and calm_limdn

            if days_in_brake >= min_brake_days and (reclaim_ma10 or v_rebound or breadth_ok) and (not limdn_hit):
                braked = False
                days_in_brake = 0
                out[i] = 1.0
            else:
                days_in_brake += 1
                out[i] = brake_exp

    return pd.Series(out, index=regime_df.index, dtype="float64")


def overlay_vol_target_crowding(
    regime_df: pd.DataFrame,
    target_vol: float = 0.22,
    min_exp: float = 0.25,
    crowd_z_start: float = 1.5,
    crowd_slope: float = 0.25,
    crowd_floor: float = 0.50,
    rebal_freq: int = 5,
    fast_drop_thresh: float = 0.15,
) -> pd.Series:
    """Realized Volatility Targeting + Bot400 Turnover-Share Crowding Gate (strictly causal).

    - Vol multiplier: `clip(target_vol / max(vol20, 0.08), min_exp, 1.0)`.
    - Crowding multiplier: tapers exposure when `bot400_amt_share_z60 > crowd_z_start`.
    - Updates every `rebal_freq` days, plus immediate defensive step-down if target drops by >= `fast_drop_thresh`.
    """
    vol20 = regime_df["micro_vol20"].to_numpy(dtype=np.float64)
    cz = regime_df["bot400_amt_share_z60"].to_numpy(dtype=np.float64)
    n = len(vol20)

    safe_vol = np.where(np.isfinite(vol20) & (vol20 > 0.08), vol20, target_vol)
    vol_exp = np.clip(target_vol / safe_vol, min_exp, 1.0)
    safe_cz = np.where(np.isfinite(cz), cz, 0.0)
    crowd_mult = np.where(
        safe_cz > crowd_z_start,
        np.clip(1.0 - crowd_slope * (safe_cz - crowd_z_start), crowd_floor, 1.0),
        1.0,
    )
    raw = np.clip(vol_exp * crowd_mult, min_exp, 1.0)

    out = np.ones(n, dtype=np.float64)
    cur = 1.0
    for i in range(n):
        if i % rebal_freq == 0 or raw[i] <= cur - fast_drop_thresh:
            cur = float(raw[i])
        out[i] = cur
    return pd.Series(out, index=regime_df.index, dtype="float64")


def overlay_composite_brake_trend(
    regime_df: pd.DataFrame,
    brake_exp: float = 0.20,
    mid_trend_exp: float = 0.75,
    bear_trend_exp: float = 0.50,
    dd10_thresh: float = -0.09,
    limdn_thresh: float = 0.08,
    breadth_low: float = 0.15,
    crowd_z_cap: float = 2.0,
    crowd_bear_cap: float = 0.65,
) -> pd.Series:
    """Composite Anti-Stampede Overlay: Fast Crash Brake + Mild Trend Filter + Crowding Cap."""
    brake_s = overlay_fast_crash_brake(
        regime_df,
        brake_exp=brake_exp,
        dd10_thresh=dd10_thresh,
        limdn_thresh=limdn_thresh,
        breadth_low=breadth_low,
    )
    trend_s = overlay_legacy_slow_ma(
        regime_df,
        ma_fast=60,
        ma_slow=120,
        rebal_freq=5,
        mid_exp=mid_trend_exp,
        bear_exp=bear_trend_exp,
    )
    comp = np.minimum(brake_s.to_numpy(dtype=np.float64), trend_s.to_numpy(dtype=np.float64))

    ew = regime_df["micro_ew"].to_numpy(dtype=np.float64)
    ma20 = regime_df["micro_ma20"].to_numpy(dtype=np.float64)
    cz = regime_df["bot400_amt_share_z60"].to_numpy(dtype=np.float64)
    crowded_weak = np.isfinite(cz) & (cz > crowd_z_cap) & np.isfinite(ma20) & (ew < ma20)
    comp = np.where(crowded_weak, np.minimum(comp, crowd_bear_cap), comp)

    return pd.Series(np.clip(comp, 0.0, 1.0), index=regime_df.index, dtype="float64")


def build_defensive_sleeve(
    exposure_s: pd.Series,
    sleeve_type: SleeveType,
    panels: V2PanelStore,
    csi300_v3v1_nav: pd.Series | None = None,
    mmf_annual: float = 0.02,
    gate_csi300_bull: bool = True,
) -> dict[str, Any]:
    """Construct strictly causal defensive sleeve weights, return series, cost, and cash yield.

    Returns dict with keys: `defensive_weights`, `defensive_ret`, `defensive_cost`, `cash_yield_annual`.
    """
    cal = panels.cal
    exp_aligned = exposure_s.reindex(cal).fillna(1.0).clip(0.0, 1.0)
    idle_w = (1.0 - exp_aligned).clip(0.0, 1.0)

    if sleeve_type == "cash_mmf":
        daily_mmf = (1.0 + mmf_annual) ** (1.0 / 252.0) - 1.0
        return {
            "defensive_weights": pd.Series(0.0, index=cal, dtype="float64"),
            "defensive_ret": pd.Series(daily_mmf, index=cal, dtype="float64"),
            "defensive_cost": 0.0,
            "cash_yield_annual": mmf_annual,
        }

    if sleeve_type == "csi300_index":
        csi_px = panels.benchmarks["SH000300"].reindex(cal).ffill()
        csi_ret = csi_px.pct_change().fillna(0.0)
        if gate_csi300_bull:
            csi_bull = csi_px > csi_px.rolling(60, min_periods=30).mean()
            def_w = idle_w.where(csi_bull, 0.0)
        else:
            def_w = idle_w
        return {
            "defensive_weights": def_w,
            "defensive_ret": csi_ret,
            "defensive_cost": 0.0005,
            "cash_yield_annual": mmf_annual,
        }

    if sleeve_type == "csi300_v3v1":
        if csi300_v3v1_nav is None or csi300_v3v1_nav.empty:
            raise ValueError("csi300_v3v1_nav must be provided for sleeve_type='csi300_v3v1'")
        nav_aligned = csi300_v3v1_nav.reindex(cal).ffill()
        v3_ret = nav_aligned.pct_change().fillna(0.0)
        # Only allocate where CSI300 V3+V1 NAV exists; rest stays in MMF cash
        has_nav = nav_aligned.notna()
        def_w = idle_w.where(has_nav, 0.0)
        return {
            "defensive_weights": def_w,
            "defensive_ret": v3_ret,
            "defensive_cost": 0.0010,
            "cash_yield_annual": mmf_annual,
        }

    raise ValueError(f"Unsupported sleeve_type: {sleeve_type}")


# ---------------------------------------------------------------------------
# Performance Metrics, Deciles & Portfolio Allocator
# ---------------------------------------------------------------------------


def compute_metrics(
    nav: pd.Series,
    turnover: pd.Series | None = None,
    exposure: pd.Series | None = None,
    start: str | None = None,
    end: str | None = None,
    stock_exposure: pd.Series | None = None,
) -> dict[str, Any]:
    """Compute comprehensive portfolio performance & stress-window metrics."""
    s = nav.dropna().copy()
    if start:
        s = s[s.index >= pd.Timestamp(start)]
    if end:
        s = s[s.index <= pd.Timestamp(end)]
    if len(s) < 2:
        return {"n_days": int(len(s))}

    s = s / float(s.iloc[0])
    n_days = len(s)
    daily_ret = s.pct_change().fillna(0.0)
    total_ret = float(s.iloc[-1] - 1.0)
    cagr_252 = float((1.0 + total_ret) ** (252.0 / max(n_days - 1, 1)) - 1.0) if total_ret > -1.0 else -1.0
    cal_days = max((s.index[-1] - s.index[0]).days, 1)
    cagr_cal = float((1.0 + total_ret) ** (365.25 / cal_days) - 1.0) if total_ret > -1.0 else -1.0
    vol = float(daily_ret.std() * math.sqrt(252.0))
    sharpe = float((daily_ret.mean() * 252.0) / vol) if vol > 1e-12 else 0.0
    neg_ret = daily_ret[daily_ret < 0.0]
    down_vol = float(neg_ret.std() * math.sqrt(252.0)) if len(neg_ret) > 1 else 0.0
    sortino = float((daily_ret.mean() * 252.0) / down_vol) if down_vol > 1e-12 else 0.0

    roll_max = s.cummax()
    dd = s / roll_max - 1.0
    mdd = float(dd.min())
    calmar = float(cagr_252 / abs(mdd)) if mdd < -1e-9 else 0.0
    win_rate = float((daily_ret > 0).mean())

    ann_rets: dict[str, float] = {}
    for yr, grp in s.groupby(s.index.year):
        if len(grp) < 5:
            continue
        prev_idx = s.index.get_loc(grp.index[0]) - 1
        base = float(s.iloc[prev_idx]) if prev_idx >= 0 else float(grp.iloc[0])
        ann_rets[str(yr)] = round(float(grp.iloc[-1] / base - 1.0) * 100.0, 2)

    def window_ret(d0: str, d1: str) -> float | None:
        sub = s[(s.index >= pd.Timestamp(d0)) & (s.index <= pd.Timestamp(d1))]
        if len(sub) < 2:
            return None
        prev_i = s.index.get_loc(sub.index[0]) - 1
        base = float(s.iloc[prev_i]) if prev_i >= 0 else float(sub.iloc[0])
        return round(float(sub.iloc[-1] / base - 1.0) * 100.0, 2)

    out: dict[str, Any] = {
        "total_ret_pct": round(total_ret * 100.0, 2),
        "cagr_252_pct": round(cagr_252 * 100.0, 2),
        "cagr_cal_pct": round(cagr_cal * 100.0, 2),
        "ann_vol_pct": round(vol * 100.0, 2),
        "sharpe": round(sharpe, 2),
        "sortino": round(sortino, 2),
        "mdd_pct": round(mdd * 100.0, 2),
        "calmar": round(calmar, 2),
        "win_rate_pct": round(win_rate * 100.0, 2),
        "n_days": n_days,
        "annual_returns_pct": ann_rets,
        "quake_2024_jf_pct": window_ret("2024-01-02", "2024-02-08"),
        "apr_2024_pct": window_ret("2024-04-01", "2024-04-30"),
    }
    if turnover is not None:
        t_sub = turnover.reindex(s.index).fillna(0.0)
        out["ann_turnover"] = round(float(t_sub.mean() * 252.0), 2)
    if exposure is not None:
        e_sub = exposure.reindex(s.index).fillna(0.0)
        out["avg_exposure_pct"] = round(float(e_sub.mean() * 100.0), 1)
    if stock_exposure is not None:
        se_sub = stock_exposure.reindex(s.index).fillna(0.0)
        out["avg_stock_exposure_pct"] = round(float(se_sub.mean() * 100.0), 1)
    return out


def compute_decile_diagnostics(
    score_df: pd.DataFrame,
    fwd_ret_df: pd.DataFrame,
    pool_mask: pd.DataFrame,
    start: str = "2020-01-02",
    end: str = "2026-12-14",
    min_stocks_per_day: int = 30,
) -> dict[str, Any]:
    """Compute cross-sectional decile monotonicity (D1..D10 + Top5%) & Rank IC inside pool_mask."""
    cal = score_df.index
    sub_dates = cal[(cal >= pd.Timestamp(start)) & (cal <= pd.Timestamp(end))]
    if len(sub_dates) == 0:
        return {"n_days": 0}

    sc_np = score_df.reindex(index=sub_dates).to_numpy(dtype=np.float64, copy=False)
    yr_np = fwd_ret_df.reindex(index=sub_dates, columns=score_df.columns).to_numpy(dtype=np.float64, copy=False)
    pm_np = pool_mask.reindex(index=sub_dates, columns=score_df.columns).fillna(False).to_numpy(dtype=bool, copy=False)

    dec_sums = np.zeros(10, dtype=np.float64)
    dec_cnts = np.zeros(10, dtype=np.int64)
    top5_rets: list[float] = []
    daily_ics: list[float] = []

    for i in range(len(sub_dates)):
        valid = pm_np[i] & np.isfinite(sc_np[i]) & np.isfinite(yr_np[i])
        n_v = int(valid.sum())
        if n_v < min_stocks_per_day:
            continue
        s_v = sc_np[i, valid]
        y_v = yr_np[i, valid]

        # Rank IC (Spearman)
        s_rk = pd.Series(s_v).rank().to_numpy(dtype=np.float64)
        y_rk = pd.Series(y_v).rank().to_numpy(dtype=np.float64)
        s_c = s_rk - s_rk.mean()
        y_c = y_rk - y_rk.mean()
        den = math.sqrt(float(np.dot(s_c, s_c) * np.dot(y_c, y_c)))
        if den > 1e-12:
            daily_ics.append(float(np.dot(s_c, y_c) / den))

        # Sort ascending by score: D1 = lowest 10%, D10 = highest 10%
        order = np.argsort(s_v, kind="mergesort")
        y_sorted = y_v[order]
        bins = np.floor(np.arange(n_v) * 10.0 / n_v).astype(np.int32)
        bins = np.clip(bins, 0, 9)
        for d in range(10):
            m = bins == d
            if m.any():
                dec_sums[d] += float(y_sorted[m].mean())
                dec_cnts[d] += 1

        k5 = max(1, int(round(n_v * 0.05)))
        top5_rets.append(float(y_sorted[-k5:].mean()))

    if len(daily_ics) == 0:
        return {"n_days": 0}

    dec_means = [
        round(float(dec_sums[d] / dec_cnts[d]) * 100.0, 4) if dec_cnts[d] > 0 else float("nan")
        for d in range(10)
    ]
    top5_mean = round(float(np.mean(top5_rets)) * 100.0, 4) if top5_rets else float("nan")

    # Spearman monotonicity of D1..D10 mean returns vs bucket index 1..10
    dec_s = pd.Series(dec_means)
    mono = float(dec_s.corr(pd.Series(np.arange(1, 11, dtype=float)), method="spearman")) if dec_s.notna().all() else float("nan")

    ic_arr = np.asarray(daily_ics, dtype=np.float64)
    ic_mean = float(ic_arr.mean())
    ic_std = float(ic_arr.std(ddof=1)) if len(ic_arr) > 1 else 0.0
    icir = ic_mean / ic_std if ic_std > 1e-12 else 0.0

    dec_dict = {f"D{d + 1}": dec_means[d] for d in range(10)}
    dec_dict["Top5pct"] = top5_mean
    return {
        "n_days": len(daily_ics),
        "ic_mean": round(ic_mean, 4),
        "ic_std": round(ic_std, 4),
        "icir": round(icir, 3),
        "ic_pos_rate": round(float((ic_arr > 0).mean()), 3),
        "monotonicity_rho": round(mono, 3) if np.isfinite(mono) else None,
        "d10_minus_d1_pct": round(dec_means[9] - dec_means[0], 4),
        "top5_minus_d1_pct": round(top5_mean - dec_means[0], 4),
        "d10_minus_d8_pct": round(dec_means[9] - dec_means[7], 4),
        "deciles_pct": dec_dict,
    }


def sim_portfolio_allocator(
    ret_df: pd.DataFrame,
    target_weights_t: pd.DataFrame,
    switch_cost_oneway: float = 0.0015,
) -> dict[str, Any]:
    """Strictly causal multi-strategy allocator: weights computed at T close execute at T+1."""
    exec_w = target_weights_t.shift(1).reindex(index=ret_df.index, columns=ret_df.columns).fillna(0.0)
    r_np = ret_df.to_numpy(dtype=np.float64, copy=False)
    w_np = exec_w.to_numpy(dtype=np.float64, copy=False)
    n_days, n_strats = r_np.shape

    w_hold = np.zeros(n_strats, dtype=np.float64)
    nav = 1.0
    nav_arr = np.ones(n_days, dtype=np.float64)
    turn_arr = np.zeros(n_days, dtype=np.float64)
    exp_arr = np.zeros(n_days, dtype=np.float64)

    for t in range(n_days):
        if t > 0:
            r_t = np.where(np.isfinite(r_np[t]), r_np[t], 0.0)
            pnl = float(np.dot(w_hold, r_t))
            nav = nav * (1.0 + pnl)
            gross = 1.0 + pnl
            if gross > 1e-12:
                w_hold = w_hold * (1.0 + r_t) / gross
        dw = w_np[t] - w_hold
        turn = 0.5 * float(np.sum(np.abs(dw)))
        cost = float(np.sum(np.abs(dw))) * switch_cost_oneway
        nav = nav * (1.0 - cost)
        w_hold = w_np[t].copy()
        nav_arr[t] = nav
        turn_arr[t] = turn
        exp_arr[t] = float(np.sum(w_hold))

    nav_s = pd.Series(nav_arr, index=ret_df.index)
    turn_s = pd.Series(turn_arr, index=ret_df.index)
    exp_s = pd.Series(exp_arr, index=ret_df.index)
    return {
        "nav": nav_s,
        "turnover": turn_s,
        "exposure": exp_s,
        "metrics": compute_metrics(nav_s, turn_s, exp_s),
    }


# ---------------------------------------------------------------------------
# Weight-Level Realistic Simulator (NextOpen + NextClose Parity)
# ---------------------------------------------------------------------------


def run_weight_backtest(
    panels: V2PanelStore,
    target_weights: pd.DataFrame,
    cfg: WeightSimConfig | None = None,
    defensive_weights: pd.Series | None = None,
    defensive_ret: pd.Series | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    """Simulate strictly causal T-close -> T+1 execution weight-level portfolio.

    Supports BOTH:
      - `NextOpen`: signal at T close -> execute at T+1 open (`adj_open`) with strict open-price
        limit-up / limit-down / suspension locks, exact overnight (`T close -> T+1 open`) and
        intraday (`T+1 open -> T+1 close`) MTM, delisting force-close, and defensive sleeve.
      - `NextClose`: exact parity with `small_cap/engine.py` (T close -> T+1 close with close limits).
    """
    if cfg is None:
        cfg = WeightSimConfig(**overrides)
    elif overrides:
        base_d = cfg.__dict__.copy()
        base_d.update(overrides)
        cfg = WeightSimConfig(**base_d)

    cal = panels.cal
    codes = panels.codes
    n_cal = len(cal)
    n_stocks = len(codes)

    # Strict causality: target computed at close of T executes on T+1
    exec_target = target_weights.shift(1).reindex(index=cal, columns=codes).fillna(0.0)
    exec_def = (
        defensive_weights.shift(1).reindex(cal).fillna(0.0).clip(0.0, 1.0)
        if defensive_weights is not None
        else pd.Series(0.0, index=cal)
    )

    mask = (cal >= pd.Timestamp(cfg.start_date)) & (cal <= pd.Timestamp(cfg.end_date))
    dates = cal[mask]
    if len(dates) == 0:
        raise ValueError(f"No trading dates in [{cfg.start_date}, {cfg.end_date}]")
    start_i = int(cal.get_loc(dates[0]))
    end_i = int(cal.get_loc(dates[-1]))
    n_sim = end_i - start_i + 1

    amt_np = panels.amount_yuan.to_numpy(dtype=np.float64, copy=False)
    adj_close_np = panels.adj_close.to_numpy(dtype=np.float64, copy=False)
    adj_open_np = panels.adj_open.to_numpy(dtype=np.float64, copy=False)
    adj_ret_np = panels.adj_ret.to_numpy(dtype=np.float64, copy=False)
    tgt_np = exec_target.to_numpy(dtype=np.float64, copy=False)
    def_tgt_np = exec_def.to_numpy(dtype=np.float64, copy=False)
    def_ret_np = (
        defensive_ret.reindex(cal).fillna(0.0).to_numpy(dtype=np.float64)
        if defensive_ret is not None
        else np.zeros(n_cal, dtype=np.float64)
    )

    halted_thresh = max(1, int(cfg.max_consec_halted_days))

    slip_oneway = (cfg.slip_rt_bps / 10_000.0) * 0.5
    buy_fee = cfg.buy_comm_rate + slip_oneway
    sell_fee = cfg.sell_comm_rate + cfg.stamp_duty + slip_oneway
    daily_cash_rate = (1.0 + cfg.cash_yield_annual) ** (1.0 / 252.0) - 1.0 if cfg.cash_yield_annual > 0.0 else 0.0

    # Strictly causal consecutive-halted counter (warmed up strictly before start_i; zero future scan!)
    has_seen_valid = np.zeros(n_stocks, dtype=bool)
    consec_halted = np.zeros(n_stocks, dtype=np.int32)
    for t_pre in range(start_i):
        trad_pre = (
            np.isfinite(amt_np[t_pre])
            & (amt_np[t_pre] > 0.0)
            & np.isfinite(adj_close_np[t_pre])
            & (adj_close_np[t_pre] > 0.0)
        )
        has_seen_valid |= trad_pre
        consec_halted = np.where(trad_pre, 0, np.where(has_seen_valid, consec_halted + 1, 0))

    nav_arr = np.ones(n_sim, dtype=np.float64)
    turn_arr = np.zeros(n_sim, dtype=np.float64)
    exp_arr = np.zeros(n_sim, dtype=np.float64)
    stock_exp_arr = np.zeros(n_sim, dtype=np.float64)
    def_exp_arr = np.zeros(n_sim, dtype=np.float64)

    limit_up_blocks = 0
    limit_down_locks = 0
    delist_closes = 0

    if cfg.exec_mode == "NextClose":
        # Exact parity path with small_cap/engine.py
        lim_up_np = panels.limit_up_close.to_numpy(dtype=bool, copy=False)
        lim_dn_np = panels.limit_down_close.to_numpy(dtype=bool, copy=False)

        w_hold = np.zeros(n_stocks, dtype=np.float64)
        w_def = 0.0
        nav = 1.0

        for k, t in enumerate(range(start_i, end_i + 1)):
            if k > 0:
                r_stock = adj_ret_np[t]
                r_stock = np.where(np.isfinite(r_stock), r_stock, 0.0)
                stock_pnl = float(np.dot(w_hold, r_stock))
                def_pnl = w_def * float(def_ret_np[t])
                w_idle = max(0.0, 1.0 - float(np.sum(w_hold)) - w_def)
                cash_pnl = w_idle * daily_cash_rate
                gross = 1.0 + stock_pnl + def_pnl + cash_pnl
                nav = nav * gross
                if gross > 1e-12:
                    w_hold = w_hold * (1.0 + r_stock) / gross
                    w_def = w_def * (1.0 + float(def_ret_np[t])) / gross

            tradable = np.isfinite(amt_np[t]) & (amt_np[t] > 0.0) & np.isfinite(adj_close_np[t]) & (adj_close_np[t] > 0.0)
            has_seen_valid |= tradable
            consec_halted = np.where(tradable, 0, np.where(has_seen_valid, consec_halted + 1, 0))

            # Strictly causal delisting settlement after >= max_consec_halted_days consecutive halted days
            delist_cost = 0.0
            held_idx = np.where(w_hold > 1e-8)[0]
            for j in held_idx:
                if consec_halted[j] >= halted_thresh:
                    delist_cost += w_hold[j] * (sell_fee + cfg.delist_haircut)
                    w_hold[j] = 0.0
                    delist_closes += 1

            w_tgt = tgt_np[t]
            can_buy = tradable & (~lim_up_np[t])
            can_sell = tradable & (~lim_dn_np[t])

            want_sell = (w_hold > 1e-8) & (w_tgt < w_hold - 1e-8)
            locked_sell = want_sell & (~can_sell)
            limit_down_locks += int(np.sum(locked_sell))
            want_buy = w_tgt > w_hold + 1e-8
            limit_up_blocks += int(np.sum(want_buy & (~can_buy)))

            w_next = w_hold.copy()
            sell_mask = want_sell & can_sell
            w_next[sell_mask] = w_tgt[sell_mask]

            total_tgt_exp = float(np.sum(w_tgt))
            buy_candidates = want_buy & can_buy
            keep_weight = float(np.sum(w_next[~buy_candidates]))
            desired_buy_add = float(np.sum(w_tgt[buy_candidates] - w_hold[buy_candidates]))
            max_add = max(0.0, min(1.0 - keep_weight, total_tgt_exp - keep_weight))
            if desired_buy_add > 1e-9 and max_add > 1e-9:
                scale = min(1.0, max_add / desired_buy_add)
                w_next[buy_candidates] = w_hold[buy_candidates] + scale * (w_tgt[buy_candidates] - w_hold[buy_candidates])

            dw = w_next - w_hold
            buy_val = float(np.sum(np.maximum(dw, 0.0)))
            sell_val = float(np.sum(np.maximum(-dw, 0.0)))

            cur_stock_exp = float(np.sum(w_next))
            w_def_next = min(float(def_tgt_np[t]), max(0.0, 1.0 - cur_stock_exp))
            def_turn = abs(w_def_next - w_def)

            cost = buy_val * buy_fee + sell_val * sell_fee + delist_cost + def_turn * cfg.defensive_cost
            nav = nav * (1.0 - cost)
            w_hold = w_next
            w_def = w_def_next

            nav_arr[k] = nav
            turn_arr[k] = 0.5 * (buy_val + sell_val + def_turn)
            stock_exp_arr[k] = cur_stock_exp
            def_exp_arr[k] = w_def
            exp_arr[k] = cur_stock_exp + w_def
    else:
        # NextOpen: dollar-conserving two-step overnight + intraday MTM with strict open-price locks
        lim_up_np = panels.limit_up_open.to_numpy(dtype=bool, copy=False)
        lim_dn_np = panels.limit_down_open.to_numpy(dtype=bool, copy=False)

        v_hold = np.zeros(n_stocks, dtype=np.float64)
        v_def = 0.0
        v_cash = 1.0

        # Track last valid adj_close strictly prior to day t
        last_close = np.full(n_stocks, np.nan, dtype=np.float64)
        for t_pre in range(start_i):
            c_pre = adj_close_np[t_pre]
            ok_pre = np.isfinite(c_pre) & (c_pre > 0.0)
            last_close[ok_pre] = c_pre[ok_pre]

        for k, t in enumerate(range(start_i, end_i + 1)):
            ao_t = adj_open_np[t]
            ac_t = adj_close_np[t]
            amt_t = amt_np[t]
            valid_ao = np.isfinite(ao_t) & (ao_t > 0.0)
            valid_ac = np.isfinite(ac_t) & (ac_t > 0.0)

            # 1) Overnight drift: (t-1 close -> t open) for held stocks ONLY.
            # Defensive sleeve & cash stay at t-1 close valuation at day t open so redeeming
            # defensive sleeve at day t open NEVER peeks at day t close return or double-counts!
            if k > 0:
                held_mask = v_hold > 1e-12
                if np.any(held_mask):
                    upd_ov = held_mask & valid_ao & np.isfinite(last_close) & (last_close > 0.0)
                    v_hold[upd_ov] *= ao_t[upd_ov] / last_close[upd_ov]

            tradable = np.isfinite(amt_t) & (amt_t > 0.0) & valid_ao
            has_seen_valid |= tradable
            consec_halted = np.where(tradable, 0, np.where(has_seen_valid, consec_halted + 1, 0))

            # 2) Strictly causal delisting settlement after >= max_consec_halted_days consecutive halted days
            held_idx = np.where(v_hold > 1e-12)[0]
            delist_sell_val = 0.0
            for j in held_idx:
                if consec_halted[j] >= halted_thresh:
                    amt_d = v_hold[j]
                    v_cash += amt_d * max(0.0, 1.0 - sell_fee - cfg.delist_haircut)
                    delist_sell_val += amt_d
                    v_hold[j] = 0.0
                    delist_closes += 1

            # 3) Execute rebalance at day t open using strictly T-1 signal (no future last_valid_idx peek!)
            pre_nav = float(np.sum(v_hold)) + v_def + v_cash
            buy_val = 0.0
            sell_val = delist_sell_val
            def_turn = 0.0

            if pre_nav > 1e-12:
                w_tgt = tgt_np[t]
                w_hold_open = v_hold / pre_nav
                can_buy = tradable & (~lim_up_np[t])
                can_sell = tradable & (~lim_dn_np[t])

                want_sell = (v_hold > 1e-12) & (w_tgt < w_hold_open - 1e-8)
                locked_sell = want_sell & (~can_sell)
                limit_down_locks += int(np.sum(locked_sell))
                want_buy = w_tgt > w_hold_open + 1e-8
                limit_up_blocks += int(np.sum(want_buy & (~can_buy)))

                # 3a) Execute sells first
                sell_mask = want_sell & can_sell
                if np.any(sell_mask):
                    v_tgt_sell = w_tgt[sell_mask] * pre_nav
                    s_amt = np.maximum(0.0, v_hold[sell_mask] - v_tgt_sell)
                    s_sum = float(np.sum(s_amt))
                    v_hold[sell_mask] = v_tgt_sell
                    v_cash += s_sum * (1.0 - sell_fee)
                    sell_val += s_sum

                # 3b) Redeem defensive sleeve BEFORE stock buys if target defensive weight dropped
                def_tgt_val = float(def_tgt_np[t]) * pre_nav
                if def_tgt_val < v_def - 1e-12:
                    d_sell = v_def - def_tgt_val
                    v_def = def_tgt_val
                    v_cash += d_sell * (1.0 - cfg.defensive_cost)
                    def_turn += d_sell

                # 3c) Execute stock buys within both target exposure cap and available cash
                buy_candidates = want_buy & can_buy
                if np.any(buy_candidates):
                    desired_adds = w_tgt[buy_candidates] * pre_nav - v_hold[buy_candidates]
                    desired_sum = float(np.sum(desired_adds))
                    total_tgt_val = float(np.sum(w_tgt)) * pre_nav
                    cur_stock_val = float(np.sum(v_hold))
                    max_add_tgt = max(0.0, total_tgt_val - cur_stock_val)
                    max_add_cash = max(0.0, v_cash / (1.0 + buy_fee))
                    max_add = min(max_add_tgt, max_add_cash)
                    if desired_sum > 1e-12 and max_add > 1e-12:
                        scale = min(1.0, max_add / desired_sum)
                        actual_adds = scale * desired_adds
                        b_sum = float(np.sum(actual_adds))
                        v_hold[buy_candidates] += actual_adds
                        v_cash -= b_sum * (1.0 + buy_fee)
                        buy_val += b_sum

                # 3d) Allocate remaining cash to defensive sleeve if desired
                if def_tgt_val > v_def + 1e-12 and v_cash > 1e-12:
                    d_need = def_tgt_val - v_def
                    d_buy = min(d_need, v_cash / (1.0 + cfg.defensive_cost))
                    if d_buy > 1e-12:
                        v_def += d_buy
                        v_cash -= d_buy * (1.0 + cfg.defensive_cost)
                        def_turn += d_buy

            # 4) Intraday drift: (t open -> t close) for held stocks + day t close return for post-open def & cash
            held_mask_post = v_hold > 1e-12
            if np.any(held_mask_post):
                upd_intra = held_mask_post & valid_ao & valid_ac
                v_hold[upd_intra] *= ac_t[upd_intra] / ao_t[upd_intra]
                # Edge case: held suspended stock with no open but valid close
                upd_fallback = held_mask_post & (~valid_ao) & valid_ac & np.isfinite(last_close) & (last_close > 0.0)
                if np.any(upd_fallback):
                    v_hold[upd_fallback] *= ac_t[upd_fallback] / last_close[upd_fallback]

            # Post-open defensive sleeve earns day t return at day t close (zero look-ahead & zero double-count)
            if v_def > 1e-12:
                v_def *= 1.0 + float(def_ret_np[t])
            if k > 0 and daily_cash_rate > 0.0 and v_cash > 0.0:
                v_cash *= 1.0 + daily_cash_rate

            # Update causal last_close strictly after day t close
            last_close[valid_ac] = ac_t[valid_ac]

            cur_stock_val = float(np.sum(v_hold))
            nav = cur_stock_val + v_def + v_cash
            nav_arr[k] = nav
            turn_arr[k] = 0.5 * (buy_val + sell_val + def_turn) / pre_nav if pre_nav > 1e-12 else 0.0
            stock_exp_arr[k] = cur_stock_val / nav if nav > 1e-12 else 0.0
            def_exp_arr[k] = v_def / nav if nav > 1e-12 else 0.0
            exp_arr[k] = (cur_stock_val + v_def) / nav if nav > 1e-12 else 0.0

    nav_s = pd.Series(nav_arr, index=dates, name="nav")
    turn_s = pd.Series(turn_arr, index=dates, name="turnover")
    exp_s = pd.Series(exp_arr, index=dates, name="exposure")
    stock_exp_s = pd.Series(stock_exp_arr, index=dates, name="stock_exposure")
    def_exp_s = pd.Series(def_exp_arr, index=dates, name="def_exposure")

    return {
        "nav": nav_s,
        "turnover": turn_s,
        "exposure": exp_s,
        "stock_exposure": stock_exp_s,
        "def_exposure": def_exp_s,
        "stats": {
            "exec_mode": cfg.exec_mode,
            "slip_rt_bps": cfg.slip_rt_bps,
            "delist_haircut": cfg.delist_haircut,
            "limit_up_blocks": limit_up_blocks,
            "limit_down_locks": limit_down_locks,
            "delist_force_closes": delist_closes,
        },
        "metrics_full": compute_metrics(nav_s, turn_s, exp_s, stock_exposure=stock_exp_s),
        "metrics_is_2020_2022": compute_metrics(
            nav_s, turn_s, exp_s, start="2020-01-02", end="2022-12-30", stock_exposure=stock_exp_s
        ),
        "metrics_oos_2023_2026": compute_metrics(
            nav_s, turn_s, exp_s, start="2023-01-03", end=cfg.end_date, stock_exposure=stock_exp_s
        ),
    }


# ---------------------------------------------------------------------------
# Exact RMB Integer-Lot Cash Simulator (25w / 50w + STAR 200-Share Rule)
# ---------------------------------------------------------------------------


def is_star_code(code: str) -> bool:
    return code.startswith("SH68")


def calc_buy_lot_order(
    code: str,
    budget: float,
    unit_raw_px: float,
    buy_comm_rate: float = 0.00011,
    min_comm: float = 0.0,
) -> tuple[int, float, float]:
    """Compute exact A-share integer buy quantity (raw shares), RMB notional, and commission.

    Rules:
      - Main Board (SH60/SZ00) & ChiNext (SZ30): multiples of 100 shares (min 100).
      - STAR Market (SH68): minimum 200 shares, then 1-share increment!
        If budget < 200 * unit_raw_px + commission -> returns (0, 0.0, 0.0) so caller skips stock.
    """
    if budget <= 0.0 or not (np.isfinite(unit_raw_px) and unit_raw_px > 0.0):
        return 0, 0.0, 0.0

    if is_star_code(code):
        min_notional = 200.0 * unit_raw_px
        min_fee = max(min_comm, min_notional * buy_comm_rate)
        if min_notional + min_fee > budget + 1e-9:
            return 0, 0.0, 0.0
        # Upper bound on shares
        n_raw = int(math.floor(budget / (unit_raw_px * (1.0 + buy_comm_rate)) + 1e-12))
        if min_comm > 0.0:
            n_raw = min(n_raw, int(math.floor(max(0.0, budget - min_comm) / unit_raw_px + 1e-12)))
        while n_raw >= 200:
            notional = float(n_raw) * unit_raw_px
            fee = max(min_comm, notional * buy_comm_rate)
            if notional + fee <= budget + 1e-9:
                return n_raw, notional, fee
            n_raw -= 1
        return 0, 0.0, 0.0

    # Main / ChiNext: 100-share lots
    lot_notional = 100.0 * unit_raw_px
    max_lots = int(math.floor(budget / (lot_notional * (1.0 + buy_comm_rate)) + 1e-12))
    if min_comm > 0.0:
        max_lots = min(max_lots, int(math.floor(max(0.0, budget - min_comm) / lot_notional + 1e-12)))
    while max_lots > 0:
        n_raw = max_lots * 100
        notional = float(n_raw) * unit_raw_px
        fee = max(min_comm, notional * buy_comm_rate)
        if notional + fee <= budget + 1e-9:
            return n_raw, notional, fee
        max_lots -= 1
    return 0, 0.0, 0.0


def calc_sell_lot_order(
    code: str,
    desired_raw_shares: float,
    cur_raw_shares: float,
    sell_all: bool = False,
) -> float:
    """Compute valid sell raw-share quantity (partial sells in 100-share lots or 1-share for STAR; odd-lot sells all)."""
    if cur_raw_shares <= 1e-9:
        return 0.0
    if sell_all or desired_raw_shares >= cur_raw_shares * (1.0 - 1e-9):
        return cur_raw_shares
    if is_star_code(code):
        if cur_raw_shares < 199.5:
            # Odd-lot STAR holding (<200): SSE only allows selling the entire holding at once
            return cur_raw_shares if desired_raw_shares >= cur_raw_shares * 0.5 else 0.0
        qty = float(math.floor(max(0.0, desired_raw_shares) + 1e-12))
        if qty < 200.0:
            # SSE STAR forbids partial sell orders < 200 shares (aligned with cb-quant)
            return 0.0
        # STAR odd-lot remainder guard: remaining < 200 shares -> liquidate all
        if cur_raw_shares - qty < 199.5:
            return cur_raw_shares
        return min(cur_raw_shares, qty)
    lots = int(math.floor(max(0.0, desired_raw_shares) / 100.0 + 1e-12))
    if lots <= 0:
        return 0.0
    qty = min(cur_raw_shares, float(lots * 100))
    if cur_raw_shares - qty < 99.5:
        return cur_raw_shares
    return qty


def run_cash_lot_backtest(
    panels: V2PanelStore,
    score_df: pd.DataFrame,
    elig_df: pd.DataFrame,
    ctor: CascadeConfig | BufferConfig,
    cfg: CashLotSimConfig | None = None,
    hold_elig_df: pd.DataFrame | None = None,
    exposure_s: pd.Series | None = None,
    defensive_weights: pd.Series | None = None,
    defensive_ret: pd.Series | None = None,
) -> dict[str, Any]:
    """Exact RMB integer-lot cash simulator with corporate-action-safe adjusted share ledger.

    Strict causality guarantees:
      1. On trading day `t`, stock scores, eligibility, exposure, and defensive weights are read
         EXCLUSIVELY from day `t - 1` close.
      2. Sells execute strictly before buys; newly bought stocks receive `hold_days = 1` AFTER
         day `t` close (T+0 impossible).
      3. Respects open-price (`NextOpen`) or close-price (`NextClose`) limit-up / limit-down /
         suspension locks, STAR 200-share min lot rule (+ skip to next candidate), ¥5 / 免5 commission,
         0.05% sell stamp duty, RT slippage, and delisting force-close.
    """
    if cfg is None:
        cfg = CashLotSimConfig()

    cal = panels.cal
    codes = panels.codes
    n_cal = len(cal)
    n_stocks = len(codes)

    mask = (cal >= pd.Timestamp(cfg.start_date)) & (cal <= pd.Timestamp(cfg.end_date))
    dates = cal[mask]
    if len(dates) == 0:
        raise ValueError(f"No trading dates in [{cfg.start_date}, {cfg.end_date}]")
    start_i = int(cal.get_loc(dates[0]))
    end_i = int(cal.get_loc(dates[-1]))
    n_sim = end_i - start_i + 1

    score_np = score_df.reindex(index=cal, columns=codes).to_numpy(dtype=np.float64, copy=False)
    elig_np = elig_df.reindex(index=cal, columns=codes).fillna(False).to_numpy(dtype=bool, copy=False)
    hold_elig_np = (
        hold_elig_df.reindex(index=cal, columns=codes).fillna(False).to_numpy(dtype=bool, copy=False)
        if hold_elig_df is not None
        else elig_np
    )
    exp_np = (
        exposure_s.reindex(cal).fillna(1.0).clip(0.0, 1.0).to_numpy(dtype=np.float64)
        if exposure_s is not None
        else np.ones(n_cal, dtype=np.float64)
    )
    def_w_np = (
        defensive_weights.reindex(cal).fillna(0.0).clip(0.0, 1.0).to_numpy(dtype=np.float64)
        if defensive_weights is not None
        else np.zeros(n_cal, dtype=np.float64)
    )
    def_ret_np = (
        defensive_ret.reindex(cal).fillna(0.0).to_numpy(dtype=np.float64)
        if defensive_ret is not None
        else np.zeros(n_cal, dtype=np.float64)
    )

    amt_np = panels.amount_yuan.to_numpy(dtype=np.float64, copy=False)
    adj_close_np = panels.adj_close.to_numpy(dtype=np.float64, copy=False)
    adj_open_np = panels.adj_open.to_numpy(dtype=np.float64, copy=False)
    raw_close_np = panels.raw_close.to_numpy(dtype=np.float64, copy=False)
    raw_open_np = panels.raw_open.to_numpy(dtype=np.float64, copy=False)

    if cfg.exec_mode == "NextOpen":
        deal_adj_np = adj_open_np
        deal_raw_np = raw_open_np
        lim_up_np = panels.limit_up_open.to_numpy(dtype=bool, copy=False)
        lim_dn_np = panels.limit_down_open.to_numpy(dtype=bool, copy=False)
    else:
        deal_adj_np = adj_close_np
        deal_raw_np = raw_close_np
        lim_up_np = panels.limit_up_close.to_numpy(dtype=bool, copy=False)
        lim_dn_np = panels.limit_down_close.to_numpy(dtype=bool, copy=False)

    halted_thresh = max(1, int(cfg.max_consec_halted_days))

    slip_oneway = (cfg.slip_rt_bps / 10_000.0) * 0.5
    daily_cash_rate = (1.0 + cfg.cash_yield_annual) ** (1.0 / 252.0) - 1.0 if cfg.cash_yield_annual > 0.0 else 0.0

    # State: exact RMB cash, defensive sleeve RMB value, and corporate-action-adjusted share count
    cash = float(cfg.capital)
    def_val = 0.0
    adj_shares = np.zeros(n_stocks, dtype=np.float64)
    hold_days = np.zeros(n_stocks, dtype=np.int32)

    last_adj_close = np.full(n_stocks, np.nan, dtype=np.float64)
    last_raw_close = np.full(n_stocks, np.nan, dtype=np.float64)
    has_seen_valid = np.zeros(n_stocks, dtype=bool)
    consec_halted = np.zeros(n_stocks, dtype=np.int32)
    for t_pre in range(start_i):
        c_pre = adj_close_np[t_pre]
        ok_pre = np.isfinite(c_pre) & (c_pre > 0.0)
        last_adj_close[ok_pre] = c_pre[ok_pre]
        rc_pre = raw_close_np[t_pre]
        ok_rc = np.isfinite(rc_pre) & (rc_pre > 0.0)
        last_raw_close[ok_rc] = rc_pre[ok_rc]
        trad_pre = np.isfinite(amt_np[t_pre]) & (amt_np[t_pre] > 0.0) & ok_pre
        has_seen_valid |= trad_pre
        consec_halted = np.where(trad_pre, 0, np.where(has_seen_valid, consec_halted + 1, 0))

    nav_arr = np.ones(n_sim, dtype=np.float64) * float(cfg.capital)
    turn_arr = np.zeros(n_sim, dtype=np.float64)
    exp_arr = np.zeros(n_sim, dtype=np.float64)
    stock_exp_arr = np.zeros(n_sim, dtype=np.float64)
    def_exp_arr = np.zeros(n_sim, dtype=np.float64)
    n_pos_arr = np.zeros(n_sim, dtype=np.int32)
    cash_ratio_arr = np.ones(n_sim, dtype=np.float64)

    # Diagnostic counters
    buy_trades = 0
    sell_trades = 0
    total_comm_rmb = 0.0
    total_stamp_rmb = 0.0
    total_slip_rmb = 0.0
    limit_up_skips = 0
    limit_down_locks = 0
    star_lot_skips = 0
    main_lot_skips = 0
    delist_closes = 0
    rebal_step = 0

    for k, t in enumerate(range(start_i, end_i + 1)):
        # 1) NextClose: prior cash & defensive sleeve earn day t return before close rebalance.
        #    NextOpen: deferred to Step 4 (after open rebalance) to avoid peeking at day t close / double-counting!
        if k > 0 and cfg.exec_mode == "NextClose":
            if daily_cash_rate > 0.0 and cash > 0.0:
                cash *= 1.0 + daily_cash_rate
            if def_val > 0.0:
                def_val *= 1.0 + float(def_ret_np[t])

        d_adj = deal_adj_np[t]
        d_raw = deal_raw_np[t]
        c_adj = adj_close_np[t]
        amt_t = amt_np[t]

        valid_deal = np.isfinite(d_adj) & (d_adj > 0.0) & np.isfinite(d_raw) & (d_raw > 0.0)
        tradable = np.isfinite(amt_t) & (amt_t > 0.0) & valid_deal
        has_seen_valid |= tradable
        consec_halted = np.where(tradable, 0, np.where(has_seen_valid, consec_halted + 1, 0))
        can_buy = tradable & (~lim_up_np[t])
        can_sell = tradable & (~lim_dn_np[t])

        # Mark-to-market at execution time (open for NextOpen, close for NextClose; fallback to last_adj_close if suspended)
        exec_mark_px = np.where(valid_deal, d_adj, last_adj_close)
        exec_mark_px = np.where(np.isfinite(exec_mark_px) & (exec_mark_px > 0.0), exec_mark_px, 0.0)

        # 2) Strictly causal delisting settlement after >= max_consec_halted_days consecutive halted days
        day_buy_notional = 0.0
        day_sell_notional = 0.0
        day_def_turn = 0.0
        bought_today = np.zeros(n_stocks, dtype=bool)

        held_idx_now = np.where(adj_shares > 1e-12)[0]
        for j in held_idx_now:
            if consec_halted[j] >= halted_thresh:
                px_j = exec_mark_px[j]
                gross = adj_shares[j] * px_j
                fill_gross = gross * (1.0 - slip_oneway) * (1.0 - cfg.delist_haircut)
                comm = max(cfg.min_comm, fill_gross * cfg.sell_comm_rate) if fill_gross > 0 else 0.0
                stamp = fill_gross * cfg.stamp_duty if fill_gross > 0 else 0.0
                cash += max(0.0, fill_gross - comm - stamp)
                day_sell_notional += fill_gross
                total_comm_rmb += comm
                total_stamp_rmb += stamp
                total_slip_rmb += gross * slip_oneway
                adj_shares[j] = 0.0
                hold_days[j] = 0
                delist_closes += 1
                sell_trades += 1

        held_mask = adj_shares > 1e-12
        pre_eq_val = float(np.sum(adj_shares[held_mask] * exec_mark_px[held_mask])) if np.any(held_mask) else 0.0
        pre_nav = cash + def_val + pre_eq_val

        # Helper to execute a stock sell
        def _exec_sell(j: int, qty_adj: float) -> bool:
            nonlocal cash, day_sell_notional, total_comm_rmb, total_stamp_rmb, total_slip_rmb, sell_trades
            if qty_adj <= 1e-12:
                return False
            px_j = float(d_adj[j])
            gross_mid = qty_adj * px_j
            fill_notional = gross_mid * (1.0 - slip_oneway)
            comm = max(cfg.min_comm, fill_notional * cfg.sell_comm_rate)
            stamp = fill_notional * cfg.stamp_duty
            cash += fill_notional - comm - stamp
            adj_shares[j] -= qty_adj
            if adj_shares[j] <= 1e-12:
                adj_shares[j] = 0.0
                hold_days[j] = 0
            day_sell_notional += fill_notional
            total_comm_rmb += comm
            total_stamp_rmb += stamp
            total_slip_rmb += gross_mid * slip_oneway
            sell_trades += 1
            return True

        # Helper to execute a stock buy (with exact integer-lot sizing)
        def _exec_buy(j: int, slot_budget: float) -> bool:
            nonlocal cash, day_buy_notional, total_comm_rmb, total_slip_rmb, buy_trades, star_lot_skips, main_lot_skips
            bud = min(slot_budget, cash)
            if bud <= 1e-6:
                return False
            raw_p = float(d_raw[j])
            adj_p = float(d_adj[j])
            unit_raw_fill = raw_p * (1.0 + slip_oneway)
            n_raw, notional, comm = calc_buy_lot_order(
                code=codes[j],
                budget=bud,
                unit_raw_px=unit_raw_fill,
                buy_comm_rate=cfg.buy_comm_rate,
                min_comm=cfg.min_comm,
            )
            if n_raw <= 0:
                if is_star_code(codes[j]):
                    star_lot_skips += 1
                else:
                    main_lot_skips += 1
                return False
            eff_factor = adj_p / raw_p
            qty_adj = float(n_raw) / eff_factor
            cash -= notional + comm
            if adj_shares[j] <= 1e-12:
                bought_today[j] = True
            adj_shares[j] += qty_adj
            day_buy_notional += notional
            total_comm_rmb += comm
            total_slip_rmb += float(n_raw) * raw_p * slip_oneway
            buy_trades += 1
            return True

        # 3) Strictly causal decision from day t-1 close
        if t > 0 and pre_nav > 1e-6:
            sig_prev = score_np[t - 1]
            elig_prev = elig_np[t - 1]
            hold_elig_prev = hold_elig_np[t - 1]
            target_exp = float(exp_np[t - 1])
            target_def_w = float(def_w_np[t - 1])
            has_signal = bool(np.any(elig_prev & np.isfinite(sig_prev)))

            target_eq_budget = pre_nav * target_exp * cfg.risk_degree
            target_def_val = pre_nav * target_def_w

            # Redeem defensive sleeve FIRST if target_def_val < def_val so cash is available for stock buys
            if target_def_val < def_val - 1e-6:
                d_sell = def_val - target_def_val
                def_val = target_def_val
                cash += d_sell * (1.0 - cfg.defensive_cost)
                day_def_turn += d_sell

            held_idxs = [int(j) for j in np.where(adj_shares > 1e-12)[0]]
            cur_exp = pre_eq_val / pre_nav

            if target_exp <= 1e-6:
                # Full risk-off: liquidate all tradable holdings (respecting T+1)
                for j in held_idxs:
                    if hold_days[j] < 1:
                        continue
                    if not can_sell[j]:
                        limit_down_locks += 1
                        continue
                    _exec_sell(j, adj_shares[j])
            elif has_signal or held_idxs:
                if isinstance(ctor, CascadeConfig):
                    rebalance_stocks = has_signal
                    top_k_cap = ctor.top_k
                    if rebalance_stocks:
                        # Strictly causal pre-sell affordability screen using day t-1 close price (`raw_close[t-1]` / `last_raw_close`)
                        # so Cascade never sells a held stock to chase an unaffordable STAR/high-price stock, with zero day-t look-ahead.
                        # Note: skip counters are ONLY incremented during actual slot filling in `_exec_buy`.
                        slot_budget_est = target_eq_budget / max(top_k_cap, 1)
                        buy_elig_eff = elig_prev.copy()
                        held_set_tmp = set(held_idxs)
                        prev_rc = raw_close_np[t - 1]
                        causal_rc = np.where(np.isfinite(prev_rc) & (prev_rc > 0.0), prev_rc, last_raw_close)
                        cand_idxs = np.where(elig_prev & np.isfinite(sig_prev))[0]
                        if len(cand_idxs) > 0:
                            sc_c = sig_prev[cand_idxs]
                            top_check_n = min(len(cand_idxs), top_k_cap + ctor.n_drop + 20)
                            top_order = cand_idxs[np.lexsort((cand_idxs, -sc_c))[:top_check_n]]
                            for j_c in top_order:
                                j_ci = int(j_c)
                                if j_ci in held_set_tmp:
                                    continue
                                px_est = float(causal_rc[j_ci])
                                if not (np.isfinite(px_est) and px_est > 0.0):
                                    continue
                                min_sh = 200.0 if is_star_code(codes[j_ci]) else 100.0
                                min_notl = min_sh * px_est * (1.0 + slip_oneway)
                                min_req = min_notl + max(cfg.min_comm, min_notl * cfg.buy_comm_rate)
                                if min_req > slot_budget_est + 1e-9:
                                    buy_elig_eff[j_ci] = False

                        sell_list, _ = cascade_step_decision(
                            held_idxs=held_idxs,
                            hold_days=hold_days,
                            scores=sig_prev,
                            buy_elig=buy_elig_eff,
                            hold_elig=hold_elig_prev,
                            codes=codes,
                            cfg=ctor,
                        )
                        # Full unheld candidate ranking for actual slot filling (records real skip counts in `_exec_buy`)
                        unheld_all = [int(j) for j in cand_idxs if int(j) not in held_set_tmp]
                        unheld_ranked = _rank_desc_indices(unheld_all, sig_prev, codes)
                        for j in sell_list:
                            if hold_days[j] < 1:
                                continue
                            if not can_sell[j]:
                                limit_down_locks += 1
                                continue
                            _exec_sell(j, adj_shares[j])
                    else:
                        unheld_ranked = []
                else:
                    # Periodic Buffer portfolio builder (also re-enter immediately if empty after 0% risk-off)
                    rebalance_stocks = has_signal and ((rebal_step % ctor.rebal_freq == 0) or (len(held_idxs) == 0))
                    if has_signal:
                        rebal_step += 1
                    unheld_ranked = []
                    if rebalance_stocks:
                        elig_idx = np.where(elig_prev & np.isfinite(sig_prev))[0]
                        if len(elig_idx) > 0:
                            sc_e = sig_prev[elig_idx]
                            order = elig_idx[np.lexsort((elig_idx, -sc_e))]
                            rank_map = {int(idx): r + 1 for r, idx in enumerate(order)}
                            held_set = set(held_idxs)
                            # Drop held stocks outside hold_buffer (or ineligible)
                            sell_list = [j for j in held_idxs if rank_map.get(j, 10**9) > ctor.hold_buffer]
                            for j in sell_list:
                                if hold_days[j] < 1:
                                    continue
                                if not can_sell[j]:
                                    limit_down_locks += 1
                                    continue
                                _exec_sell(j, adj_shares[j])
                            unheld_ranked = [int(idx) for idx in order if int(idx) not in held_set]
                    top_k_cap = ctor.top_k

                # If exposure stepped down materially, trim remaining holdings proportionally in valid lots
                rem_held = [int(j) for j in np.where(adj_shares > 1e-12)[0]]
                cur_rem_eq = float(np.sum(adj_shares[rem_held] * exec_mark_px[rem_held])) if rem_held else 0.0
                if exposure_s is not None and cur_rem_eq > target_eq_budget * (1.0 + cfg.exposure_deadband) and rem_held:
                    scale_ratio = target_eq_budget / cur_rem_eq
                    for j in rem_held:
                        if hold_days[j] < 1:
                            continue
                        if not can_sell[j]:
                            limit_down_locks += 1
                            continue
                        eff_factor = float(d_adj[j] / d_raw[j])
                        cur_raw = adj_shares[j] * eff_factor
                        desired_raw_sell = cur_raw * (1.0 - scale_ratio)
                        raw_sell = calc_sell_lot_order(codes[j], desired_raw_sell, cur_raw, sell_all=False)
                        if raw_sell > 0.0:
                            qty_adj_sell = min(adj_shares[j], raw_sell / eff_factor)
                            _exec_sell(j, qty_adj_sell)
                    rem_held = [int(j) for j in np.where(adj_shares > 1e-12)[0]]
                    cur_rem_eq = float(np.sum(adj_shares[rem_held] * exec_mark_px[rem_held])) if rem_held else 0.0

                # Fill open slots up to strict top_k_cap, scanning unheld_ranked and skipping limit-up / STAR lot blocks!
                buy_slots = max(0, top_k_cap - len(rem_held))
                if buy_slots > 0 and unheld_ranked and cash > 1e-6:
                    avail_eq_add = max(0.0, target_eq_budget - cur_rem_eq)
                    if avail_eq_add > 1e-6:
                        # Equal slot budget capped by target_eq_budget / top_k_cap (or remaining cash / remaining slots)
                        base_slot_budget = min(
                            target_eq_budget / max(top_k_cap, 1),
                            avail_eq_add / buy_slots,
                        )
                        # In Track A (full exposure, no overlay), allow deploying excess cash cleanly across open slots
                        if exposure_s is None:
                            base_slot_budget = min(
                                max(target_eq_budget / max(top_k_cap, 1), min(cash, avail_eq_add) / buy_slots),
                                cash,
                            )
                        filled = 0
                        for j in unheld_ranked:
                            if filled >= buy_slots:
                                break
                            if not can_buy[j]:
                                limit_up_skips += 1
                                continue
                            # Recompute remaining slot budget cleanly from remaining slots & cash
                            rem_slots = buy_slots - filled
                            cur_eq_tmp = float(np.sum(adj_shares[adj_shares > 1e-12] * exec_mark_px[adj_shares > 1e-12]))
                            rem_eq_add = max(0.0, target_eq_budget - cur_eq_tmp)
                            if exposure_s is None:
                                slot_bud = min(cash / rem_slots, rem_eq_add / rem_slots) if rem_eq_add > 0 else 0.0
                            else:
                                slot_bud = min(base_slot_budget, rem_eq_add / rem_slots, cash)
                            if slot_bud <= 1e-6:
                                break
                            if _exec_buy(j, slot_bud):
                                filled += 1

                # If Track B exposure increased and existing holdings are under target, top up held stocks equally
                if exposure_s is not None and cash > 1e-6:
                    rem_held = [int(j) for j in np.where(adj_shares > 1e-12)[0]]
                    cur_rem_eq = float(np.sum(adj_shares[rem_held] * exec_mark_px[rem_held])) if rem_held else 0.0
                    shortfall = target_eq_budget - cur_rem_eq
                    if shortfall > pre_nav * cfg.exposure_deadband and rem_held:
                        tgt_per_stock = target_eq_budget / len(rem_held)
                        for j in rem_held:
                            if not can_buy[j]:
                                continue
                            cur_v = adj_shares[j] * exec_mark_px[j]
                            need_v = tgt_per_stock - cur_v
                            if need_v <= 1e-6:
                                continue
                            _exec_buy(j, min(need_v, cash))

            # Allocate remaining cash into defensive sleeve if target_def_val > def_val
            if target_def_val > def_val + 1e-6 and cash > 1e-6:
                d_need = target_def_val - def_val
                d_buy = min(d_need, cash / (1.0 + cfg.defensive_cost))
                if d_buy > 1e-6:
                    def_val += d_buy
                    cash -= d_buy * (1.0 + cfg.defensive_cost)
                    day_def_turn += d_buy

        # 4) Close-of-day mark-to-market & hold_days update
        if cfg.exec_mode == "NextOpen":
            if def_val > 1e-12:
                def_val *= 1.0 + float(def_ret_np[t])
            if k > 0 and daily_cash_rate > 0.0 and cash > 0.0:
                cash *= 1.0 + daily_cash_rate

        valid_c = np.isfinite(c_adj) & (c_adj > 0.0)
        last_adj_close[valid_c] = c_adj[valid_c]
        rc_t = raw_close_np[t]
        valid_rc = np.isfinite(rc_t) & (rc_t > 0.0)
        last_raw_close[valid_rc] = rc_t[valid_rc]

        pos_mask = adj_shares > 1e-12
        close_px_mark = np.where(np.isfinite(last_adj_close) & (last_adj_close > 0.0), last_adj_close, 0.0)
        eq_val = float(np.sum(adj_shares[pos_mask] * close_px_mark[pos_mask])) if np.any(pos_mask) else 0.0
        nav = cash + def_val + eq_val

        # Update hold_days strictly AFTER close (bought today -> 1, carried -> +1, zero -> 0)
        hold_days = np.where(pos_mask, np.where(bought_today, 1, hold_days + 1), 0)

        nav_arr[k] = nav
        turn_arr[k] = 0.5 * (day_buy_notional + day_sell_notional + day_def_turn) / pre_nav if pre_nav > 1e-6 else 0.0
        stock_exp_arr[k] = eq_val / nav if nav > 1e-6 else 0.0
        def_exp_arr[k] = def_val / nav if nav > 1e-6 else 0.0
        exp_arr[k] = (eq_val + def_val) / nav if nav > 1e-6 else 0.0
        n_pos_arr[k] = int(np.sum(pos_mask))
        cash_ratio_arr[k] = cash / nav if nav > 1e-6 else 1.0

    nav_norm = pd.Series(nav_arr / float(cfg.capital), index=dates, name="nav")
    nav_rmb = pd.Series(nav_arr, index=dates, name="nav_rmb")
    turn_s = pd.Series(turn_arr, index=dates, name="turnover")
    exp_s = pd.Series(exp_arr, index=dates, name="exposure")
    stock_exp_s = pd.Series(stock_exp_arr, index=dates, name="stock_exposure")
    def_exp_s = pd.Series(def_exp_arr, index=dates, name="def_exposure")

    daily_df = pd.DataFrame(
        {
            "nav": nav_norm,
            "nav_rmb": nav_rmb,
            "turnover": turn_s,
            "exposure": exp_s,
            "stock_exposure": stock_exp_s,
            "def_exposure": def_exp_s,
            "cash_ratio": cash_ratio_arr,
            "n_pos": n_pos_arr,
        },
        index=dates,
    )

    total_fees_rmb = total_comm_rmb + total_stamp_rmb
    stats = {
        "capital_rmb": cfg.capital,
        "final_nav_rmb": round(float(nav_arr[-1]), 2),
        "exec_mode": cfg.exec_mode,
        "min_comm": cfg.min_comm,
        "slip_rt_bps": cfg.slip_rt_bps,
        "delist_haircut": cfg.delist_haircut,
        "buy_trades": buy_trades,
        "sell_trades": sell_trades,
        "total_trades": buy_trades + sell_trades,
        "total_comm_rmb": round(total_comm_rmb, 2),
        "total_stamp_rmb": round(total_stamp_rmb, 2),
        "total_fees_rmb": round(total_fees_rmb, 2),
        "total_slip_rmb": round(total_slip_rmb, 2),
        "limit_up_skips": limit_up_skips,
        "limit_down_locks": limit_down_locks,
        "star_lot_skips": star_lot_skips,
        "main_lot_skips": main_lot_skips,
        "delist_force_closes": delist_closes,
        "avg_n_pos": round(float(np.mean(n_pos_arr[1:])) if len(n_pos_arr) > 1 else float(n_pos_arr[0]), 2),
        "max_n_pos": int(np.max(n_pos_arr)),
        "avg_cash_pct": round(float(np.mean(cash_ratio_arr) * 100.0), 2),
    }

    return {
        "nav": nav_norm,
        "nav_rmb": nav_rmb,
        "turnover": turn_s,
        "exposure": exp_s,
        "stock_exposure": stock_exp_s,
        "def_exposure": def_exp_s,
        "daily": daily_df,
        "stats": stats,
        "metrics_full": compute_metrics(nav_norm, turn_s, exp_s, stock_exposure=stock_exp_s),
        "metrics_is_2020_2022": compute_metrics(
            nav_norm, turn_s, exp_s, start="2020-01-02", end="2022-12-30", stock_exposure=stock_exp_s
        ),
        "metrics_oos_2023_2026": compute_metrics(
            nav_norm, turn_s, exp_s, start="2023-01-03", end=cfg.end_date, stock_exposure=stock_exp_s
        ),
    }
