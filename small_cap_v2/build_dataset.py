"""Build strictly causal, zero-look-ahead SmallCap V2 dataset (2019-01 ~ 2026-12).

100% local execution — ZERO network fetches, ZERO Qlib runtime dependency.
Reads local `/Users/lee/.qlib/qlib_data/cn_data_full/small_cap_cache/{panels,yjbb,benchmarks.parquet}`
and materializes atomically under `/Users/lee/.qlib/small_cap_v2_cache/`:
  1. `small_cap_v2_dataset.parquet` — flat DataFrame sorted by `["date", "code"]` covering all
     `in_train2000` rows (`base_elig & ((mv_rank_base <= 2000) | in_bot1500)`), 106 strictly causal
     `float32` features across 5 groups, 23 metadata/mask columns, and 9 future-aligned targets.
  2. `small_cap_v2_regime.parquet` — daily market & micro-cap crowding/stress regime table indexed
     by `date` (`datetime64[ns]`), 32 strictly causal `float32` features.
  3. `small_cap_v2_meta.json` — grouped feature list, legacy Base42 mapping, coverage stats,
     industry ID dictionary, and PIT/causality verification summary.
  4. `exec_aux_panels/*.parquet` — full-universe aligned `(date x code)` execution helper panels:
     `adj_open.parquet`, `limit_up_open.parquet`, `limit_down_open.parquet`,
     `exact_pit_fin_risk.parquet`, `industry_map.parquet`.

Usage:
    KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 /Users/lee/code/qlib/.venv/bin/python \
        /Users/lee/code/qlib/small_cap_v2/build_dataset.py
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from typing import Any
import warnings

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths & Schema Constants
# ---------------------------------------------------------------------------
DEFAULT_CACHE_DIR = Path("/Users/lee/.qlib/qlib_data/cn_data_full/small_cap_cache")
DEFAULT_OUT_DIR = Path("/Users/lee/.qlib/small_cap_v2_cache")
OPTIONAL_EM_AUDIT_PATH = Path("/Users/lee/.qlib/csi300_v2_cache/raw_sources/raw_em_pit_financials.parquet")

CHINEXT_REFORM_DATE = pd.Timestamp("2020-08-24")

META_MASK_COLS: list[str] = [
    "date",
    "code",
    "board",
    "industry_id",
    "circ_mv",
    "raw_open",
    "raw_close",
    "adj_open",
    "adj_close",
    "amount_yuan",
    "listed_days",
    "is_st",
    "pit_fin_risk",
    "elig_safe",
    "mv_rank_base",
    "mv_rank_safe",
    "in_bot400",
    "in_bot800",
    "in_bot1500",
    "in_train2000",
    "is_limit_up_t1_open",
    "is_limit_down_t1_open",
    "is_suspended_t1",
]

PRICE_VOL_FEATURES: list[str] = [
    "roc_1", "roc_2", "roc_3", "roc_5", "roc_10", "roc_20", "roc_40", "roc_60", "roc_120",
    "mom_20_5", "mom_60_5", "mom_60_20", "mom_120_20",
    "vol_5", "vol_10", "vol_20", "vol_60", "vol_ratio_5_20", "vol_ratio_20_60",
    "ma_bias_5", "ma_bias_10", "ma_bias_20", "ma_bias_60",
    "max_dd_20", "max_dd_60", "pos_in_hl_5", "pos_in_hl_20", "pos_in_hl_60",
    "skew_20", "kurt_20", "pos_days_10", "pos_days_20",
]

MICROSTRUCTURE_FEATURES: list[str] = [
    "overnight_ret_1d", "overnight_ret_5d", "overnight_ret_20d",
    "intraday_ret_1d", "intraday_ret_5d", "intraday_ret_20d",
    "overnight_minus_intraday_1d", "overnight_minus_intraday_5d", "overnight_minus_intraday_20d",
    "close_vs_vwap_1d", "close_vs_vwap_5d", "close_vs_vwap_20d",
    "vwap_vs_open_1d", "vwap_vs_open_5d", "vwap_vs_open_20d",
    "hl_range_1d", "hl_range_5d", "upper_shadow_1d", "lower_shadow_1d",
    "close_pos_in_range_5d", "close_pos_in_range_20d",
    "parkinson_vol_20d", "garman_klass_vol_20d",
    "up_down_vol_ratio_20d",
    "smart_money_daily_5d", "smart_money_daily_20d",
]

LIQUIDITY_SIZE_FEATURES: list[str] = [
    "log_mv", "log_price", "log_amt_5", "log_amt_20", "log_amt_60",
    "turn_1", "turn_5", "turn_20", "turn_60", "turn_std_20", "turn_cv_20",
    "turn_ratio_5_20", "turn_ratio_20_60", "amt_ratio_5_20",
    "illiq_5", "illiq_20", "vol_ret_corr_20", "amt_ret_corr_20",
]

PIT_FUNDAMENTAL_FEATURES: list[str] = [
    "pit_ep", "pit_bp", "pit_sp",
    "pit_roe_val", "pit_gross_margin", "pit_ocf_to_np", "pit_ocf_yield",
    "pit_rev_yoy", "pit_rev_qoq", "pit_np_yoy", "pit_np_qoq",
    "pit_roe_chg", "pit_np_accel",
    "pit_days_since_notice", "pit_pead_ret_5d", "pit_pead_active",
]

INDUSTRY_REL_FEATURES: list[str] = [
    "ind_rel_ret_1d", "ind_rel_ret_5d", "ind_rel_ret_20d", "ind_rel_ret_60d",
    "ind_mom_5d", "ind_mom_20d", "ind_mom_60d",
    "ind_rel_turn_20d", "ind_rel_bp", "ind_rel_roe",
    "beta_bot1000_20d", "idio_vol_20d",
    "mv_rel_ret_5d", "mv_rel_ret_20d",
]

FEATURE_GROUPS: dict[str, list[str]] = {
    "price_vol": PRICE_VOL_FEATURES,
    "microstructure": MICROSTRUCTURE_FEATURES,
    "liquidity_size": LIQUIDITY_SIZE_FEATURES,
    "pit_fundamental": PIT_FUNDAMENTAL_FEATURES,
    "industry_rel": INDUSTRY_REL_FEATURES,
}

ALL_FEATURES: list[str] = (
    PRICE_VOL_FEATURES
    + MICROSTRUCTURE_FEATURES
    + LIQUIDITY_SIZE_FEATURES
    + PIT_FUNDAMENTAL_FEATURES
    + INDUSTRY_REL_FEATURES
)

# Direct V1 legacy equivalent features (exact 42) for IS Base42 vs Full106 ablation
LEGACY_BASE42_FEATURES: list[str] = [
    "roc_1", "roc_2", "roc_3", "roc_5", "roc_10", "roc_20", "roc_40", "roc_60",
    "vol_5", "vol_10", "vol_20", "vol_60",
    "ma_bias_5", "ma_bias_10", "ma_bias_20", "ma_bias_60",
    "max_dd_20", "max_dd_60", "pos_in_hl_5", "pos_in_hl_20", "pos_in_hl_60",
    "skew_20", "pos_days_20",
    "intraday_ret_1d", "hl_range_1d", "upper_shadow_1d", "lower_shadow_1d",
    "log_mv", "log_price", "log_amt_20", "turn_1", "turn_5", "turn_20", "turn_60",
    "turn_ratio_5_20", "amt_ratio_5_20", "illiq_5", "illiq_20", "vol_ret_corr_20",
    "pit_roe_val", "pit_sp", "pit_bp",
]

TARGET_COLS: list[str] = [
    "y_1d_open",
    "y_3d_open",
    "y_5d_open",
    "y_10d_open",
    "y_5d_close",
    "y_1d_open_szneut",
    "y_3d_open_szneut",
    "y_5d_open_szneut",
    "y_3d_open_soft",
]

REGIME_COLS: list[str] = [
    "bot400_ret_1d", "bot400_ret_5d", "bot400_ret_10d", "bot400_ret_20d", "bot400_ret_60d",
    "bot1000_ret_1d", "bot1000_ret_20d",
    "bot400_vol_10d", "bot400_vol_20d", "bot400_vol_60d",
    "bot400_dd_60d", "bot400_dd_120d",
    "bot400_vs_ma20", "bot400_vs_ma60", "bot400_vs_ma120",
    "bot400_vs_csi300_5d", "bot400_vs_csi300_20d", "bot400_vs_csi300_60d", "bot400_vs_csi1000_20d",
    "csi300_vs_ma60", "csi1000_vs_ma60", "gz2000_vs_ma60",
    "bot400_breadth_ma20", "bot400_breadth_ma60",
    "bot400_limdn_ratio", "bot400_limdn_ratio_5d", "bot1000_limdn_ratio", "bot400_limup_ratio",
    "bot400_turn_z60", "bot400_amt_share_z60", "bot400_cs_disp_20d", "bot400_illiq_z60",
]


# ---------------------------------------------------------------------------
# Atomic File I/O Helpers
# ---------------------------------------------------------------------------
def _atomic_to_parquet(df: pd.DataFrame, path: Path, index: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    df.to_parquet(tmp_path, index=index, compression="zstd", compression_level=3)
    os.replace(tmp_path, path)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)


# ---------------------------------------------------------------------------
# Board, Price, VWAP & Open-Limit Helpers
# ---------------------------------------------------------------------------
def code_to_board(code: str) -> int:
    """Encode board: 0=Main (SH60/SZ00), 1=ChiNext (SZ30), 2=STAR (SH68)."""
    if code.startswith(("SH60", "SZ00")):
        return 0
    if code.startswith("SZ30"):
        return 1
    if code.startswith("SH68"):
        return 2
    raise ValueError(f"Unsupported A-share code prefix: {code}")


def compute_adj_open(
    raw_open: pd.DataFrame,
    raw_close: pd.DataFrame,
    adj_close: pd.DataFrame,
) -> pd.DataFrame:
    """Compute split/dividend adjusted open: raw_open * (adj_close / raw_close)."""
    valid = (raw_open > 0) & (raw_close > 0) & (adj_close > 0)
    adj_factor = (adj_close / raw_close.where(raw_close > 0)).replace([np.inf, -np.inf], np.nan)
    adj_open = (raw_open * adj_factor).where(valid).replace([np.inf, -np.inf], np.nan)
    return adj_open.astype("float32")


def compute_clean_raw_vwap(
    amount_yuan: pd.DataFrame,
    vol_shares: pd.DataFrame,
    raw_close: pd.DataFrame,
    min_ratio: float = 0.75,
    max_ratio: float = 1.25,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute raw_vwap = amount_yuan / vol_shares with ratio guard [0.75, 1.25] vs raw_close."""
    raw_vwap_unfiltered = (
        amount_yuan.where(amount_yuan > 0) / vol_shares.where(vol_shares > 0)
    ).replace([np.inf, -np.inf], np.nan)
    ratio = (raw_vwap_unfiltered / raw_close.where(raw_close > 0)).replace([np.inf, -np.inf], np.nan)
    in_bounds = (ratio >= min_ratio) & (ratio <= max_ratio)
    finite_mask = np.isfinite(ratio.values)
    n_finite = int(finite_mask.sum())
    n_outliers = int((finite_mask & (~in_bounds.values)).sum())
    clean_vwap = raw_vwap_unfiltered.where(in_bounds).astype("float32")
    clean_ratio = ratio.where(in_bounds).values
    clean_ratio_fin = clean_ratio[np.isfinite(clean_ratio)]
    stats = {
        "total_finite_cells": n_finite,
        "outliers_masked": n_outliers,
        "outlier_rate_pct": round((n_outliers / max(n_finite, 1)) * 100.0, 5),
        "clean_ratio_min": round(float(np.min(clean_ratio_fin)), 5) if len(clean_ratio_fin) else None,
        "clean_ratio_median": round(float(np.median(clean_ratio_fin)), 5) if len(clean_ratio_fin) else None,
        "clean_ratio_max": round(float(np.max(clean_ratio_fin)), 5) if len(clean_ratio_fin) else None,
    }
    return clean_vwap, stats


def compute_board_limit_pct(
    cal: pd.DatetimeIndex,
    codes: list[str],
    is_st: pd.DataFrame,
) -> pd.DataFrame:
    """Exact A-share board-aware daily price limit ratio:
    - Main Board (SH60/SZ00): 10% (5% when is_st)
    - ChiNext (SZ30): 10% before 2020-08-24, 20% on/after 2020-08-24
    - STAR (SH68): 20% always
    """
    lim_pct = pd.DataFrame(0.10, index=cal, columns=codes, dtype="float32")
    star_cols = [c for c in codes if c.startswith("SH68")]
    chinext_cols = [c for c in codes if c.startswith("SZ30")]
    main_cols = [c for c in codes if c.startswith(("SH60", "SZ00"))]

    if star_cols:
        lim_pct[star_cols] = np.float32(0.20)
    if chinext_cols:
        lim_pct.loc[cal >= CHINEXT_REFORM_DATE, chinext_cols] = np.float32(0.20)
    if main_cols:
        main_st = is_st[main_cols].reindex(index=cal).fillna(False).astype(bool)
        lim_pct[main_cols] = lim_pct[main_cols].where(~main_st, np.float32(0.05))
    return lim_pct


def compute_open_limit_masks(
    raw_open: pd.DataFrame,
    raw_close: pd.DataFrame,
    adj_open: pd.DataFrame,
    adj_close: pd.DataFrame,
    amount_yuan: pd.DataFrame,
    lim_pct: pd.DataFrame,
    tol: float = 0.002,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute exact board-aware open limit-up / limit-down boolean panels.

    Uses exact unadjusted `raw_open` vs previous trading bar `raw_close` on regular days
    (exact exchange tick precision), and automatically switches to split/dividend-adjusted
    `adj_open` vs previous `adj_close` on ex-dividend / split dates (`|af_t/af_{t-1}-1| >= 0.005`)
    so corporate actions never cause false limit-down locks.
    """
    prev_rc = raw_close.ffill().shift(1)
    prev_ac = adj_close.ffill().shift(1)

    adj_factor = (adj_close / raw_close.where(raw_close > 0)).replace([np.inf, -np.inf], np.nan)
    prev_af = adj_factor.ffill().shift(1)
    af_chg = (adj_factor / prev_af.where(prev_af > 0) - 1.0).abs()
    is_corp_action = (af_chg >= 0.005).fillna(False)

    trad_open = (amount_yuan > 0) & (raw_open > 0) & (prev_rc > 0)

    up_raw = raw_open >= prev_rc * (1.0 + lim_pct - tol)
    dn_raw = raw_open <= prev_rc * (1.0 - lim_pct + tol)

    up_adj = (adj_open > 0) & (prev_ac > 0) & (adj_open >= prev_ac * (1.0 + lim_pct - tol))
    dn_adj = (adj_open > 0) & (prev_ac > 0) & (adj_open <= prev_ac * (1.0 - lim_pct + tol))

    limit_up_open = (trad_open & up_raw.where(~is_corp_action, up_adj)).fillna(False).astype(bool)
    limit_down_open = (trad_open & dn_raw.where(~is_corp_action, dn_adj)).fillna(False).astype(bool)
    return limit_up_open, limit_down_open


# ---------------------------------------------------------------------------
# Exact PIT Financial & Causal Industry State Machine
# ---------------------------------------------------------------------------
def _statutory_pit_date(q: str) -> pd.Timestamp:
    yr = int(q[:4])
    mmdd = q[4:]
    if mmdd == "1231":
        return pd.Timestamp(f"{yr + 1}-05-01")
    if mmdd == "0331":
        return pd.Timestamp(f"{yr}-05-01")
    if mmdd == "0630":
        return pd.Timestamp(f"{yr}-09-01")
    if mmdd == "0930":
        return pd.Timestamp(f"{yr}-11-01")
    raise ValueError(f"Unknown quarter string: {q}")


def _annualize_mult(mmdd: str) -> float:
    return {"0331": 4.0, "0630": 2.0, "0930": 4.0 / 3.0, "1231": 1.0}[mmdd]


def _extract_list_dates(listed_days: pd.DataFrame) -> dict[str, pd.Timestamp]:
    """Infer each stock's listing date from `listed_days` panel (first bar where listed_days > 0)."""
    cal = listed_days.index
    vals = listed_days.values
    list_dates: dict[str, pd.Timestamp] = {}
    for j, code in enumerate(listed_days.columns):
        pos = np.where(vals[:, j] > 0)[0]
        if len(pos) > 0:
            i0 = int(pos[0])
            list_dates[code] = cal[i0] - pd.Timedelta(days=int(vals[i0, j]))
    return list_dates


def recover_pit_notice_dates(
    yjbb_by_q: dict[str, pd.DataFrame],
    code_map: dict[str, str],
    list_dates: dict[str, pd.Timestamp] | None = None,
    late_window_days: int = 60,
    first_notice_ledger: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Parse local yjbb quarterly tables and recover exact PIT `notice_date` with zero look-ahead.

    EastMoney `stock_yjbb_em` stores `UPDATE_DATE` in `最新公告日期`, which is overwritten one year
    later when the `(Q + 1yr)` report publishes comparative numbers. Consequently:
      - If `first_notice_ledger` (`first_notice_dates.parquet`) records a valid `(code, quarter)`
        filing date in `(report_date, statutory_deadline + late_window_days]`, prefer it first so
        append-only PIT ledger entries match `export_v2_live.py` and remain immune to +1yr overwrites.
      - For reports not yet overwritten (2025Q4-2026Q3 and delisted firms), `Q.最新公告日期` lies in
        `(report_date, statutory_deadline + late_window_days]` and IS the exact original filing date.
      - For earlier reports (2020Q4-2025Q3), `(Q - 1yr).最新公告日期` lies in
        `(report_date, statutory_deadline + late_window_days]` and recovers the exact original filing
        date of quarter `Q` (verified 96.8% exact day match and 0.00% leakage on listed A-shares).
      - Whenever neither lies in `(report_date, statutory_deadline + late_window_days]`, strictly
        fall back to the statutory disclosure deadline (`05-01` / `09-01` / `11-01`).
      - If a stock has a known listing date later than `notice_date` (backfilled pre-IPO history),
        clamp `notice_date = max(notice_date, list_date)` so pre-IPO reports never appear early.
    """
    qs = sorted(q for q in yjbb_by_q.keys() if len(str(q)) == 8 and str(q).isdigit())
    upd_by_q: dict[str, pd.Series] = {}
    cleaned_by_q: dict[str, pd.DataFrame] = {}

    ledger_map: dict[tuple[str, str], pd.Timestamp] = {}
    if first_notice_ledger is not None and not first_notice_ledger.empty:
        nd_col = (
            "first_notice_date"
            if "first_notice_date" in first_notice_ledger.columns
            else ("notice_date" if "notice_date" in first_notice_ledger.columns else None)
        )
        if nd_col is not None and {"code", "quarter"}.issubset(first_notice_ledger.columns):
            for code_v, q_v, nd_v in zip(
                first_notice_ledger["code"],
                first_notice_ledger["quarter"],
                first_notice_ledger[nd_col],
            ):
                nd_l = pd.to_datetime(nd_v, errors="coerce")
                if pd.notna(nd_l):
                    ledger_map[(str(code_v), str(q_v))] = pd.Timestamp(nd_l).tz_localize(None)

    for q in qs:
        raw_df = yjbb_by_q[q]
        if "股票代码" not in raw_df.columns:
            continue
        df = raw_df.copy()
        df["code"] = df["股票代码"].astype(str).str.zfill(6).map(code_map)
        df = df.dropna(subset=["code"]).drop_duplicates(subset=["code"], keep="last")
        df["upd_dt"] = pd.to_datetime(df["最新公告日期"], errors="coerce")
        cleaned_by_q[q] = df
        upd_by_q[q] = df.set_index("code")["upd_dt"]

    records: list[pd.DataFrame] = []
    src_counts = {
        "first_notice_ledger": 0,
        "curr_yjbb": 0,
        "prev_q_comparative": 0,
        "statutory_fallback": 0,
    }
    clamped_pre_ipo = 0

    for q in qs:
        df = cleaned_by_q.get(q)
        if df is None or df.empty:
            continue
        rpt_dt = pd.Timestamp(f"{q[:4]}-{q[4:6]}-{q[6:]}")
        stat_dt = _statutory_pit_date(q)
        max_dt = stat_dt + pd.Timedelta(days=late_window_days)
        prev_q = f"{int(q[:4]) - 1}{q[4:]}"

        if ledger_map:
            led_dt = pd.Series(
                [ledger_map.get((c, q), pd.NaT) for c in df["code"]],
                index=df.index,
                dtype="datetime64[ns]",
            )
        else:
            led_dt = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
        curr_upd = df["upd_dt"]
        prev_upd = df["code"].map(upd_by_q[prev_q]) if prev_q in upd_by_q else pd.Series(pd.NaT, index=df.index)

        m_ledger = led_dt.notna() & (led_dt > rpt_dt) & (led_dt <= max_dt)
        m_curr = (~m_ledger) & curr_upd.notna() & (curr_upd > rpt_dt) & (curr_upd <= max_dt)
        m_prev = (~m_ledger) & (~m_curr) & prev_upd.notna() & (prev_upd > rpt_dt) & (prev_upd <= max_dt)
        m_stat = (~m_ledger) & (~m_curr) & (~m_prev)

        notice_dt = pd.Series(stat_dt, index=df.index, dtype="datetime64[ns]")
        notice_dt[m_ledger] = led_dt[m_ledger]
        notice_dt[m_curr] = curr_upd[m_curr]
        notice_dt[m_prev] = prev_upd[m_prev]

        src_counts["first_notice_ledger"] += int(m_ledger.sum())
        src_counts["curr_yjbb"] += int(m_curr.sum())
        src_counts["prev_q_comparative"] += int(m_prev.sum())
        src_counts["statutory_fallback"] += int(m_stat.sum())

        if list_dates:
            l_ser = df["code"].map(list_dates)
            pre_ipo = l_ser.notna() & (notice_dt < l_ser)
            if pre_ipo.any():
                clamped_pre_ipo += int(pre_ipo.sum())
                notice_dt[pre_ipo] = l_ser[pre_ipo]

        out_q = pd.DataFrame({
            "code": df["code"].values,
            "report_date": rpt_dt,
            "quarter": q,
            "notice_date": notice_dt.values,
            "eps": pd.to_numeric(df["每股收益"], errors="coerce").values,
            "rev": pd.to_numeric(df["营业总收入-营业总收入"], errors="coerce").values,
            "rev_yoy": pd.to_numeric(df["营业总收入-同比增长"], errors="coerce").values,
            "rev_qoq": pd.to_numeric(df["营业总收入-季度环比增长"], errors="coerce").values,
            "np": pd.to_numeric(df["净利润-净利润"], errors="coerce").values,
            "np_yoy": pd.to_numeric(df["净利润-同比增长"], errors="coerce").values,
            "np_qoq": pd.to_numeric(df["净利润-季度环比增长"], errors="coerce").values,
            "bps": pd.to_numeric(df["每股净资产"], errors="coerce").values,
            "roe": pd.to_numeric(df["净资产收益率"], errors="coerce").values,
            "ocf_ps": pd.to_numeric(df["每股经营现金流量"], errors="coerce").values,
            "gross_margin": pd.to_numeric(df["销售毛利率"], errors="coerce").values,
            "industry": df["所处行业"].astype(object).values,
        })
        records.append(out_q)

    filings_df = pd.concat(records, ignore_index=True) if records else pd.DataFrame()
    total = int(len(filings_df))
    stats = {
        "total_filings": total,
        "source_counts": src_counts,
        "source_pct": {k: round(v / max(total, 1) * 100.0, 2) for k, v in src_counts.items()},
        "clamped_pre_ipo_count": clamped_pre_ipo,
        "late_window_days": late_window_days,
    }
    return filings_df, stats


def build_pit_fundamental_and_industry_panels(
    cal: pd.DatetimeIndex,
    codes: list[str],
    yjbb_dir: Path,
    raw_close: pd.DataFrame,
    adj_close: pd.DataFrame,
    circ_mv: pd.DataFrame,
    listed_days: pd.DataFrame,
    seed_static_industry: bool = True,
) -> tuple[
    dict[str, pd.DataFrame],
    pd.DataFrame,
    pd.DataFrame,
    dict[int, str],
    pd.DataFrame,
    pd.DataFrame,
    dict[str, Any],
]:
    """Construct all 16 strictly PIT fundamental features, `exact_pit_fin_risk`, and causal `industry_map`.

    Strictly enforces `NOTICE_DATE < trade_date` via `np.searchsorted(cal_ns, notice_date, side='right')`.
    Zero same-day leakage (`0.0%`).
    """
    code_map = {c[2:]: c for c in codes}
    yjbb_files = sorted(
        p for p in yjbb_dir.glob("*.parquet")
        if len(p.stem) == 8 and p.stem.isdigit()
    )
    if not yjbb_files:
        raise FileNotFoundError(f"No yjbb parquet files found in {yjbb_dir}")

    ledger_path = yjbb_dir / "first_notice_dates.parquet"
    first_notice_ledger = pd.read_parquet(ledger_path) if ledger_path.is_file() else None

    yjbb_by_q = {p.stem: pd.read_parquet(p) for p in yjbb_files}
    list_dates = _extract_list_dates(listed_days)
    filings_df, rec_stats = recover_pit_notice_dates(
        yjbb_by_q,
        code_map,
        list_dates=list_dates,
        first_notice_ledger=first_notice_ledger,
    )

    n_days, n_codes = len(cal), len(codes)
    cal_ns = cal.values.astype("datetime64[ns]")
    code_to_idx = {c: j for j, c in enumerate(codes)}
    adj_close_vals = adj_close.values

    # Build deterministic alphabetical industry dictionary
    valid_inds = sorted({
        str(x).strip()
        for x in filings_df["industry"].dropna().unique().tolist()
        if str(x).strip() and str(x).strip().lower() != "nan"
    })
    ind_name_to_id = {nm: i for i, nm in enumerate(valid_inds)}
    ind_id_to_name = {i: nm for i, nm in enumerate(valid_inds)}

    # Pre-allocate output arrays
    ann_np_arr = np.full((n_days, n_codes), np.nan, dtype=np.float32)
    ann_rev_arr = np.full((n_days, n_codes), np.nan, dtype=np.float32)
    bps_arr = np.full((n_days, n_codes), np.nan, dtype=np.float32)
    roe_ttm_arr = np.full((n_days, n_codes), np.nan, dtype=np.float32)
    gm_arr = np.full((n_days, n_codes), np.nan, dtype=np.float32)
    ocf_to_np_arr = np.full((n_days, n_codes), np.nan, dtype=np.float32)
    ocf_ps_ttm_arr = np.full((n_days, n_codes), np.nan, dtype=np.float32)
    rev_yoy_arr = np.full((n_days, n_codes), np.nan, dtype=np.float32)
    rev_qoq_arr = np.full((n_days, n_codes), np.nan, dtype=np.float32)
    np_yoy_arr = np.full((n_days, n_codes), np.nan, dtype=np.float32)
    np_qoq_arr = np.full((n_days, n_codes), np.nan, dtype=np.float32)
    roe_chg_arr = np.full((n_days, n_codes), np.nan, dtype=np.float32)
    np_accel_arr = np.full((n_days, n_codes), np.nan, dtype=np.float32)
    dsa_arr = np.full((n_days, n_codes), np.nan, dtype=np.float32)
    pead_ret_arr = np.zeros((n_days, n_codes), dtype=np.float32)
    pead_act_arr = np.zeros((n_days, n_codes), dtype=np.float32)

    ind_arr = np.full((n_days, n_codes), -1, dtype=np.int16)
    notice_arr = np.full((n_days, n_codes), np.datetime64("NaT"), dtype="datetime64[ns]")
    report_arr = np.full((n_days, n_codes), np.datetime64("NaT"), dtype="datetime64[ns]")

    for code, grp in filings_df.groupby("code", sort=False):
        j = code_to_idx.get(code)
        if j is None:
            continue

        # Sort chronologically by (notice_date, report_date)
        grp_s = grp.sort_values(["notice_date", "report_date"], kind="mergesort")

        # Seed quasi-static initial industry label ONLY from earliest non-null quarter within/before calendar
        # (Spec Section 2: fallback earliest available industry fills ONLY the pre-first-filing gap;
        #  never overwrites historical disclosures and never pulls post-window future filings backward!)
        cur_ind_id = -1
        seed_ind_id = -1
        if seed_static_industry:
            for row_s in grp_s.itertuples(index=False):
                if pd.notna(row_s.industry):
                    s_ind = str(row_s.industry).strip()
                    if s_ind in ind_name_to_id:
                        sp_seed = int(np.searchsorted(cal_ns, pd.Timestamp(row_s.notice_date).to_datetime64(), side="right"))
                        if sp_seed < n_days:
                            seed_ind_id = ind_name_to_id[s_ind]
                            cur_ind_id = seed_ind_id
                        break

        avail_by_rd: dict[pd.Timestamp, dict[str, Any]] = {}
        active_rd: pd.Timestamp | None = None
        last_notice_dt: pd.Timestamp | None = None
        prev_active_rd_for_pead: pd.Timestamp | None = None
        last_pead_start_pos: int = -1
        last_pead_p_pre: float = np.nan

        # Group filings sharing exact same notice_date
        event_states: list[tuple[int, dict[str, Any]]] = []
        for nd, nd_grp in grp_s.groupby("notice_date", sort=True):
            nd_ts = pd.Timestamp(nd)
            # First trading day STRICTLY AFTER notice_date -> guarantees notice_date < trade_date!
            start_pos = int(np.searchsorted(cal_ns, nd_ts.to_datetime64(), side="right"))

            ev_ind = cur_ind_id
            for row in nd_grp.itertuples(index=False):
                rd_ts = pd.Timestamp(row.report_date)
                rec = {
                    "report_date": rd_ts,
                    "notice_date": nd_ts,
                    "eps": float(row.eps) if pd.notna(row.eps) else np.nan,
                    "rev": float(row.rev) if pd.notna(row.rev) else np.nan,
                    "rev_yoy": float(row.rev_yoy) / 100.0 if pd.notna(row.rev_yoy) else np.nan,
                    "rev_qoq": float(row.rev_qoq) / 100.0 if pd.notna(row.rev_qoq) else np.nan,
                    "np": float(row.np) if pd.notna(row.np) else np.nan,
                    "np_yoy": float(row.np_yoy) / 100.0 if pd.notna(row.np_yoy) else np.nan,
                    "np_qoq": float(row.np_qoq) / 100.0 if pd.notna(row.np_qoq) else np.nan,
                    "bps": float(row.bps) if pd.notna(row.bps) else np.nan,
                    "roe": float(row.roe) if pd.notna(row.roe) else np.nan,
                    "ocf_ps": float(row.ocf_ps) if pd.notna(row.ocf_ps) else np.nan,
                    "gross_margin": float(row.gross_margin) / 100.0 if pd.notna(row.gross_margin) else np.nan,
                }
                avail_by_rd[rd_ts] = rec
                if active_rd is None or rd_ts >= active_rd:
                    active_rd = rd_ts
                if pd.notna(row.industry):
                    s_ind = str(row.industry).strip()
                    if s_ind in ind_name_to_id:
                        ev_ind = ind_name_to_id[s_ind]

            cur_ind_id = ev_ind
            if active_rd is None or start_pos >= n_days:
                continue

            cur = avail_by_rd[active_rd]
            mmdd = active_rd.strftime("%m%d")
            yr = active_rd.year
            mult = _annualize_mult(mmdd)
            prev_q4 = avail_by_rd.get(pd.Timestamp(f"{yr - 1}-12-31"))
            prev_same_q = avail_by_rd.get(pd.Timestamp(f"{yr - 1}-{mmdd[:2]}-{mmdd[2:]}"))

            # TTM when prior Q4 & same-quarter available causally, else annualized
            if mmdd == "1231":
                ann_np = cur["np"]
                ann_rev = cur["rev"]
                roe_ttm = cur["roe"] / 100.0 if np.isfinite(cur["roe"]) else np.nan
                ocf_ps_ttm = cur["ocf_ps"]
            else:
                if (
                    prev_q4 is not None
                    and prev_same_q is not None
                    and np.isfinite(cur["np"])
                    and np.isfinite(prev_q4["np"])
                    and np.isfinite(prev_same_q["np"])
                ):
                    ann_np = cur["np"] + prev_q4["np"] - prev_same_q["np"]
                else:
                    ann_np = cur["np"] * mult if np.isfinite(cur["np"]) else np.nan

                if (
                    prev_q4 is not None
                    and prev_same_q is not None
                    and np.isfinite(cur["rev"])
                    and np.isfinite(prev_q4["rev"])
                    and np.isfinite(prev_same_q["rev"])
                ):
                    ann_rev = cur["rev"] + prev_q4["rev"] - prev_same_q["rev"]
                else:
                    ann_rev = cur["rev"] * mult if np.isfinite(cur["rev"]) else np.nan

                if (
                    prev_q4 is not None
                    and prev_same_q is not None
                    and np.isfinite(cur["roe"])
                    and np.isfinite(prev_q4["roe"])
                    and np.isfinite(prev_same_q["roe"])
                ):
                    roe_ttm = (cur["roe"] + prev_q4["roe"] - prev_same_q["roe"]) / 100.0
                else:
                    roe_ttm = (cur["roe"] * mult) / 100.0 if np.isfinite(cur["roe"]) else np.nan

                if (
                    prev_q4 is not None
                    and prev_same_q is not None
                    and np.isfinite(cur["ocf_ps"])
                    and np.isfinite(prev_q4["ocf_ps"])
                    and np.isfinite(prev_same_q["ocf_ps"])
                ):
                    ocf_ps_ttm = cur["ocf_ps"] + prev_q4["ocf_ps"] - prev_same_q["ocf_ps"]
                else:
                    ocf_ps_ttm = cur["ocf_ps"] * mult if np.isfinite(cur["ocf_ps"]) else np.nan

            cur["roe_ttm"] = roe_ttm

            # OCF to Net Profit: per-share OCF / max(|EPS|, 0.05) clipped [-5, 5]
            if np.isfinite(cur["ocf_ps"]) and np.isfinite(cur["eps"]):
                ocf_to_np = float(np.clip(cur["ocf_ps"] / max(abs(cur["eps"]), 0.05), -5.0, 5.0))
            else:
                ocf_to_np = np.nan

            # Change vs immediately preceding causally available report period
            earlier_rds = sorted(rd for rd in avail_by_rd.keys() if rd < active_rd)
            roe_chg = np.nan
            np_accel = np.nan
            if earlier_rds:
                prev_rep = avail_by_rd[earlier_rds[-1]]
                prev_roe_ttm = prev_rep.get("roe_ttm", np.nan)
                if np.isfinite(roe_ttm) and np.isfinite(prev_roe_ttm):
                    roe_chg = roe_ttm - prev_roe_ttm
                if np.isfinite(cur["np_yoy"]) and np.isfinite(prev_rep["np_yoy"]):
                    np_accel = cur["np_yoy"] - prev_rep["np_yoy"]

            # Pre-announcement baseline price strictly <= notice_date (index < start_pos)
            if active_rd != prev_active_rd_for_pead or last_notice_dt is None:
                p_pre = np.nan
                for back in range(1, 21):
                    t_idx = start_pos - back
                    if t_idx < 0:
                        break
                    val = adj_close_vals[t_idx, j]
                    if np.isfinite(val) and val > 0:
                        p_pre = float(val)
                        break
                last_pead_start_pos = start_pos
                last_pead_p_pre = p_pre
                last_notice_dt = nd_ts
                prev_active_rd_for_pead = active_rd

            state = {
                "report_date": active_rd,
                "notice_date": last_notice_dt,
                "ann_np": ann_np,
                "ann_rev": ann_rev,
                "bps": cur["bps"],
                "roe_ttm": roe_ttm,
                "gross_margin": cur["gross_margin"],
                "ocf_to_np": ocf_to_np,
                "ocf_ps_ttm": ocf_ps_ttm,
                "rev_yoy": cur["rev_yoy"],
                "rev_qoq": cur["rev_qoq"],
                "np_yoy": cur["np_yoy"],
                "np_qoq": cur["np_qoq"],
                "roe_chg": roe_chg,
                "np_accel": np_accel,
                "ind_id": cur_ind_id,
                "t_first_after": last_pead_start_pos,
                "p_pre": last_pead_p_pre,
            }
            if event_states and event_states[-1][0] == start_pos:
                event_states[-1] = (start_pos, state)
            else:
                event_states.append((start_pos, state))

        # Fill pre-first-filing gap ONLY with earliest disclosure (never overwriting historical intervals)
        if event_states:
            first_s_pos = event_states[0][0]
            if first_s_pos > 0 and seed_ind_id >= 0:
                ind_arr[:first_s_pos, j] = seed_ind_id
        elif seed_ind_id >= 0:
            ind_arr[:, j] = seed_ind_id

        # Write intervals [s_pos, e_pos)
        for idx_ev, (s_pos, st) in enumerate(event_states):
            e_pos = event_states[idx_ev + 1][0] if idx_ev + 1 < len(event_states) else n_days
            if s_pos >= e_pos:
                continue

            ann_np_arr[s_pos:e_pos, j] = st["ann_np"]
            ann_rev_arr[s_pos:e_pos, j] = st["ann_rev"]
            bps_arr[s_pos:e_pos, j] = st["bps"]
            roe_ttm_arr[s_pos:e_pos, j] = st["roe_ttm"]
            gm_arr[s_pos:e_pos, j] = st["gross_margin"]
            ocf_to_np_arr[s_pos:e_pos, j] = st["ocf_to_np"]
            ocf_ps_ttm_arr[s_pos:e_pos, j] = st["ocf_ps_ttm"]
            rev_yoy_arr[s_pos:e_pos, j] = st["rev_yoy"]
            rev_qoq_arr[s_pos:e_pos, j] = st["rev_qoq"]
            np_yoy_arr[s_pos:e_pos, j] = st["np_yoy"]
            np_qoq_arr[s_pos:e_pos, j] = st["np_qoq"]
            roe_chg_arr[s_pos:e_pos, j] = st["roe_chg"]
            np_accel_arr[s_pos:e_pos, j] = st["np_accel"]
            if st["ind_id"] >= 0:
                ind_arr[s_pos:e_pos, j] = st["ind_id"]

            nd64 = st["notice_date"].to_datetime64()
            rd64 = st["report_date"].to_datetime64()
            notice_arr[s_pos:e_pos, j] = nd64
            report_arr[s_pos:e_pos, j] = rd64

            # Strictly positive calendar days since notice (>= 1)
            dsa = ((cal_ns[s_pos:e_pos] - nd64) / np.timedelta64(1, "D")).astype(np.float32)
            dsa_arr[s_pos:e_pos, j] = dsa
            pead_act_arr[s_pos:e_pos, j] = ((dsa >= 1.0) & (dsa <= 20.0)).astype(np.float32)

            # Purely causal PEAD: return from p_pre (<= notice_date) to min(t, t_first_after + 4) if dsa <= 40 else 0
            p_pre = st["p_pre"]
            if np.isfinite(p_pre) and p_pre > 0:
                t_first = st["t_first_after"]
                t_indices = np.arange(s_pos, e_pos)
                active40 = (dsa >= 1.0) & (dsa <= 40.0)
                if np.any(active40):
                    t_end = np.minimum(t_indices[active40], min(t_first + 4, n_days - 1))
                    p_end = adj_close_vals[t_end, j]
                    # Causal fallback if halted on t_end: scan backward within [t_first, t_end]
                    nan_pe = ~np.isfinite(p_end) | (p_end <= 0)
                    if np.any(nan_pe):
                        p_end = p_end.copy()
                        for k_nan in np.where(nan_pe)[0]:
                            te_k = int(t_end[k_nan])
                            for back_t in range(te_k - 1, max(t_first - 1, -1), -1):
                                v_b = adj_close_vals[back_t, j]
                                if np.isfinite(v_b) and v_b > 0:
                                    p_end[k_nan] = v_b
                                    break
                    pead_vals = np.where(
                        np.isfinite(p_end) & (p_end > 0),
                        np.clip(p_end / p_pre - 1.0, -0.8, 3.0),
                        0.0,
                    ).astype(np.float32)
                    pead_ret_arr[t_indices[active40], j] = pead_vals

    # Hard PIT causality audit: NOTICE_DATE < trade_date MUST hold 100.00%
    populated_mask = ~np.isnat(notice_arr)
    same_or_future_leaks = int(np.sum(populated_mask & (notice_arr >= cal_ns[:, None])))
    if same_or_future_leaks != 0:
        raise AssertionError(f"CRITICAL PIT VIOLATION: {same_or_future_leaks} cells have NOTICE_DATE >= trade_date!")

    rep_after_notice = int(np.sum(populated_mask & (~np.isnat(report_arr)) & (report_arr > notice_arr)))
    if rep_after_notice != 0:
        raise AssertionError(f"CRITICAL PIT VIOLATION: {rep_after_notice} cells have REPORT_DATE > NOTICE_DATE!")

    # Convert to aligned float32 DataFrames & apply bounded clips for extreme small-base outliers
    def _df(arr: np.ndarray, lo: float | None = None, hi: float | None = None) -> pd.DataFrame:
        out = arr
        if lo is not None or hi is not None:
            out = np.clip(out, lo, hi)
        return pd.DataFrame(out, index=cal, columns=codes, dtype="float32")

    ann_np_df = _df(ann_np_arr)
    ann_rev_df = _df(ann_rev_arr)
    bps_df = _df(bps_arr)
    ocf_ps_ttm_df = _df(ocf_ps_ttm_arr)

    mv_pos = circ_mv.where(circ_mv > 0)
    rc_pos = raw_close.where(raw_close > 0)

    pit_feats: dict[str, pd.DataFrame] = {
        "pit_ep": (ann_np_df / mv_pos).replace([np.inf, -np.inf], np.nan).clip(-5.0, 5.0).astype("float32"),
        "pit_bp": (bps_df / rc_pos).replace([np.inf, -np.inf], np.nan).clip(-5.0, 10.0).astype("float32"),
        "pit_sp": (ann_rev_df / mv_pos).replace([np.inf, -np.inf], np.nan).clip(0.0, 50.0).astype("float32"),
        "pit_roe_val": _df(roe_ttm_arr, -2.0, 2.0),
        "pit_gross_margin": _df(gm_arr, -1.0, 1.5),
        "pit_ocf_to_np": _df(ocf_to_np_arr, -5.0, 5.0),
        "pit_ocf_yield": (ocf_ps_ttm_df / rc_pos).replace([np.inf, -np.inf], np.nan).clip(-5.0, 5.0).astype("float32"),
        "pit_rev_yoy": _df(rev_yoy_arr, -10.0, 20.0),
        "pit_rev_qoq": _df(rev_qoq_arr, -10.0, 20.0),
        "pit_np_yoy": _df(np_yoy_arr, -10.0, 20.0),
        "pit_np_qoq": _df(np_qoq_arr, -10.0, 20.0),
        "pit_roe_chg": _df(roe_chg_arr, -2.0, 2.0),
        "pit_np_accel": _df(np_accel_arr, -20.0, 20.0),
        "pit_days_since_notice": pd.DataFrame(
            np.where(np.isfinite(dsa_arr), np.log(np.clip(dsa_arr, 1.0, 180.0)), np.nan),
            index=cal,
            columns=codes,
            dtype="float32",
        ),
        "pit_pead_ret_5d": _df(pead_ret_arr, -0.8, 3.0),
        "pit_pead_active": _df(pead_act_arr, 0.0, 1.0),
    }

    # Exact PIT financial risk mask (New Nine Articles redline):
    # Negative net assets OR (annualized/TTM net profit < 0 AND annualized/TTM revenue < 3e8)
    exact_pit_fin_risk = (
        (bps_df <= 0.0) | ((ann_np_df < 0.0) & (ann_rev_df < 3e8))
    ).fillna(False).astype(bool)

    industry_map = pd.DataFrame(ind_arr, index=cal, columns=codes, dtype="int16")
    notice_df = pd.DataFrame(notice_arr, index=cal, columns=codes)
    report_df = pd.DataFrame(report_arr, index=cal, columns=codes)

    audit_info = {
        **rec_stats,
        "populated_pit_cells": int(populated_mask.sum()),
        "same_day_or_future_notice_leaks": same_or_future_leaks,
        "report_after_notice_violations": rep_after_notice,
        "unique_industries": len(ind_id_to_name),
        "codes_with_industry": int((industry_map.iloc[-1] >= 0).sum()),
        "exact_pit_fin_risk_rate_pct": round(float(exact_pit_fin_risk.values.mean() * 100.0), 3),
    }
    return pit_feats, exact_pit_fin_risk, industry_map, ind_id_to_name, notice_df, report_df, audit_info


# ---------------------------------------------------------------------------
# Feature Group Builders (Strictly Causal <= T)
# ---------------------------------------------------------------------------
def _rolling_corr_fast(a: pd.DataFrame, b: pd.DataFrame, window: int, min_periods: int) -> pd.DataFrame:
    """Fast exact vectorized rolling Pearson correlation across two aligned (T x N) DataFrames."""
    valid = a.notna() & b.notna()
    av = a.where(valid).astype("float64")
    bv = b.where(valid).astype("float64")
    cnt = valid.astype("float64").rolling(window, min_periods=min_periods).sum()
    sx = av.rolling(window, min_periods=min_periods).sum()
    sy = bv.rolling(window, min_periods=min_periods).sum()
    sxx = (av * av).rolling(window, min_periods=min_periods).sum()
    syy = (bv * bv).rolling(window, min_periods=min_periods).sum()
    sxy = (av * bv).rolling(window, min_periods=min_periods).sum()

    cov_num = sxy - (sx * sy) / cnt
    var_x = (sxx - (sx * sx) / cnt).clip(lower=0.0)
    var_y = (syy - (sy * sy) / cnt).clip(lower=0.0)
    denom = np.sqrt(var_x * var_y)
    corr = cov_num / denom.where(denom > 1e-12)
    return corr.clip(-1.0, 1.0).replace([np.inf, -np.inf], np.nan).astype("float32")


def build_price_vol_features(adj_close: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Group 1: 32 multi-horizon price, momentum, reversal, volatility & higher-moment features."""
    c = adj_close.where(adj_close > 0)
    ret1 = (c / c.shift(1) - 1.0).replace([np.inf, -np.inf], np.nan)

    feats: dict[str, pd.DataFrame] = {}
    for w in [1, 2, 3, 5, 10, 20, 40, 60, 120]:
        feats[f"roc_{w}"] = (c / c.shift(w) - 1.0).replace([np.inf, -np.inf], np.nan).astype("float32")

    feats["mom_20_5"] = (c.shift(5) / c.shift(20) - 1.0).replace([np.inf, -np.inf], np.nan).astype("float32")
    feats["mom_60_5"] = (c.shift(5) / c.shift(60) - 1.0).replace([np.inf, -np.inf], np.nan).astype("float32")
    feats["mom_60_20"] = (c.shift(20) / c.shift(60) - 1.0).replace([np.inf, -np.inf], np.nan).astype("float32")
    feats["mom_120_20"] = (c.shift(20) / c.shift(120) - 1.0).replace([np.inf, -np.inf], np.nan).astype("float32")

    for w in [5, 10, 20, 60]:
        mp = max(3, w // 2)
        feats[f"vol_{w}"] = ret1.rolling(w, min_periods=mp).std().astype("float32")
        ma = c.rolling(w, min_periods=mp).mean()
        feats[f"ma_bias_{w}"] = (c / ma.where(ma > 0) - 1.0).replace([np.inf, -np.inf], np.nan).astype("float32")

    feats["vol_ratio_5_20"] = (feats["vol_5"] / (feats["vol_20"] + 1e-6)).replace([np.inf, -np.inf], np.nan).astype("float32")
    feats["vol_ratio_20_60"] = (feats["vol_20"] / (feats["vol_60"] + 1e-6)).replace([np.inf, -np.inf], np.nan).astype("float32")

    for w in [20, 60]:
        mp = max(3, w // 2)
        rmax = c.rolling(w, min_periods=mp).max()
        feats[f"max_dd_{w}"] = (c / rmax.where(rmax > 0) - 1.0).replace([np.inf, -np.inf], np.nan).astype("float32")

    for w in [5, 20, 60]:
        mp = max(3, w // 2)
        rmax = c.rolling(w, min_periods=mp).max()
        rmin = c.rolling(w, min_periods=mp).min()
        span = (rmax - rmin).replace(0.0, np.nan)
        feats[f"pos_in_hl_{w}"] = ((c - rmin) / span).clip(0.0, 1.0).astype("float32")

    feats["skew_20"] = ret1.rolling(20, min_periods=10).skew().replace([np.inf, -np.inf], np.nan).astype("float32")
    feats["kurt_20"] = ret1.rolling(20, min_periods=10).kurt().replace([np.inf, -np.inf], np.nan).astype("float32")
    pos_flag = (ret1 > 0.0).where(ret1.notna()).astype("float32")
    feats["pos_days_10"] = pos_flag.rolling(10, min_periods=5).mean().astype("float32")
    feats["pos_days_20"] = pos_flag.rolling(20, min_periods=10).mean().astype("float32")

    assert list(feats.keys()) == PRICE_VOL_FEATURES or set(feats.keys()) == set(PRICE_VOL_FEATURES)
    return {k: feats[k] for k in PRICE_VOL_FEATURES}


def build_microstructure_features(
    raw_open: pd.DataFrame,
    raw_high: pd.DataFrame,
    raw_low: pd.DataFrame,
    raw_close: pd.DataFrame,
    adj_open: pd.DataFrame,
    adj_close: pd.DataFrame,
    raw_vwap: pd.DataFrame,
    turn_pct: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Group 2: 26 overnight/intraday split & VWAP microstructure proxy features."""
    ro = raw_open.where(raw_open > 0)
    rh = raw_high.where(raw_high > 0)
    rl = raw_low.where(raw_low > 0)
    rc = raw_close.where(raw_close > 0)
    ac = adj_close.where(adj_close > 0)
    ao = adj_open.where(adj_open > 0)
    vw = raw_vwap.where(raw_vwap > 0)

    ret1 = (ac / ac.shift(1) - 1.0).replace([np.inf, -np.inf], np.nan)
    ov_1d = (ao / ac.shift(1) - 1.0).replace([np.inf, -np.inf], np.nan)
    in_1d = (rc / ro - 1.0).replace([np.inf, -np.inf], np.nan)

    feats: dict[str, pd.DataFrame] = {}
    feats["overnight_ret_1d"] = ov_1d.astype("float32")
    feats["overnight_ret_5d"] = ov_1d.rolling(5, min_periods=2).sum().astype("float32")
    feats["overnight_ret_20d"] = ov_1d.rolling(20, min_periods=5).sum().astype("float32")

    feats["intraday_ret_1d"] = in_1d.astype("float32")
    feats["intraday_ret_5d"] = in_1d.rolling(5, min_periods=2).sum().astype("float32")
    feats["intraday_ret_20d"] = in_1d.rolling(20, min_periods=5).sum().astype("float32")

    feats["overnight_minus_intraday_1d"] = (feats["overnight_ret_1d"] - feats["intraday_ret_1d"]).astype("float32")
    feats["overnight_minus_intraday_5d"] = (feats["overnight_ret_5d"] - feats["intraday_ret_5d"]).astype("float32")
    feats["overnight_minus_intraday_20d"] = (feats["overnight_ret_20d"] - feats["intraday_ret_20d"]).astype("float32")

    cv_1d = (rc / vw - 1.0).replace([np.inf, -np.inf], np.nan)
    feats["close_vs_vwap_1d"] = cv_1d.astype("float32")
    feats["close_vs_vwap_5d"] = cv_1d.rolling(5, min_periods=2).mean().astype("float32")
    feats["close_vs_vwap_20d"] = cv_1d.rolling(20, min_periods=5).mean().astype("float32")

    vo_1d = (vw / ro - 1.0).replace([np.inf, -np.inf], np.nan)
    feats["vwap_vs_open_1d"] = vo_1d.astype("float32")
    feats["vwap_vs_open_5d"] = vo_1d.rolling(5, min_periods=2).mean().astype("float32")
    feats["vwap_vs_open_20d"] = vo_1d.rolling(20, min_periods=5).mean().astype("float32")

    hl_abs = (rh - rl).clip(lower=0.0)
    hl_1d = (hl_abs / rc).replace([np.inf, -np.inf], np.nan)
    feats["hl_range_1d"] = hl_1d.astype("float32")
    feats["hl_range_5d"] = hl_1d.rolling(5, min_periods=2).mean().astype("float32")

    max_oc = pd.DataFrame(np.maximum(ro.values, rc.values), index=rc.index, columns=rc.columns)
    min_oc = pd.DataFrame(np.minimum(ro.values, rc.values), index=rc.index, columns=rc.columns)
    feats["upper_shadow_1d"] = ((rh - max_oc).clip(lower=0.0) / (hl_abs + 1e-6)).where(rc.notna() & ro.notna()).astype("float32")
    feats["lower_shadow_1d"] = ((min_oc - rl).clip(lower=0.0) / (hl_abs + 1e-6)).where(rc.notna() & ro.notna()).astype("float32")

    close_pos_1d = ((rc - rl) / (hl_abs + 1e-6)).clip(0.0, 1.0).where(rc.notna() & rh.notna() & rl.notna())
    feats["close_pos_in_range_5d"] = close_pos_1d.rolling(5, min_periods=2).mean().astype("float32")
    feats["close_pos_in_range_20d"] = close_pos_1d.rolling(20, min_periods=5).mean().astype("float32")

    # Parkinson & Garman-Klass range-based volatility estimators
    log_hl = np.log((rh / rl).clip(lower=1.0))
    log_co = np.log((rc / ro).clip(lower=1e-4))
    parkinson_var = (log_hl ** 2) / (4.0 * np.log(2.0))
    gk_var = (0.5 * (log_hl ** 2) - (2.0 * np.log(2.0) - 1.0) * (log_co ** 2)).clip(lower=0.0)
    feats["parkinson_vol_20d"] = np.sqrt(parkinson_var.rolling(20, min_periods=5).mean().clip(lower=0.0)).astype("float32")
    feats["garman_klass_vol_20d"] = np.sqrt(gk_var.rolling(20, min_periods=5).mean().clip(lower=0.0)).astype("float32")

    # Upside vs downside semivariance ratio
    up_sq = ret1.clip(lower=0.0) ** 2
    dn_sq = ret1.clip(upper=0.0) ** 2
    feats["up_down_vol_ratio_20d"] = np.log(
        (up_sq.rolling(20, min_periods=5).sum() + 1e-8)
        / (dn_sq.rolling(20, min_periods=5).sum() + 1e-8)
    ).replace([np.inf, -np.inf], np.nan).astype("float32")

    # Smart money daily proxy: S = |ret_1d| / sqrt(turn_pct + 0.01) weighted return
    turn_clean = turn_pct.where(turn_pct >= 0)
    smart_w = (ret1.abs() / np.sqrt(turn_clean + 0.01)).replace([np.inf, -np.inf], np.nan)
    smart_num = smart_w * ret1
    feats["smart_money_daily_5d"] = (
        smart_num.rolling(5, min_periods=2).sum() / (smart_w.rolling(5, min_periods=2).sum() + 1e-6)
    ).replace([np.inf, -np.inf], np.nan).astype("float32")
    feats["smart_money_daily_20d"] = (
        smart_num.rolling(20, min_periods=5).sum() / (smart_w.rolling(20, min_periods=5).sum() + 1e-6)
    ).replace([np.inf, -np.inf], np.nan).astype("float32")

    assert set(feats.keys()) == set(MICROSTRUCTURE_FEATURES)
    return {k: feats[k] for k in MICROSTRUCTURE_FEATURES}


def build_liquidity_size_features(
    circ_mv: pd.DataFrame,
    raw_close: pd.DataFrame,
    amount_yuan: pd.DataFrame,
    vol_shares: pd.DataFrame,
    turn_pct: pd.DataFrame,
    adj_close: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Group 3: 18 liquidity, turnover, volume-price & size features."""
    ac = adj_close.where(adj_close > 0)
    ret1 = (ac / ac.shift(1) - 1.0).replace([np.inf, -np.inf], np.nan)
    amt_pos = amount_yuan.where(amount_yuan > 0)
    vol_pos = vol_shares.where(vol_shares > 0)
    turn_pos = turn_pct.where(amount_yuan > 0)

    amt_5 = amt_pos.rolling(5, min_periods=2).mean()
    amt_20 = amt_pos.rolling(20, min_periods=5).mean()
    amt_60 = amt_pos.rolling(60, min_periods=15).mean()

    turn_5 = turn_pos.rolling(5, min_periods=2).mean()
    turn_20 = turn_pos.rolling(20, min_periods=5).mean()
    turn_60 = turn_pos.rolling(60, min_periods=15).mean()
    turn_std_20 = turn_pos.rolling(20, min_periods=5).std()

    illiq_1d = ret1.abs() / (amt_pos / 1e8).clip(lower=0.05)

    feats: dict[str, pd.DataFrame] = {
        "log_mv": np.log(circ_mv.where(circ_mv > 0).clip(lower=1e7)).astype("float32"),
        "log_price": np.log(raw_close.where(raw_close > 0).clip(lower=0.1)).astype("float32"),
        "log_amt_5": np.log(amt_5.clip(lower=1e4)).astype("float32"),
        "log_amt_20": np.log(amt_20.clip(lower=1e4)).astype("float32"),
        "log_amt_60": np.log(amt_60.clip(lower=1e4)).astype("float32"),
        "turn_1": turn_pos.astype("float32"),
        "turn_5": turn_5.astype("float32"),
        "turn_20": turn_20.astype("float32"),
        "turn_60": turn_60.astype("float32"),
        "turn_std_20": turn_std_20.astype("float32"),
        "turn_cv_20": (turn_std_20 / (turn_20 + 0.05)).replace([np.inf, -np.inf], np.nan).astype("float32"),
        "turn_ratio_5_20": (turn_5 / (turn_20 + 0.05)).replace([np.inf, -np.inf], np.nan).astype("float32"),
        "turn_ratio_20_60": (turn_20 / (turn_60 + 0.05)).replace([np.inf, -np.inf], np.nan).astype("float32"),
        "amt_ratio_5_20": (amt_5 / (amt_20 + 1e5)).replace([np.inf, -np.inf], np.nan).astype("float32"),
        "illiq_5": illiq_1d.rolling(5, min_periods=2).mean().replace([np.inf, -np.inf], np.nan).astype("float32"),
        "illiq_20": illiq_1d.rolling(20, min_periods=5).mean().replace([np.inf, -np.inf], np.nan).astype("float32"),
        "vol_ret_corr_20": _rolling_corr_fast(ret1, np.log(vol_pos.clip(lower=1.0)), window=20, min_periods=10),
        "amt_ret_corr_20": _rolling_corr_fast(ret1, np.log(amt_pos.clip(lower=1e4)), window=20, min_periods=10),
    }

    assert set(feats.keys()) == set(LIQUIDITY_SIZE_FEATURES)
    return {k: feats[k] for k in LIQUIDITY_SIZE_FEATURES}


# ---------------------------------------------------------------------------
# Daily Market & Micro-Cap Crowding / Stress Regime Table (Strictly Causal)
# ---------------------------------------------------------------------------
def _rolling_z(s: pd.Series, window: int = 60, min_periods: int = 15) -> pd.Series:
    mu = s.rolling(window, min_periods=min_periods).mean()
    sd = s.rolling(window, min_periods=min_periods).std()
    z = (s - mu) / sd.where(sd > 1e-8)
    return z.replace([np.inf, -np.inf], np.nan).clip(-6.0, 6.0).astype("float32")


def build_regime_table(
    cal: pd.DatetimeIndex,
    adj_close: pd.DataFrame,
    amount_yuan: pd.DataFrame,
    turn_pct: pd.DataFrame,
    limit_up: pd.DataFrame,
    limit_down: pd.DataFrame,
    pool_bot400: pd.DataFrame,
    pool_bot1000: pd.DataFrame,
    tradable: pd.DataFrame,
    benchmarks_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """Build strictly causal daily regime table (`small_cap_v2_regime.parquet`) and EW Bot1000 return series."""
    ac = adj_close.where(adj_close > 0)
    ret1 = (ac / ac.shift(1) - 1.0).replace([np.inf, -np.inf], np.nan)

    # Strictly causal EW pool indices: pool membership at T-1 earns day T return!
    pool400_prev = pool_bot400.shift(1, fill_value=False).astype(bool)
    pool1000_prev = pool_bot1000.shift(1, fill_value=False).astype(bool)

    bot400_ret_1d = ret1.where(pool400_prev).mean(axis=1).fillna(0.0)
    bot1000_ret_1d = ret1.where(pool1000_prev).mean(axis=1).fillna(0.0)
    bot400_nav = (1.0 + bot400_ret_1d).cumprod()
    bot1000_nav = (1.0 + bot1000_ret_1d).cumprod()

    # Benchmarks (strictly forward-filled only — NEVER bfilled!)
    bm = benchmarks_df.copy()
    bm["date"] = pd.to_datetime(bm["date"])
    bm_piv = bm.pivot(index="date", columns="code", values="close").reindex(cal).ffill()
    csi300 = bm_piv["SH000300"] if "SH000300" in bm_piv.columns else pd.Series(np.nan, index=cal)
    csi1000 = bm_piv["SH000852"] if "SH000852" in bm_piv.columns else pd.Series(np.nan, index=cal)
    gz2000 = bm_piv["SZ399303"] if "SZ399303" in bm_piv.columns else pd.Series(np.nan, index=cal)

    reg = pd.DataFrame(index=cal)
    reg.index.name = "date"

    # Bot400 & Bot1000 multi-horizon returns
    reg["bot400_ret_1d"] = bot400_ret_1d
    reg["bot400_ret_5d"] = bot400_nav.pct_change(5)
    reg["bot400_ret_10d"] = bot400_nav.pct_change(10)
    reg["bot400_ret_20d"] = bot400_nav.pct_change(20)
    reg["bot400_ret_60d"] = bot400_nav.pct_change(60)

    reg["bot1000_ret_1d"] = bot1000_ret_1d
    reg["bot1000_ret_20d"] = bot1000_nav.pct_change(20)

    # Realized annualized volatility
    reg["bot400_vol_10d"] = bot400_ret_1d.rolling(10, min_periods=5).std() * np.sqrt(252.0)
    reg["bot400_vol_20d"] = bot400_ret_1d.rolling(20, min_periods=10).std() * np.sqrt(252.0)
    reg["bot400_vol_60d"] = bot400_ret_1d.rolling(60, min_periods=20).std() * np.sqrt(252.0)

    # Drawdown from rolling peak
    reg["bot400_dd_60d"] = bot400_nav / bot400_nav.rolling(60, min_periods=1).max() - 1.0
    reg["bot400_dd_120d"] = bot400_nav / bot400_nav.rolling(120, min_periods=1).max() - 1.0

    # MA ratios
    reg["bot400_vs_ma20"] = bot400_nav / bot400_nav.rolling(20, min_periods=5).mean() - 1.0
    reg["bot400_vs_ma60"] = bot400_nav / bot400_nav.rolling(60, min_periods=15).mean() - 1.0
    reg["bot400_vs_ma120"] = bot400_nav / bot400_nav.rolling(120, min_periods=30).mean() - 1.0

    # Cross-market relative strength & broad index trends
    reg["bot400_vs_csi300_5d"] = reg["bot400_ret_5d"] - csi300.pct_change(5)
    reg["bot400_vs_csi300_20d"] = reg["bot400_ret_20d"] - csi300.pct_change(20)
    reg["bot400_vs_csi300_60d"] = reg["bot400_ret_60d"] - csi300.pct_change(60)
    reg["bot400_vs_csi1000_20d"] = reg["bot400_ret_20d"] - csi1000.pct_change(20)

    reg["csi300_vs_ma60"] = csi300 / csi300.rolling(60, min_periods=15).mean() - 1.0
    reg["csi1000_vs_ma60"] = csi1000 / csi1000.rolling(60, min_periods=15).mean() - 1.0
    reg["gz2000_vs_ma60"] = gz2000 / gz2000.rolling(60, min_periods=15).mean() - 1.0

    # Micro-cap breadth, limit-down/up stress, crowding & illiquidity indicators (strictly day <= T)
    ma20 = ac.rolling(20, min_periods=5).mean()
    ma60 = ac.rolling(60, min_periods=15).mean()
    reg["bot400_breadth_ma20"] = (ac > ma20).where(pool_bot400 & ma20.notna()).mean(axis=1)
    reg["bot400_breadth_ma60"] = (ac > ma60).where(pool_bot400 & ma60.notna()).mean(axis=1)

    limdn_400 = limit_down.astype("float32").where(pool_bot400).mean(axis=1)
    reg["bot400_limdn_ratio"] = limdn_400
    reg["bot400_limdn_ratio_5d"] = limdn_400.rolling(5, min_periods=1).mean()
    reg["bot1000_limdn_ratio"] = limit_down.astype("float32").where(pool_bot1000).mean(axis=1)
    reg["bot400_limup_ratio"] = limit_up.astype("float32").where(pool_bot400).mean(axis=1)

    bot400_turn_mean = turn_pct.where(pool_bot400).mean(axis=1)
    reg["bot400_turn_z60"] = _rolling_z(bot400_turn_mean, window=60, min_periods=15)

    tot_amt = amount_yuan.where(tradable).sum(axis=1)
    b400_amt = amount_yuan.where(pool_bot400).sum(axis=1)
    amt_share = (b400_amt / tot_amt.where(tot_amt > 0)).replace([np.inf, -np.inf], np.nan)
    reg["bot400_amt_share_z60"] = _rolling_z(amt_share, window=60, min_periods=15)

    cs_disp_1d = ret1.where(pool_bot400).std(axis=1)
    reg["bot400_cs_disp_20d"] = cs_disp_1d.rolling(20, min_periods=5).mean()

    illiq_1d = ret1.abs() / (amount_yuan.where(amount_yuan > 0) / 1e8).clip(lower=0.05)
    b400_illiq_med = illiq_1d.where(pool_bot400).median(axis=1)
    reg["bot400_illiq_z60"] = _rolling_z(b400_illiq_med, window=60, min_periods=15)

    reg = reg[REGIME_COLS].apply(pd.to_numeric, errors="coerce").astype("float32")
    reg = reg.replace([np.inf, -np.inf], np.nan).astype("float32")
    return reg, bot1000_ret_1d.astype("float32")


# ---------------------------------------------------------------------------
# Group 5: Industry-Relative, Size-Decile-Relative & Idiosyncratic Features
# ---------------------------------------------------------------------------
def _compute_industry_means_2d(
    panel_np: np.ndarray,
    ind_id_np: np.ndarray,
    elig_np: np.ndarray,
    n_ind: int,
    min_count: int = 2,
) -> np.ndarray:
    """Strictly per-date equal-weight industry means via vectorized np.bincount."""
    n_days, n_codes = panel_np.shape
    out = np.full((n_days, n_codes), np.nan, dtype=np.float32)
    if n_ind <= 0:
        return out
    for t in range(n_days):
        ids_t = ind_id_np[t]
        vals_t = panel_np[t]
        valid = elig_np[t] & (ids_t >= 0) & np.isfinite(vals_t)
        if not np.any(valid):
            continue
        ids_v = ids_t[valid]
        vals_v = vals_t[valid].astype(np.float64)
        cnt = np.bincount(ids_v, minlength=n_ind)
        sm = np.bincount(ids_v, weights=vals_v, minlength=n_ind)
        means = np.where(cnt >= min_count, sm / np.maximum(cnt, 1), np.nan)
        has_id = ids_t >= 0
        out[t, has_id] = means[ids_t[has_id]].astype(np.float32)
    return out


def _compute_size_decile_rel_2d(
    panel_np: np.ndarray,
    circ_mv_np: np.ndarray,
    pool_np: np.ndarray,
    n_buckets: int = 10,
) -> np.ndarray:
    """Strictly per-date return minus equal-weight mean of same size decile inside `pool_np`."""
    n_days, n_codes = panel_np.shape
    out = np.full((n_days, n_codes), np.nan, dtype=np.float32)
    for t in range(n_days):
        valid = pool_np[t] & np.isfinite(circ_mv_np[t]) & np.isfinite(panel_np[t])
        idx = np.where(valid)[0]
        n_v = len(idx)
        if n_v < n_buckets:
            continue
        order = np.argsort(circ_mv_np[t, idx], kind="mergesort")
        sorted_idx = idx[order]
        buckets = (np.arange(n_v, dtype=np.int64) * n_buckets) // n_v
        vals = panel_np[t, sorted_idx].astype(np.float64)
        cnt = np.bincount(buckets, minlength=n_buckets)
        sm = np.bincount(buckets, weights=vals, minlength=n_buckets)
        means = np.where(cnt > 0, sm / np.maximum(cnt, 1), np.nan)
        out[t, sorted_idx] = (vals - means[buckets]).astype(np.float32)
    return out


def build_industry_rel_features(
    price_vol: dict[str, pd.DataFrame],
    liquidity_size: dict[str, pd.DataFrame],
    pit_feats: dict[str, pd.DataFrame],
    adj_close: pd.DataFrame,
    industry_map: pd.DataFrame,
    n_industries: int,
    base_elig: pd.DataFrame,
    in_train2000: pd.DataFrame,
    circ_mv: pd.DataFrame,
    bot1000_ret_1d: pd.Series,
) -> dict[str, pd.DataFrame]:
    """Group 5: 14 industry-relative, size-bucket-relative & Bot1000 idiosyncratic features."""
    cal = adj_close.index
    codes = list(adj_close.columns)
    ind_np = industry_map.values
    base_np = base_elig.values

    def _to_df(arr: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(arr, index=cal, columns=codes, dtype="float32")

    feats: dict[str, pd.DataFrame] = {}

    # Industry EW returns & relative returns (strictly per-date T across base_elig)
    for w, emit_mom in [(1, False), (5, True), (20, True), (60, True)]:
        r_panel = price_vol[f"roc_{w}"].values
        ind_m_rel = _compute_industry_means_2d(r_panel, ind_np, base_np, n_industries, min_count=2)
        feats[f"ind_rel_ret_{w}d"] = _to_df(r_panel - ind_m_rel)
        if emit_mom:
            ind_m_mom = _compute_industry_means_2d(r_panel, ind_np, base_np, n_industries, min_count=1)
            feats[f"ind_mom_{w}d"] = _to_df(ind_m_mom)

    # Industry-relative turnover, B/P, ROE
    for feat_out, src_df in [
        ("ind_rel_turn_20d", liquidity_size["turn_20"]),
        ("ind_rel_bp", pit_feats["pit_bp"]),
        ("ind_rel_roe", pit_feats["pit_roe_val"]),
    ]:
        arr = src_df.values
        ind_m = _compute_industry_means_2d(arr, ind_np, base_np, n_industries, min_count=2)
        feats[feat_out] = _to_df(arr - ind_m)

    # 20d rolling Beta & Idiosyncratic Vol vs strictly causal EW Bot1000
    ac = adj_close.where(adj_close > 0)
    ret1 = (ac / ac.shift(1) - 1.0).replace([np.inf, -np.inf], np.nan)
    mkt = bot1000_ret_1d.reindex(cal).astype("float64")
    r_f64 = ret1.astype("float64")

    m_mean = mkt.rolling(20, min_periods=10).mean()
    m_var = mkt.rolling(20, min_periods=10).var(ddof=0)
    s_mean = r_f64.rolling(20, min_periods=10).mean()
    s_var = r_f64.rolling(20, min_periods=10).var(ddof=0)
    sm_mean = r_f64.mul(mkt, axis=0).rolling(20, min_periods=10).mean()
    cov20 = sm_mean - s_mean.mul(m_mean, axis=0)

    m_var_safe = m_var.where(m_var > 1e-10)
    beta20 = cov20.div(m_var_safe, axis=0).clip(-3.0, 5.0)
    idio_var = (s_var - (cov20 ** 2).div(m_var_safe, axis=0)).clip(lower=0.0)
    feats["beta_bot1000_20d"] = beta20.replace([np.inf, -np.inf], np.nan).astype("float32")
    feats["idio_vol_20d"] = np.sqrt(idio_var).replace([np.inf, -np.inf], np.nan).astype("float32")

    # Size-decile relative returns strictly within in_train2000 on date T
    pool_np = in_train2000.values
    mv_np = circ_mv.values
    feats["mv_rel_ret_5d"] = _to_df(_compute_size_decile_rel_2d(price_vol["roc_5"].values, mv_np, pool_np))
    feats["mv_rel_ret_20d"] = _to_df(_compute_size_decile_rel_2d(price_vol["roc_20"].values, mv_np, pool_np))

    assert set(feats.keys()) == set(INDUSTRY_REL_FEATURES)
    return {k: feats[k] for k in INDUSTRY_REL_FEATURES}


# ---------------------------------------------------------------------------
# Targets (Strictly Future-Aligned & Per-Date Independent Neutralization)
# ---------------------------------------------------------------------------
def _per_date_szneut_and_soft(
    y_np: np.ndarray,
    log_mv_np: np.ndarray,
    ind_id_np: np.ndarray,
    pool_np: np.ndarray,
    compute_soft: bool = False,
    min_ind_count: int = 3,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Strictly per-date neutralization within `pool_np` (ZERO cross-date leakage):
      1. Cross-sectionally winsorize `y` at [0.5%, 99.5%] on date T.
      2. OLS residualize winsorized `y` against `[1, z(log_mv)]`.
      3. Subtract per-industry median residual (industries with count >= min_ind_count; else global median).
      4. Optionally compute `y_soft = 0.5 * cs_z(y_winsor) + 0.5 * cs_z(y_szneut)`.
    """
    n_days, n_codes = y_np.shape
    out_neut = np.full((n_days, n_codes), np.nan, dtype=np.float32)
    out_soft = np.full((n_days, n_codes), np.nan, dtype=np.float32) if compute_soft else None

    for t in range(n_days):
        valid = pool_np[t] & np.isfinite(y_np[t])
        idx = np.where(valid)[0]
        n_v = len(idx)
        if n_v < 15:
            continue

        yv = y_np[t, idx].astype(np.float64)
        lo, hi = np.quantile(yv, [0.005, 0.995])
        yw = np.clip(yv, lo, hi)

        # OLS against [1, z(log_mv)]
        sz = log_mv_np[t, idx].astype(np.float64)
        fin_sz = np.isfinite(sz)
        if fin_sz.sum() >= 5:
            sz_fill = np.where(fin_sz, sz, np.nanmedian(sz))
            sz_mu = float(np.mean(sz_fill))
            sz_sd = float(np.std(sz_fill))
            if sz_sd > 1e-8:
                sz_z = (sz_fill - sz_mu) / sz_sd
                yw_mu = float(np.mean(yw))
                beta = float(np.mean(sz_z * (yw - yw_mu)))  # var(sz_z) == 1.0
                r_sz = (yw - yw_mu) - beta * sz_z
            else:
                r_sz = yw - float(np.mean(yw))
        else:
            r_sz = yw - float(np.mean(yw))

        # Subtract industry median (for industries with >= min_ind_count valid stocks; else global median)
        inds = ind_id_np[t, idx]
        global_med = float(np.median(r_sz))
        ind_meds = np.full(n_v, global_med, dtype=np.float64)
        uniq_ids, counts = np.unique(inds, return_counts=True)
        for uid, cnt in zip(uniq_ids, counts):
            if uid >= 0 and cnt >= min_ind_count:
                m_u = inds == uid
                ind_meds[m_u] = float(np.median(r_sz[m_u]))

        resid = r_sz - ind_meds
        out_neut[t, idx] = resid.astype(np.float32)

        if compute_soft and out_soft is not None:
            sd_raw = float(np.std(yw))
            sd_neut = float(np.std(resid))
            if sd_raw > 1e-10 and sd_neut > 1e-10:
                z_raw = (yw - float(np.mean(yw))) / sd_raw
                z_neut = (resid - float(np.mean(resid))) / sd_neut
                out_soft[t, idx] = (0.5 * z_raw + 0.5 * z_neut).astype(np.float32)

    return out_neut, out_soft


def build_targets(
    adj_open: pd.DataFrame,
    adj_close: pd.DataFrame,
    log_mv: pd.DataFrame,
    industry_map: pd.DataFrame,
    in_train2000: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Build all 9 strictly future-aligned forward return & neutralized targets."""
    cal = adj_open.index
    codes = list(adj_open.columns)

    ao_t1 = adj_open.shift(-1).where(adj_open.shift(-1) > 0)
    ac_t1 = adj_close.shift(-1).where(adj_close.shift(-1) > 0)

    def _fwd(num: pd.DataFrame, den: pd.DataFrame) -> pd.DataFrame:
        return (num.where(num > 0) / den - 1.0).replace([np.inf, -np.inf], np.nan).astype("float32")

    targets: dict[str, pd.DataFrame] = {
        "y_1d_open": _fwd(adj_open.shift(-2), ao_t1),
        "y_3d_open": _fwd(adj_open.shift(-4), ao_t1),
        "y_5d_open": _fwd(adj_open.shift(-6), ao_t1),
        "y_10d_open": _fwd(adj_open.shift(-11), ao_t1),
        "y_5d_close": _fwd(adj_close.shift(-6), ac_t1),
    }

    mv_np = log_mv.values
    ind_np = industry_map.values
    pool_np = in_train2000.values

    y1_neut, _ = _per_date_szneut_and_soft(targets["y_1d_open"].values, mv_np, ind_np, pool_np, compute_soft=False)
    y3_neut, y3_soft = _per_date_szneut_and_soft(targets["y_3d_open"].values, mv_np, ind_np, pool_np, compute_soft=True)
    y5_neut, _ = _per_date_szneut_and_soft(targets["y_5d_open"].values, mv_np, ind_np, pool_np, compute_soft=False)

    targets["y_1d_open_szneut"] = pd.DataFrame(y1_neut, index=cal, columns=codes, dtype="float32")
    targets["y_3d_open_szneut"] = pd.DataFrame(y3_neut, index=cal, columns=codes, dtype="float32")
    targets["y_5d_open_szneut"] = pd.DataFrame(y5_neut, index=cal, columns=codes, dtype="float32")
    targets["y_3d_open_soft"] = pd.DataFrame(y3_soft, index=cal, columns=codes, dtype="float32")

    assert set(targets.keys()) == set(TARGET_COLS)
    return {k: targets[k] for k in TARGET_COLS}


# ---------------------------------------------------------------------------
# Optional External Ground-Truth Audit (Read-Only)
# ---------------------------------------------------------------------------
def _audit_pit_against_raw_em(
    notice_df: pd.DataFrame,
    report_df: pd.DataFrame,
    listed_days: pd.DataFrame,
    em_path: Path = OPTIONAL_EM_AUDIT_PATH,
) -> dict[str, Any] | None:
    """Optional read-only cross-check of recovered NOTICE_DATE against raw EastMoney CSI300 PIT file."""
    if not em_path.exists():
        return None
    em = pd.read_parquet(em_path, columns=["SECURITY_CODE", "report_date", "notice_date"])
    em["code6"] = em["SECURITY_CODE"].astype(str).str.zfill(6)
    em["rd"] = pd.to_datetime(em["report_date"])
    em["true_nd"] = pd.to_datetime(em["notice_date"])
    em_key = em.drop_duplicates(["code6", "rd"], keep="last").set_index(["code6", "rd"])["true_nd"].to_dict()

    cal = notice_df.index
    n_checked = 0
    n_leaks_listed60 = 0
    for j, code in enumerate(notice_df.columns):
        c6 = code[2:]
        nd_col = notice_df.iloc[:, j].values
        rd_col = report_df.iloc[:, j].values
        ld_col = listed_days.iloc[:, j].values
        # Sample distinct (rd, nd) transitions for this code
        valid = (~np.isnat(nd_col)) & (~np.isnat(rd_col)) & (ld_col >= 60)
        if not np.any(valid):
            continue
        idxs = np.where(valid)[0]
        seen_rds: set[pd.Timestamp] = set()
        for t_i in idxs:
            rd_t = pd.Timestamp(rd_col[t_i])
            if rd_t in seen_rds:
                continue
            seen_rds.add(rd_t)
            true_nd = em_key.get((c6, rd_t))
            if true_nd is None or pd.isna(true_nd):
                continue
            n_checked += 1
            # Effective trade date cal[t_i] MUST be strictly > true_nd for zero leakage!
            if cal[t_i] <= true_nd:
                n_leaks_listed60 += 1
    return {
        "em_audit_file": str(em_path),
        "listed60_stock_quarters_checked": n_checked,
        "effective_date_le_true_notice_count": n_leaks_listed60,
        "effective_leak_rate_pct": round((n_leaks_listed60 / max(n_checked, 1)) * 100.0, 4),
    }


# ---------------------------------------------------------------------------
# Full Build Pipeline
# ---------------------------------------------------------------------------
def build_all(
    cache_dir: Path = DEFAULT_CACHE_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    seed_static_industry: bool = True,
) -> dict[str, Any]:
    """Execute end-to-end strictly local SmallCap V2 dataset & auxiliary panels materialization."""
    t0 = time.time()
    pdir = cache_dir / "panels"
    yjbb_dir = cache_dir / "yjbb"
    bench_path = cache_dir / "benchmarks.parquet"

    print(f"[1/7] Loading local panels from {pdir} ...")
    raw_close = pd.read_parquet(pdir / "raw_close.parquet")
    cal = pd.DatetimeIndex(pd.to_datetime(raw_close.index)).sort_values()
    codes = sorted(raw_close.columns.tolist())

    def _load(name: str, dtype: str | None = None) -> pd.DataFrame:
        df = pd.read_parquet(pdir / f"{name}.parquet")
        df.index = pd.DatetimeIndex(pd.to_datetime(df.index))
        df = df.reindex(index=cal, columns=codes)
        if dtype is not None:
            df = df.astype(dtype)
        return df

    raw_open = _load("raw_open", "float32")
    raw_close = _load("raw_close", "float32")
    raw_high = _load("raw_high", "float32")
    raw_low = _load("raw_low", "float32")
    adj_close = _load("adj_close", "float32")
    vol_shares = _load("vol_shares", "float32")
    turn_pct = _load("turn_pct", "float32")
    amount_yuan = _load("amount_yuan", "float32")
    circ_mv = _load("circ_mv", "float32")
    is_st = _load("is_st").fillna(False).astype(bool)
    limit_up = _load("limit_up").fillna(False).astype(bool)
    limit_down = _load("limit_down").fillna(False).astype(bool)
    listed_days = _load("listed_days").fillna(0).astype("int32")
    benchmarks_df = pd.read_parquet(bench_path)

    print(f"      Calendar: {cal[0].date()} ~ {cal[-1].date()} ({len(cal)} days), Stocks: {len(codes)}")

    print("[2/7] Computing adj_open, clean raw_vwap, and board-aware open-limit masks ...")
    adj_open = compute_adj_open(raw_open, raw_close, adj_close)
    raw_vwap, vwap_stats = compute_clean_raw_vwap(amount_yuan, vol_shares, raw_close)
    lim_pct = compute_board_limit_pct(cal, codes, is_st)
    limit_up_open, limit_down_open = compute_open_limit_masks(
        raw_open, raw_close, adj_open, adj_close, amount_yuan, lim_pct
    )
    print(
        f"      raw_vwap outliers masked: {vwap_stats['outliers_masked']:,} "
        f"({vwap_stats['outlier_rate_pct']:.4f}%), median ratio={vwap_stats['clean_ratio_median']}"
    )

    print("[3/7] Building exact-PIT fundamentals (NOTICE_DATE < trade_date) & causal industry map ...")
    (
        pit_feats,
        exact_pit_fin_risk,
        industry_map,
        ind_id_to_name,
        notice_df,
        report_df,
        pit_audit,
    ) = build_pit_fundamental_and_industry_panels(
        cal=cal,
        codes=codes,
        yjbb_dir=yjbb_dir,
        raw_close=raw_close,
        adj_close=adj_close,
        circ_mv=circ_mv,
        listed_days=listed_days,
        seed_static_industry=seed_static_industry,
    )
    print(
        f"      PIT filings={pit_audit['total_filings']:,} "
        f"(curr={pit_audit['source_pct']['curr_yjbb']}%, "
        f"prev_q={pit_audit['source_pct']['prev_q_comparative']}%, "
        f"stat={pit_audit['source_pct']['statutory_fallback']}%), "
        f"same_day_leaks={pit_audit['same_day_or_future_notice_leaks']}, "
        f"industries={pit_audit['unique_industries']}"
    )

    print("[4/7] Computing eligibility masks, size ranks, and daily regime table ...")
    tradable = (amount_yuan > 0) & circ_mv.notna() & (circ_mv > 0) & adj_close.notna() & (adj_close > 0)
    base_elig = tradable & (~is_st) & (listed_days >= 60)

    amt_med20 = amount_yuan.rolling(20, min_periods=5).median()
    elig_safe = (
        tradable
        & (~is_st)
        & (listed_days >= 1095)
        & (raw_close >= 2.0)
        & (amt_med20 >= 2e7)
        & (~exact_pit_fin_risk)
    ).fillna(False).astype(bool)

    mv_rank_base_f = circ_mv.where(base_elig).rank(axis=1, ascending=True, method="first")
    mv_rank_safe_f = circ_mv.where(elig_safe).rank(axis=1, ascending=True, method="first")
    mv_rank_base = mv_rank_base_f.fillna(999999).astype("int32")
    mv_rank_safe = mv_rank_safe_f.fillna(999999).astype("int32")

    in_bot400 = (elig_safe & (mv_rank_safe <= 400)).astype(bool)
    in_bot800 = (elig_safe & (mv_rank_safe <= 800)).astype(bool)
    in_bot1500 = (elig_safe & (mv_rank_safe <= 1500)).astype(bool)
    # Option A contract: union of Bottom-2000 base & Safe Bottom-1500 for 100% Bot400/800/1500 prediction coverage
    in_train2000 = (base_elig & ((mv_rank_base <= 2000) | in_bot1500)).astype(bool)

    pool_bot1000 = (elig_safe & (mv_rank_safe <= 1000)).astype(bool)
    regime_df, bot1000_ret_1d = build_regime_table(
        cal=cal,
        adj_close=adj_close,
        amount_yuan=amount_yuan,
        turn_pct=turn_pct,
        limit_up=limit_up,
        limit_down=limit_down,
        pool_bot400=in_bot400,
        pool_bot1000=pool_bot1000,
        tradable=tradable,
        benchmarks_df=benchmarks_df,
    )
    print(
        f"      in_train2000 rows={int(in_train2000.values.sum()):,} "
        f"(avg={in_train2000.sum(axis=1).mean():.1f}/day, max={int(in_train2000.sum(axis=1).max())}/day); "
        f"regime shape={regime_df.shape}"
    )

    print("[5/7] Computing 106 strictly causal features across all 5 groups ...")
    price_vol_feats = build_price_vol_features(adj_close)
    micro_feats = build_microstructure_features(
        raw_open=raw_open,
        raw_high=raw_high,
        raw_low=raw_low,
        raw_close=raw_close,
        adj_open=adj_open,
        adj_close=adj_close,
        raw_vwap=raw_vwap,
        turn_pct=turn_pct,
    )
    liq_feats = build_liquidity_size_features(
        circ_mv=circ_mv,
        raw_close=raw_close,
        amount_yuan=amount_yuan,
        vol_shares=vol_shares,
        turn_pct=turn_pct,
        adj_close=adj_close,
    )
    ind_rel_feats = build_industry_rel_features(
        price_vol=price_vol_feats,
        liquidity_size=liq_feats,
        pit_feats=pit_feats,
        adj_close=adj_close,
        industry_map=industry_map,
        n_industries=len(ind_id_to_name),
        base_elig=base_elig,
        in_train2000=in_train2000,
        circ_mv=circ_mv,
        bot1000_ret_1d=bot1000_ret_1d,
    )

    all_feat_panels: dict[str, pd.DataFrame] = {}
    all_feat_panels.update(price_vol_feats)
    all_feat_panels.update(micro_feats)
    all_feat_panels.update(liq_feats)
    all_feat_panels.update(pit_feats)
    all_feat_panels.update(ind_rel_feats)
    assert list(all_feat_panels.keys()) == ALL_FEATURES

    print("[6/7] Computing 9 future-aligned targets & assembling flat dataset ...")
    target_panels = build_targets(
        adj_open=adj_open,
        adj_close=adj_close,
        log_mv=liq_feats["log_mv"],
        industry_map=industry_map,
        in_train2000=in_train2000,
    )

    # Diagnostic T+1 execution masks (NEVER features!)
    is_limit_up_t1_open = limit_up_open.shift(-1, fill_value=False).astype(bool)
    is_limit_down_t1_open = limit_down_open.shift(-1, fill_value=False).astype(bool)
    is_suspended_t1 = (~(amount_yuan.shift(-1) > 0)).fillna(True).astype(bool)

    # Direct lexicographical (date, code) extraction via np.where on sorted cal & codes
    row_idx, col_idx = np.where(in_train2000.values)
    board_by_col = np.array([code_to_board(c) for c in codes], dtype=np.int8)
    codes_arr = np.array(codes, dtype=object)

    data_cols: dict[str, Any] = {
        "date": cal.values[row_idx],
        "code": codes_arr[col_idx],
        "board": board_by_col[col_idx],
        "industry_id": industry_map.values[row_idx, col_idx].astype(np.int16),
        "circ_mv": circ_mv.values[row_idx, col_idx].astype(np.float32),
        "raw_open": raw_open.values[row_idx, col_idx].astype(np.float32),
        "raw_close": raw_close.values[row_idx, col_idx].astype(np.float32),
        "adj_open": adj_open.values[row_idx, col_idx].astype(np.float32),
        "adj_close": adj_close.values[row_idx, col_idx].astype(np.float32),
        "amount_yuan": amount_yuan.values[row_idx, col_idx].astype(np.float32),
        "listed_days": listed_days.values[row_idx, col_idx].astype(np.int32),
        "is_st": is_st.values[row_idx, col_idx].astype(bool),
        "pit_fin_risk": exact_pit_fin_risk.values[row_idx, col_idx].astype(bool),
        "elig_safe": elig_safe.values[row_idx, col_idx].astype(bool),
        "mv_rank_base": mv_rank_base.values[row_idx, col_idx].astype(np.int32),
        "mv_rank_safe": mv_rank_safe.values[row_idx, col_idx].astype(np.int32),
        "in_bot400": in_bot400.values[row_idx, col_idx].astype(bool),
        "in_bot800": in_bot800.values[row_idx, col_idx].astype(bool),
        "in_bot1500": in_bot1500.values[row_idx, col_idx].astype(bool),
        "in_train2000": in_train2000.values[row_idx, col_idx].astype(bool),
        "is_limit_up_t1_open": is_limit_up_t1_open.values[row_idx, col_idx].astype(bool),
        "is_limit_down_t1_open": is_limit_down_t1_open.values[row_idx, col_idx].astype(bool),
        "is_suspended_t1": is_suspended_t1.values[row_idx, col_idx].astype(bool),
    }

    for fn in ALL_FEATURES:
        arr = all_feat_panels[fn].values[row_idx, col_idx].astype(np.float32)
        arr = np.where(np.isfinite(arr), arr, np.nan).astype(np.float32)
        data_cols[fn] = arr

    for tn in TARGET_COLS:
        arr = target_panels[tn].values[row_idx, col_idx].astype(np.float32)
        arr = np.where(np.isfinite(arr), arr, np.nan).astype(np.float32)
        data_cols[tn] = arr

    dataset_df = pd.DataFrame(data_cols)
    expected_cols = META_MASK_COLS + ALL_FEATURES + TARGET_COLS
    assert list(dataset_df.columns) == expected_cols

    # Sanity checks: strictly sorted by [date, code], zero infinities in features/targets
    assert dataset_df["date"].is_monotonic_increasing, "Dataset not sorted by date!"
    for fn in ALL_FEATURES:
        assert not np.isinf(dataset_df[fn].values).any(), f"Infinite value found in feature {fn}"
    for tn in TARGET_COLS:
        assert not np.isinf(dataset_df[tn].values).any(), f"Infinite value found in target {tn}"

    # Coverage statistics by year & feature group
    yrs = pd.DatetimeIndex(dataset_df["date"]).year
    yearly_coverage: dict[str, dict[str, Any]] = {}
    for yr in sorted(yrs.unique().tolist()):
        sub = dataset_df.loc[yrs == yr]
        yr_info: dict[str, Any] = {
            "rows": int(len(sub)),
            "avg_stocks_per_day": round(float(len(sub) / max(sub["date"].nunique(), 1)), 1),
            "in_bot400_avg_per_day": round(float(sub["in_bot400"].sum() / max(sub["date"].nunique(), 1)), 1),
            "in_bot800_avg_per_day": round(float(sub["in_bot800"].sum() / max(sub["date"].nunique(), 1)), 1),
            "in_bot1500_avg_per_day": round(float(sub["in_bot1500"].sum() / max(sub["date"].nunique(), 1)), 1),
        }
        for grp_name, grp_cols in FEATURE_GROUPS.items():
            yr_info[grp_name] = round(float(sub[grp_cols].notna().mean().mean() * 100.0), 2)
        yr_info["targets"] = round(float(sub[TARGET_COLS].notna().mean().mean() * 100.0), 2)
        yearly_coverage[str(int(yr))] = yr_info

    # Optional external EM ground-truth audit (if present locally)
    em_audit = _audit_pit_against_raw_em(notice_df, report_df, listed_days)

    print(f"[7/7] Writing all artifacts atomically to {out_dir} ...")
    out_dir.mkdir(parents=True, exist_ok=True)
    aux_dir = out_dir / "exec_aux_panels"
    aux_dir.mkdir(parents=True, exist_ok=True)

    dataset_path = out_dir / "small_cap_v2_dataset.parquet"
    regime_path = out_dir / "small_cap_v2_regime.parquet"
    meta_path = out_dir / "small_cap_v2_meta.json"

    _atomic_to_parquet(dataset_df, dataset_path, index=False)
    _atomic_to_parquet(regime_df, regime_path, index=True)

    aux_panels: dict[str, pd.DataFrame] = {
        "adj_open": adj_open,
        "limit_up_open": limit_up_open,
        "limit_down_open": limit_down_open,
        "exact_pit_fin_risk": exact_pit_fin_risk,
        "industry_map": industry_map,
    }
    aux_sizes_mb: dict[str, float] = {}
    for name, df in aux_panels.items():
        p = aux_dir / f"{name}.parquet"
        _atomic_to_parquet(df, p, index=True)
        aux_sizes_mb[name] = round(p.stat().st_size / 1e6, 2)

    elapsed = round(time.time() - t0, 1)
    meta: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": elapsed,
        "source_cache_dir": str(cache_dir),
        "dataset_path": str(dataset_path),
        "regime_path": str(regime_path),
        "exec_aux_panels_dir": str(aux_dir),
        "date_range": [str(cal[0].date()), str(cal[-1].date())],
        "n_trading_days": int(len(cal)),
        "n_universe_stocks": int(len(codes)),
        "dataset_shape": [int(dataset_df.shape[0]), int(dataset_df.shape[1])],
        "dataset_size_mb": round(dataset_path.stat().st_size / 1e6, 2),
        "regime_shape": [int(regime_df.shape[0]), int(regime_df.shape[1])],
        "regime_size_mb": round(regime_path.stat().st_size / 1e6, 2),
        "exec_aux_sizes_mb": aux_sizes_mb,
        "max_stocks_per_day_in_train2000": int(in_train2000.sum(axis=1).max()),
        "avg_stocks_per_day_in_train2000": round(float(in_train2000.sum(axis=1).mean()), 1),
        "universe_definition": {
            "base_elig": "tradable & ~is_st & listed_days >= 60",
            "elig_safe": "tradable & ~is_st & listed_days >= 1095 & raw_close >= 2.0 & amt_med20 >= 2e7 & ~exact_pit_fin_risk",
            "in_bot400": "elig_safe & (mv_rank_safe <= 400)",
            "in_bot800": "elig_safe & (mv_rank_safe <= 800)",
            "in_bot1500": "elig_safe & (mv_rank_safe <= 1500)",
            "in_train2000": "base_elig & ((mv_rank_base <= 2000) | in_bot1500)",
        },
        "feature_groups": FEATURE_GROUPS,
        "base42_features": LEGACY_BASE42_FEATURES,
        "schema": {
            "meta_mask_cols": META_MASK_COLS,
            "feature_groups": FEATURE_GROUPS,
            "feature_counts_by_group": {k: len(v) for k, v in FEATURE_GROUPS.items()},
            "feature_cols": ALL_FEATURES,
            "feature_count": len(ALL_FEATURES),
            "legacy_base42_features": LEGACY_BASE42_FEATURES,
            "target_cols": TARGET_COLS,
            "non_feature_cols": META_MASK_COLS + TARGET_COLS,
            "regime_cols": REGIME_COLS,
            "regime_feature_count": len(REGIME_COLS),
            "board_encoding": {"0": "main", "1": "chinext", "2": "star"},
        },
        "industry_id_to_name": {str(k): v for k, v in ind_id_to_name.items()},
        "yearly_coverage_pct": yearly_coverage,
        "causality_and_pit_audit": {
            "pit_gating_rule": "NOTICE_DATE < trade_date (strict right-sided searchsorted on trading calendar)",
            "pit_audit": pit_audit,
            "vwap_audit": vwap_stats,
            "open_limit_rates_pct": {
                "limit_up_open": round(float(limit_up_open.values.mean() * 100.0), 4),
                "limit_down_open": round(float(limit_down_open.values.mean() * 100.0), 4),
            },
            "optional_raw_em_cross_check": em_audit,
        },
    }
    _atomic_write_text(meta_path, json.dumps(meta, indent=2, ensure_ascii=False))

    print("\n" + "=" * 78)
    print(f"SmallCap V2 Dataset Build Complete in {elapsed:.1f}s")
    print(f"  Dataset : {dataset_path} | shape={dataset_df.shape} | size={meta['dataset_size_mb']} MB")
    print(f"  Regime  : {regime_path} | shape={regime_df.shape} | size={meta['regime_size_mb']} MB")
    print(f"  AuxDir  : {aux_dir} | sizes_mb={aux_sizes_mb}")
    print(f"  Meta    : {meta_path}")
    print(f"  Features: {len(ALL_FEATURES)} total -> {meta['schema']['feature_counts_by_group']}")
    print(f"  PIT     : same_day_leaks={pit_audit['same_day_or_future_notice_leaks']} | em_check={em_audit}")
    print("=" * 78)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Build SmallCap V2 strictly causal dataset")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    build_all(cache_dir=args.cache_dir, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
