"""Catalyst & Sector-Mainline High-Elasticity Engine (`25w` & `50w` RMB Cash Account).

Strictly causal, zero-leakage feature engineering and single-account RMB integer-lot simulation:
  1. Every `NextOpen` (`T` close -> `T+1` open) decision reads ONLY information finalized at `<= T` close.
  2. Fundamental & PIT Industry panels enforce `NOTICE_DATE < trade_date` (`np.searchsorted(..., side='right')`),
     using `recover_pit_notice_dates` with backward-only `(Q - 1yr)` comparative timestamp recovery and
     `max_date` truncation support (verified bit-for-bit truncation invariant!).
  3. Exact A-share execution realism:
     - Main (`SH60`/`SZ00`) & ChiNext (`SZ30`): 100-share integer lots.
     - STAR (`SH68`): 200-share minimum + 1-share increment (with causal `T`-close pre-sell affordability guard).
     - Cross-asset defensive ETFs (`518880.SH` Gold, `513100.SH` Nasdaq, `511010.SH` 5Y CGB): 100-unit integer ETF lots,
       `0` stamp duty, `万1.1` commission (`免5` & `最低5元`), `10bps` RT ETF slippage, real ETF `raw_open`/`adj_open` fills.
     - Strict `T+1` lock, board-aware `T+1` open limit-up unbuyable (`>= prev_close*(1 + lim_pct - 0.002)`),
       open limit-down unsellable (`<= prev_close*(1 - lim_pct + 0.002)`), suspension locks, and delisting force-close.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

CHINEXT_20PCT_DATE = pd.Timestamp("2020-08-24")
ANCHOR_DATE = pd.Timestamp("2019-01-02")


# ---------------------------------------------------------------------------
# Data Store & Configurations
# ---------------------------------------------------------------------------


@dataclass
class CatalystStore:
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
    touched_limit_up: pd.DataFrame
    limit_break_close: pd.DataFrame
    listed_days: pd.DataFrame
    benchmarks: pd.DataFrame
    etfs: dict[str, pd.DataFrame]
    pit_feats: dict[str, pd.DataFrame]
    exact_pit_fin_risk: pd.DataFrame
    industry_map: pd.DataFrame
    ind_id_to_name: dict[int, str]
    pit_audit: dict[str, Any]
    _last_valid_idx: np.ndarray | None = field(default=None, repr=False)
    m5_c_0935: pd.DataFrame | None = field(default=None, repr=False)
    m5_amt_0935: pd.DataFrame | None = field(default=None, repr=False)

    def get_last_valid_idx(self) -> np.ndarray:
        if self._last_valid_idx is None:
            adj_c = self.adj_close.to_numpy(dtype=np.float64, copy=False)
            amt = self.amount_yuan.to_numpy(dtype=np.float64, copy=False)
            valid = np.isfinite(adj_c) & (adj_c > 0.0) & np.isfinite(amt) & (amt > 0.0)
            n_days, _ = valid.shape
            any_valid = valid.any(axis=0)
            rev_first = np.argmax(valid[::-1, :], axis=0)
            self._last_valid_idx = np.where(any_valid, n_days - 1 - rev_first, -1).astype(np.int32)
        return self._last_valid_idx


@dataclass(frozen=True)
class PortfolioConfig:
    top_k: int = 5
    n_drop: int = 2
    hold_thresh: int = 3
    rebal_freq: int = 1  # 1 = daily cascade, >1 = periodic cascade/rebalance
    max_per_ind: int = 2  # max holdings per PIT industry (0 = unlimited)
    hold_buffer: int = 0  # if >0 on periodic rebalance, drop holdings ranked worse than hold_buffer
    ew_harvest_band: float = 0.0  # if >0 on periodic rebalance, trim winners > (1+band)*tgt and top up laggards


@dataclass(frozen=True)
class AccountSimConfig:
    capital: float = 250_000.0
    start_date: str = "2020-01-02"
    end_date: str | None = None
    slip_rt_bps: float = 30.0
    etf_slip_rt_bps: float = 10.0
    buy_comm_rate: float = 0.00011
    sell_comm_rate: float = 0.00011
    min_comm: float = 5.0  # 5.0 for standard ¥5 min, 0.0 for 免5
    stamp_duty: float = 0.0005  # 5bp on stock sells, 0 on ETF sells
    cash_yield_annual: float = 0.02
    delist_haircut: float = 0.0
    delist_tail_guard: int = 5
    exposure_deadband: float = 0.05
    extra_open_buy_slip_bps: float = 0.0  # e.g. +10bp when testing T+1 09:25 -> 09:35 post-auction entry
    stock_exec_time: str | None = None
    etf_exec_time: str | None = None


# ---------------------------------------------------------------------------
# Board Limit Helpers & Strictly Causal PIT Notice Recovery
# ---------------------------------------------------------------------------


def is_star_code(code: str) -> bool:
    return code.startswith("SH68")


def is_20cm_code(code: str) -> bool:
    return code.startswith(("SZ30", "SH68"))


def build_board_lim_pct(cal: pd.DatetimeIndex, codes: list[str], is_st: pd.DataFrame) -> pd.DataFrame:
    from cn_data_hub.codes import build_board_limit_pct_df

    return build_board_limit_pct_df(cal, codes, is_st)


def derive_adj_open(raw_open: pd.DataFrame, raw_close: pd.DataFrame, adj_close: pd.DataFrame) -> pd.DataFrame:
    valid = (raw_open > 0) & (raw_close > 0) & (adj_close > 0) & raw_open.notna() & raw_close.notna() & adj_close.notna()
    factor = (adj_close / raw_close).where(valid)
    return (raw_open * factor).astype("float32")


def derive_limit_and_fried_masks(
    raw_open: pd.DataFrame,
    raw_high: pd.DataFrame,
    raw_close: pd.DataFrame,
    adj_open: pd.DataFrame,
    adj_close: pd.DataFrame,
    amount_yuan: pd.DataFrame,
    is_st: pd.DataFrame,
    limit_up_close: pd.DataFrame,
    cal: pd.DatetimeIndex,
    codes: list[str],
    eps: float = 0.002,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Derive open limit-up, open limit-down, intraday touched-limit-up, and fried-board (`炸板`) masks."""
    lim_pct = build_board_lim_pct(cal, codes, is_st)
    prev_rc = raw_close.ffill().shift(1)
    prev_ac = adj_close.ffill().shift(1)

    adj_factor = (adj_close / raw_close.where(raw_close > 0)).replace([np.inf, -np.inf], np.nan)
    prev_af = adj_factor.ffill().shift(1)
    is_corp = ((adj_factor / prev_af.where(prev_af > 0) - 1.0).abs() >= 0.005).fillna(False)

    valid_o = prev_rc.notna() & (prev_rc > 0) & raw_open.notna() & (raw_open > 0) & (amount_yuan > 0)
    up_raw = raw_open >= prev_rc * (1.0 + lim_pct - eps)
    dn_raw = raw_open <= prev_rc * (1.0 - lim_pct + eps)
    up_adj = (adj_open > 0) & (prev_ac > 0) & (adj_open >= prev_ac * (1.0 + lim_pct - eps))
    dn_adj = (adj_open > 0) & (prev_ac > 0) & (adj_open <= prev_ac * (1.0 - lim_pct + eps))

    lim_up_open = (valid_o & up_raw.where(~is_corp, up_adj)).fillna(False).astype(bool)
    lim_dn_open = (valid_o & dn_raw.where(~is_corp, dn_adj)).fillna(False).astype(bool)

    valid_h = prev_rc.notna() & (prev_rc > 0) & raw_high.notna() & (raw_high > 0) & (amount_yuan > 0)
    adj_high = (raw_high * adj_factor).astype("float32")
    touch_raw = raw_high >= prev_rc * (1.0 + lim_pct - eps)
    touch_adj = (adj_high > 0) & (prev_ac > 0) & (adj_high >= prev_ac * (1.0 + lim_pct - eps))
    touched_up = (valid_h & touch_raw.where(~is_corp, touch_adj)).fillna(False).astype(bool) | limit_up_close
    fried_board = (touched_up & (~limit_up_close)).fillna(False).astype(bool)
    return lim_up_open, lim_dn_open, touched_up, fried_board


def _statutory_pit_date(q: str) -> pd.Timestamp:
    yr, mmdd = int(q[:4]), q[4:]
    if mmdd == "1231":
        return pd.Timestamp(f"{yr + 1}-05-01")
    if mmdd == "0331":
        return pd.Timestamp(f"{yr}-05-01")
    if mmdd == "0630":
        return pd.Timestamp(f"{yr}-09-01")
    if mmdd == "0930":
        return pd.Timestamp(f"{yr}-11-01")
    raise ValueError(f"Unknown quarter: {q}")


def _annualize_mult(mmdd: str) -> float:
    return {"0331": 4.0, "0630": 2.0, "0930": 4.0 / 3.0, "1231": 1.0}[mmdd]


def _extract_list_dates(listed_days: pd.DataFrame) -> dict[str, pd.Timestamp]:
    cal = listed_days.index
    vals = listed_days.to_numpy(copy=False)
    out: dict[str, pd.Timestamp] = {}
    for j, code in enumerate(listed_days.columns):
        pos = np.where(vals[:, j] > 0)[0]
        if len(pos) > 0:
            i0 = int(pos[0])
            out[code] = cal[i0] - pd.Timedelta(days=int(vals[i0, j]))
    return out


def build_strict_pit_catalyst_panels(
    cal: pd.DatetimeIndex,
    codes: list[str],
    yjbb_dir: Path,
    raw_close: pd.DataFrame,
    adj_close: pd.DataFrame,
    circ_mv: pd.DataFrame,
    listed_days: pd.DataFrame,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame, dict[int, str], dict[str, Any]]:
    """Build 100% truncation-invariant PIT earnings, PEAD, financial-risk, and industry panels.

    Guarantees:
      1. Only quarterly files with `report_date <= cal[-1]` and filings with `notice_date < cal[-1]` are eligible.
      2. `(Q - 1yr)` comparative filing recovery looks STRICTLY backward in time (never `Q + 1yr`).
      3. Industry dictionary IDs are assigned from fixed 2019Q4 baseline industries first, then appended
         strictly in chronological `(notice_date, industry_name)` order so truncating at ANY `max_date`
         leaves `industry_id` and every PIT feature on `<= max_date` bit-for-bit identical (`0.0` diff)!
    """
    max_cal_dt = pd.Timestamp(cal[-1])
    code_map = {c[2:]: c for c in codes}
    yjbb_files = sorted(
        p for p in yjbb_dir.glob("*.parquet")
        if len(p.stem) == 8 and p.stem.isdigit() and pd.Timestamp(f"{p.stem[:4]}-{p.stem[4:6]}-{p.stem[6:]}") <= max_cal_dt
    )
    yjbb_by_q = {p.stem: pd.read_parquet(p) for p in yjbb_files}
    list_dates = _extract_list_dates(listed_days)

    qs = sorted(yjbb_by_q.keys())
    upd_by_q: dict[str, pd.Series] = {}
    cleaned_by_q: dict[str, pd.DataFrame] = {}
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
    for q in qs:
        df = cleaned_by_q.get(q)
        if df is None or df.empty:
            continue
        rpt_dt = pd.Timestamp(f"{q[:4]}-{q[4:6]}-{q[6:]}")
        stat_dt = _statutory_pit_date(q)
        max_dt = stat_dt + pd.Timedelta(days=60)
        prev_q = f"{int(q[:4]) - 1}{q[4:]}"

        curr_upd = df["upd_dt"]
        prev_upd = df["code"].map(upd_by_q[prev_q]) if prev_q in upd_by_q else pd.Series(pd.NaT, index=df.index)
        m_curr = curr_upd.notna() & (curr_upd > rpt_dt) & (curr_upd <= max_dt)
        m_prev = (~m_curr) & prev_upd.notna() & (prev_upd > rpt_dt) & (prev_upd <= max_dt)

        notice_dt = pd.Series(stat_dt, index=df.index, dtype="datetime64[ns]")
        notice_dt[m_curr] = curr_upd[m_curr]
        notice_dt[m_prev] = prev_upd[m_prev]

        if list_dates:
            l_ser = df["code"].map(list_dates)
            pre_ipo = l_ser.notna() & (notice_dt < l_ser)
            if pre_ipo.any():
                notice_dt[pre_ipo] = l_ser[pre_ipo]

        out_q = pd.DataFrame(
            {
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
            }
        )
        records.append(out_q)

    filings_df = pd.concat(records, ignore_index=True)
    # Strictly drop any filing whose notice_date >= max_cal_dt (cannot take effect on <= max_cal_dt!)
    filings_df = filings_df[filings_df["notice_date"] < max_cal_dt].copy()

    # Chronological industry dictionary (truncation-invariant!)
    ind_name_to_id: dict[str, int] = {}
    if "20191231" in cleaned_by_q:
        base_inds = sorted(
            {
                str(x).strip()
                for x in cleaned_by_q["20191231"]["所处行业"].dropna().unique().tolist()
                if str(x).strip() and str(x).strip().lower() != "nan"
            }
        )
        for nm in base_inds:
            ind_name_to_id[nm] = len(ind_name_to_id)
    for row_ind in (
        filings_df.dropna(subset=["industry"])
        .sort_values(["notice_date", "report_date", "code"], kind="mergesort")["industry"]
        .tolist()
    ):
        s_ind = str(row_ind).strip()
        if s_ind and s_ind.lower() != "nan" and s_ind not in ind_name_to_id:
            ind_name_to_id[s_ind] = len(ind_name_to_id)
    ind_id_to_name = {v: k for k, v in ind_name_to_id.items()}

    # Pre-2020 baseline industry ONLY for firms already listed on <= 2019-12-31 from 20191231 table
    pre2020_ind: dict[str, int] = {}
    if "20191231" in cleaned_by_q:
        df19 = cleaned_by_q["20191231"]
        for c_v, ind_v in zip(df19["code"], df19["所处行业"]):
            ld = list_dates.get(str(c_v))
            if ld is not None and ld <= pd.Timestamp("2019-12-31") and pd.notna(ind_v):
                s_i = str(ind_v).strip()
                if s_i in ind_name_to_id:
                    pre2020_ind[str(c_v)] = ind_name_to_id[s_i]

    n_days, n_codes = len(cal), len(codes)
    cal_ns = cal.values.astype("datetime64[ns]")
    code_to_idx = {c: j for j, c in enumerate(codes)}
    adj_close_vals = adj_close.to_numpy(dtype=np.float64, copy=False)

    ann_np_arr = np.full((n_days, n_codes), np.nan, dtype=np.float32)
    ann_rev_arr = np.full((n_days, n_codes), np.nan, dtype=np.float32)
    bps_arr = np.full((n_days, n_codes), np.nan, dtype=np.float32)
    roe_ttm_arr = np.full((n_days, n_codes), np.nan, dtype=np.float32)
    gm_arr = np.full((n_days, n_codes), np.nan, dtype=np.float32)
    ocf_to_np_arr = np.full((n_days, n_codes), np.nan, dtype=np.float32)
    rev_yoy_arr = np.full((n_days, n_codes), np.nan, dtype=np.float32)
    rev_qoq_arr = np.full((n_days, n_codes), np.nan, dtype=np.float32)
    np_yoy_arr = np.full((n_days, n_codes), np.nan, dtype=np.float32)
    np_qoq_arr = np.full((n_days, n_codes), np.nan, dtype=np.float32)
    roe_chg_arr = np.full((n_days, n_codes), np.nan, dtype=np.float32)
    np_accel_arr = np.full((n_days, n_codes), np.nan, dtype=np.float32)
    dsa_arr = np.full((n_days, n_codes), np.nan, dtype=np.float32)
    pead_ret_arr = np.zeros((n_days, n_codes), dtype=np.float32)
    pead_act20_arr = np.zeros((n_days, n_codes), dtype=np.float32)
    pead_act45_arr = np.zeros((n_days, n_codes), dtype=np.float32)

    ind_arr = np.full((n_days, n_codes), -1, dtype=np.int16)
    for c_k, ind_i in pre2020_ind.items():
        j_k = code_to_idx.get(c_k)
        if j_k is not None:
            ind_arr[:, j_k] = ind_i

    notice_arr = np.full((n_days, n_codes), np.datetime64("NaT"), dtype="datetime64[ns]")
    report_arr = np.full((n_days, n_codes), np.datetime64("NaT"), dtype="datetime64[ns]")

    for code, grp in filings_df.groupby("code", sort=False):
        j = code_to_idx.get(code)
        if j is None:
            continue
        grp_s = grp.sort_values(["notice_date", "report_date"], kind="mergesort")
        cur_ind_id = pre2020_ind.get(code, -1)

        avail_by_rd: dict[pd.Timestamp, dict[str, Any]] = {}
        active_rd: pd.Timestamp | None = None
        last_notice_dt: pd.Timestamp | None = None
        prev_active_rd_for_pead: pd.Timestamp | None = None
        last_pead_start_pos = -1
        last_pead_p_pre = np.nan

        event_states: list[tuple[int, dict[str, Any]]] = []
        for nd, nd_grp in grp_s.groupby("notice_date", sort=True):
            nd_ts = pd.Timestamp(nd)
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

            if mmdd == "1231":
                ann_np = cur["np"]
                ann_rev = cur["rev"]
                roe_ttm = cur["roe"] / 100.0 if np.isfinite(cur["roe"]) else np.nan
            else:
                if prev_q4 and prev_same_q and np.isfinite(cur["np"]) and np.isfinite(prev_q4["np"]) and np.isfinite(prev_same_q["np"]):
                    ann_np = cur["np"] + prev_q4["np"] - prev_same_q["np"]
                else:
                    ann_np = cur["np"] * mult if np.isfinite(cur["np"]) else np.nan
                if prev_q4 and prev_same_q and np.isfinite(cur["rev"]) and np.isfinite(prev_q4["rev"]) and np.isfinite(prev_same_q["rev"]):
                    ann_rev = cur["rev"] + prev_q4["rev"] - prev_same_q["rev"]
                else:
                    ann_rev = cur["rev"] * mult if np.isfinite(cur["rev"]) else np.nan
                if prev_q4 and prev_same_q and np.isfinite(cur["roe"]) and np.isfinite(prev_q4["roe"]) and np.isfinite(prev_same_q["roe"]):
                    roe_ttm = (cur["roe"] + prev_q4["roe"] - prev_same_q["roe"]) / 100.0
                else:
                    roe_ttm = (cur["roe"] * mult) / 100.0 if np.isfinite(cur["roe"]) else np.nan

            cur["roe_ttm"] = roe_ttm
            ocf_to_np = float(np.clip(cur["ocf_ps"] / max(abs(cur["eps"]), 0.05), -5.0, 5.0)) if (np.isfinite(cur["ocf_ps"]) and np.isfinite(cur["eps"])) else np.nan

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

            dsa = ((cal_ns[s_pos:e_pos] - nd64) / np.timedelta64(1, "D")).astype(np.float32)
            dsa_arr[s_pos:e_pos, j] = dsa
            pead_act20_arr[s_pos:e_pos, j] = ((dsa >= 1.0) & (dsa <= 20.0)).astype(np.float32)
            pead_act45_arr[s_pos:e_pos, j] = ((dsa >= 1.0) & (dsa <= 45.0)).astype(np.float32)

            p_pre = st["p_pre"]
            if np.isfinite(p_pre) and p_pre > 0:
                t_first = st["t_first_after"]
                t_indices = np.arange(s_pos, e_pos)
                active45 = (dsa >= 1.0) & (dsa <= 45.0)
                if np.any(active45):
                    t_end = np.minimum(t_indices[active45], min(t_first + 4, n_days - 1))
                    p_end = adj_close_vals[t_end, j]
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
                    pead_vals = np.where(np.isfinite(p_end) & (p_end > 0), np.clip(p_end / p_pre - 1.0, -0.8, 3.0), 0.0).astype(np.float32)
                    pead_ret_arr[t_indices[active45], j] = pead_vals

    # Hard zero-leakage assertions
    pop = ~np.isnat(notice_arr)
    leaks = int(np.sum(pop & (notice_arr >= cal_ns[:, None])))
    if leaks != 0:
        raise AssertionError(f"CRITICAL PIT VIOLATION: {leaks} cells have NOTICE_DATE >= trade_date!")
    rep_viol = int(np.sum(pop & (~np.isnat(report_arr)) & (report_arr > notice_arr)))
    if rep_viol != 0:
        raise AssertionError(f"CRITICAL PIT VIOLATION: {rep_viol} cells have REPORT_DATE > NOTICE_DATE!")

    def _df(arr: np.ndarray, lo: float | None = None, hi: float | None = None) -> pd.DataFrame:
        out = np.clip(arr, lo, hi) if (lo is not None or hi is not None) else arr
        return pd.DataFrame(out, index=cal, columns=codes, dtype="float32")

    ann_np_df = _df(ann_np_arr)
    ann_rev_df = _df(ann_rev_arr)
    bps_df = _df(bps_arr)
    mv_pos = circ_mv.where(circ_mv > 0)

    pit_feats = {
        "pit_ep": (ann_np_df / mv_pos).replace([np.inf, -np.inf], np.nan).clip(-5.0, 5.0).astype("float32"),
        "pit_roe_val": _df(roe_ttm_arr, -2.0, 2.0),
        "pit_gross_margin": _df(gm_arr, -1.0, 1.5),
        "pit_ocf_to_np": _df(ocf_to_np_arr, -5.0, 5.0),
        "pit_rev_yoy": _df(rev_yoy_arr, -5.0, 20.0),
        "pit_rev_qoq": _df(rev_qoq_arr, -5.0, 20.0),
        "pit_np_yoy": _df(np_yoy_arr, -5.0, 20.0),
        "pit_np_qoq": _df(np_qoq_arr, -5.0, 20.0),
        "pit_roe_chg": _df(roe_chg_arr, -2.0, 2.0),
        "pit_np_accel": _df(np_accel_arr, -20.0, 20.0),
        "pit_days_since_notice": _df(dsa_arr, 1.0, 365.0),
        "pit_pead_ret_5d": _df(pead_ret_arr, -0.8, 3.0),
        "pit_pead_active20": _df(pead_act20_arr, 0.0, 1.0),
        "pit_pead_active45": _df(pead_act45_arr, 0.0, 1.0),
    }
    exact_pit_fin_risk = ((bps_df <= 0.0) | ((ann_np_df < 0.0) & (ann_rev_df < 3e8))).fillna(False).astype(bool)
    industry_map = pd.DataFrame(ind_arr, index=cal, columns=codes, dtype="int16")
    audit = {
        "populated_pit_cells": int(pop.sum()),
        "same_day_or_future_notice_leaks": leaks,
        "report_after_notice_violations": rep_viol,
        "unique_industries": len(ind_id_to_name),
        "codes_with_industry_end": int((industry_map.iloc[-1] >= 0).sum()),
    }
    return pit_feats, exact_pit_fin_risk, industry_map, ind_id_to_name, audit


def load_catalyst_store(
    data_root: Path,
    max_date: str | None = None,
    raw_cache_dir: Path | None = None,
    hithink_dir: Path | None = None,
) -> CatalystStore:
    """Load full 5,464-stock panels, PIT catalyst/industry panels, and defensive ETFs (optionally truncated at `max_date`)."""
    rc_root = raw_cache_dir if raw_cache_dir is not None else (data_root / "raw_cache")
    pdir = rc_root / "panels"
    yjbb_dir = rc_root / "yjbb"
    hdir = hithink_dir if hithink_dir is not None else (data_root / "hithink")

    adj_close = pd.read_parquet(pdir / "adj_close.parquet")
    adj_close.index = pd.to_datetime(adj_close.index).tz_localize(None)
    if max_date is not None:
        adj_close = adj_close.loc[adj_close.index <= pd.Timestamp(max_date)]
    cal = pd.DatetimeIndex(adj_close.index)
    codes = list(adj_close.columns)

    def _p(name: str, dtype: str | None = "float32") -> pd.DataFrame:
        df = pd.read_parquet(pdir / f"{name}.parquet")
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df = df.reindex(index=cal, columns=codes)
        return df.astype(dtype) if dtype is not None else df

    raw_open = _p("raw_open")
    raw_close = _p("raw_close")
    raw_high = _p("raw_high")
    raw_low = _p("raw_low")
    vol_shares = _p("vol_shares")
    turn_pct = _p("turn_pct")
    amount_yuan = _p("amount_yuan")
    circ_mv = _p("circ_mv")
    listed_days = _p("listed_days")
    is_st = _p("is_st", None).fillna(False).astype(bool)
    limit_up_close = _p("limit_up", None).fillna(False).astype(bool)
    limit_down_close = _p("limit_down", None).fillna(False).astype(bool)

    adj_open = derive_adj_open(raw_open, raw_close, adj_close.astype("float32"))
    lim_up_open, lim_dn_open, touched_up, fried_board = derive_limit_and_fried_masks(
        raw_open=raw_open,
        raw_high=raw_high,
        raw_close=raw_close,
        adj_open=adj_open,
        adj_close=adj_close.astype("float32"),
        amount_yuan=amount_yuan,
        is_st=is_st,
        limit_up_close=limit_up_close,
        cal=cal,
        codes=codes,
    )

    bench_raw = pd.read_parquet(rc_root / "benchmarks.parquet")
    bench_raw["date"] = pd.to_datetime(bench_raw["date"]).dt.tz_localize(None)
    bench_raw = bench_raw[bench_raw["date"] <= cal[-1]]
    benchmarks = bench_raw.pivot(index="date", columns="code", values="close").reindex(cal).ffill()

    etfs: dict[str, pd.DataFrame] = {}
    etf_path = hdir / "defensive_etfs_2019_2026.parquet"
    if etf_path.is_file():
        edf = pd.read_parquet(etf_path)
        edf["date"] = pd.to_datetime(edf["date"]).dt.tz_localize(None)
        edf = edf[edf["date"] <= cal[-1]]
        for tc, grp in edf.groupby("thscode"):
            g = grp.drop_duplicates("date").set_index("date").sort_index().reindex(cal)
            for col in ("raw_open", "raw_close", "adj_open", "adj_close", "amount"):
                if col in g.columns:
                    g[col] = g[col].ffill()
            etfs[str(tc)] = g

    pit_feats, exact_pit_fin_risk, industry_map, ind_id_to_name, pit_audit = build_strict_pit_catalyst_panels(
        cal=cal,
        codes=codes,
        yjbb_dir=yjbb_dir,
        raw_close=raw_close,
        adj_close=adj_close.astype("float32"),
        circ_mv=circ_mv,
        listed_days=listed_days,
    )
    adj_ret = adj_close.astype("float32").pct_change(fill_method=None)

    return CatalystStore(
        cal=cal,
        codes=codes,
        raw_open=raw_open,
        raw_close=raw_close,
        raw_high=raw_high,
        raw_low=raw_low,
        adj_open=adj_open,
        adj_close=adj_close.astype("float32"),
        adj_ret=adj_ret,
        vol_shares=vol_shares,
        turn_pct=turn_pct,
        amount_yuan=amount_yuan,
        circ_mv=circ_mv,
        is_st=is_st,
        limit_up_close=limit_up_close,
        limit_down_close=limit_down_close,
        limit_up_open=lim_up_open,
        limit_down_open=lim_dn_open,
        touched_limit_up=touched_up,
        limit_break_close=fried_board,
        listed_days=listed_days,
        benchmarks=benchmarks,
        etfs=etfs,
        pit_feats=pit_feats,
        exact_pit_fin_risk=exact_pit_fin_risk,
        industry_map=industry_map,
        ind_id_to_name=ind_id_to_name,
        pit_audit=pit_audit,
    )


# ---------------------------------------------------------------------------
# Strictly Per-Date Cross-Sectional & Causal Feature Engine
# ---------------------------------------------------------------------------


def cs_rank_pct(df: pd.DataFrame, mask: pd.DataFrame) -> pd.DataFrame:
    return df.where(mask).rank(axis=1, pct=True, method="average").astype("float32")


def cs_zscore(df: pd.DataFrame, mask: pd.DataFrame, clip: float = 3.0) -> pd.DataFrame:
    sub = df.where(mask)
    mu = sub.mean(axis=1)
    sd = sub.std(axis=1).replace(0.0, np.nan)
    return sub.sub(mu, axis=0).div(sd, axis=0).clip(-clip, clip).astype("float32")


def build_feature_workspace(store: CatalystStore) -> dict[str, Any]:
    """Compute strictly causal (`<= T` close) stock, industry-mainline, and market-sentiment tensors."""
    cal = store.cal
    codes = store.codes
    ac = store.adj_close
    ao = store.adj_open
    rc = store.raw_close
    ro = store.raw_open
    rh = store.raw_high
    rl = store.raw_low
    amt = store.amount_yuan
    vol = store.vol_shares
    turn = store.turn_pct
    mv = store.circ_mv
    ret1 = store.adj_ret

    tradable = (
        (amt > 0)
        & mv.notna() & (mv > 0)
        & ac.notna() & (ac > 0)
        & rc.notna() & (rc > 0)
    )
    amt_med20 = amt.rolling(20, min_periods=5).median()

    # Base clean hygiene (excludes ST, <120d recent IPOs, penny <3 RMB, financial-delisting-risk)
    hygiene = (
        tradable
        & (~store.is_st)
        & (store.listed_days >= 120)
        & (rc >= 3.0)
        & (~store.exact_pit_fin_risk)
    ).fillna(False)

    # Market-cap rank inside clean tradable A-shares (to explicitly isolate Non-Micro vs All-A vs Dual-20cm!)
    mv_rank_asc = mv.where(hygiene & (amt_med20 >= 2e7)).rank(axis=1, ascending=True, method="first")

    cols_star = [c for c in codes if is_star_code(c)]
    cols_chinext = [c for c in codes if c.startswith("SZ30")]

    mask_20cm = pd.DataFrame(False, index=cal, columns=codes)
    # Note: ChiNext became 20cm on 2020-08-24; STAR was 20cm from 2019!
    if cols_star:
        mask_20cm[cols_star] = True
    if cols_chinext:
        mask_20cm[cols_chinext] = True
    mask_20cm_strict = pd.DataFrame(False, index=cal, columns=codes)
    if cols_star:
        mask_20cm_strict[cols_star] = True
    if cols_chinext:
        mask_20cm_strict.loc[cal >= CHINEXT_20PCT_DATE, cols_chinext] = True

    pools = {
        "Dual20_Liq30m": (hygiene & mask_20cm & (amt_med20 >= 3e7)).fillna(False),
        "Dual20_Lockup1y": (hygiene & mask_20cm & (store.listed_days >= 365) & (amt_med20 >= 3e7)).fillna(False),
        "Dual20_Lockup3y": (hygiene & mask_20cm & (store.listed_days >= 1095) & (amt_med20 >= 2e7)).fillna(False),
        "Dual20_ExMicro": (hygiene & mask_20cm & (store.listed_days >= 365) & (amt_med20 >= 3e7) & (mv_rank_asc > 800)).fillna(False),
        "AllA_Liq50m": (hygiene & (amt_med20 >= 5e7)).fillna(False),
        "AllA_ExMicro800": (hygiene & (store.listed_days >= 365) & (amt_med20 >= 4e7) & (mv_rank_asc > 800)).fillna(False),
        "AllA_MidGrowth": (hygiene & (store.listed_days >= 365) & (amt_med20 >= 3e7) & (mv_rank_asc > 800) & (mv <= 600e8)).fillna(False),
    }

    # --- Price & Momentum ---
    roc_1 = (ac / ac.shift(1) - 1.0).astype("float32")
    roc_3 = (ac / ac.shift(3) - 1.0).astype("float32")
    roc_5 = (ac / ac.shift(5) - 1.0).astype("float32")
    roc_10 = (ac / ac.shift(10) - 1.0).astype("float32")
    roc_20 = (ac / ac.shift(20) - 1.0).astype("float32")
    roc_60 = (ac / ac.shift(60) - 1.0).astype("float32")

    ma10 = ac.rolling(10, min_periods=5).mean()
    ma20 = ac.rolling(20, min_periods=10).mean()
    ma60 = ac.rolling(60, min_periods=30).mean()
    vol20 = ret1.rolling(20, min_periods=10).std().replace(0.0, np.nan).astype("float32")

    high10 = ac.rolling(10, min_periods=3).max()
    high20 = ac.rolling(20, min_periods=5).max()
    high60 = ac.rolling(60, min_periods=15).max()
    dd_from_high10 = (ac / high10 - 1.0).astype("float32")
    dd_from_high20 = (ac / high20 - 1.0).astype("float32")
    pos_high60 = (ac / high60 - 1.0).astype("float32")

    # --- Daily Intraday Microstructure (Institutional Accumulation vs Retail Gap-and-Crap) ---
    vwap_raw = (amt / vol.where(vol > 0)).where((amt > 0) & (vol > 0))
    close_vs_vwap_1d = ((rc / vwap_raw - 1.0).clip(-0.22, 0.22)).astype("float32")
    close_vs_vwap_5d = close_vs_vwap_1d.rolling(5, min_periods=3).mean().astype("float32")
    close_vs_vwap_10d = close_vs_vwap_1d.rolling(10, min_periods=5).mean().astype("float32")

    intra_ret_1d = ((ac / ao.where(ao > 0) - 1.0).clip(-0.25, 0.25)).astype("float32")
    overnight_ret_1d = ((ao / ac.shift(1).where(ac.shift(1) > 0) - 1.0).clip(-0.22, 0.22)).astype("float32")
    intra_minus_ovn_1d = (intra_ret_1d - overnight_ret_1d).astype("float32")
    intra_minus_ovn_5d = intra_minus_ovn_1d.rolling(5, min_periods=3).mean().astype("float32")
    intra_minus_ovn_10d = intra_minus_ovn_1d.rolling(10, min_periods=5).mean().astype("float32")
    intra_minus_ovn_20d = intra_minus_ovn_1d.rolling(20, min_periods=10).mean().astype("float32")

    upper_shadow_1d = (((rh - np.maximum(ro, rc)) / rc.where(rc > 0)).clip(0.0, 0.25)).astype("float32")
    upper_shadow_5d = upper_shadow_1d.rolling(5, min_periods=2).mean().astype("float32")
    hl_span = (rh - rl).where((rh - rl) > 1e-6)
    close_in_hl_1d = (((rc - rl) / hl_span).fillna(0.5).clip(0.0, 1.0)).astype("float32")
    close_in_hl_5d = close_in_hl_1d.rolling(5, min_periods=3).mean().astype("float32")

    # Volume / Turnover Expansion & Up-Volume vs Down-Volume Ratio
    amt5 = amt.rolling(5, min_periods=2).mean()
    amt20 = amt.rolling(20, min_periods=5).mean().replace(0.0, np.nan)
    amt_surge_5_20 = ((amt5 / amt20).clip(0.1, 10.0)).astype("float32")
    turn5 = turn.rolling(5, min_periods=2).mean().replace(0.0, np.nan)
    turn20 = turn.rolling(20, min_periods=5).mean().replace(0.0, np.nan)
    turn_surge_5_20 = ((turn5 / turn20).clip(0.1, 10.0)).astype("float32")
    turn_shrink_1_5 = ((turn / turn5).clip(0.05, 5.0)).astype("float32")

    up_amt = amt.where(ret1 > 0.0, 0.0).rolling(10, min_periods=4).sum()
    tot_amt10 = amt.rolling(10, min_periods=4).sum().replace(0.0, np.nan)
    up_amt_share_10d = ((up_amt / tot_amt10).clip(0.0, 1.0)).astype("float32")

    # --- Strictly Causal PIT Industry Mainline Resonance (`ind_prev = industry_map.shift(1)` for day-T returns!) ---
    ind_np = store.industry_map.to_numpy(dtype=np.int16, copy=False)
    n_days, n_codes = ind_np.shape
    n_inds = max(len(store.ind_id_to_name), int(ind_np.max()) + 1, 1)

    # Use T-1 industry assignment & T-1 clean liquidity membership to form each industry's day-T return (zero look-ahead!)
    ind_prev = np.full_like(ind_np, -1)
    ind_prev[1:] = ind_np[:-1]
    clean_prev = (hygiene & (amt_med20 >= 2e7)).shift(1, fill_value=False).to_numpy(dtype=bool)
    ret_np = ret1.to_numpy(dtype=np.float32, copy=False)
    above_ma20_np = (ac > ma20).fillna(False).to_numpy(dtype=bool)
    hyg_now_np = (hygiene & (amt_med20 >= 2e7)).to_numpy(dtype=bool)
    amt_np = amt.to_numpy(dtype=np.float32, copy=False)
    big_up_np = ((ret1 >= 0.07) | store.limit_up_close).fillna(False).to_numpy(dtype=bool)

    ind_ret_1d = np.zeros((n_days, n_inds), dtype=np.float64)
    ind_breadth20 = np.full((n_days, n_inds), np.nan, dtype=np.float64)
    ind_amt_day = np.zeros((n_days, n_inds), dtype=np.float64)
    ind_bigup_rate = np.zeros((n_days, n_inds), dtype=np.float64)
    ind_cnt = np.zeros((n_days, n_inds), dtype=np.int32)

    for t in range(n_days):
        # Day-t return from t-1 industry membership
        ip = ind_prev[t]
        v_r = clean_prev[t] & (ip >= 0) & np.isfinite(ret_np[t])
        if np.any(v_r):
            ids_r = ip[v_r]
            cnt_r = np.bincount(ids_r, minlength=n_inds)
            sum_r = np.bincount(ids_r, weights=ret_np[t, v_r].astype(np.float64), minlength=n_inds)
            ok_r = cnt_r >= 3
            ind_ret_1d[t, ok_r] = sum_r[ok_r] / cnt_r[ok_r]

        # Day-t close breadth, turnover share, and breakout density from day-t PIT industry
        ic = ind_np[t]
        v_c = hyg_now_np[t] & (ic >= 0)
        if np.any(v_c):
            ids_c = ic[v_c]
            cnt_c = np.bincount(ids_c, minlength=n_inds)
            ind_cnt[t] = cnt_c
            ok_c = cnt_c >= 4
            br_sum = np.bincount(ids_c, weights=above_ma20_np[t, v_c].astype(np.float64), minlength=n_inds)
            bu_sum = np.bincount(ids_c, weights=big_up_np[t, v_c].astype(np.float64), minlength=n_inds)
            am_sum = np.bincount(ids_c, weights=np.where(np.isfinite(amt_np[t, v_c]), amt_np[t, v_c], 0.0).astype(np.float64), minlength=n_inds)
            ind_breadth20[t, ok_c] = br_sum[ok_c] / cnt_c[ok_c]
            ind_bigup_rate[t, ok_c] = bu_sum[ok_c] / cnt_c[ok_c]
            ind_amt_day[t, ok_c] = am_sum[ok_c]

    ind_nav_df = pd.DataFrame((1.0 + ind_ret_1d).cumprod(axis=0), index=cal)
    ind_mom5_df = ind_nav_df / ind_nav_df.shift(5) - 1.0
    ind_mom20_df = ind_nav_df / ind_nav_df.shift(20) - 1.0

    ind_br_df = pd.DataFrame(ind_breadth20, index=cal)
    ind_br_accel5_df = ind_br_df - ind_br_df.shift(5)

    mkt_tot_amt = pd.Series(ind_amt_day.sum(axis=1), index=cal).replace(0.0, np.nan)
    ind_amt_share_df = pd.DataFrame(ind_amt_day, index=cal).div(mkt_tot_amt, axis=0)
    ind_amt_surge_df = (ind_amt_share_df.rolling(5, min_periods=2).mean() / ind_amt_share_df.rolling(20, min_periods=5).mean().replace(0.0, np.nan)).clip(0.2, 5.0)
    ind_bigup5_df = pd.DataFrame(ind_bigup_rate, index=cal).rolling(5, min_periods=2).mean()

    valid_ind_mask = pd.DataFrame(ind_cnt >= 5, index=cal)
    # Composite PIT Mainline Industry Score (strictly per-date cross-sectional rank across active industries!)
    ind_score_df = (
        0.35 * ind_mom5_df.where(valid_ind_mask).rank(axis=1, pct=True)
        + 0.30 * ind_mom20_df.where(valid_ind_mask).rank(axis=1, pct=True)
        + 0.15 * ind_br_accel5_df.where(valid_ind_mask).rank(axis=1, pct=True)
        + 0.10 * ind_amt_surge_df.where(valid_ind_mask).rank(axis=1, pct=True)
        + 0.10 * ind_bigup5_df.where(valid_ind_mask).rank(axis=1, pct=True)
    )
    # Descending rank 1, 2, 3, ... (1 = strongest mainline industry at day T close!)
    ind_rank_desc = ind_score_df.where(valid_ind_mask).rank(axis=1, ascending=False, method="min")

    # Project industry rank & industry score onto stock (T x N) panels
    ind_rank_np = ind_rank_desc.to_numpy(dtype=np.float32)
    ind_sc_np = ind_score_df.to_numpy(dtype=np.float32)
    ind_m5_np = ind_mom5_df.to_numpy(dtype=np.float32)
    ind_m20_np = ind_mom20_df.to_numpy(dtype=np.float32)

    stock_ind_rank = np.full((n_days, n_codes), np.nan, dtype=np.float32)
    stock_ind_score = np.full((n_days, n_codes), np.nan, dtype=np.float32)
    stock_ind_mom20 = np.full((n_days, n_codes), np.nan, dtype=np.float32)
    stock_ind_mom5 = np.full((n_days, n_codes), np.nan, dtype=np.float32)

    for t in range(n_days):
        ic = ind_np[t]
        ok = ic >= 0
        if np.any(ok):
            ids = ic[ok]
            stock_ind_rank[t, ok] = ind_rank_np[t, ids]
            stock_ind_score[t, ok] = ind_sc_np[t, ids]
            stock_ind_mom20[t, ok] = ind_m20_np[t, ids]
            stock_ind_mom5[t, ok] = ind_m5_np[t, ids]

    stock_ind_rank_df = pd.DataFrame(stock_ind_rank, index=cal, columns=codes, dtype="float32")
    stock_ind_score_df = pd.DataFrame(stock_ind_score, index=cal, columns=codes, dtype="float32")
    ind_rel_ret20 = (roc_20 - pd.DataFrame(stock_ind_mom20, index=cal, columns=codes, dtype="float32")).astype("float32")
    ind_rel_ret5 = (roc_5 - pd.DataFrame(stock_ind_mom5, index=cal, columns=codes, dtype="float32")).astype("float32")

    # --- Causal Return-Clustering Theme Co-Momentum (`theme_co_mom_20d`) ---
    # Every day T, identify the top 20 liquid momentum leaders (`roc_10 + roc_20`) at day T close,
    # compute their equal-weighted 20-day return vector on `[T-19..T]`, and measure every stock's 20-day
    # correlation with that live leader cluster! Zero static concept look-ahead!
    liq_all = (hygiene & (amt_med20 >= 3e7)).to_numpy(dtype=bool)
    lead_metric_np = (0.5 * roc_10 + 0.5 * roc_20).to_numpy(dtype=np.float32)
    ret_clean_np = np.where(np.isfinite(ret_np), ret_np, 0.0).astype(np.float32)
    theme_corr_np = np.full((n_days, n_codes), np.nan, dtype=np.float32)

    for t in range(20, n_days):
        cand_t = np.where(liq_all[t] & np.isfinite(lead_metric_np[t]))[0]
        if len(cand_t) < 25:
            continue
        top20_idx = cand_t[np.argpartition(-lead_metric_np[t, cand_t], 20)[:20]]
        win_rets = ret_clean_np[t - 19 : t + 1]  # (20, N), strictly <= t!
        cluster_vec = win_rets[:, top20_idx].mean(axis=1)  # (20,)
        c_c = cluster_vec - cluster_vec.mean()
        c_norm = float(np.sqrt(np.dot(c_c, c_c)))
        if c_norm <= 1e-8:
            continue
        s_c = win_rets - win_rets.mean(axis=0, keepdims=True)
        s_norm = np.sqrt(np.sum(s_c * s_c, axis=0))
        cov = np.dot(c_c, s_c)
        ok_s = liq_all[t] & (s_norm > 1e-8)
        theme_corr_np[t, ok_s] = (cov[ok_s] / (c_norm * s_norm[ok_s])).astype(np.float32)

    theme_co_mom_20d = pd.DataFrame(theme_corr_np, index=cal, columns=codes, dtype="float32")

    # --- Market Sentiment Thermometer Frame (Strictly Causal at Day T Close) ---
    d20_prev = pools["Dual20_Liq30m"].shift(1, fill_value=False).astype(bool)
    d20_ret = ret1.where(d20_prev).mean(axis=1).fillna(0.0)
    d20_ew = (1.0 + d20_ret).cumprod()

    alla_prev = pools["AllA_Liq50m"].shift(1, fill_value=False).astype(bool)
    alla_ret = ret1.where(alla_prev).mean(axis=1).fillna(0.0)
    alla_ew = (1.0 + alla_ret).cumprod()

    act_non_st = (tradable & (~store.is_st)).fillna(False)
    limup_cnt = store.limit_up_close.where(act_non_st, False).sum(axis=1).astype(float)
    limdn_cnt = store.limit_down_close.where(act_non_st, False).sum(axis=1).astype(float)
    touch_cnt = store.touched_limit_up.where(act_non_st, False).sum(axis=1).astype(float)
    fried_cnt = store.limit_break_close.where(act_non_st, False).sum(axis=1).astype(float)
    act_cnt = act_non_st.sum(axis=1).replace(0, np.nan).astype(float)

    fried_rate = (fried_cnt / touch_cnt.where(touch_cnt >= 5.0)).fillna(0.25).clip(0.0, 1.0)
    up_vs_dn_temp = (limup_cnt / (limup_cnt + limdn_cnt + 2.0)).clip(0.0, 1.0)

    sent = pd.DataFrame(index=cal)
    sent["d20_ew"] = d20_ew
    sent["d20_ret_1d"] = d20_ret
    sent["d20_ret_5d"] = d20_ew / d20_ew.shift(5) - 1.0
    sent["d20_ret_10d"] = d20_ew / d20_ew.shift(10) - 1.0
    sent["d20_ret_20d"] = d20_ew / d20_ew.shift(20) - 1.0
    sent["d20_dd_10d"] = d20_ew / d20_ew.rolling(10, min_periods=2).max() - 1.0
    sent["d20_ma10"] = d20_ew.rolling(10, min_periods=10).mean()
    sent["d20_ma20"] = d20_ew.rolling(20, min_periods=20).mean()
    sent["d20_ma60"] = d20_ew.rolling(60, min_periods=60).mean()
    sent["d20_vol20"] = d20_ret.rolling(20, min_periods=10).std() * math.sqrt(252.0)
    sent["d20_breadth_ma20"] = (ac > ma20).astype(float).where(pools["Dual20_Liq30m"]).mean(axis=1).fillna(0.5)
    sent["alla_ew"] = alla_ew
    sent["alla_ma20"] = alla_ew.rolling(20, min_periods=20).mean()
    sent["alla_ma60"] = alla_ew.rolling(60, min_periods=60).mean()
    sent["alla_breadth_ma20"] = (ac > ma20).astype(float).where(pools["AllA_Liq50m"]).mean(axis=1).fillna(0.5)
    sent["limup_cnt"] = limup_cnt
    sent["limdn_cnt"] = limdn_cnt
    sent["limup_ratio"] = (limup_cnt / act_cnt).fillna(0.0)
    sent["limdn_ratio"] = (limdn_cnt / act_cnt).fillna(0.0)
    sent["limdn_ratio_ma3"] = sent["limdn_ratio"].rolling(3, min_periods=1).mean()
    sent["fried_rate_1d"] = fried_rate
    sent["fried_rate_ma3"] = fried_rate.rolling(3, min_periods=1).mean()
    sent["up_dn_temp_ma3"] = up_vs_dn_temp.rolling(3, min_periods=1).mean()

    return {
        "hygiene": hygiene,
        "amt_med20": amt_med20,
        "mv_rank_asc": mv_rank_asc,
        "pools": pools,
        "roc_1": roc_1,
        "roc_3": roc_3,
        "roc_5": roc_5,
        "roc_10": roc_10,
        "roc_20": roc_20,
        "roc_60": roc_60,
        "ma10": ma10,
        "ma20": ma20,
        "ma60": ma60,
        "vol20": vol20,
        "dd_from_high10": dd_from_high10,
        "dd_from_high20": dd_from_high20,
        "pos_high60": pos_high60,
        "close_vs_vwap_1d": close_vs_vwap_1d,
        "close_vs_vwap_5d": close_vs_vwap_5d,
        "close_vs_vwap_10d": close_vs_vwap_10d,
        "intra_ret_1d": intra_ret_1d,
        "overnight_ret_1d": overnight_ret_1d,
        "intra_minus_ovn_5d": intra_minus_ovn_5d,
        "intra_minus_ovn_10d": intra_minus_ovn_10d,
        "intra_minus_ovn_20d": intra_minus_ovn_20d,
        "upper_shadow_1d": upper_shadow_1d,
        "upper_shadow_5d": upper_shadow_5d,
        "close_in_hl_5d": close_in_hl_5d,
        "amt_surge_5_20": amt_surge_5_20,
        "turn_surge_5_20": turn_surge_5_20,
        "turn_shrink_1_5": turn_shrink_1_5,
        "up_amt_share_10d": up_amt_share_10d,
        "stock_ind_rank": stock_ind_rank_df,
        "stock_ind_score": stock_ind_score_df,
        "ind_rel_ret20": ind_rel_ret20,
        "ind_rel_ret5": ind_rel_ret5,
        "ind_rank_table": ind_rank_desc,
        "ind_score_table": ind_score_df,
        "theme_co_mom_20d": theme_co_mom_20d,
        "sentiment": sent,
    }


# ---------------------------------------------------------------------------
# Market Sentiment Thermometer & Cross-Asset Defensive ETF Selector
# ---------------------------------------------------------------------------


def build_sentiment_thermometer_exposure(
    sent: pd.DataFrame,
    mode: Literal["full", "trend_ma20_60", "thermometer_strict", "thermometer_fast_v", "thermometer_weekly_panic"] = "thermometer_weekly_panic",
    dd10_freeze: float = -0.085,
    limdn_freeze: float = 0.020,
    fried_freeze: float = 0.52,
    mid_exp: float = 0.50,
    bear_exp: float = 0.0,
) -> pd.Series:
    """Strictly causal Market Sentiment Thermometer evaluated at day T close (applied at T+1 Open)."""
    idx = sent.index
    n = len(idx)
    if mode == "full":
        return pd.Series(1.0, index=idx, dtype="float64")

    ew = sent["d20_ew"].to_numpy(dtype=np.float64)
    ma10 = sent["d20_ma10"].to_numpy(dtype=np.float64)
    ma20 = sent["d20_ma20"].to_numpy(dtype=np.float64)
    ma60 = sent["d20_ma60"].to_numpy(dtype=np.float64)
    r5 = sent["d20_ret_5d"].to_numpy(dtype=np.float64)
    dd10 = sent["d20_dd_10d"].to_numpy(dtype=np.float64)
    br20 = sent["d20_breadth_ma20"].to_numpy(dtype=np.float64)
    ld = sent["limdn_ratio"].to_numpy(dtype=np.float64)
    ld3 = sent["limdn_ratio_ma3"].to_numpy(dtype=np.float64)
    fr3 = sent["fried_rate_ma3"].to_numpy(dtype=np.float64)
    temp3 = sent["up_dn_temp_ma3"].to_numpy(dtype=np.float64)

    if mode == "thermometer_weekly_panic":
        # Two-stage causal thermometer:
        #   - Normal uptrend (ew > MA20 or ew > MA60 on weekly check): 1.0 equity
        #   - Grinding downtrend (ew < MA20 and ew < MA60, no panic): `mid_exp` (0.50 equity + 0.50 defensive ETF/Cash)
        #   - Acute sentiment freeze / stampede (limit-down spike, 10d crash <= -8.5%, or breadth ice-point <= 16%): `bear_exp` (0.0)
        #     with rapid V-bottom re-entry (`ew > MA10` or `5d rebound >= +4.5%` once limit-downs calm)!
        anchor_pos = int(idx.searchsorted(ANCHOR_DATE))
        is_wk = ((np.arange(n) - anchor_pos) % 5) == 0
        out = np.ones(n, dtype=np.float64)
        cur_trend_exp = 1.0
        braked = False
        b_days = 0
        for i in range(n):
            if not np.isfinite(ma20[i]):
                out[i] = 1.0
                continue
            abv10 = np.isfinite(ma10[i]) and (ew[i] > ma10[i])
            abv20 = ew[i] > ma20[i]
            abv60 = (not np.isfinite(ma60[i])) or (ew[i] > ma60[i])
            if is_wk[i]:
                cur_trend_exp = 1.0 if (abv20 or abv60) else mid_exp

            panic_hit = (
                (ld[i] >= limdn_freeze)
                or (ld3[i] >= limdn_freeze * 0.75)
                or (np.isfinite(dd10[i]) and dd10[i] <= dd10_freeze and (not abv20))
                or (br20[i] <= 0.16 and (not abv20))
            )
            if not braked:
                if panic_hit:
                    braked = True
                    b_days = 1
                    out[i] = bear_exp
                else:
                    out[i] = cur_trend_exp
            else:
                calm = ld[i] < limdn_freeze * 0.5
                v_rebound = calm and (abv10 or (np.isfinite(r5[i]) and r5[i] >= 0.045))
                reclaim = calm and abv20 and (br20[i] >= 0.32)
                if b_days >= 2 and (v_rebound or reclaim) and (not panic_hit):
                    braked = False
                    b_days = 0
                    out[i] = 1.0  # Immediate V-bottom re-entry!
                else:
                    b_days += 1
                    out[i] = bear_exp
        return pd.Series(out, index=idx, dtype="float64")

    if mode == "trend_ma20_60":
        out = np.full(n, mid_exp, dtype=np.float64)
        abv20 = np.isfinite(ma20) & (ew > ma20)
        abv60 = np.isfinite(ma60) & (ew > ma60)
        out[abv20 & abv60] = 1.0
        out[(~abv20) & (~abv60) & np.isfinite(ma60)] = bear_exp
        out[~np.isfinite(ma60)] = 1.0
        return pd.Series(out, index=idx, dtype="float64")

    out = np.ones(n, dtype=np.float64)
    frozen = False
    freeze_days = 0

    for i in range(n):
        if not np.isfinite(ma20[i]):
            out[i] = 1.0
            continue
        abv10 = np.isfinite(ma10[i]) and (ew[i] > ma10[i])
        abv20 = ew[i] > ma20[i]
        abv60 = (not np.isfinite(ma60[i])) or (ew[i] > ma60[i])

        panic_ld = (ld[i] >= limdn_freeze) or (ld3[i] >= limdn_freeze * 0.75)
        panic_dd = np.isfinite(dd10[i]) and (dd10[i] <= dd10_freeze) and (not abv10)
        bear_trend = (not abv20) and (not abv60)
        blowoff_chill = (not abv20) and (fr3[i] >= fried_freeze) and (temp3[i] < 0.55)
        ice_breadth = (br20[i] <= 0.20) and (not abv20)

        freeze_hit = panic_ld or panic_dd or bear_trend or blowoff_chill or ice_breadth

        if not frozen:
            if freeze_hit:
                frozen = True
                freeze_days = 1
                out[i] = bear_exp
            else:
                if abv20 and (abv60 or temp3[i] >= 0.65):
                    out[i] = 1.0
                else:
                    out[i] = mid_exp if mode == "thermometer_fast_v" else bear_exp
        else:
            calm_ld = ld[i] < limdn_freeze * 0.6
            # Rapid V-bottom re-entry: strong 5d thrust + breadth/sentiment ignition OR reclaim MA20!
            v_thrust = (
                mode == "thermometer_fast_v"
                and calm_ld
                and abv10
                and np.isfinite(r5[i])
                and (r5[i] >= 0.045)
                and (temp3[i] >= 0.65)
                and (fr3[i] < fried_freeze)
            )
            trend_reclaim = calm_ld and abv20 and (abv60 or br20[i] >= 0.45) and (temp3[i] >= 0.55)

            if freeze_days >= 2 and (v_thrust or trend_reclaim) and (not panic_ld):
                frozen = False
                freeze_days = 0
                out[i] = 1.0
            else:
                freeze_days += 1
                out[i] = bear_exp

    return pd.Series(out, index=idx, dtype="float64")


MAX_ETF_BUY_PREMIUM_PCT: float = 3.0


def build_causal_defensive_etf_choice(
    store: CatalystStore,
    *,
    max_buy_prem_pct: float = MAX_ETF_BUY_PREMIUM_PCT,
    rebal_freq: int = 5,
) -> pd.Series:
    """Strictly causal day-T close choice among Gold (`518880.SH`), Nasdaq (`513100.SH`), 5Y CGB (`511010.SH`), or `CASH`.

    Rule (zero fitted weights):
      - Compute 20d & 60d risk-adjusted momentum (`0.5*ret20 + 0.5*ret60`) / `vol20` for Gold (`518880.SH`) and Nasdaq (`513100.SH`).
      - Veto any ETF whose causal NAV premium `causal_nav_prem_pct[t] > max_buy_prem_pct` (`+3.0%`).
      - Pick whichever eligible Gold / Nasdaq has `adj_close > MA20` AND positive 60d return AND higher risk-adjusted score;
        if neither qualifies, pick `511010.SH` (5Y Treasury ETF) if `adj_close > MA20`, else `CASH`.
      - Sample on canonical 5-day grid anchored at `ANCHOR_DATE` (`2019-01-02`), with a daily causal post-sample
        safety cap so mid-week premium spikes `> 3.0%` immediately fall back to `518880.SH` / `511010.SH` / `CASH`.
    """
    cal = store.cal
    scores: dict[str, pd.Series] = {}
    prem_by_tc: dict[str, pd.Series] = {}
    for tc in ("518880.SH", "513100.SH"):
        if tc not in store.etfs:
            continue
        edf = store.etfs[tc]
        ac = edf["adj_close"].reindex(cal).ffill()
        r1 = ac.pct_change()
        r20 = ac / ac.shift(20) - 1.0
        r60 = ac / ac.shift(60) - 1.0
        ma20 = ac.rolling(20, min_periods=15).mean()
        v20 = (r1.rolling(20, min_periods=10).std() * math.sqrt(252.0)).clip(lower=0.06)
        cond = (ac > ma20) & (r60 > 0.0) & (r20 > -0.01)
        if "causal_nav_prem_pct" in edf.columns:
            prem_s = pd.to_numeric(edf["causal_nav_prem_pct"], errors="coerce").reindex(cal)
            prem_by_tc[tc] = prem_s
            cond = cond & (prem_s.isna() | (prem_s <= max_buy_prem_pct))
        sc = ((0.5 * r20 + 0.5 * r60) / v20).where(cond)
        scores[tc] = sc

    bond_fallback = pd.Series("CASH", index=cal, dtype="object")
    if "511010.SH" in store.etfs:
        b_ac = store.etfs["511010.SH"]["adj_close"].reindex(cal).ffill()
        b_ma20 = b_ac.rolling(20, min_periods=15).mean()
        bond_fallback[b_ac > b_ma20] = "511010.SH"

    choice = bond_fallback.copy()
    if scores:
        sdf = pd.DataFrame(scores, index=cal)
        valid_rows = sdf.notna().any(axis=1)
        if valid_rows.any():
            best_etf = sdf.loc[valid_rows].idxmax(axis=1)
            choice.loc[valid_rows] = best_etf

    if rebal_freq <= 1:
        return choice.fillna("CASH")

    # Sample defensive ETF choice on anchored weekly grid (rebal_freq=5, ANCHOR_DATE=2019-01-02)
    n = len(cal)
    anchor_pos = int(cal.searchsorted(ANCHOR_DATE))
    wk_mask = ((np.arange(n) - anchor_pos) % rebal_freq) == 0
    out_arr = np.empty(n, dtype=object)
    choice_arr = choice.to_numpy(dtype=object)
    cur_ch = str(choice_arr[0]) if n > 0 else "CASH"
    for t in range(n):
        if wk_mask[t]:
            cur_ch = str(choice_arr[t])
        elif cur_ch in prem_by_tc:
            pv = float(prem_by_tc[cur_ch].iloc[t])
            if math.isfinite(pv) and pv > max_buy_prem_pct:
                # Daily post-sample safety cap: latch fallback (eligible Gold or 5Y Bond or CASH) until next 5d sample
                cur_ch = str(choice_arr[t])
        out_arr[t] = cur_ch
    return pd.Series(out_arr, index=cal, dtype="object").fillna("CASH")


# ---------------------------------------------------------------------------
# Exact Single-Account RMB Integer-Lot Simulator (Stocks + Real 100-Lot Defensive ETF)
# ---------------------------------------------------------------------------


def calc_buy_lot_order(
    code: str,
    budget: float,
    unit_raw_px: float,
    buy_comm_rate: float = 0.00011,
    min_comm: float = 0.0,
    is_etf: bool = False,
) -> tuple[int, float, float]:
    if budget <= 0.0 or not (np.isfinite(unit_raw_px) and unit_raw_px > 0.0):
        return 0, 0.0, 0.0

    if (not is_etf) and is_star_code(code):
        min_notional = 200.0 * unit_raw_px
        min_fee = max(min_comm, min_notional * buy_comm_rate)
        if min_notional + min_fee > budget + 1e-9:
            return 0, 0.0, 0.0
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

    # Main / ChiNext / ETF: 100-share lots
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


def calc_sell_lot_order(code: str, desired_raw_shares: float, cur_raw_shares: float, sell_all: bool = False) -> float:
    if cur_raw_shares <= 1e-9:
        return 0.0
    if sell_all or desired_raw_shares >= cur_raw_shares * (1.0 - 1e-9):
        return cur_raw_shares
    if is_star_code(code):
        if cur_raw_shares < 199.5:
            return cur_raw_shares if desired_raw_shares >= cur_raw_shares * 0.5 else 0.0
        qty = float(math.floor(max(0.0, desired_raw_shares) + 1e-12))
        if qty < 200.0:
            return 0.0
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


def _rank_desc_indices(indices: list[int], scores: np.ndarray, codes: list[str]) -> list[int]:
    return sorted(
        indices,
        key=lambda j: (0, -float(scores[j]), codes[j]) if np.isfinite(scores[j]) else (1, 0.0, codes[j]),
    )


def _rank_worst_unlocked(indices: list[int], scores: np.ndarray, hold_days: np.ndarray, codes: list[str]) -> list[int]:
    return sorted(
        indices,
        key=lambda j: (
            (0, float(scores[j]), -int(hold_days[j]), codes[j])
            if np.isfinite(scores[j])
            else (-1, 0.0, -int(hold_days[j]), codes[j])
        ),
    )


def compute_metrics(
    nav: pd.Series,
    turnover: pd.Series | None = None,
    exposure: pd.Series | None = None,
    start: str | None = None,
    end: str | None = None,
    stock_exposure: pd.Series | None = None,
) -> dict[str, Any]:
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

    dd = s / s.cummax() - 1.0
    mdd = float(dd.min())
    calmar = float(cagr_252 / abs(mdd)) if mdd < -1e-9 else 0.0

    ann_rets: dict[str, float] = {}
    ann_mdds: dict[str, float] = {}
    for yr, grp in s.groupby(s.index.year):
        if len(grp) < 5:
            continue
        prev_idx = s.index.get_loc(grp.index[0]) - 1
        base = float(s.iloc[prev_idx]) if prev_idx >= 0 else float(grp.iloc[0])
        ann_rets[str(yr)] = round(float(grp.iloc[-1] / base - 1.0) * 100.0, 2)
        g_norm = grp / base
        ann_mdds[str(yr)] = round(float((g_norm / g_norm.cummax() - 1.0).min()) * 100.0, 2)

    out: dict[str, Any] = {
        "total_ret_pct": round(total_ret * 100.0, 2),
        "cagr_252_pct": round(cagr_252 * 100.0, 2),
        "cagr_cal_pct": round(cagr_cal * 100.0, 2),
        "ann_vol_pct": round(vol * 100.0, 2),
        "sharpe": round(sharpe, 2),
        "sortino": round(sortino, 2),
        "mdd_pct": round(mdd * 100.0, 2),
        "calmar": round(calmar, 2),
        "win_rate_pct": round(float((daily_ret > 0).mean()) * 100.0, 2),
        "n_days": n_days,
        "annual_returns_pct": ann_rets,
        "annual_mdd_pct": ann_mdds,
    }
    if turnover is not None:
        out["ann_turnover"] = round(float(turnover.reindex(s.index).fillna(0.0).mean() * 252.0), 2)
    if exposure is not None:
        out["avg_exposure_pct"] = round(float(exposure.reindex(s.index).fillna(0.0).mean() * 100.0), 1)
    if stock_exposure is not None:
        out["avg_stock_exposure_pct"] = round(float(stock_exposure.reindex(s.index).fillna(0.0).mean() * 100.0), 1)
    return out


def load_m5_c_0935_panel(
    cal: pd.DatetimeIndex,
    codes: list[str],
    *,
    hithink_dir: Path | None = None,
    hub_root: Path | str = Path("~/.qlib/hub_v2").expanduser(),
) -> pd.DataFrame | None:
    """Load strictly causal `09:35` (`[09:30, 09:35)` bar-end) unadjusted intraday price panel `m5_c_0935`."""
    if hithink_dir is not None:
        local_p = Path(hithink_dir) / "m5_c_0935.parquet"
        if local_p.is_file():
            df = pd.read_parquet(local_p)
            if {"date", "code", "m5_c_0935"}.issubset(df.columns):
                df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
                df = df[df["date"] <= cal[-1]]
                piv = df.pivot_table(index="date", columns="code", values="m5_c_0935", aggfunc="last")
                return piv.reindex(index=cal, columns=codes).astype("float32")
            df.index = pd.to_datetime(df.index).tz_localize(None)
            df = df.loc[df.index <= cal[-1]]
            return df.reindex(index=cal, columns=codes).astype("float32")

    silver_5m_dir = Path(hub_root).expanduser() / "silver" / "micro_5m_daily"
    if silver_5m_dir.is_dir():
        from cn_data_hub.v2.contract import read_year_shards_dedup_pandas

        all_5m = read_year_shards_dedup_pandas(
            silver_5m_dir,
            columns=["date", "code", "m5_c_0935"],
            start=cal[0],
            end=cal[-1],
        )
        if not all_5m.empty:
            n_cal, n_st = len(cal), len(codes)
            out = np.full((n_cal, n_st), np.nan, dtype=np.float32)
            cal_idx = pd.DatetimeIndex(cal).tz_localize(None)
            codes_idx = pd.Index(codes, dtype="object")
            d_idx = cal_idx.get_indexer(pd.to_datetime(all_5m["date"]).dt.tz_localize(None))
            c_idx = codes_idx.get_indexer(all_5m["code"].astype(str))
            valid = (d_idx >= 0) & (c_idx >= 0)
            if valid.any():
                vals = pd.to_numeric(all_5m["m5_c_0935"], errors="coerce").to_numpy(dtype=np.float32, copy=False)
                out[d_idx[valid], c_idx[valid]] = vals[valid]
            return pd.DataFrame(out, index=cal, columns=codes, dtype="float32")
    return None


def run_catalyst_lot_backtest(
    store: CatalystStore,
    score_df: pd.DataFrame,
    buy_elig_df: pd.DataFrame,
    hold_elig_df: pd.DataFrame | None = None,
    port_cfg: PortfolioConfig | None = None,
    sim_cfg: AccountSimConfig | None = None,
    exposure_s: pd.Series | None = None,
    defensive_etf_choice: pd.Series | None = None,
    morning_auction_allow_t: pd.DataFrame | None = None,
    morning_auction_boost_t: pd.DataFrame | None = None,
    morning_exec_raw_px_t: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Single-account exact RMB integer-lot simulator (`T` close -> `T+1` open execution).

    Note on optional `morning_auction_allow_t` / `morning_auction_boost_t`:
      - MUST be None for all standard `NextOpen` (`T` close -> `T+1` open) backtests!
      - When provided (signals depending on day `t` `09:25` call-auction outcome), buy execution MUST use
        day `t` `09:35` intraday unadjusted price `m5_c_0935` (via `morning_exec_raw_px_t` or `store.m5_c_0935`);
        never executes backwards in time at `09:25` `raw_open[t]`.
    """
    p_cfg = port_cfg or PortfolioConfig()
    cfg = sim_cfg or AccountSimConfig()

    cal = store.cal
    codes = store.codes
    n_cal, n_stocks = len(cal), len(codes)

    eff_end_str = cfg.end_date if cfg.end_date else cal[-1].strftime("%Y-%m-%d")
    mask = (cal >= pd.Timestamp(cfg.start_date)) & (cal <= pd.Timestamp(eff_end_str))
    dates = cal[mask]
    if len(dates) == 0:
        raise ValueError(f"No trading dates in [{cfg.start_date}, {eff_end_str}]")
    start_i = int(cal.get_loc(dates[0]))
    end_i = int(cal.get_loc(dates[-1]))
    n_sim = end_i - start_i + 1

    score_np = score_df.reindex(index=cal, columns=codes).to_numpy(dtype=np.float64, copy=False)
    buy_elig_np = buy_elig_df.reindex(index=cal, columns=codes).fillna(False).to_numpy(dtype=bool, copy=False)
    hold_elig_np = (
        hold_elig_df.reindex(index=cal, columns=codes).fillna(False).to_numpy(dtype=bool, copy=False)
        if hold_elig_df is not None
        else buy_elig_np
    )
    ind_np = store.industry_map.to_numpy(dtype=np.int16, copy=False)
    exp_np = (
        exposure_s.reindex(cal).fillna(1.0).clip(0.0, 1.0).to_numpy(dtype=np.float64)
        if exposure_s is not None
        else np.ones(n_cal, dtype=np.float64)
    )
    etf_choice_arr = (
        defensive_etf_choice.reindex(cal).fillna("CASH").astype(str).to_numpy()
        if defensive_etf_choice is not None
        else np.full(n_cal, "CASH", dtype=object)
    )

    auc_allow_np = (
        morning_auction_allow_t.reindex(index=cal, columns=codes).fillna(True).to_numpy(dtype=bool, copy=False)
        if morning_auction_allow_t is not None
        else None
    )
    auc_boost_np = (
        morning_auction_boost_t.reindex(index=cal, columns=codes).fillna(0.0).to_numpy(dtype=np.float64, copy=False)
        if morning_auction_boost_t is not None
        else None
    )
    use_morning_auction = (auc_allow_np is not None) or (auc_boost_np is not None)
    m5_raw_np: np.ndarray | None = None
    lim_pct_np: np.ndarray | None = None
    if use_morning_auction:
        m5_src = morning_exec_raw_px_t if morning_exec_raw_px_t is not None else store.m5_c_0935
        if m5_src is None:
            raise ValueError(
                "Look-ahead violation: morning_auction_allow_t / morning_auction_boost_t depends on day-T 09:25 "
                "call-auction results and requires 09:35 intraday price panel `m5_c_0935` (via `morning_exec_raw_px_t` "
                "or `store.m5_c_0935`); buying at 09:25 `raw_open[t]` is strictly forbidden."
            )
        m5_raw_np = m5_src.reindex(index=cal, columns=codes).to_numpy(dtype=np.float64, copy=False)
        lim_pct_np = build_board_lim_pct(cal, codes, store.is_st).to_numpy(dtype=np.float64, copy=False)

    amt_np = store.amount_yuan.to_numpy(dtype=np.float64, copy=False)
    adj_close_np = store.adj_close.to_numpy(dtype=np.float64, copy=False)
    adj_open_np = store.adj_open.to_numpy(dtype=np.float64, copy=False)
    raw_close_np = store.raw_close.to_numpy(dtype=np.float64, copy=False)
    raw_open_np = store.raw_open.to_numpy(dtype=np.float64, copy=False)
    lim_up_np = store.limit_up_open.to_numpy(dtype=bool, copy=False)
    lim_dn_np = store.limit_down_open.to_numpy(dtype=bool, copy=False)

    use_stock_exec_m5 = (not use_morning_auction) and bool(cfg.stock_exec_time) and (store.m5_c_0935 is not None)
    stock_m5_c_np = (
        store.m5_c_0935.reindex(index=cal, columns=codes).to_numpy(dtype=np.float64, copy=False)
        if (use_stock_exec_m5 and store.m5_c_0935 is not None)
        else None
    )
    stock_m5_a_np = (
        store.m5_amt_0935.reindex(index=cal, columns=codes).to_numpy(dtype=np.float64, copy=False)
        if (use_stock_exec_m5 and store.m5_amt_0935 is not None)
        else None
    )
    if use_stock_exec_m5 and lim_pct_np is None:
        lim_pct_np = build_board_lim_pct(cal, codes, store.is_st).to_numpy(dtype=np.float64, copy=False)

    # Prepare ETF price & causal 5m/halt arrays for real 100-unit integer ETF lot execution
    etf_codes = sorted(store.etfs.keys())
    etf_ro = {ec: store.etfs[ec]["raw_open"].reindex(cal).to_numpy(dtype=np.float64) for ec in etf_codes}
    etf_rc = {
        ec: (
            store.etfs[ec]["raw_close"].reindex(cal).to_numpy(dtype=np.float64)
            if "raw_close" in store.etfs[ec].columns
            else etf_ro[ec]
        )
        for ec in etf_codes
    }
    etf_ao = {ec: store.etfs[ec]["adj_open"].reindex(cal).to_numpy(dtype=np.float64) for ec in etf_codes}
    etf_ac = {ec: store.etfs[ec]["adj_close"].reindex(cal).to_numpy(dtype=np.float64) for ec in etf_codes}
    etf_amt = {
        ec: (
            pd.to_numeric(store.etfs[ec]["amount"], errors="coerce").reindex(cal).to_numpy(dtype=np.float64)
            if "amount" in store.etfs[ec].columns
            else np.ones(n_cal, dtype=np.float64)
        )
        for ec in etf_codes
    }
    etf_lu = {
        ec: (
            store.etfs[ec]["limit_up_open"].reindex(cal).where(lambda s: s.notna(), False).astype(bool).to_numpy(dtype=bool)
            if "limit_up_open" in store.etfs[ec].columns
            else np.zeros(n_cal, dtype=bool)
        )
        for ec in etf_codes
    }
    etf_ld = {
        ec: (
            store.etfs[ec]["limit_down_open"].reindex(cal).where(lambda s: s.notna(), False).astype(bool).to_numpy(dtype=bool)
            if "limit_down_open" in store.etfs[ec].columns
            else np.zeros(n_cal, dtype=bool)
        )
        for ec in etf_codes
    }
    etf_halt_am = {
        ec: (
            pd.Series(store.etfs[ec]["morning_halted"], index=store.etfs[ec].index, dtype="boolean")
            .reindex(cal)
            .fillna(False)
            .to_numpy(dtype=bool)
            if "morning_halted" in store.etfs[ec].columns
            else np.zeros(n_cal, dtype=bool)
        )
        for ec in etf_codes
    }
    etf_m5_c = {
        ec: (
            pd.to_numeric(store.etfs[ec]["m5_c_0935"], errors="coerce").reindex(cal).to_numpy(dtype=np.float64)
            if "m5_c_0935" in store.etfs[ec].columns
            else None
        )
        for ec in etf_codes
    }
    etf_m5_a = {
        ec: (
            pd.to_numeric(store.etfs[ec]["m5_amt_0935"], errors="coerce").reindex(cal).to_numpy(dtype=np.float64)
            if "m5_amt_0935" in store.etfs[ec].columns
            else None
        )
        for ec in etf_codes
    }
    use_etf_exec_m5 = bool(cfg.etf_exec_time) or any(etf_m5_c[ec] is not None for ec in etf_codes)
    etf_adj_shares: dict[str, float] = {ec: 0.0 for ec in etf_codes}
    last_etf_ac: dict[str, float] = {ec: float("nan") for ec in etf_codes}
    for t_pre in range(start_i):
        for ec in etf_codes:
            v_ep = float(etf_ac[ec][t_pre])
            if math.isfinite(v_ep) and v_ep > 0.0:
                last_etf_ac[ec] = v_ep

    # Strictly causal consecutive-halt counter (replaces future-peeking `get_last_valid_idx()` so truncating
    # at ANY `max_date` produces 0.000000000000 bit-for-bit identical NAV across all days 1..N!)
    consec_halted = np.zeros(n_stocks, dtype=np.int32)

    slip_sell = (cfg.slip_rt_bps / 10_000.0) * 0.5
    slip_buy = slip_sell + (cfg.extra_open_buy_slip_bps / 10_000.0)
    etf_slip = (cfg.etf_slip_rt_bps / 10_000.0) * 0.5
    daily_cash_rate = (1.0 + cfg.cash_yield_annual) ** (1.0 / 252.0) - 1.0 if cfg.cash_yield_annual > 0.0 else 0.0

    # Anchor periodic rebalance mask if rebal_freq > 1
    if p_cfg.rebal_freq > 1:
        anchor_pos = int(cal.searchsorted(ANCHOR_DATE))
        rebal_mask_all = ((np.arange(n_cal) - anchor_pos) % p_cfg.rebal_freq) == 0
    else:
        rebal_mask_all = np.ones(n_cal, dtype=bool)

    cash = float(cfg.capital)
    adj_shares = np.zeros(n_stocks, dtype=np.float64)
    hold_days = np.zeros(n_stocks, dtype=np.int32)

    last_adj_close = np.full(n_stocks, np.nan, dtype=np.float64)
    last_raw_close = np.full(n_stocks, np.nan, dtype=np.float64)
    for t_pre in range(start_i):
        c_p = adj_close_np[t_pre]
        ok_c = np.isfinite(c_p) & (c_p > 0.0)
        last_adj_close[ok_c] = c_p[ok_c]
        r_p = raw_close_np[t_pre]
        ok_r = np.isfinite(r_p) & (r_p > 0.0)
        last_raw_close[ok_r] = r_p[ok_r]

    nav_arr = np.ones(n_sim, dtype=np.float64) * float(cfg.capital)
    turn_arr = np.zeros(n_sim, dtype=np.float64)
    exp_arr = np.zeros(n_sim, dtype=np.float64)
    stock_exp_arr = np.zeros(n_sim, dtype=np.float64)
    def_exp_arr = np.zeros(n_sim, dtype=np.float64)
    cash_ratio_arr = np.ones(n_sim, dtype=np.float64)
    n_pos_arr = np.zeros(n_sim, dtype=np.int32)

    buy_trades = 0
    sell_trades = 0
    etf_trades = 0
    total_comm_rmb = 0.0
    total_stamp_rmb = 0.0
    total_slip_rmb = 0.0
    limit_up_skips = 0
    limit_down_locks = 0
    star_lot_skips = 0
    main_lot_skips = 0
    delist_closes = 0

    for k, t in enumerate(range(start_i, end_i + 1)):
        d_adj = adj_open_np[t]
        d_raw = raw_open_np[t]
        c_adj = adj_close_np[t]
        c_raw = raw_close_np[t]
        amt_t = amt_np[t]

        if use_stock_exec_m5 and stock_m5_c_np is not None:
            sm5_c = stock_m5_c_np[t]
            sm5_a = stock_m5_a_np[t] if stock_m5_a_np is not None else None
            zero_sm5 = (np.isfinite(sm5_a) & (sm5_a <= 0.0)) if sm5_a is not None else np.zeros(n_stocks, dtype=bool)
            has_sm5 = (~zero_sm5) & np.isfinite(sm5_c) & (sm5_c > 0.0)
            af_st = np.where(
                np.isfinite(c_raw) & (c_raw > 0.0) & np.isfinite(c_adj) & (c_adj > 0.0),
                c_adj / np.where(c_raw > 0.0, c_raw, 1.0),
                np.where(d_raw > 0.0, d_adj / np.where(d_raw > 0.0, d_raw, 1.0), np.nan),
            )
            sm5_ro = np.round(sm5_c, 2)
            d_raw = np.where(has_sm5, sm5_ro, d_raw)
            d_adj = np.where(has_sm5 & np.isfinite(af_st) & (af_st > 0.0), sm5_ro * af_st, d_adj)
            valid_deal = (~zero_sm5) & np.isfinite(d_adj) & (d_adj > 0.0) & np.isfinite(d_raw) & (d_raw > 0.0)
        else:
            valid_deal = np.isfinite(d_adj) & (d_adj > 0.0) & np.isfinite(d_raw) & (d_raw > 0.0)
        tradable = np.isfinite(amt_t) & (amt_t > 0.0) & valid_deal
        if use_morning_auction and m5_raw_np is not None and lim_pct_np is not None:
            m5_t = m5_raw_np[t]
            has_0935_t = np.isfinite(m5_t) & (m5_t > 0.0) & valid_deal
            safe_d_raw = np.where(valid_deal, d_raw, 1.0)
            cur_af = np.where(valid_deal, d_adj / safe_d_raw, np.nan)
            prev_af = np.where(
                np.isfinite(last_raw_close) & (last_raw_close > 0.0) & np.isfinite(last_adj_close) & (last_adj_close > 0.0),
                last_adj_close / np.where(last_raw_close > 0.0, last_raw_close, 1.0),
                np.nan,
            )
            is_corp_t = np.isfinite(prev_af) & (prev_af > 0.0) & np.isfinite(cur_af) & (np.abs(cur_af / prev_af - 1.0) >= 0.005)
            ref_prev_rc = np.where(is_corp_t & (cur_af > 0.0), last_adj_close / np.where(cur_af > 0.0, cur_af, 1.0), last_raw_close)
            lim_up_0935 = (
                has_0935_t
                & np.isfinite(ref_prev_rc)
                & (ref_prev_rc > 0.0)
                & (m5_t >= ref_prev_rc * (1.0 + lim_pct_np[t] - 0.002))
            )
            buy_raw_px = np.where(has_0935_t, m5_t, np.nan)
            buy_adj_px = np.where(has_0935_t, m5_t * cur_af, np.nan)
            can_buy = tradable & has_0935_t & (~lim_up_0935)
            can_sell = tradable & (~lim_dn_np[t])
        elif use_stock_exec_m5 and lim_pct_np is not None:
            has_0935_t = np.ones(n_stocks, dtype=bool)
            buy_raw_px = d_raw
            buy_adj_px = d_adj
            safe_d_raw = np.where(valid_deal, d_raw, 1.0)
            cur_af = np.where(valid_deal, d_adj / safe_d_raw, np.nan)
            prev_af = np.where(
                np.isfinite(last_raw_close) & (last_raw_close > 0.0) & np.isfinite(last_adj_close) & (last_adj_close > 0.0),
                last_adj_close / np.where(last_raw_close > 0.0, last_raw_close, 1.0),
                np.nan,
            )
            is_corp_t = np.isfinite(prev_af) & (prev_af > 0.0) & np.isfinite(cur_af) & (np.abs(cur_af / prev_af - 1.0) >= 0.005)
            ref_prev_rc = np.where(is_corp_t & (cur_af > 0.0), last_adj_close / np.where(cur_af > 0.0, cur_af, 1.0), last_raw_close)
            lim_up_exec = (
                valid_deal
                & np.isfinite(ref_prev_rc)
                & (ref_prev_rc > 0.0)
                & (d_raw >= ref_prev_rc * (1.0 + lim_pct_np[t] - 0.002))
            )
            lim_dn_exec = (
                valid_deal
                & np.isfinite(ref_prev_rc)
                & (ref_prev_rc > 0.0)
                & (d_raw <= ref_prev_rc * (1.0 - lim_pct_np[t] + 0.002))
            )
            can_buy = tradable & (~lim_up_exec)
            can_sell = tradable & (~lim_dn_exec)
        else:
            has_0935_t = np.ones(n_stocks, dtype=bool)
            buy_raw_px = d_raw
            buy_adj_px = d_adj
            can_buy = tradable & (~lim_up_np[t])
            can_sell = tradable & (~lim_dn_np[t])
        if auc_allow_np is not None:
            can_buy = can_buy & auc_allow_np[t]

        exec_mark_px = np.where(valid_deal, d_adj, last_adj_close)
        exec_mark_px = np.where(np.isfinite(exec_mark_px) & (exec_mark_px > 0.0), exec_mark_px, 0.0)
        if use_morning_auction:
            buy_mark_px = np.where(has_0935_t & np.isfinite(buy_adj_px) & (buy_adj_px > 0.0), buy_adj_px, exec_mark_px)
        else:
            buy_mark_px = exec_mark_px

        day_buy_notl = 0.0
        day_sell_notl = 0.0
        bought_today = np.zeros(n_stocks, dtype=bool)

        # Strictly causal delisting / prolonged-halt settlement (>= 45 consecutive halted trading days observed <= t-1)
        for j in np.where(adj_shares > 1e-12)[0]:
            if consec_halted[j] >= 45 and (not tradable[j]):
                gross = adj_shares[j] * exec_mark_px[j]
                fill_g = gross * (1.0 - slip_sell) * (1.0 - cfg.delist_haircut)
                comm = max(cfg.min_comm, fill_g * cfg.sell_comm_rate) if fill_g > 0 else 0.0
                stamp = fill_g * cfg.stamp_duty if fill_g > 0 else 0.0
                cash += max(0.0, fill_g - comm - stamp)
                day_sell_notl += fill_g
                total_comm_rmb += comm
                total_stamp_rmb += stamp
                total_slip_rmb += gross * slip_sell
                adj_shares[j] = 0.0
                hold_days[j] = 0
                delist_closes += 1
                sell_trades += 1

        def _resolve_etf_exec(ec: str, _t: int = t) -> tuple[float, float, bool, bool]:
            """Return `(exec_ro, exec_ao, can_buy_etf, can_sell_etf)` at day `_t` execution slot."""
            amt_e = float(etf_amt[ec][_t])
            ro_e = float(etf_ro[ec][_t])
            ao_e = float(etf_ao[ec][_t])
            rc_e = float(etf_rc[ec][_t])
            ac_e = float(etf_ac[ec][_t])
            if not (math.isfinite(amt_e) and amt_e > 0.0):
                return float("nan"), float("nan"), False, False
            if use_etf_exec_m5:
                if bool(etf_halt_am[ec][_t]):
                    return float("nan"), float("nan"), False, False
                m5_a_arr = etf_m5_a[ec]
                if m5_a_arr is not None and math.isfinite(float(m5_a_arr[_t])) and float(m5_a_arr[_t]) <= 0.0:
                    return float("nan"), float("nan"), False, False
                m5_c_arr = etf_m5_c[ec]
                if m5_c_arr is not None and math.isfinite(float(m5_c_arr[_t])) and float(m5_c_arr[_t]) > 0.0:
                    ro_m5 = round(float(m5_c_arr[_t]), 3)
                    af_e = (ac_e / rc_e) if (math.isfinite(rc_e) and rc_e > 0 and math.isfinite(ac_e) and ac_e > 0) else (
                        (ao_e / ro_e) if (math.isfinite(ro_e) and ro_e > 0 and math.isfinite(ao_e) and ao_e > 0) else float("nan")
                    )
                    if math.isfinite(af_e) and af_e > 0:
                        ro_e = ro_m5
                        ao_e = ro_m5 * af_e
            if not (math.isfinite(ro_e) and ro_e > 0.0 and math.isfinite(ao_e) and ao_e > 0.0):
                return float("nan"), float("nan"), False, False
            return ro_e, ao_e, (not bool(etf_lu[ec][_t])), (not bool(etf_ld[ec][_t]))

        def _etf_open_val(_t: int = t) -> float:
            tot = 0.0
            for ec, sh in etf_adj_shares.items():
                if sh > 1e-12:
                    _, ao_e, _, _ = _resolve_etf_exec(ec, _t)
                    mark_e = ao_e if (math.isfinite(ao_e) and ao_e > 0.0) else (
                        last_etf_ac[ec] if (math.isfinite(last_etf_ac[ec]) and last_etf_ac[ec] > 0.0) else 0.0
                    )
                    tot += sh * mark_e
            return tot

        def _sell_etf(ec: str, frac: float = 1.0, _t: int = t) -> None:
            nonlocal cash, day_sell_notl, total_comm_rmb, total_slip_rmb, etf_trades
            sh = etf_adj_shares[ec]
            if sh <= 1e-12:
                return
            ro_e, ao_e, _, ok_sell_e = _resolve_etf_exec(ec, _t)
            if not ok_sell_e:
                return
            eff = ao_e / ro_e
            cur_raw = sh * eff
            raw_sell = cur_raw if frac >= 0.999 else float(int(math.floor(cur_raw * frac / 100.0 + 1e-12)) * 100)
            if raw_sell <= 0:
                return
            if cur_raw - raw_sell < 99.5:
                raw_sell = cur_raw
            qty_adj = min(sh, raw_sell / eff)
            gross_mid = qty_adj * ao_e
            fill_notl = gross_mid * (1.0 - etf_slip)
            comm = max(cfg.min_comm, fill_notl * cfg.sell_comm_rate)
            # Zero stamp duty on ETFs!
            cash += fill_notl - comm
            etf_adj_shares[ec] = 0.0 if (sh - qty_adj) <= 1e-12 else (sh - qty_adj)
            day_sell_notl += fill_notl
            total_comm_rmb += comm
            total_slip_rmb += gross_mid * etf_slip
            etf_trades += 1

        def _buy_etf(ec: str, budget: float, _t: int = t) -> bool:
            nonlocal cash, day_buy_notl, total_comm_rmb, total_slip_rmb, etf_trades
            if ec not in etf_adj_shares:
                return False
            bud = min(budget, cash)
            if bud <= 100.0:
                return False
            ro_e, ao_e, ok_buy_e, _ = _resolve_etf_exec(ec, _t)
            if not ok_buy_e:
                return False
            unit_fill = ro_e * (1.0 + etf_slip)
            n_raw, notl, comm = calc_buy_lot_order(
                code=ec,
                budget=bud,
                unit_raw_px=unit_fill,
                buy_comm_rate=cfg.buy_comm_rate,
                min_comm=cfg.min_comm,
                is_etf=True,
            )
            if n_raw <= 0:
                return False
            eff = ao_e / ro_e
            etf_adj_shares[ec] += float(n_raw) / eff
            cash -= notl + comm
            day_buy_notl += notl
            total_comm_rmb += comm
            total_slip_rmb += float(n_raw) * ro_e * etf_slip
            etf_trades += 1
            return True

        held_mask = adj_shares > 1e-12
        pre_eq_val = float(np.sum(adj_shares[held_mask] * exec_mark_px[held_mask])) if np.any(held_mask) else 0.0
        pre_def_val = _etf_open_val()
        pre_nav = cash + pre_eq_val + pre_def_val

        def _exec_sell(
            j: int,
            qty_adj: float,
            _d_adj: np.ndarray = d_adj,
            _hold_days: np.ndarray = hold_days,
        ) -> bool:
            nonlocal cash, day_sell_notl, total_comm_rmb, total_stamp_rmb, total_slip_rmb, sell_trades
            if qty_adj <= 1e-12:
                return False
            px_j = float(_d_adj[j])
            gross_mid = qty_adj * px_j
            fill_notl = gross_mid * (1.0 - slip_sell)
            comm = max(cfg.min_comm, fill_notl * cfg.sell_comm_rate)
            stamp = fill_notl * cfg.stamp_duty
            cash += fill_notl - comm - stamp
            adj_shares[j] -= qty_adj
            if adj_shares[j] <= 1e-12:
                adj_shares[j] = 0.0
                _hold_days[j] = 0
            day_sell_notl += fill_notl
            total_comm_rmb += comm
            total_stamp_rmb += stamp
            total_slip_rmb += gross_mid * slip_sell
            sell_trades += 1
            return True

        def _exec_buy(
            j: int,
            slot_budget: float,
            _buy_raw_px: np.ndarray = buy_raw_px,
            _buy_adj_px: np.ndarray = buy_adj_px,
            _bought_today: np.ndarray = bought_today,
        ) -> bool:
            nonlocal cash, day_buy_notl, total_comm_rmb, total_slip_rmb, buy_trades, star_lot_skips, main_lot_skips
            bud = min(slot_budget, cash)
            if bud <= 1e-6:
                return False
            raw_p = float(_buy_raw_px[j])
            adj_p = float(_buy_adj_px[j])
            if not (math.isfinite(raw_p) and raw_p > 0.0 and math.isfinite(adj_p) and adj_p > 0.0):
                return False
            unit_raw_fill = raw_p * (1.0 + slip_buy)
            n_raw, notl, comm = calc_buy_lot_order(
                code=codes[j],
                budget=bud,
                unit_raw_px=unit_raw_fill,
                buy_comm_rate=cfg.buy_comm_rate,
                min_comm=cfg.min_comm,
                is_etf=False,
            )
            if n_raw <= 0:
                if is_star_code(codes[j]):
                    star_lot_skips += 1
                else:
                    main_lot_skips += 1
                return False
            eff_factor = adj_p / raw_p
            qty_adj = float(n_raw) / eff_factor
            cash -= notl + comm
            if adj_shares[j] <= 1e-12:
                _bought_today[j] = True
            adj_shares[j] += qty_adj
            day_buy_notl += notl
            total_comm_rmb += comm
            total_slip_rmb += float(n_raw) * raw_p * slip_buy
            buy_trades += 1
            return True

        # Strictly causal decision:
        #   - Sells at 09:25 Open (Steps A/B/B2/C) use PURE `t - 1` close signals (`sig_sell_prev` / `elig_sell_prev`),
        #     NEVER peeking day `t` 09:25 `auc_boost_np[t]` or 09:35 `has_0935_t`!
        #   - Buys at 09:35 `m5_c_0935` (Steps D/E when `use_morning_auction=True`, or 09:25 Open when False)
        #     use `sig_buy` / `elig_buy`.
        if t > 0 and pre_nav > 1e-6:
            sig_sell_prev = score_np[t - 1]
            elig_sell_prev = buy_elig_np[t - 1]
            sig_buy = sig_sell_prev.copy()
            if auc_boost_np is not None:
                # Stocks missing 09:35 intraday price cannot enjoy 09:25 auction boost or execute at 09:25 open
                sig_buy = sig_buy + np.where(has_0935_t, auc_boost_np[t], 0.0)
            elig_buy = (elig_sell_prev & has_0935_t) if use_morning_auction else elig_sell_prev
            hold_elig_prev = hold_elig_np[t - 1]
            ind_prev_day = ind_np[t - 1]
            target_exp = float(exp_np[t - 1])
            target_etf = str(etf_choice_arr[t - 1])
            has_sell_signal = bool(np.any(elig_sell_prev & np.isfinite(sig_sell_prev)))
            has_buy_signal = bool(np.any(elig_buy & np.isfinite(sig_buy)))
            has_signal = has_sell_signal or has_buy_signal

            target_eq_budget = pre_nav * target_exp
            target_def_budget = pre_nav * max(0.0, 1.0 - target_exp) if target_etf in etf_adj_shares else 0.0

            # 1) Liquidate any non-target defensive ETF, or trim target ETF if equity exposure increased
            for ec in etf_codes:
                if etf_adj_shares[ec] > 1e-12 and ec != target_etf:
                    _sell_etf(ec, 1.0)
            if target_etf in etf_adj_shares and etf_adj_shares[target_etf] > 1e-12:
                cur_etf_v = _etf_open_val()
                if cur_etf_v > target_def_budget + pre_nav * cfg.exposure_deadband:
                    sell_frac = 1.0 if target_def_budget <= 100.0 else (cur_etf_v - target_def_budget) / cur_etf_v
                    _sell_etf(target_etf, sell_frac)

            held_idxs = [int(j) for j in np.where(adj_shares > 1e-12)[0]]

            if target_exp <= 1e-6:
                for j in held_idxs:
                    if hold_days[j] < 1:
                        continue
                    if not can_sell[j]:
                        limit_down_locks += 1
                        continue
                    _exec_sell(j, adj_shares[j])
            elif has_signal or held_idxs:
                # Always execute hard hold-ineligible (e.g. ST / trailing-stop breach) daily;
                # execute 09:25 rotation drops strictly on pure t-1 close signals (`do_rotate_sell`),
                # and execute 09:35 (or 09:25 standard) slot fills on `do_rotate_buy`!
                rebal_due = bool(rebal_mask_all[t - 1]) or len(held_idxs) == 0
                do_rotate_sell = has_sell_signal and rebal_due
                do_rotate_buy = has_buy_signal and rebal_due

                # Causal pre-sell affordability filter strictly at t-1 close (zero day-t 09:25/09:35 info!)
                top_k_cap = p_cfg.top_k
                slot_budget_est = target_eq_budget / max(top_k_cap, 1)
                buy_elig_sell_eff = elig_sell_prev.copy()
                held_set_tmp = set(held_idxs)
                prev_rc = raw_close_np[t - 1]
                causal_rc = np.where(np.isfinite(prev_rc) & (prev_rc > 0.0), prev_rc, last_raw_close)
                cand_sell_idxs = np.where(elig_sell_prev & np.isfinite(sig_sell_prev))[0]
                if len(cand_sell_idxs) > 0:
                    sc_c = sig_sell_prev[cand_sell_idxs]
                    top_check_n = min(len(cand_sell_idxs), top_k_cap + p_cfg.n_drop + 25)
                    top_order = cand_sell_idxs[np.lexsort((cand_sell_idxs, -sc_c))[:top_check_n]]
                    for j_c in top_order:
                        j_ci = int(j_c)
                        if j_ci in held_set_tmp:
                            continue
                        px_est = float(causal_rc[j_ci])
                        if not (np.isfinite(px_est) and px_est > 0.0):
                            continue
                        min_sh = 200.0 if is_star_code(codes[j_ci]) else 100.0
                        min_notl = min_sh * px_est * (1.0 + slip_buy)
                        min_req = min_notl + max(cfg.min_comm, min_notl * cfg.buy_comm_rate)
                        if min_req > slot_budget_est + 1e-9:
                            buy_elig_sell_eff[j_ci] = False

                # Step A: Forced exit of holdings that breached trailing stop / ST / financial risk at t-1 close
                forced_sells = [j for j in held_idxs if (hold_days[j] >= 1) and (not hold_elig_prev[j])]
                surviving = [j for j in held_idxs if j not in set(forced_sells)]

                # Step B: Buffer or Cascade rotation drops of unlocked worst-ranked holdings at 09:25 Open
                # Strictly uses `sig_sell_prev` and `buy_elig_sell_eff` (`<= t-1` close only!)
                rot_sells: list[int] = []
                if do_rotate_sell and p_cfg.hold_buffer > 0:
                    hold_valid = np.where(hold_elig_prev & np.isfinite(sig_sell_prev))[0]
                    ranked_all = _rank_desc_indices([int(j) for j in hold_valid], sig_sell_prev, codes)
                    rk_map = {j_idx: r_i + 1 for r_i, j_idx in enumerate(ranked_all)}
                    for j_s in surviving:
                        if hold_days[j_s] >= p_cfg.hold_thresh and rk_map.get(j_s, 10**9) > p_cfg.hold_buffer:
                            rot_sells.append(j_s)
                elif do_rotate_sell and p_cfg.n_drop > 0:
                    unheld_eff = [int(j) for j in np.where(buy_elig_sell_eff & np.isfinite(sig_sell_prev))[0] if int(j) not in held_set_tmp]
                    unheld_eff_ranked = _rank_desc_indices(unheld_eff, sig_sell_prev, codes)
                    unlocked = [j for j in surviving if hold_days[j] >= p_cfg.hold_thresh]
                    worst_unlocked = _rank_worst_unlocked(unlocked, sig_sell_prev, hold_days, codes)
                    open_slots_after_force = max(0, top_k_cap - len(surviving))
                    best_avail_idx = open_slots_after_force
                    for j_w in worst_unlocked:
                        if len(rot_sells) >= p_cfg.n_drop:
                            break
                        if best_avail_idx < len(unheld_eff_ranked):
                            cand_j = unheld_eff_ranked[best_avail_idx]
                            if (not np.isfinite(sig_sell_prev[j_w])) or (float(sig_sell_prev[cand_j]) > float(sig_sell_prev[j_w])):
                                rot_sells.append(j_w)
                                best_avail_idx += 1

                for j in forced_sells + rot_sells:
                    if hold_days[j] < 1:
                        continue
                    if not can_sell[j]:
                        limit_down_locks += 1
                        continue
                    _exec_sell(j, adj_shares[j])

                # Step B2: Optional Weekly Equal-Weight Rebalancing Harvest (trim spike winners > (1+band)*slot_tgt!)
                if do_rotate_sell and p_cfg.ew_harvest_band > 0.0:
                    rem_h0 = [int(j) for j in np.where(adj_shares > 1e-12)[0]]
                    if rem_h0 and target_eq_budget > 1e-6:
                        slot_tgt = target_eq_budget / max(top_k_cap, len(rem_h0))
                        for j in rem_h0:
                            if hold_days[j] < 1 or (not can_sell[j]):
                                continue
                            cur_v = adj_shares[j] * exec_mark_px[j]
                            if cur_v > slot_tgt * (1.0 + p_cfg.ew_harvest_band):
                                eff_f = float(d_adj[j] / d_raw[j])
                                cur_raw = adj_shares[j] * eff_f
                                des_raw_sell = cur_raw * ((cur_v - slot_tgt) / cur_v)
                                raw_s = calc_sell_lot_order(codes[j], des_raw_sell, cur_raw, sell_all=False)
                                if raw_s > 0.0:
                                    _exec_sell(j, min(adj_shares[j], raw_s / eff_f))

                # Step C: Proportional trim if target_exp stepped down
                rem_held = [int(j) for j in np.where(adj_shares > 1e-12)[0]]
                cur_rem_eq = float(np.sum(adj_shares[rem_held] * exec_mark_px[rem_held])) if rem_held else 0.0
                if exposure_s is not None and cur_rem_eq > target_eq_budget * (1.0 + cfg.exposure_deadband) and rem_held:
                    scale_ratio = target_eq_budget / cur_rem_eq
                    for j in rem_held:
                        if hold_days[j] < 1 or (not can_sell[j]):
                            continue
                        eff_factor = float(d_adj[j] / d_raw[j])
                        cur_raw = adj_shares[j] * eff_factor
                        raw_sell = calc_sell_lot_order(codes[j], cur_raw * (1.0 - scale_ratio), cur_raw, sell_all=False)
                        if raw_sell > 0.0:
                            _exec_sell(j, min(adj_shares[j], raw_sell / eff_factor))
                    rem_held = [int(j) for j in np.where(adj_shares > 1e-12)[0]]
                    cur_rem_eq = float(np.sum(adj_shares[rem_held] * exec_mark_px[rem_held])) if rem_held else 0.0

                # Step D: Fill open slots up to top_k_cap (enforcing industry cap `max_per_ind` from t-1 PIT industry!)
                cand_buy_idxs = np.where(elig_buy & np.isfinite(sig_buy))[0]
                buy_slots = max(0, top_k_cap - len(rem_held))
                if (do_rotate_buy or (has_buy_signal and len(rem_held) == 0)) and buy_slots > 0 and len(cand_buy_idxs) > 0 and cash > 1e-6:
                    rem_set = set(rem_held)
                    unheld_all = [int(j) for j in cand_buy_idxs if int(j) not in rem_set]
                    unheld_ranked = _rank_desc_indices(unheld_all, sig_buy, codes)

                    ind_counts: dict[int, int] = {}
                    for j_h in rem_held:
                        ih = int(ind_prev_day[j_h])
                        if ih >= 0:
                            ind_counts[ih] = ind_counts.get(ih, 0) + 1

                    filled = 0
                    for j in unheld_ranked:
                        if filled >= buy_slots:
                            break
                        ih = int(ind_prev_day[j])
                        if p_cfg.max_per_ind > 0 and ih >= 0 and ind_counts.get(ih, 0) >= p_cfg.max_per_ind:
                            continue
                        if not can_buy[j]:
                            limit_up_skips += 1
                            continue
                        rem_slots = buy_slots - filled
                        cur_eq_tmp = float(np.sum(adj_shares[adj_shares > 1e-12] * buy_mark_px[adj_shares > 1e-12]))
                        rem_eq_add = max(0.0, target_eq_budget - cur_eq_tmp)
                        if rem_eq_add <= 1e-6:
                            break
                        slot_bud = min(cash / rem_slots, rem_eq_add / rem_slots, cash)
                        if exposure_s is not None:
                            slot_bud = min(slot_bud, max(target_eq_budget / max(top_k_cap, 1), rem_eq_add / rem_slots))
                        if _exec_buy(j, slot_bud):
                            filled += 1
                            if ih >= 0:
                                ind_counts[ih] = ind_counts.get(ih, 0) + 1

                # Step E: Top up held positions if exposure increased OR on ew_harvest rebalance
                if (exposure_s is not None or (do_rotate_buy and p_cfg.ew_harvest_band > 0.0)) and cash > 1e-6:
                    rem_held = [int(j) for j in np.where(adj_shares > 1e-12)[0]]
                    cur_rem_eq = float(np.sum(adj_shares[rem_held] * buy_mark_px[rem_held])) if rem_held else 0.0
                    if (
                        (target_eq_budget - cur_rem_eq > pre_nav * cfg.exposure_deadband)
                        or (do_rotate_buy and p_cfg.ew_harvest_band > 0.0)
                    ) and rem_held:
                        tgt_per = target_eq_budget / len(rem_held)
                        for j in rem_held:
                            if not can_buy[j]:
                                continue
                            cur_vj = adj_shares[j] * buy_mark_px[j]
                            thresh_add = tgt_per * p_cfg.ew_harvest_band if (do_rotate_buy and p_cfg.ew_harvest_band > 0.0) else 1000.0
                            need_v = tgt_per - cur_vj
                            if need_v > max(1500.0, thresh_add):
                                _exec_buy(j, min(need_v, cash))

            # 2) Deploy remaining defensive budget into real 100-unit ETF lots if target_etf != CASH
            #    (reroute to 511010.SH 5Y Bond fallback if target_etf is morning-halted/unbuyable at execution!)
            if target_etf in etf_adj_shares and target_def_budget > 100.0 and cash > 100.0:
                cur_etf_v = _etf_open_val()
                if target_def_budget - cur_etf_v > max(2000.0, pre_nav * cfg.exposure_deadband):
                    buy_bud = min(target_def_budget - cur_etf_v, cash)
                    if not _buy_etf(target_etf, buy_bud) and target_etf != "511010.SH" and "511010.SH" in etf_adj_shares:
                        _buy_etf("511010.SH", buy_bud)

        # End-of-day mark-to-market & idle cash MMF accrual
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

        def_close_val = 0.0
        for ec, sh in etf_adj_shares.items():
            ec_t = float(etf_ac[ec][t])
            if math.isfinite(ec_t) and ec_t > 0.0:
                last_etf_ac[ec] = ec_t
            if sh > 1e-12:
                mark_ec = last_etf_ac[ec] if (math.isfinite(last_etf_ac[ec]) and last_etf_ac[ec] > 0.0) else 0.0
                def_close_val += sh * mark_ec

        nav = cash + eq_val + def_close_val
        hold_days = np.where(pos_mask, np.where(bought_today, 1, hold_days + 1), 0)
        active_day = np.isfinite(amt_t) & (amt_t > 0.0) & valid_c
        consec_halted = np.where(active_day, 0, consec_halted + 1)

        nav_arr[k] = nav
        turn_arr[k] = 0.5 * (day_buy_notl + day_sell_notl) / pre_nav if pre_nav > 1e-6 else 0.0
        stock_exp_arr[k] = eq_val / nav if nav > 1e-6 else 0.0
        def_exp_arr[k] = def_close_val / nav if nav > 1e-6 else 0.0
        exp_arr[k] = (eq_val + def_close_val) / nav if nav > 1e-6 else 0.0
        n_pos_arr[k] = int(np.sum(pos_mask))
        cash_ratio_arr[k] = cash / nav if nav > 1e-6 else 1.0

    nav_norm = pd.Series(nav_arr / float(cfg.capital), index=dates, name="nav")
    ret_s = nav_norm.pct_change().fillna(float(nav_norm.iloc[0] - 1.0) if len(nav_norm) > 0 else 0.0).rename("ret")
    nav_rmb = pd.Series(nav_arr, index=dates, name="nav_rmb")
    turn_s = pd.Series(turn_arr, index=dates, name="turnover")
    exp_s = pd.Series(exp_arr, index=dates, name="exposure")
    stock_exp_s = pd.Series(stock_exp_arr, index=dates, name="stock_exposure")
    def_exp_s = pd.Series(def_exp_arr, index=dates, name="def_exposure")

    daily_df = pd.DataFrame(
        {
            "nav": nav_norm,
            "ret": ret_s,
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
    daily_df.index.name = "date"

    stats = {
        "capital_rmb": cfg.capital,
        "final_nav_rmb": round(float(nav_arr[-1]), 2),
        "min_comm": cfg.min_comm,
        "slip_rt_bps": cfg.slip_rt_bps,
        "etf_slip_rt_bps": cfg.etf_slip_rt_bps,
        "extra_open_buy_slip_bps": cfg.extra_open_buy_slip_bps,
        "buy_trades": buy_trades,
        "sell_trades": sell_trades,
        "etf_trades": etf_trades,
        "total_comm_rmb": round(total_comm_rmb, 2),
        "total_stamp_rmb": round(total_stamp_rmb, 2),
        "total_fees_rmb": round(total_comm_rmb + total_stamp_rmb, 2),
        "total_slip_rmb": round(total_slip_rmb, 2),
        "limit_up_skips": limit_up_skips,
        "limit_down_locks": limit_down_locks,
        "star_lot_skips": star_lot_skips,
        "main_lot_skips": main_lot_skips,
        "delist_force_closes": delist_closes,
        "avg_n_pos": round(float(np.mean(n_pos_arr[1:])) if len(n_pos_arr) > 1 else float(n_pos_arr[0]), 2),
        "avg_cash_pct": round(float(np.mean(cash_ratio_arr) * 100.0), 2),
    }

    return {
        "nav": nav_norm,
        "ret": ret_s,
        "daily": daily_df,
        "stats": stats,
        "metrics_full": compute_metrics(nav_norm, turn_s, exp_s, stock_exposure=stock_exp_s),
        "metrics_is_2020_2022": compute_metrics(nav_norm, turn_s, exp_s, start="2020-01-02", end="2022-12-30", stock_exposure=stock_exp_s),
        "metrics_oos_2023_2026": compute_metrics(nav_norm, turn_s, exp_s, start="2023-01-03", end=eff_end_str, stock_exposure=stock_exp_s),
        "metrics_oos_from_2023": compute_metrics(nav_norm, turn_s, exp_s, start="2023-01-03", end=eff_end_str, stock_exposure=stock_exp_s),
    }
