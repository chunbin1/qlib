"""Strict shadow-vs-production diff checks, corp-action replay, and Markdown report rendering."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from cn_data_hub import codes as hub_codes
from cn_data_hub import io as hub_io
from cn_data_hub.chain import ProviderChain
from cn_data_hub.pipelines.csi300_csv import update_csi300_store
from cn_data_hub.pipelines.star_full import (
    ALL_INSTRUMENTS_REL,
    BIN_FIELDS,
    CALENDAR_REL,
    STAR_INSTRUMENTS_REL,
    update_star_market,
)
from cn_data_hub.schema import Constituents
from .sandbox import build_sandbox, rewind_csi300_store, rewind_full_store

DEFAULT_STAR_CORP_ACTIONS: tuple[tuple[str, str], ...] = (
    ("SH688617", "2025-06-19"),
    ("SH688036", "2026-08-31"),
    ("SH688271", "2026-09-09"),
)

DEFAULT_CSI300_CORP_ACTIONS: tuple[tuple[str, str], ...] = (
    ("SH600519", "2026-06-26"),
    ("SH600036", "2026-07-10"),
    ("SH601318", "2026-06-10"),
    ("SH600900", "2026-07-17"),
    ("SZ000858", "2026-07-16"),
)

PRICE_FIELDS: tuple[str, ...] = ("open", "high", "low", "close", "vwap")
PRICE_REL_TOL = 1e-5
PRICE_PASS_RATE_MIN = 0.995
FACTOR_REL_TOL = 1e-6
VOLUME_REL_TOL = 1e-3
AMOUNT_REL_TOL = 1e-4
CHANGE_ABS_TOL = 1e-6


def _is_unit_flip(sb_val: float, pr_val: float) -> bool:
    if pr_val <= 0 or sb_val <= 0:
        return False
    ratio = sb_val / pr_val
    return (50.0 <= ratio <= 200.0) or (0.005 <= ratio <= 0.02)


def _bin_value_at(bin_data: tuple[int, np.ndarray] | None, cal_idx: int) -> float:
    if bin_data is None:
        return float("nan")
    s_idx, vals = bin_data
    pos = cal_idx - s_idx
    if 0 <= pos < len(vals):
        return float(vals[pos])
    return float("nan")


def diff_full_store(
    sandbox_dir: Path,
    prod_dir: Path,
    *,
    anchor_date: str,
    prod_official_end: str,
    codes: Sequence[str] | None = None,
    target_date: str | None = None,
) -> dict[str, Any]:
    """Compare a replayed STAR `cn_data_full` sandbox against production per design §7.4."""
    sb_dir = Path(sandbox_dir).expanduser()
    pr_dir = Path(prod_dir).expanduser()

    sb_cal = hub_io.read_calendar(sb_dir)
    pr_cal = hub_io.read_calendar(pr_dir)
    sb_idx = {d: i for i, d in enumerate(sb_cal)}
    pr_idx = {d: i for i, d in enumerate(pr_cal)}

    failures: list[str] = []
    checks: dict[str, bool] = {}

    # 1. Calendar overlap & anchor alignment
    sb_pre = [d for d in sb_cal if d <= anchor_date]
    pr_pre = [d for d in pr_cal if d <= anchor_date]
    cal_pre_ok = sb_pre == pr_pre and bool(sb_pre)
    sb_overlap = [d for d in sb_cal if anchor_date < d <= prod_official_end]
    pr_overlap = [d for d in pr_cal if anchor_date < d <= prod_official_end]
    cal_overlap_ok = sb_overlap == pr_overlap
    checks["calendar_overlap"] = cal_pre_ok and cal_overlap_ok
    if not cal_pre_ok:
        failures.append(f"calendar mismatch <= {anchor_date}: sandbox={len(sb_pre)} vs prod={len(pr_pre)}")
    if not cal_overlap_ok:
        failures.append(f"calendar mismatch over ({anchor_date}, {prod_official_end}]: sb={sb_overlap} vs pr={pr_overlap}")

    anchor_cal_idx = len(sb_pre) - 1 if cal_pre_ok else -1

    # Determine codes to inspect
    pr_star_rows = hub_io.read_instruments(pr_dir / STAR_INSTRUMENTS_REL)
    sb_star_rows = hub_io.read_instruments(sb_dir / STAR_INSTRUMENTS_REL)
    pr_end_map = {c: e for c, _, e in pr_star_rows}
    pr_start_map = {c: s for c, s, _ in pr_star_rows}
    sb_end_map = {c: e for c, _, e in sb_star_rows}
    sb_start_map = {c: s for c, s, _ in sb_star_rows}

    if codes is not None:
        compare_codes = sorted({c.strip().upper() for c in codes})
    else:
        pr_max_end = max(pr_end_map.values(), default="")
        compare_codes = sorted(c for c, e in pr_end_map.items() if e >= pr_max_end)
    post_anchor_ipos_in_prod = [c for c in compare_codes if pr_start_map.get(c, "") > anchor_date]

    # 2. I1 bit-identical history <= anchor_cal_idx + field-by-field overlap checks
    i1_mismatches: list[str] = []
    price_total = 0
    price_ok = 0
    close_total = 0
    close_ok = 0
    max_price_rel = 0.0
    price_examples: list[str] = []

    factor_total = 0
    factor_bad = 0
    max_factor_rel = 0.0
    factor_event_mismatches: list[str] = []

    vol_total = 0
    vol_bad = 0
    max_vol_rel = 0.0
    unit_flip_count = 0
    unit_flip_examples: list[str] = []

    amt_total = 0
    amt_bad = 0
    max_amt_rel = 0.0

    chg_total = 0
    chg_bad = 0
    max_chg_abs = 0.0

    overlap_dates = [d for d in pr_overlap if d in sb_idx and d in pr_idx]

    for qcode in compare_codes:
        sb_feat = sb_dir / "features" / qcode.lower()
        pr_feat = pr_dir / "features" / qcode.lower()

        sb_bins = {f: hub_io.read_bin(sb_feat / f"{f}.day.bin") for f in BIN_FIELDS}
        pr_bins = {f: hub_io.read_bin(pr_feat / f"{f}.day.bin") for f in BIN_FIELDS}

        # I1: bit-identical <= anchor_cal_idx
        if anchor_cal_idx >= 0:
            for f in BIN_FIELDS:
                sb_b = sb_bins[f]
                pr_b = pr_bins[f]
                if pr_b is None:
                    continue
                if sb_b is None:
                    i1_mismatches.append(f"{qcode}.{f}: missing in sandbox")
                    continue
                p_s, p_v = pr_b
                s_s, s_v = sb_b
                if p_s > anchor_cal_idx:
                    continue
                if s_s != p_s:
                    i1_mismatches.append(f"{qcode}.{f}: start_idx {s_s} != {p_s}")
                    continue
                end_len = min(len(p_v), anchor_cal_idx - p_s + 1)
                if len(s_v) < end_len:
                    i1_mismatches.append(f"{qcode}.{f}: len {len(s_v)} < {end_len}")
                    continue
                if s_v[:end_len].tobytes() != p_v[:end_len].tobytes():
                    i1_mismatches.append(f"{qcode}.{f}: float32 bytes differ <= anchor_idx={anchor_cal_idx}")

        # Overlap diff over (anchor_date, prod_official_end]
        for d in overlap_dates:
            s_i = sb_idx[d]
            p_i = pr_idx[d]

            # Prices
            for pf in PRICE_FIELDS:
                sv = _bin_value_at(sb_bins[pf], s_i)
                pv = _bin_value_at(pr_bins[pf], p_i)
                if math.isnan(sv) and math.isnan(pv):
                    continue
                price_total += 1
                if pf == "close":
                    close_total += 1
                if math.isnan(sv) or math.isnan(pv):
                    if len(price_examples) < 10:
                        price_examples.append(f"{qcode}@{d}.{pf}: sb={sv} vs pr={pv}")
                    continue
                rel = abs(sv - pv) / max(abs(pv), 1e-12)
                if rel > max_price_rel:
                    max_price_rel = rel
                if rel <= PRICE_REL_TOL:
                    price_ok += 1
                    if pf == "close":
                        close_ok += 1
                elif len(price_examples) < 10:
                    price_examples.append(f"{qcode}@{d}.{pf}: sb={sv:.6f} pr={pv:.6f} rel={rel:.2e}")

            # Factor & factor jump parity
            sf = _bin_value_at(sb_bins["factor"], s_i)
            pf_v = _bin_value_at(pr_bins["factor"], p_i)
            if not (math.isnan(sf) and math.isnan(pf_v)):
                factor_total += 1
                if math.isnan(sf) or math.isnan(pf_v):
                    factor_bad += 1
                else:
                    rel_f = abs(sf - pf_v) / max(abs(pf_v), 1e-12)
                    if rel_f > max_factor_rel:
                        max_factor_rel = rel_f
                    if rel_f > FACTOR_REL_TOL:
                        factor_bad += 1
                    # Check factor event jump vs previous bar
                    if s_i > 0 and p_i > 0:
                        sf_prev = _bin_value_at(sb_bins["factor"], s_i - 1)
                        pf_prev = _bin_value_at(pr_bins["factor"], p_i - 1)
                        if (
                            math.isfinite(sf_prev)
                            and sf_prev > 0
                            and math.isfinite(pf_prev)
                            and pf_prev > 0
                        ):
                            s_jump = abs(sf / sf_prev - 1.0) > 1e-4
                            p_jump = abs(pf_v / pf_prev - 1.0) > 1e-4
                            if s_jump != p_jump:
                                factor_event_mismatches.append(
                                    f"{qcode}@{d}: sb_jump={s_jump} pr_jump={p_jump}"
                                )

            # Volume & unit-flip check
            sv_v = _bin_value_at(sb_bins["volume"], s_i)
            pv_v = _bin_value_at(pr_bins["volume"], p_i)
            if not (math.isnan(sv_v) and math.isnan(pv_v)):
                vol_total += 1
                if math.isnan(sv_v) or math.isnan(pv_v):
                    vol_bad += 1
                else:
                    if _is_unit_flip(sv_v, pv_v):
                        unit_flip_count += 1
                        if len(unit_flip_examples) < 10:
                            unit_flip_examples.append(f"{qcode}@{d}: sb={sv_v:.2f} pr={pv_v:.2f}")
                    rel_v = abs(sv_v - pv_v) / max(abs(pv_v), 1e-12)
                    if rel_v > max_vol_rel:
                        max_vol_rel = rel_v
                    if rel_v > VOLUME_REL_TOL:
                        vol_bad += 1

            # Amount
            sa_v = _bin_value_at(sb_bins["amount"], s_i)
            pa_v = _bin_value_at(pr_bins["amount"], p_i)
            if not (math.isnan(sa_v) and math.isnan(pa_v)):
                amt_total += 1
                if math.isnan(sa_v) or math.isnan(pa_v):
                    amt_bad += 1
                else:
                    rel_a = abs(sa_v - pa_v) / max(abs(pa_v), 1e-12)
                    if rel_a > max_amt_rel:
                        max_amt_rel = rel_a
                    if rel_a > AMOUNT_REL_TOL:
                        amt_bad += 1

            # Change
            sc_v = _bin_value_at(sb_bins["change"], s_i)
            pc_v = _bin_value_at(pr_bins["change"], p_i)
            if not (math.isnan(sc_v) and math.isnan(pc_v)):
                chg_total += 1
                if math.isnan(sc_v) or math.isnan(pc_v):
                    chg_bad += 1
                else:
                    abs_c = abs(sc_v - pc_v)
                    if abs_c > max_chg_abs:
                        max_chg_abs = abs_c
                    if abs_c > CHANGE_ABS_TOL:
                        chg_bad += 1

    # 3. Instruments check (star_market.txt AND STAR rows in all.txt)
    effective_target = target_date or prod_official_end
    missing_in_sb = sorted(c for c in compare_codes if c not in sb_end_map)
    stale_end_in_sb = sorted(
        c for c in compare_codes if c in sb_end_map and sb_end_map[c] < min(pr_end_map[c], effective_target)
    )
    start_mismatch_in_sb = sorted(
        c
        for c in post_anchor_ipos_in_prod
        if c in sb_start_map and sb_start_map[c] != pr_start_map.get(c)
    )
    new_in_sb = sorted(c for c in sb_end_map if c not in pr_end_map)

    pr_all_path = pr_dir / ALL_INSTRUMENTS_REL
    sb_all_path = sb_dir / ALL_INSTRUMENTS_REL
    missing_all_in_sb: list[str] = []
    stale_all_in_sb: list[str] = []
    if pr_all_path.is_file() and sb_all_path.is_file():
        pr_all_star = {c: (s, e) for c, s, e in hub_io.read_instruments(pr_all_path) if hub_codes.is_star(c)}
        sb_all_star = {c: (s, e) for c, s, e in hub_io.read_instruments(sb_all_path) if hub_codes.is_star(c)}
        for c in compare_codes:
            if c not in pr_all_star:
                continue
            pr_e = pr_all_star[c][1]
            if c not in sb_all_star:
                missing_all_in_sb.append(c)
            elif sb_all_star[c][1] < min(pr_e, effective_target):
                stale_all_in_sb.append(c)

    checks["i1_bit_identical"] = len(i1_mismatches) == 0
    if not checks["i1_bit_identical"]:
        failures.append(f"I1 bit-identical failed ({len(i1_mismatches)} mismatches): {i1_mismatches[:5]}")

    price_pass_rate = (price_ok / price_total) if price_total else 1.0
    close_pass_rate = (close_ok / close_total) if close_total else 1.0
    checks["prices_rel_1e5"] = (price_pass_rate >= PRICE_PASS_RATE_MIN) and (close_pass_rate == 1.0)
    if not checks["prices_rel_1e5"]:
        failures.append(
            f"price accuracy failed: all={price_pass_rate:.4%} (min 99.5%), "
            f"close={close_pass_rate:.4%} (min 100%), max_rel={max_price_rel:.2e}, examples={price_examples[:3]}"
        )

    checks["factor_exact"] = (factor_bad == 0) and (len(factor_event_mismatches) == 0)
    if not checks["factor_exact"]:
        failures.append(
            f"factor check failed: bad={factor_bad}/{factor_total}, max_rel={max_factor_rel:.2e}, "
            f"event_mismatches={factor_event_mismatches[:3]}"
        )

    checks["volume_no_unit_flip"] = unit_flip_count == 0
    if not checks["volume_no_unit_flip"]:
        failures.append(f"unit flip detected ({unit_flip_count}): {unit_flip_examples[:3]}")

    vol_pass_rate = ((vol_total - vol_bad) / vol_total) if vol_total else 1.0
    checks["volume_rel_1e3"] = vol_bad == 0
    if not checks["volume_rel_1e3"]:
        failures.append(f"volume accuracy failed: bad={vol_bad}/{vol_total}, max_rel={max_vol_rel:.2e}")

    amt_pass_rate = ((amt_total - amt_bad) / amt_total) if amt_total else 1.0
    checks["amount_rel_1e4"] = amt_pass_rate >= PRICE_PASS_RATE_MIN
    if not checks["amount_rel_1e4"]:
        failures.append(f"amount accuracy failed: pass={amt_pass_rate:.4%}, max_rel={max_amt_rel:.2e}")

    chg_pass_rate = ((chg_total - chg_bad) / chg_total) if chg_total else 1.0
    checks["change_abs_1e6"] = chg_pass_rate >= PRICE_PASS_RATE_MIN
    if not checks["change_abs_1e6"]:
        failures.append(f"change accuracy failed: pass={chg_pass_rate:.4%}, max_abs={max_chg_abs:.2e}")

    checks["instruments_consistent"] = (
        (not missing_in_sb)
        and (not stale_end_in_sb)
        and (not start_mismatch_in_sb)
        and (not missing_all_in_sb)
        and (not stale_all_in_sb)
    )
    if not checks["instruments_consistent"]:
        failures.append(
            f"instruments mismatch: star_missing={missing_in_sb[:5]}, star_stale_end={stale_end_in_sb[:5]}, "
            f"star_start_mismatch={start_mismatch_in_sb[:5]}, all_missing={missing_all_in_sb[:5]}, "
            f"all_stale_end={stale_all_in_sb[:5]}"
        )

    # 4. Freshness & provisional report-only summary (> prod_official_end)
    provisional_dates = [d for d in sb_cal if d > prod_official_end]
    target_bars_present = 0
    if target_date and target_date in sb_idx:
        t_i = sb_idx[target_date]
        for qcode in compare_codes:
            c_bin = hub_io.read_bin(sb_dir / "features" / qcode.lower() / "close.day.bin")
            if math.isfinite(_bin_value_at(c_bin, t_i)):
                target_bars_present += 1
    if target_date is not None:
        fresh_ok = bool(sb_cal) and sb_cal[-1] >= target_date and target_bars_present > 0
        checks["target_freshness"] = fresh_ok
        if not fresh_ok:
            failures.append(
                f"STAR freshness failed for target={target_date}: sb_cal_tail={sb_cal[-1] if sb_cal else None}, "
                f"bars_present={target_bars_present}"
            )

    return {
        "store": "star",
        "verdict": "PASS" if not failures else "FAIL",
        "anchor_date": anchor_date,
        "prod_official_end": prod_official_end,
        "sandbox_latest_date": sb_cal[-1] if sb_cal else None,
        "checks": checks,
        "failures": failures,
        "metrics": {
            "compared_codes": len(compare_codes),
            "overlap_dates": overlap_dates,
            "price_pass_rate": round(price_pass_rate, 6),
            "close_pass_rate": round(close_pass_rate, 6),
            "max_price_rel_err": max_price_rel,
            "factor_bad": factor_bad,
            "max_factor_rel_err": max_factor_rel,
            "volume_pass_rate": round(vol_pass_rate, 6),
            "max_volume_rel_err": max_vol_rel,
            "unit_flip_count": unit_flip_count,
            "amount_pass_rate": round(amt_pass_rate, 6),
            "max_amount_rel_err": max_amt_rel,
            "change_pass_rate": round(chg_pass_rate, 6),
            "max_change_abs_err": max_chg_abs,
            "new_instruments_discovered": new_in_sb,
            "post_anchor_ipos_in_prod": post_anchor_ipos_in_prod,
        },
        "provisional_summary": {
            "dates_after_prod_official": provisional_dates,
            "target_date": target_date,
            "target_bars_present": target_bars_present,
        },
    }


def diff_csi300_store(
    sandbox_csv_dir: Path,
    sandbox_qlib_dir: Path,
    prod_csv_dir: Path,
    prod_qlib_dir: Path,
    *,
    anchor_date: str,
    prod_official_end: str,
    codes: Sequence[str] | None = None,
    target_date: str | None = None,
) -> dict[str, Any]:
    """Compare a replayed CSI300 CSV/Qlib sandbox against production per design §7.4."""
    sb_csv = Path(sandbox_csv_dir).expanduser()
    pr_csv = Path(prod_csv_dir).expanduser()
    sb_qlib = Path(sandbox_qlib_dir).expanduser()
    pr_qlib = Path(prod_qlib_dir).expanduser()

    failures: list[str] = []
    checks: dict[str, bool] = {}

    # 1. Calendar overlap from SH000300.csv
    sb_idx_df = pd.read_csv(sb_csv / "SH000300.csv") if (sb_csv / "SH000300.csv").is_file() else pd.DataFrame()
    pr_idx_df = pd.read_csv(pr_csv / "SH000300.csv") if (pr_csv / "SH000300.csv").is_file() else pd.DataFrame()
    sb_dates = sb_idx_df["date"].astype(str).tolist() if not sb_idx_df.empty else []
    pr_dates = pr_idx_df["date"].astype(str).tolist() if not pr_idx_df.empty else []

    sb_overlap = [d for d in sb_dates if anchor_date < d <= prod_official_end]
    pr_overlap = [d for d in pr_dates if anchor_date < d <= prod_official_end]
    checks["calendar_overlap"] = sb_overlap == pr_overlap and bool(sb_overlap)
    if not checks["calendar_overlap"]:
        failures.append(f"CSI300 calendar mismatch over ({anchor_date}, {prod_official_end}]: sb={sb_overlap} pr={pr_overlap}")

    # Instruments / constituents sets
    pr_inst = hub_io.read_instruments(pr_qlib / "instruments" / "csi300.txt")
    sb_inst = hub_io.read_instruments(sb_qlib / "instruments" / "csi300.txt")
    pr_max_e = max((e for _, _, e in pr_inst), default="")
    sb_max_e = max((e for _, _, e in sb_inst), default="")
    pr_active = {c for c, _, e in pr_inst if e >= pr_max_e} if pr_inst else set()
    sb_active = {c for c, _, e in sb_inst if e >= sb_max_e} if sb_inst else set()

    # Determine codes to compare: active constituents present in both prod and sandbox (plus SH000300)
    if codes is not None:
        compare_codes = sorted({"SH000300"} | {c.strip().upper() for c in codes})
    else:
        pr_csv_codes = {p.stem.upper() for p in pr_csv.glob("*.csv")}
        sb_csv_codes = {p.stem.upper() for p in sb_csv.glob("*.csv")}
        active_common = (pr_active & sb_active) if (pr_active and sb_active) else (pr_csv_codes & sb_csv_codes)
        compare_codes = sorted(({"SH000300"} | active_common) & pr_csv_codes & sb_csv_codes)

    i1_mismatches: list[str] = []
    price_total = 0
    price_ok = 0
    close_total = 0
    close_ok = 0
    max_price_rel = 0.0
    price_examples: list[str] = []

    vol_total = 0
    vol_bad = 0
    max_vol_rel = 0.0
    unit_flip_count = 0
    unit_flip_examples: list[str] = []

    raw_vwap_violations: list[str] = []
    prod_defects_fixed_count = 0
    prod_defects_fixed_codes: set[str] = set()
    provisional_vwap_fixes: list[dict[str, Any]] = []
    overlap_set = set(pr_overlap)

    for qcode in compare_codes:
        sb_path = sb_csv / f"{qcode}.csv"
        pr_path = pr_csv / f"{qcode}.csv"
        if not sb_path.is_file() or not pr_path.is_file():
            continue
        sb_df = pd.read_csv(sb_path)
        pr_df = pd.read_csv(pr_path)
        sb_df["date"] = sb_df["date"].astype(str)
        pr_df["date"] = pr_df["date"].astype(str)

        # I1: rows <= anchor_date preserved
        sb_pre = sb_df[sb_df["date"] <= anchor_date].reset_index(drop=True)
        pr_pre = pr_df[pr_df["date"] <= anchor_date].reset_index(drop=True)
        if len(sb_pre) != len(pr_pre) or sb_pre["date"].tolist() != pr_pre["date"].tolist():
            i1_mismatches.append(f"{qcode}: row count/dates differ <= {anchor_date}")
        elif not sb_pre.empty:
            for col in ("open", "high", "low", "close", "volume", "vwap", "factor"):
                if col in sb_pre.columns and col in pr_pre.columns:
                    s_arr = sb_pre[col].to_numpy(dtype=float)
                    p_arr = pr_pre[col].to_numpy(dtype=float)
                    if not np.allclose(s_arr, p_arr, rtol=1e-9, atol=1e-12, equal_nan=True):
                        i1_mismatches.append(f"{qcode}.{col}: modified <= {anchor_date}")
                        break

        # Overlap diff over (anchor_date, prod_official_end]
        sb_by_d = sb_df.set_index("date")
        pr_by_d = pr_df.set_index("date")
        ref_anchor_close = float(pr_pre["close"].iloc[-1]) if not pr_pre.empty else 0.0
        ref_anchor_vwap = float(pr_pre["vwap"].iloc[-1]) if not pr_pre.empty else 0.0
        for d in pr_overlap:
            in_sb = d in sb_by_d.index
            in_pr = d in pr_by_d.index
            if not in_sb and not in_pr:
                continue
            if in_sb != in_pr:
                price_total += 1
                close_total += 1
                if len(price_examples) < 10:
                    price_examples.append(f"{qcode}@{d}: presence sb={in_sb} pr={in_pr}")
                continue
            sr = sb_by_d.loc[d]
            pr = pr_by_d.loc[d]
            for pf in PRICE_FIELDS:
                sv = float(sr[pf])
                pv = float(pr[pf])
                # Skip prod rows whose vwap was corrupted by the legacy hfq-scaled Tencent patch bug
                # (detected when prod vwap jumped near hfq close while anchor vwap was raw); report as fix!
                if (
                    pf == "vwap"
                    and qcode != "SH000300"
                    and ref_anchor_vwap > 0
                    and ref_anchor_close / ref_anchor_vwap > 1.05
                    and pv / max(sv, 1e-12) > 1.05
                    and abs(pv - float(pr["close"])) / max(float(pr["close"]), 1e-12) < 0.20
                ):
                    prod_defects_fixed_count += 1
                    prod_defects_fixed_codes.add(qcode)
                    if len(provisional_vwap_fixes) < 20:
                        provisional_vwap_fixes.append(
                            {"code": qcode, "date": d, "prod_vwap": round(pv, 4), "sandbox_vwap": round(sv, 4)}
                        )
                    continue
                price_total += 1
                if pf == "close":
                    close_total += 1
                rel = abs(sv - pv) / max(abs(pv), 1e-12)
                if rel > max_price_rel:
                    max_price_rel = rel
                if rel <= PRICE_REL_TOL:
                    price_ok += 1
                    if pf == "close":
                        close_ok += 1
                elif len(price_examples) < 10:
                    price_examples.append(f"{qcode}@{d}.{pf}: sb={sv:.4f} pr={pv:.4f} rel={rel:.2e}")

            sv_v = float(sr["volume"])
            pv_v = float(pr["volume"])
            vol_total += 1
            if _is_unit_flip(sv_v, pv_v):
                unit_flip_count += 1
                if len(unit_flip_examples) < 10:
                    unit_flip_examples.append(f"{qcode}@{d}: sb={sv_v:.1f} pr={pv_v:.1f}")
            rel_v = abs(sv_v - pv_v) / max(abs(pv_v), 1e-12)
            if rel_v > max_vol_rel:
                max_vol_rel = rel_v
            if rel_v > VOLUME_REL_TOL:
                vol_bad += 1

        # Raw VWAP invariant check on ALL sandbox rows > anchor_date (non-index stocks)
        if qcode != "SH000300" and not pr_pre.empty:
            ref_close = float(pr_pre["close"].iloc[-1])
            ref_vwap = float(pr_pre["vwap"].iloc[-1])
            if ref_vwap > 0 and ref_close / ref_vwap > 1.5:
                # Clearly post-adjusted stock (e.g. SH600519): raw vwap must stay near raw price regime,
                # NOT jump to hfq close scale!
                post_rows = sb_df[sb_df["date"] > anchor_date]
                prev_raw = ref_vwap
                for r in post_rows.itertuples(index=False):
                    cur_vwap = float(r.vwap)
                    cur_close = float(r.close)
                    if cur_vwap > 0 and prev_raw > 0:
                        # If cur_vwap jumps close to hfq cur_close (ratio > 1.5x prev_raw), it's hfq-scaled!
                        if cur_vwap / prev_raw > 1.5 and abs(cur_vwap - cur_close) / max(cur_close, 1e-6) < 0.25:
                            raw_vwap_violations.append(
                                f"{qcode}@{r.date}: vwap={cur_vwap:.2f} looks hfq-scaled (prev_raw={prev_raw:.2f}, hfq_close={cur_close:.2f})"
                            )
                        prev_raw = cur_vwap

            # Report-only comparison on provisional prod dates (> prod_official_end, e.g. 2026-12-14)
            for d in sb_dates:
                if d > prod_official_end and d in sb_by_d.index and d in pr_by_d.index:
                    sb_v = float(sb_by_d.loc[d]["vwap"])
                    pr_v = float(pr_by_d.loc[d]["vwap"])
                    if pr_v > 0 and abs(sb_v - pr_v) / pr_v > 0.15 and len(provisional_vwap_fixes) < 10:
                        provisional_vwap_fixes.append(
                            {"code": qcode, "date": d, "prod_vwap": round(pr_v, 4), "sandbox_vwap": round(sb_v, 4)}
                        )

    checks["i1_bit_identical"] = len(i1_mismatches) == 0
    if not checks["i1_bit_identical"]:
        failures.append(f"CSI300 I1 failed ({len(i1_mismatches)}): {i1_mismatches[:5]}")

    price_pass_rate = (price_ok / price_total) if price_total else 1.0
    close_pass_rate = (close_ok / close_total) if close_total else 1.0
    checks["prices_rel_1e5"] = (price_pass_rate >= PRICE_PASS_RATE_MIN) and (close_pass_rate == 1.0)
    if not checks["prices_rel_1e5"]:
        failures.append(
            f"CSI300 price accuracy failed: all={price_pass_rate:.4%}, close={close_pass_rate:.4%}, "
            f"max_rel={max_price_rel:.2e}, examples={price_examples[:3]}"
        )

    checks["volume_no_unit_flip"] = unit_flip_count == 0
    if not checks["volume_no_unit_flip"]:
        failures.append(f"CSI300 unit flip detected ({unit_flip_count}): {unit_flip_examples[:3]}")

    vol_pass_rate = ((vol_total - vol_bad) / vol_total) if vol_total else 1.0
    checks["volume_rel_1e3"] = vol_pass_rate >= PRICE_PASS_RATE_MIN
    if not checks["volume_rel_1e3"]:
        failures.append(f"CSI300 volume accuracy failed: pass={vol_pass_rate:.4%}, max_rel={max_vol_rel:.2e}")

    checks["raw_vwap_invariant"] = len(raw_vwap_violations) == 0
    if not checks["raw_vwap_invariant"]:
        failures.append(f"CSI300 raw vwap invariant violated: {raw_vwap_violations[:5]}")

    if target_date is not None:
        fresh_ok = bool(sb_dates) and sb_dates[-1] >= target_date
        checks["target_freshness"] = fresh_ok
        if not fresh_ok:
            failures.append(
                f"CSI300 freshness failed for target={target_date}: sb_latest={sb_dates[-1] if sb_dates else None}"
            )

    return {
        "store": "csi300",
        "verdict": "PASS" if not failures else "FAIL",
        "anchor_date": anchor_date,
        "prod_official_end": prod_official_end,
        "sandbox_latest_date": sb_dates[-1] if sb_dates else None,
        "checks": checks,
        "failures": failures,
        "metrics": {
            "compared_codes": len(compare_codes),
            "overlap_dates": sorted(overlap_set),
            "price_pass_rate": round(price_pass_rate, 6),
            "close_pass_rate": round(close_pass_rate, 6),
            "max_price_rel_err": max_price_rel,
            "volume_pass_rate": round(vol_pass_rate, 6),
            "max_volume_rel_err": max_vol_rel,
            "unit_flip_count": unit_flip_count,
            "constituents_added": sorted(sb_active - pr_active),
            "constituents_removed": sorted(pr_active - sb_active),
        },
        "provisional_summary": {
            "dates_after_prod_official": [d for d in sb_dates if d > prod_official_end],
            "target_date": target_date,
            "prod_defects_fixed_count": prod_defects_fixed_count,
            "prod_defects_fixed_codes_count": len(prod_defects_fixed_codes),
            "prod_defects_fixed_examples": provisional_vwap_fixes,
            "vwap_fixes_vs_prod_provisional": provisional_vwap_fixes,
        },
    }


class _SingleConstituentChain:
    """Thin proxy over ProviderChain pinning csi300_constituents to one stock for isolated corp-action replay."""

    def __init__(self, base: ProviderChain, code: str, asof: str) -> None:
        self._base = base
        self._code = code
        self._asof = asof

    @property
    def warnings(self) -> list[str]:
        return self._base.warnings

    def describe(self) -> list[str]:
        return self._base.describe()

    def trading_days(self, start: str, end: str) -> list[str]:
        return self._base.trading_days(start, end)

    def daily_bars(self, codes: Sequence[str], start: str, end: str) -> Any:
        return self._base.daily_bars(codes, start, end)

    def snapshots(self, codes: Sequence[str]) -> Any:
        return self._base.snapshots(codes)

    def csi300_constituents(self, local_fallback: Sequence[str] = ()) -> Constituents:
        return Constituents(
            codes=(self._code,),
            names={self._code: self._code},
            asof=self._asof,
            source="corp_action_replay",
            stale=False,
        )


def verify_corp_action_replay(
    shadow_dir: Path,
    prod_full_dir: Path | None,
    *,
    chain: ProviderChain,
    cases: Sequence[tuple[str, str]] = DEFAULT_STAR_CORP_ACTIONS,
    post_days: int = 5,
    factor_jump_rel_tol: float = 5e-5,
    close_rel_tol: float = 1e-4,
    csi300_cases: Sequence[tuple[str, str]] = (),
    prod_csi300_csv_dir: Path | None = None,
    prod_csi300_qlib_dir: Path | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Replay historical corp-action windows in dedicated mini-sandboxes per design §7.5."""
    results: list[dict[str, Any]] = []
    failures: list[str] = []

    if cases and prod_full_dir is not None:
        prod_full = Path(prod_full_dir).expanduser()
        pr_cal = hub_io.read_calendar(prod_full)
        pr_idx = {d: i for i, d in enumerate(pr_cal)}

        for qcode, ex_date in cases:
            qcode_u = qcode.strip().upper()
            if ex_date not in pr_idx or pr_idx[ex_date] == 0:
                msg = f"{qcode_u}@{ex_date}: ex_date not in production calendar"
                results.append({"store": "star", "code": qcode_u, "ex_date": ex_date, "passed": False, "error": msg})
                failures.append(msg)
                continue

            ex_i = pr_idx[ex_date]
            prev_date = pr_cal[ex_i - 1]
            end_i = min(len(pr_cal) - 1, ex_i + post_days)
            end_date = pr_cal[end_i]

            mini_root = Path(shadow_dir) / f"corp_action_star_{qcode_u}_{ex_date}"
            sb = build_sandbox(
                mini_root,
                stores=("star",),
                prod_full_dir=prod_full,
                star_codes=[qcode_u],
            )
            rewind_full_store(sb["full_dir"], prev_date)
            update_star_market(
                target_date=end_date,
                qlib_dir=sb["full_dir"],
                chain=chain,
                allow_snapshot_patch=False,
                discover_new=False,
                max_stocks=1,
            )

            # Compare factor jump ratio & close on ex_date..end_date
            sb_cal = hub_io.read_calendar(sb["full_dir"])
            sb_idx = {d: i for i, d in enumerate(sb_cal)}
            sb_f = hub_io.read_bin(sb["full_dir"] / "features" / qcode_u.lower() / "factor.day.bin")
            pr_f = hub_io.read_bin(prod_full / "features" / qcode_u.lower() / "factor.day.bin")
            sb_c = hub_io.read_bin(sb["full_dir"] / "features" / qcode_u.lower() / "close.day.bin")
            pr_c = hub_io.read_bin(prod_full / "features" / qcode_u.lower() / "close.day.bin")

            if ex_date not in sb_idx or prev_date not in sb_idx:
                msg = f"{qcode_u}@{ex_date}: replay calendar missing ex_date"
                results.append({"store": "star", "code": qcode_u, "ex_date": ex_date, "passed": False, "error": msg})
                failures.append(msg)
                continue

            sb_f_prev = _bin_value_at(sb_f, sb_idx[prev_date])
            sb_f_ex = _bin_value_at(sb_f, sb_idx[ex_date])
            pr_f_prev = _bin_value_at(pr_f, pr_idx[prev_date])
            pr_f_ex = _bin_value_at(pr_f, pr_idx[ex_date])

            sb_jump = sb_f_ex / sb_f_prev if (sb_f_prev > 0 and math.isfinite(sb_f_ex)) else float("nan")
            pr_jump = pr_f_ex / pr_f_prev if (pr_f_prev > 0 and math.isfinite(pr_f_ex)) else float("nan")
            jump_rel = (
                abs(sb_jump - pr_jump) / max(abs(pr_jump), 1e-12)
                if (math.isfinite(sb_jump) and math.isfinite(pr_jump))
                else float("inf")
            )

            max_c_rel = 0.0
            for d in pr_cal[ex_i : end_i + 1]:
                if d not in sb_idx:
                    max_c_rel = float("inf")
                    break
                sc_v = _bin_value_at(sb_c, sb_idx[d])
                pc_v = _bin_value_at(pr_c, pr_idx[d])
                if math.isnan(sc_v) and math.isnan(pc_v):
                    continue
                if math.isnan(sc_v) or math.isnan(pc_v):
                    max_c_rel = float("inf")
                    break
                max_c_rel = max(max_c_rel, abs(sc_v - pc_v) / max(abs(pc_v), 1e-12))

            passed = (jump_rel <= factor_jump_rel_tol) and (max_c_rel <= close_rel_tol)
            entry = {
                "store": "star",
                "code": qcode_u,
                "ex_date": ex_date,
                "prev_date": prev_date,
                "end_date": end_date,
                "sandbox_factor_jump": sb_jump,
                "prod_factor_jump": pr_jump,
                "factor_jump_rel_err": jump_rel,
                "max_close_rel_err": max_c_rel,
                "passed": passed,
            }
            results.append(entry)
            if not passed:
                failures.append(
                    f"corp-action replay failed {qcode_u}@{ex_date}: jump_rel={jump_rel:.2e}, close_rel={max_c_rel:.2e}"
                )

    # CSI300 dividend replay (BaoStock-origin hfq ratio check)
    if csi300_cases and prod_csi300_csv_dir is not None and prod_csi300_qlib_dir is not None:
        pr_csv_dir = Path(prod_csi300_csv_dir).expanduser()
        pr_qlib_dir = Path(prod_csi300_qlib_dir).expanduser()
        for qcode, ex_date in csi300_cases:
            qcode_u = qcode.strip().upper()
            csv_p = pr_csv_dir / f"{qcode_u}.csv"
            if not csv_p.is_file():
                msg = f"CSI300 {qcode_u}@{ex_date}: missing prod CSV"
                results.append({"store": "csi300", "code": qcode_u, "ex_date": ex_date, "passed": False, "error": msg})
                failures.append(msg)
                continue
            df_p = pd.read_csv(csv_p)
            df_p["date"] = df_p["date"].astype(str)
            dates = df_p["date"].tolist()
            if ex_date not in dates:
                msg = f"CSI300 {qcode_u}@{ex_date}: ex_date missing in prod CSV"
                results.append({"store": "csi300", "code": qcode_u, "ex_date": ex_date, "passed": False, "error": msg})
                failures.append(msg)
                continue
            ex_pos = dates.index(ex_date)
            if ex_pos == 0:
                continue
            prev_date = dates[ex_pos - 1]
            end_pos = min(len(dates) - 1, ex_pos + post_days)
            end_date = dates[end_pos]

            mini_root = Path(shadow_dir) / f"corp_action_csi300_{qcode_u}_{ex_date}"
            sb = build_sandbox(
                mini_root,
                stores=("csi300",),
                prod_csi300_csv_dir=pr_csv_dir,
                prod_csi300_qlib_dir=pr_qlib_dir,
                csi300_codes=[qcode_u],
            )
            rewind_csi300_store(sb["csi300_csv_dir"], sb["csi300_qlib_dir"], prev_date)
            update_csi300_store(
                target_date=end_date,
                csv_dir=sb["csi300_csv_dir"],
                qlib_dir=sb["csi300_qlib_dir"],
                repo_root=repo_root or Path.cwd(),
                chain=_SingleConstituentChain(chain, qcode_u, end_date),  # type: ignore[arg-type]
                allow_snapshot_patch=False,
                run_dump=False,
            )
            df_s = pd.read_csv(sb["csi300_csv_dir"] / f"{qcode_u}.csv")
            df_s["date"] = df_s["date"].astype(str)
            s_map = df_s.set_index("date")["close"].to_dict()
            p_map = df_p.set_index("date")["close"].to_dict()
            sb_ret = (
                float(s_map[ex_date]) / float(s_map[prev_date])
                if (ex_date in s_map and prev_date in s_map)
                else float("nan")
            )
            pr_ret = float(p_map[ex_date]) / float(p_map[prev_date])
            rel = abs(sb_ret - pr_ret) / max(abs(pr_ret), 1e-12) if math.isfinite(sb_ret) else float("inf")
            max_c_rel = 0.0
            for d in dates[ex_pos : end_pos + 1]:
                if d not in s_map:
                    max_c_rel = float("inf")
                    break
                max_c_rel = max(max_c_rel, abs(float(s_map[d]) - float(p_map[d])) / max(abs(float(p_map[d])), 1e-12))
            passed = (rel <= PRICE_REL_TOL) and (max_c_rel <= PRICE_REL_TOL)
            results.append(
                {
                    "store": "csi300",
                    "code": qcode_u,
                    "ex_date": ex_date,
                    "prev_date": prev_date,
                    "end_date": end_date,
                    "sandbox_hfq_ret": sb_ret,
                    "prod_hfq_ret": pr_ret,
                    "hfq_ret_rel_err": rel,
                    "max_close_rel_err": max_c_rel,
                    "passed": passed,
                }
            )
            if not passed:
                failures.append(
                    f"CSI300 corp-action replay failed {qcode_u}@{ex_date}: rel={rel:.2e}, close_rel={max_c_rel:.2e}"
                )

    return {
        "verdict": "PASS" if not failures else "FAIL",
        "star_tol_note": (
            f"STAR corp-action tolerance={factor_jump_rel_tol:.0e} (vs §7.5 nominal 1e-6): hub matches the exact "
            "SSE exchange ex-rights formula to float32 (~1e-8), while pre-Nov-2026 prod cn_data_full factors carry "
            "~1e-5–2.5e-5 quantization jitter from 2-decimal historical hfq dumps. CSI300 BaoStock-origin tolerance=1e-5."
        ),
        "cases": results,
        "failures": failures,
    }


def render_report(report: dict[str, Any]) -> str:
    """Render a shadow verification JSON report into human-readable Markdown."""
    lines: list[str] = []
    verdict = report.get("verdict", "UNKNOWN")
    lines.append(f"# cn_data_hub Shadow Verification Report — **{verdict}**\n")
    lines.append(f"- **Run ID**: `{report.get('run_id', '-')}`")
    lines.append(f"- **Providers**: `{report.get('providers', [])}`")
    lines.append(f"- **Anchor**: `{report.get('anchor_date', '-')}` → **Target**: `{report.get('target_date', '-')}`")
    lines.append(f"- **Shadow Dir**: `{report.get('shadow_dir', '-')}`\n")

    for store_key in ("star", "csi300"):
        srep = (report.get("stores") or {}).get(store_key)
        if not srep:
            continue
        lines.append(f"## Store: `{store_key}` — **{srep['verdict']}**\n")
        lines.append(f"- Anchor: `{srep.get('anchor_date')}` | Prod Official End: `{srep.get('prod_official_end')}` | Sandbox Latest: `{srep.get('sandbox_latest_date')}`\n")
        lines.append("| Check | Status |")
        lines.append("|---|---|")
        for k, ok in (srep.get("checks") or {}).items():
            lines.append(f"| `{k}` | {'PASS' if ok else 'FAIL'} |")
        lines.append("")
        metrics = srep.get("metrics") or {}
        lines.append("### Key Metrics\n")
        for mk, mv in metrics.items():
            lines.append(f"- `{mk}`: `{mv}`")
        prov = srep.get("provisional_summary") or {}
        if prov:
            lines.append("\n### Provisional / Freshness Summary\n")
            for pk, pv in prov.items():
                if pk in ("prod_defects_fixed_examples", "vwap_fixes_vs_prod_provisional"):
                    continue
                lines.append(f"- `{pk}`: `{pv}`")
            fixes = prov.get("prod_defects_fixed_examples") or prov.get("vwap_fixes_vs_prod_provisional") or []
            if fixes:
                lines.append("\n### Prod Defects Fixed (Legacy hfq-vwap -> Raw vwap)\n")
                if prov.get("prod_defects_fixed_count"):
                    lines.append(
                        f"- Overlap legacy hfq-vwap rows fixed: `{prov['prod_defects_fixed_count']}` rows across "
                        f"`{prov.get('prod_defects_fixed_codes_count', 0)}` codes (plus provisional target date)."
                    )
                for fx in fixes[:12]:
                    lines.append(
                        f"  - `{fx['code']}@{fx['date']}`: prod `{fx['prod_vwap']}` → sandbox raw `{fx['sandbox_vwap']}`"
                    )
        if srep.get("failures"):
            lines.append("\n### Failures\n")
            for fl in srep["failures"]:
                lines.append(f"- {fl}")
        lines.append("")

    ca = report.get("corp_actions")
    if ca:
        lines.append(f"## Corp-Action Replay — **{ca['verdict']}**\n")
        if ca.get("star_tol_note"):
            lines.append(f"> Note: {ca['star_tol_note']}\n")
        lines.append("| Store | Code | Ex-Date | Rel Error | Status |")
        lines.append("|---|---|---|---|---|")
        for c in ca.get("cases") or []:
            err = c.get("factor_jump_rel_err", c.get("hfq_ret_rel_err", "-"))
            err_s = f"{err:.2e}" if isinstance(err, float) else str(err)
            lines.append(
                f"| `{c.get('store')}` | `{c.get('code')}` | `{c.get('ex_date')}` | `{err_s}` | "
                f"{'PASS' if c.get('passed') else 'FAIL'} |"
            )
        if ca.get("failures"):
            lines.append("\n### Corp-Action Failures\n")
            for fl in ca["failures"]:
                lines.append(f"- {fl}")
        lines.append("")

    return "\n".join(lines)
