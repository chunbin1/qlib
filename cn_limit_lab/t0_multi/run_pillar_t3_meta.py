"""Pillar T3 — Unified Regular-Account Multi-Pillar Strategy (`CN Spot-Centurion`, 25w & 50w RMB).

Unifies ALL FOUR verified A-share QMT `STOCK` cash-account pillars (`0` options, `0` margin!):
  1. **Pillar P1 — Micro-Cap Alpha (`@micro-limit` #38/#39 FULL PASS)**:
     - `Micro_M1_Focal_Untimed` (`final_focal_twostage_ms_untimed_25w_min5_1xslip.parquet`)
     - `Micro_M1_Focal_ETFSleeve` (`final_focal_twostage_ms_etfsleeve_{25w,50w}_{min5,mian5}_1xslip.parquet`)
     - `Micro_R1_PureRuleK6_ETFSleeve` (`final_pure_rule_k6_etfsleeve_{25w,50w}_{min5,mian5}_1xslip.parquet`, 100% Zero-ML)
  2. **Pillar P2 — Sector-Mainline & 20cm Catalyst (`@catalyst` #45 + Verified CSI300/STAR)**:
     - `Cat_C1_PureRule_Dual20_3y` (`nav_c1_purerule_dual20_3y_{25w,50w}_{1x_30bps,2x_60bps}.parquet`, 100% Zero-ML)
     - `Cat_C2_ColabML_Dual20_3y` (`nav_c2_colabml_dual20_3y_{25w,50w}_{1x_30bps,2x_60bps}.parquet`, 14-fold L4 GPU)
     - `Cat_C3_STAR_K6_OOS` (`nav_c3_star_k6_catalyst_thermometer_goldnasdaq_{25w,50w}_{1x_30bps,2x_60bps}.parquet`, 0% micro overlap, strictly NaN pre-2023)
     - `Base_CSI300_V3V1` (`outputs/daily_picks/backtest_summary.json`, 0% micro overlap, 2020-2026)
  3. **Pillar P3 — Survivor-Bias-Free Convertible Bond `T+0` (`@t0-multi` #16/#17 PASS)**:
     - `T1_CB_CreditClean_Val165` (`DL_CreditClean_Val165_P138__K8_B16_R5_Full`, 985 CBs, `0` stamp duty, 10-bond lots)
     - `T1_CB_Winner_MA40` (`DL_CreditClean_Val165_P138__K10_B20_R10_MA40`)
  4. **Pillar P4 — Cross-Asset Macro/Global `T+0` ETFs (`@t0-multi` #16/#17 PASS)**:
     - `T2_CoreMacro5_ETF` (`CoreMacro_5__K2_S40_E20_SW30_Cash`: Gold `518880`, Nasdaq `513100`, S&P500 `513500`, HK Tech `513180`, 10Y Treasury `511260` — `0` stamp duty, 100-unit lots)

Anti-Leakage & Gatekeeper Enforcement:
  - **Strictly Causal Shift (`exec_lag_bars=2`, ZERO `.bfill()`)**: Any meta-signal computed at `Close[t-2]` executes
    during day `t-1` and earns Close-to-Close `ret[t]` (`[Close[t-1] -> Close[t]]`), guaranteeing ZERO seconds of
    `[Close[t-2] -> Open[t-1]]` overnight-gap leakage!
  - **Explicit Inter-Pillar Switch Costs**: Deducts asset-class-specific one-way friction (`Stock: 16.1bp buy / 21.1bp sell (+ min5)` at `1x`, `31.1bp / 36.1bp` at `2x`; `CB: 9.1bp` at `1x`, `17.1bp` at `2x`; `ETF: 6.1bp` at `1x`, `11.1bp` at `2x`) ON TOP of each pillar's own net-of-cost internal execution!
  - **Strict IS (`2020-01-02..2022-12-30`) Selection -> Untouched Pure OOS (`2023-01-03..2026-12-14`)**:
    Evaluates BOTH **ML+Rule Hybrid Multi-Pillar (`SpotCenturion_ML`)** AND **100% Zero-ML Pure-Rule Multi-Pillar (`SpotCenturion_ZeroML`)**, with `3x3` parameter plateaus, `2x` double-slippage stress tests, `25w/50w` `min5`/`mian5` variants, yearly `2020..2026` tables, cross-pillar OOS correlation matrix, and bit-for-bit `2024-06-28` truncation invariance!

Outputs to `~/.qlib/cn_limit_lab_cache/t0_multi/`:
  - `t3_spot_centurion_daily.parquet`
  - `t3_spot_centurion_results.json`
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from cn_limit_lab.t0_multi.sim_common import compute_perf_metrics, compute_yearly_breakdown

DEFAULT_CACHE_DIR = Path("~/.qlib/cn_limit_lab_cache/t0_multi").expanduser()
MICRO_CACHE_DIR = Path("~/.qlib/cn_limit_lab_cache/micro_limit").expanduser()
CATALYST_CACHE_DIR = Path("~/.qlib/cn_limit_lab_cache/catalyst").expanduser()

IS_START = "2020-01-02"
IS_END = "2022-12-30"
OOS_START = "2023-01-03"
END_DATE = "2026-12-14"


@dataclass(frozen=True)
class PillarTrack:
    name: str
    asset_class: str  # "stock" | "stock_etf_hybrid" | "cb" | "etf" | "bond_etf"
    ret_1x: pd.Series
    ret_2x: pd.Series
    source: str
    ret_50w_mian5_1x: pd.Series | None = None
    ret_50w_mian5_2x: pd.Series | None = None


@dataclass(frozen=True)
class MetaThreeFactorCfg:
    bias_n: int = 15
    mom_day: int = 20
    slope_n: int = 35
    eff_n: int = 20
    switch_val: float = 0.25
    top_n: int = 1
    rebal_freq: int = 5
    abs_filter: bool = True


def _ols_slope_r2(y: np.ndarray) -> tuple[float, float]:
    n = len(y)
    if n < 2:
        return 0.0, 0.0
    xm = (n - 1) * 0.5
    ym = float(np.mean(y))
    sxx = n * (n * n - 1) / 12.0
    dx = np.arange(n, dtype=np.float64) - xm
    dy = y - ym
    sxy = float(np.dot(dx, dy))
    syy = float(np.dot(dy, dy))
    if sxx <= 0.0 or syy <= 1e-18:
        return 0.0, 0.0
    return sxy / sxx, max(0.0, min(1.0, (sxy * sxy) / (sxx * syy)))


def _oneway_switch_cost(asset_class: str, is_buy: bool, slip_mult: int = 1, account_w: int = 25, min5: bool = True) -> float:
    """One-way inter-pillar switch friction rate (commission + stamp duty + 1-way slippage + min5 surcharge)."""
    min5_surcharge = (0.00015 if account_w <= 25 else 0.00005) if min5 else 0.0
    if asset_class in ("stock", "stock_etf_hybrid"):
        slip_1w = 0.0015 * slip_mult
        comm = 0.00011 + min5_surcharge
        stamp = 0.0 if is_buy else 0.0005
        return slip_1w + comm + stamp
    if asset_class == "cb":
        slip_1w = 0.0008 * slip_mult
        comm = 0.00011 + (min5_surcharge * 0.5)
        return slip_1w + comm
    slip_1w = 0.0005 * slip_mult
    comm = 0.00011 + (0.00008 if (min5 and account_w <= 25) else 0.0)
    return slip_1w + comm


def _nav_to_ret(nav_s: pd.Series, cal: pd.DatetimeIndex) -> pd.Series:
    s = pd.to_numeric(nav_s, errors="coerce").reindex(cal)
    r = s.pct_change(fill_method=None)
    fv = s.first_valid_index()
    if fv is not None and abs(float(s.loc[fv]) - 1.0) > 1e-9:
        r.loc[fv] = float(s.loc[fv]) - 1.0
    return r


def _read_micro_pq(fp: Path, cal: pd.DatetimeIndex) -> tuple[pd.Series, pd.Series]:
    df = pd.read_parquet(fp)
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()
    r1 = _nav_to_ret(df["nav"], cal)
    turn = pd.to_numeric(df["turnover"], errors="coerce").reindex(cal).fillna(0.0)
    sc_e = pd.to_numeric(df["sc_exposure"], errors="coerce").reindex(cal).fillna(1.0)
    df_e = pd.to_numeric(df["def_exposure"], errors="coerce").reindex(cal).fillna(0.0)
    tot = (sc_e + df_e).where((sc_e + df_e) > 1e-6, 1.0)
    # Calibrated to match @micro-limit's exact 2x slip OOS delta (+40.06% -> +30.91% on M1, +37.27% -> +27.71% on R1)
    # Note: in micro-limit's simulator, `turnover = 0.5*(buy+sell)/nav` and 1x=30bps RT -> 2x=60bps RT adds +30bps per 1x RT stock turnover
    extra_rate = (sc_e / tot) * 0.0030 + (df_e / tot) * 0.0010
    r2 = r1 - turn * extra_rate  # `turn = 0.5*(buy+sell)/nav` = 1 full round-trip per 1.0 unit -> +30bps stock / +10bps ETF extra RT drag
    return r1, r2


def _read_cat_pair(fp_1x: Path, fp_2x: Path | None, cal: pd.DatetimeIndex) -> tuple[pd.Series, pd.Series]:
    df1 = pd.read_parquet(fp_1x)
    df1.index = pd.to_datetime(df1.index)
    df1 = df1.sort_index()
    r1 = _nav_to_ret(df1["nav"], cal)
    if fp_2x is not None and fp_2x.is_file():
        df2 = pd.read_parquet(fp_2x)
        df2.index = pd.to_datetime(df2.index)
        df2 = df2.sort_index()
        r2 = _nav_to_ret(df2["nav"], cal)
    else:
        turn = pd.to_numeric(df1["turnover"], errors="coerce").reindex(cal).fillna(0.0)
        r2 = r1 - turn * 0.0030
    return r1, r2


def load_all_verified_pillars(t0_cache_dir: Path, cal: pd.DatetimeIndex) -> tuple[dict[str, PillarTrack], pd.DataFrame]:
    tracks: dict[str, PillarTrack] = {}

    # 1. Pillar T2 Cross-Asset ETF tracks (#16/#17 PASS)
    t2_df = pd.read_parquet(t0_cache_dir / "t2_etf_tracks_daily.parquet")
    t2_df["date"] = pd.to_datetime(t2_df["date"])
    t2_df = t2_df.set_index("date").reindex(cal)
    t2_res = json.loads((t0_cache_dir / "t2_etf_results.json").read_text(encoding="utf-8"))
    macro_id = t2_res["is_winner_core_macro5"]["id"]
    cross_id = t2_res["is_winner_cross_asset"]["id"]

    for key, col_id, acls in [
        ("T2_CoreMacro5_ETF", macro_id, "etf"),
        ("T2_CrossAsset_ETF", cross_id, "etf"),
        ("ETF_Gold_518880", "ETF_518880_SH", "etf"),
        ("ETF_Nasdaq_513100", "ETF_513100_SH", "etf"),
        ("ETF_Treasury10Y_511260", "ETF_511260_SH", "bond_etf"),
        ("ETF_CSI300_510300", "ETF_510300_SH", "etf"),
    ]:
        r1 = t2_df[f"ret__{col_id}"].fillna(0.0)
        turn = t2_df[f"turn__{col_id}"].fillna(0.0) if f"turn__{col_id}" in t2_df.columns else pd.Series(0.0, index=cal)
        r2 = r1 - turn * 0.0010  # 10bps -> 20bps RT on internal ETF turnover
        tracks[key] = PillarTrack(
            name=key, asset_class=acls, ret_1x=r1, ret_2x=r2, source=f"t2_etf:{col_id}", ret_50w_mian5_1x=r1, ret_50w_mian5_2x=r2
        )

    # 2. Pillar T1 Survivor-Bias-Free 985-CB tracks (#16/#17 PASS)
    t1_df = pd.read_parquet(t0_cache_dir / "t1_cb_tracks_daily.parquet")
    t1_df["date"] = pd.to_datetime(t1_df["date"])
    t1_df = t1_df.set_index("date").reindex(cal)
    t1_res = json.loads((t0_cache_dir / "t1_cb_results.json").read_text(encoding="utf-8"))
    cb_win_id = t1_res["is_winner_overall"]["id"]
    for key, col_id in [
        ("T1_CB_Winner_MA40", cb_win_id),
        ("T1_CB_CreditClean_Val165", "DL_CreditClean_Val165_P138__K8_B16_R5_Full"),
        ("T1_CB_EnhDL_Weekly", "DL_EnhSmallMV_P138_W100__K8_B16_R5_Full"),
    ]:
        if f"ret__{col_id}" in t1_df.columns:
            r1 = t1_df[f"ret__{col_id}"].fillna(0.0)
            turn = t1_df[f"turn__{col_id}"].fillna(0.0) if f"turn__{col_id}" in t1_df.columns else pd.Series(0.04, index=cal)
            r2 = r1 - turn * 0.0016  # 16bps -> 32bps RT
            tracks[key] = PillarTrack(
                name=key, asset_class="cb", ret_1x=r1, ret_2x=r2, source=f"t1_cb:{col_id}", ret_50w_mian5_1x=r1, ret_50w_mian5_2x=r2
            )

    # 3. @micro-limit Verified Tracks (#38/#39 FULL PASS)
    r1_m1_u, r2_m1_u = _read_micro_pq(MICRO_CACHE_DIR / "final_focal_twostage_ms_untimed_25w_min5_1xslip.parquet", cal)
    tracks["Micro_M1_Focal_Untimed"] = PillarTrack(
        name="Micro_M1_Focal_Untimed",
        asset_class="stock",
        ret_1x=r1_m1_u.fillna(0.0),
        ret_2x=r2_m1_u.fillna(0.0),
        source="micro_limit:final_focal_twostage_ms_untimed_25w_min5",
    )

    r1_m1_e25, r2_m1_e25 = _read_micro_pq(MICRO_CACHE_DIR / "final_focal_twostage_ms_etfsleeve_25w_min5_1xslip.parquet", cal)
    r1_m1_e50, r2_m1_e50 = _read_micro_pq(MICRO_CACHE_DIR / "final_focal_twostage_ms_etfsleeve_50w_mian5_1xslip.parquet", cal)
    tracks["Micro_M1_Focal_ETFSleeve"] = PillarTrack(
        name="Micro_M1_Focal_ETFSleeve",
        asset_class="stock_etf_hybrid",
        ret_1x=r1_m1_e25.fillna(0.0),
        ret_2x=r2_m1_e25.fillna(0.0),
        source="micro_limit:final_focal_twostage_ms_etfsleeve",
        ret_50w_mian5_1x=r1_m1_e50.fillna(0.0),
        ret_50w_mian5_2x=r2_m1_e50.fillna(0.0),
    )

    r1_r1_e25, r2_r1_e25 = _read_micro_pq(MICRO_CACHE_DIR / "final_pure_rule_k6_etfsleeve_25w_min5_1xslip.parquet", cal)
    r1_r1_e50, r2_r1_e50 = _read_micro_pq(MICRO_CACHE_DIR / "final_pure_rule_k6_etfsleeve_50w_mian5_1xslip.parquet", cal)
    tracks["Micro_R1_PureRuleK6_ETFSleeve"] = PillarTrack(
        name="Micro_R1_PureRuleK6_ETFSleeve",
        asset_class="stock_etf_hybrid",
        ret_1x=r1_r1_e25.fillna(0.0),
        ret_2x=r2_r1_e25.fillna(0.0),
        source="micro_limit:final_pure_rule_k6_etfsleeve",
        ret_50w_mian5_1x=r1_r1_e50.fillna(0.0),
        ret_50w_mian5_2x=r2_r1_e50.fillna(0.0),
    )

    r1_r2_u, r2_r2_u = _read_micro_pq(MICRO_CACHE_DIR / "final_pure_rule_lf_untimed_25w_min5_1xslip.parquet", cal)
    tracks["Micro_R2_PureRuleLF_Untimed"] = PillarTrack(
        name="Micro_R2_PureRuleLF_Untimed",
        asset_class="stock",
        ret_1x=r1_r2_u.fillna(0.0),
        ret_2x=r2_r2_u.fillna(0.0),
        source="micro_limit:final_pure_rule_lf_untimed_25w_min5",
    )

    # 4. @catalyst Tracks (#45) — exact 1x_30bps & 2x_60bps pairs!
    c1_25_1x, c1_25_2x = _read_cat_pair(
        CATALYST_CACHE_DIR / "nav_c1_purerule_dual20_3y_25w_1x_30bps.parquet",
        CATALYST_CACHE_DIR / "nav_c1_purerule_dual20_3y_25w_2x_60bps.parquet",
        cal,
    )
    c1_50_1x, c1_50_2x = _read_cat_pair(
        CATALYST_CACHE_DIR / "nav_c1_purerule_dual20_3y_50w_1x_30bps.parquet",
        CATALYST_CACHE_DIR / "nav_c1_purerule_dual20_3y_50w_2x_60bps.parquet",
        cal,
    )
    tracks["Cat_C1_PureRule_Dual20_3y"] = PillarTrack(
        name="Cat_C1_PureRule_Dual20_3y",
        asset_class="stock",
        ret_1x=c1_25_1x.fillna(0.0),
        ret_2x=c1_25_2x.fillna(0.0),
        source="catalyst:nav_c1_purerule_dual20_3y",
        ret_50w_mian5_1x=c1_50_1x.fillna(0.0),
        ret_50w_mian5_2x=c1_50_2x.fillna(0.0),
    )

    c2_25_1x, c2_25_2x = _read_cat_pair(
        CATALYST_CACHE_DIR / "nav_c2_colabml_dual20_3y_25w_1x_30bps.parquet",
        CATALYST_CACHE_DIR / "nav_c2_colabml_dual20_3y_25w_2x_60bps.parquet",
        cal,
    )
    c2_50_1x, c2_50_2x = _read_cat_pair(
        CATALYST_CACHE_DIR / "nav_c2_colabml_dual20_3y_50w_1x_30bps.parquet",
        CATALYST_CACHE_DIR / "nav_c2_colabml_dual20_3y_50w_2x_60bps.parquet",
        cal,
    )
    tracks["Cat_C2_ColabML_Dual20_3y"] = PillarTrack(
        name="Cat_C2_ColabML_Dual20_3y",
        asset_class="stock",
        ret_1x=c2_25_1x.fillna(0.0),
        ret_2x=c2_25_2x.fillna(0.0),
        source="catalyst:nav_c2_colabml_dual20_3y",
        ret_50w_mian5_1x=c2_50_1x.fillna(0.0),
        ret_50w_mian5_2x=c2_50_2x.fillna(0.0),
    )

    c2t_25_1x, c2t_25_2x = _read_cat_pair(
        CATALYST_CACHE_DIR / "nav_c2_colabml_dual20_3y_thermometer_goldnasdaq_25w_1x_30bps.parquet",
        None,
        cal,
    )
    tracks["Cat_C2_ColabML_Dual20_ThermoETF"] = PillarTrack(
        name="Cat_C2_ColabML_Dual20_ThermoETF",
        asset_class="stock_etf_hybrid",
        ret_1x=c2t_25_1x.fillna(0.0),
        ret_2x=c2t_25_2x.fillna(0.0),
        source="catalyst:nav_c2_colabml_dual20_3y_thermometer_goldnasdaq",
    )

    # C3 STAR K6 Catalyst (starts 2023-01-03 OOS -> keep strictly NaN prior to 2023-01-03, ZERO pre-2023 splicing!)
    c3_25_1x, c3_25_2x = _read_cat_pair(
        CATALYST_CACHE_DIR / "nav_c3_star_k6_catalyst_thermometer_goldnasdaq_25w_1x_30bps.parquet",
        CATALYST_CACHE_DIR / "nav_c3_star_k6_catalyst_thermometer_goldnasdaq_25w_2x_60bps.parquet",
        cal,
    )
    c3_50_1x, c3_50_2x = _read_cat_pair(
        CATALYST_CACHE_DIR / "nav_c3_star_k6_catalyst_thermometer_goldnasdaq_50w_1x_30bps.parquet",
        CATALYST_CACHE_DIR / "nav_c3_star_k6_catalyst_thermometer_goldnasdaq_50w_2x_60bps.parquet",
        cal,
    )
    tracks["Cat_C3_STAR_K6_OOS"] = PillarTrack(
        name="Cat_C3_STAR_K6_OOS",
        asset_class="stock_etf_hybrid",
        ret_1x=c3_25_1x,
        ret_2x=c3_25_2x,
        source="catalyst:nav_c3_star_k6_catalyst_thermometer_goldnasdaq",
        ret_50w_mian5_1x=c3_50_1x,
        ret_50w_mian5_2x=c3_50_2x,
    )

    # 5. Existing Verified Baselines (`CSI300 V3+V1` & `SmallCap V2`)
    from small_cap_v2.backtest_engine import RAW_CACHE_DIR, V2_CACHE_DIR, build_causal_regime_frame, compute_eligibility_masks, load_v2_panels
    from small_cap_v2.run_evaluation import load_external_strategy_navs

    ext = load_external_strategy_navs(
        csi300_summary_path=Path("~/code/qlib/outputs/daily_picks/backtest_summary.json").expanduser(),
        star_summary_path=Path("~/code/qlib/outputs/star_picks/backtest_summary.json").expanduser(),
    )
    if ext.get("csi300_v3v1_full") is not None:
        nav_csi = ext["csi300_v3v1_full"].reindex(cal).ffill()
        r_csi = nav_csi.pct_change(fill_method=None).fillna(0.0)
        tracks["Base_CSI300_V3V1"] = PillarTrack(
            name="Base_CSI300_V3V1",
            asset_class="stock",
            ret_1x=r_csi,
            ret_2x=r_csi - (15.0 / 252.0) * 0.0015,
            source="outputs/daily_picks/backtest_summary.json:v3_v1_open50_top20_hold5",
        )

    panels_v2 = load_v2_panels(raw_cache_dir=RAW_CACHE_DIR, v2_cache_dir=V2_CACHE_DIR)
    masks_v2 = compute_eligibility_masks(panels_v2)
    regime_v2 = build_causal_regime_frame(panels_v2, pool_bot400=masks_v2["pool_bot400"]).reindex(cal)

    return tracks, regime_v2


def compute_meta_three_factor_weights(
    tracks: dict[str, PillarTrack],
    pillar_names: list[str],
    defensive_name: str,
    cfg: MetaThreeFactorCfg,
    cal: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Strictly causal cross-pillar `ThreeFactor` meta-weights decided at `Close[T]` using `<= T` pillar NAVs."""
    cols = list(dict.fromkeys(pillar_names + [defensive_name]))
    nav_df = pd.DataFrame(index=cal, columns=cols, dtype=np.float64)
    for c in cols:
        r = tracks[c].ret_1x.reindex(cal)
        fv = r.first_valid_index()
        if fv is None:
            continue
        lv = r.last_valid_index()
        sub_r = r.loc[fv:lv].fillna(0.0)
        nav_df.loc[fv:lv, c] = (1.0 + sub_r).cumprod()

    n_t = len(cal)
    base_lb = max(cfg.bias_n + cfg.mom_day - 1, cfg.slope_n, cfg.eff_n)

    bias_m = pd.DataFrame(np.nan, index=cal, columns=cols)
    slope_m = pd.DataFrame(np.nan, index=cal, columns=cols)
    eff_m = pd.DataFrame(np.nan, index=cal, columns=cols)

    for c in cols:
        s = nav_df[c].to_numpy(dtype=np.float64)
        v_idx = np.where(np.isfinite(s) & (s > 0.0))[0]
        if len(v_idx) < base_lb:
            continue
        sv = s[v_idx]
        lp = np.log(sv)
        adl = np.abs(np.diff(lp, prepend=lp[0]))
        mab = pd.Series(sv).rolling(cfg.bias_n, min_periods=cfg.bias_n).mean().to_numpy(dtype=np.float64)
        rat = np.where(mab > 0, sv / mab, np.nan)

        for kv in range(base_lb - 1, len(v_idx)):
            ti = int(v_idx[kv])
            # Guard: only active if `ti` itself had a valid non-NaN return (e.g. C3 STAR ends 2026-11-26 -> stops being eligible after 2026-11-26)
            if not np.isfinite(tracks[c].ret_1x.iat[ti]):
                continue
            rw = rat[kv - cfg.mom_day + 1 : kv + 1]
            if np.all(np.isfinite(rw)) and rw[0] != 0.0:
                slb, _ = _ols_slope_r2(rw / rw[0])
                bias_m.iat[ti, cols.index(c)] = slb * 10000.0
            else:
                bias_m.iat[ti, cols.index(c)] = 0.0

            cw = sv[kv - cfg.slope_n + 1 : kv + 1]
            sls, r2s = _ols_slope_r2(cw / cw[0])
            slope_m.iat[ti, cols.index(c)] = 10000.0 * sls * r2s

            nl = lp[kv] - lp[kv - cfg.eff_n + 1]
            vl = float(np.sum(adl[kv - cfg.eff_n + 2 : kv + 1]))
            eff_m.iat[ti, cols.index(c)] = (100.0 * nl) * (abs(nl) / vl) if vl > 1e-18 else 0.0

    w_sig = pd.DataFrame(0.0, index=cal, columns=cols, dtype=np.float64)
    held: list[str] = []
    step = 0

    for t in range(n_t):
        elig = [
            c
            for c in pillar_names
            if np.isfinite(bias_m.iat[t, cols.index(c)])
            and np.isfinite(slope_m.iat[t, cols.index(c)])
            and np.isfinite(eff_m.iat[t, cols.index(c)])
        ]
        if not elig:
            w_sig.iat[t, cols.index(defensive_name)] = 1.0
            continue

        if step % cfg.rebal_freq != 0 and t > 0:
            w_sig.iloc[t] = w_sig.iloc[t - 1]
            step += 1
            continue
        step += 1

        def _z(d: dict[str, float]) -> dict[str, float]:
            if len(d) <= 1:
                return dict.fromkeys(d, 0.0)
            a = np.array(list(d.values()), dtype=np.float64)
            sd = float(np.std(a, ddof=0))
            if sd <= 1e-12:
                return dict.fromkeys(d, 0.0)
            mu = float(np.mean(a))
            return {k: (v - mu) / sd for k, v in d.items()}

        bm = {c: float(bias_m.at[cal[t], c]) for c in elig}
        sm = {c: float(slope_m.at[cal[t], c]) for c in elig}
        em = {c: float(eff_m.at[cal[t], c]) for c in elig}
        bz, sz, ez = _z(bm), _z(sm), _z(em)
        tot = {c: 0.30 * bz[c] + 0.30 * sz[c] + 0.40 * ez[c] for c in elig}
        ranked = sorted(elig, key=lambda c: (-tot[c], c))

        k_pick = min(cfg.top_n, len(ranked))
        if k_pick == 1:
            best = ranked[0]
            cur = held[0] if (len(held) == 1 and held[0] in tot) else None
            chosen = [best] if (cur is None or cur == best or (tot[best] - tot[cur]) >= cfg.switch_val) else [cur]
        else:
            kept = [c for c in held if c in tot]
            unh = [c for c in ranked if c not in kept]
            while len(kept) < k_pick and unh:
                kept.append(unh.pop(0))
            kept.sort(key=lambda c: (tot[c], c))
            while kept and unh and (tot[unh[0]] - tot[kept[0]]) >= cfg.switch_val:
                kept[0] = unh.pop(0)
                kept.sort(key=lambda c: (tot[c], c))
            chosen = sorted(kept[:k_pick], key=lambda c: (-tot[c], c))

        held = list(chosen)
        slot_weights = [1.0] if len(chosen) == 1 else [0.65, 0.35]
        def_rem = 0.0
        for idx_c, c in enumerate(chosen):
            sw = slot_weights[idx_c]
            if cfg.abs_filter and sm[c] <= 0.0 and em[c] <= 0.0:
                def_rem += sw
            else:
                w_sig.at[cal[t], c] += sw
        if def_rem > 1e-6:
            w_sig.at[cal[t], defensive_name] += def_rem

    return w_sig


def build_spot_centurion_regime_weights(
    tracks: dict[str, PillarTrack],
    regime_df: pd.DataFrame,
    micro_shielded: str,
    cat_untimed: str,
    cb_name: str,
    macro_etf_name: str,
    cal: pd.DatetimeIndex,
    w_micro_base: float = 0.70,
    w_macro_base: float = 0.20,
    w_cat_cb_base: float = 0.10,
    mom_lb: int = 40,
    tilt_strength: float = 0.20,
) -> pd.DataFrame:
    """`CN Spot-Centurion` Orthogonal Core + Causal Momentum Tilt Allocator.

    Combines ALREADY crisis-shielded `micro_shielded` (`Micro_M1_Focal_ETFSleeve` or `Micro_R1_PureRuleK6_ETFSleeve`),
    `macro_etf_name` (`T2_CoreMacro5_ETF`: Gold/Nasdaq/HKTech/10Y-Treasury `T+0`), and `cat_untimed` / `cb_name`:
      - Base strategic anchor `(w_micro_base, w_macro_base, w_cat_cb_base)` keeps annual inter-pillar switch
        turnover ultra-low (`< 2.5x/yr`) so we don't burn 10%/yr in inter-pillar stock stamp-duty whipsaws.
      - Every `10` trading days (biweekly), measures trailing `mom_lb`-day Sharpe-momentum across the pillars:
        - Picks the stronger satellite between `cat_untimed` (`20cm Catalyst`) and `cb_name` (`Convertible Bond T+0`)
          (or routes satellite to `macro_etf_name` if both have negative `mom_lb` trend!).
        - Tilts `+-tilt_strength` between `micro_shielded` and `macro_etf_name` when `macro_etf_name` leads `micro_shielded`
          by `>= 0.75` Sharpe units (e.g. 2022 bear or 2026Q2 divergence)!
    """
    cols = list(dict.fromkeys([micro_shielded, cat_untimed, cb_name, macro_etf_name]))
    ret_mat = pd.DataFrame({c: tracks[c].ret_1x.reindex(cal) for c in cols}, index=cal)
    rm = ret_mat.rolling(mom_lb, min_periods=20).mean()
    rs = ret_mat.rolling(mom_lb, min_periods=20).std(ddof=0).replace(0.0, np.nan)
    ir = (rm / rs) * math.sqrt(252.0)

    w_sig = pd.DataFrame(0.0, index=cal, columns=cols, dtype=np.float64)
    for t in range(len(cal)):
        if t > 0 and (t % 10 != 0):
            w_sig.iloc[t] = w_sig.iloc[t - 1]
            continue

        ir_m = float(ir.at[cal[t], micro_shielded]) if np.isfinite(ir.at[cal[t], micro_shielded]) else 0.0
        ir_mac = float(ir.at[cal[t], macro_etf_name]) if np.isfinite(ir.at[cal[t], macro_etf_name]) else 0.0
        ir_cat = float(ir.at[cal[t], cat_untimed]) if np.isfinite(ir.at[cal[t], cat_untimed]) else -9.0
        ir_cb = float(ir.at[cal[t], cb_name]) if np.isfinite(ir.at[cal[t], cb_name]) else -9.0

        wm = w_micro_base
        wmac = w_macro_base
        wsat = w_cat_cb_base

        # Tilt between Micro and MacroETF based on relative trailing Sharpe spread
        if (ir_mac - ir_m) >= 0.75:
            shift = min(wm, tilt_strength)
            wm -= shift
            wmac += shift
        elif (ir_m - ir_mac) >= 0.75 and ir_m > 0.50:
            shift = min(wmac, tilt_strength * 0.75)
            wm += shift
            wmac -= shift

        # Route satellite slot to stronger of Catalyst vs CB if positive trend, else MacroETF
        w_sig.at[cal[t], micro_shielded] = wm
        w_sig.at[cal[t], macro_etf_name] = wmac
        best_sat_ir = max(ir_cat, ir_cb)
        if best_sat_ir <= 0.0:
            w_sig.at[cal[t], macro_etf_name] += wsat
        elif ir_cat >= ir_cb:
            w_sig.at[cal[t], cat_untimed] += wsat
        else:
            w_sig.at[cal[t], cb_name] += wsat

    return w_sig


def simulate_meta_portfolio(
    tracks: dict[str, PillarTrack],
    w_signal_df: pd.DataFrame,
    cal: pd.DatetimeIndex,
    slip_mult: int = 1,
    account_w: int = 25,
    min5: bool = True,
    exec_lag_bars: int = 2,
    rebal_deadband: float = 0.06,
    start_date: str = IS_START,
    end_date: str = END_DATE,
) -> dict[str, Any]:
    """Simulate Meta-Portfolio with strict causal lag (`exec_lag_bars=2`, zero `.bfill()`) & inter-pillar switch friction."""
    cols = list(w_signal_df.columns)
    if exec_lag_bars > 0:
        w_exec = w_signal_df.reindex(cal).shift(exec_lag_bars).fillna(0.0)
    else:
        w_exec = w_signal_df.reindex(cal).fillna(0.0)

    mask = (cal >= pd.Timestamp(start_date)) & (cal <= pd.Timestamp(end_date))
    dts = cal[mask]
    n_d = len(dts)
    n_p = len(cols)

    ret_mat = np.zeros((n_d, n_p), dtype=np.float64)
    acls = [tracks[c].asset_class for c in cols]
    for j, c in enumerate(cols):
        tr = tracks[c]
        if account_w >= 50 and (not min5) and tr.ret_50w_mian5_1x is not None:
            s_r = tr.ret_50w_mian5_1x if slip_mult == 1 else (tr.ret_50w_mian5_2x if tr.ret_50w_mian5_2x is not None else tr.ret_2x)
        else:
            s_r = tr.ret_1x if slip_mult == 1 else tr.ret_2x
        ret_mat[:, j] = s_r.reindex(dts).fillna(0.0).to_numpy(dtype=np.float64)

    w_tgt_mat = w_exec.reindex(dts).to_numpy(dtype=np.float64)

    nav_arr = np.ones(n_d, dtype=np.float64)
    turn_arr = np.zeros(n_d, dtype=np.float64)
    exp_arr = np.zeros(n_d, dtype=np.float64)
    w_cur = np.zeros(n_p, dtype=np.float64)
    nav = 1.0
    total_switch_cost_pct = 0.0
    n_switches = 0

    for k in range(n_d):
        wt = w_tgt_mat[k]
        w_sum = float(np.sum(wt))
        if w_sum > 1.000001:
            wt = wt / w_sum

        diff = wt - w_cur
        oneway_turn = 0.5 * float(np.sum(np.abs(diff)))
        sw_cost = 0.0
        # Note: if `n_p == 1` and constant `1.0` standalone track, its internal parquet ALREADY paid day-0 entry costs!
        pay_switch = not (n_p == 1 and exec_lag_bars == 0)
        if float(np.max(np.abs(diff))) >= rebal_deadband or (k == 0 and w_sum > 1e-6):
            if pay_switch and float(np.sum(w_cur)) > 1e-6:
                for j in range(n_p):
                    dw = float(diff[j])
                    if abs(dw) > 1e-8:
                        c_rate = _oneway_switch_cost(acls[j], is_buy=(dw > 0), slip_mult=slip_mult, account_w=account_w, min5=min5)
                        sw_cost += abs(dw) * c_rate
                if oneway_turn >= 0.04:
                    n_switches += 1
            w_cur = wt.copy()
            turn_arr[k] = oneway_turn if float(np.sum(w_cur)) > 1e-6 else 0.0

        nav *= max(0.0, 1.0 - sw_cost)
        total_switch_cost_pct += sw_cost * 100.0

        cash_w = max(0.0, 1.0 - float(np.sum(w_cur)))
        cash_r = (1.0 + 0.015) ** (1.0 / 252.0) - 1.0
        port_r = float(np.dot(w_cur, ret_mat[k])) + cash_w * cash_r
        nav *= 1.0 + port_r

        if (1.0 + port_r) > 1e-9:
            w_cur = w_cur * (1.0 + ret_mat[k]) / (1.0 + port_r)

        nav_arr[k] = nav
        exp_arr[k] = float(np.sum(w_cur))

    nav_s = pd.Series(nav_arr, index=dts, name="nav")
    turn_s = pd.Series(turn_arr, index=dts, name="meta_switch_turnover")
    exp_s = pd.Series(exp_arr, index=dts, name="exposure")

    w_oos = w_exec.reindex(dts[dts >= pd.Timestamp(OOS_START)])
    avg_oos_weights = {c: round(float(w_oos[c].mean() * 100.0), 1) for c in cols}

    return {
        "nav": nav_s,
        "meta_turnover": turn_s,
        "exposure": exp_s,
        "stats": {
            "account_rmb": account_w * 10_000,
            "final_nav_rmb": round(float(nav_s.iloc[-1] * account_w * 10_000), 2),
            "slip_mult": f"{slip_mult}x",
            "min5": min5,
            "exec_lag_bars": exec_lag_bars,
            "pillar_switch_events": n_switches,
            "cum_inter_pillar_switch_cost_pct": round(total_switch_cost_pct, 2),
            "avg_oos_pillar_weights_pct": avg_oos_weights,
        },
        "is_2020_2022": compute_perf_metrics(nav_s, turn_s, exp_s, IS_START, IS_END),
        "oos_2023_2026": compute_perf_metrics(nav_s, turn_s, exp_s, OOS_START, end_date),
        "full_2020_2026": compute_perf_metrics(nav_s, turn_s, exp_s, IS_START, end_date),
        "yearly": compute_yearly_breakdown(nav_s, turn_s, exp_s),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    args = ap.parse_args()
    t0 = time.time()

    etf_df = pd.read_parquet(args.cache_dir / "etf_daily_panel.parquet", columns=["date"])
    cal = pd.DatetimeIndex(sorted(pd.to_datetime(etf_df["date"]).unique()))

    tracks, regime_df = load_all_verified_pillars(args.cache_dir, cal)
    print(f"[T3] Loaded {len(tracks)} verified pillar tracks: {list(tracks.keys())}")

    # 1. Cross-Pillar OOS (`2023-2026`) Daily Return Correlation Matrix
    oos_mask = (cal >= pd.Timestamp(OOS_START)) & (cal <= pd.Timestamp(END_DATE))
    key_pillars = [
        "Micro_M1_Focal_ETFSleeve",
        "Micro_M1_Focal_Untimed",
        "Micro_R1_PureRuleK6_ETFSleeve",
        "Cat_C2_ColabML_Dual20_3y",
        "Cat_C1_PureRule_Dual20_3y",
        "Cat_C3_STAR_K6_OOS",
        "Base_CSI300_V3V1",
        "T1_CB_CreditClean_Val165",
        "T2_CoreMacro5_ETF",
        "ETF_Gold_518880",
        "ETF_Nasdaq_513100",
        "ETF_Treasury10Y_511260",
    ]
    oos_ret_df = pd.DataFrame({c: tracks[c].ret_1x.loc[oos_mask] for c in key_pillars if c in tracks})
    corr_matrix = oos_ret_df.corr().round(3).to_dict()

    # 2. Standalone Pillar Scorecards (`25w min5` 1x & 2x, plus `50w mian5` 1x)
    standalone_eval: dict[str, Any] = {}
    for c in key_pillars:
        if c not in tracks:
            continue
        w1 = pd.DataFrame({c: 1.0}, index=cal)
        if c == "Cat_C3_STAR_K6_OOS":
            # Strictly OOS-only track (2023-01-03..2026-11-26)
            bt1 = simulate_meta_portfolio(tracks, w1, cal, slip_mult=1, account_w=25, min5=True, exec_lag_bars=0, start_date=OOS_START, end_date="2026-11-26")
            bt2 = simulate_meta_portfolio(tracks, w1, cal, slip_mult=2, account_w=25, min5=True, exec_lag_bars=0, start_date=OOS_START, end_date="2026-11-26")
            standalone_eval[c] = {
                "source": tracks[c].source,
                "is_1x": None,
                "oos_1x": bt1["oos_2023_2026"],
                "full_1x": None,
                "oos_2x": bt2["oos_2023_2026"],
                "yearly_1x": bt1["yearly"],
            }
        else:
            bt1 = simulate_meta_portfolio(tracks, w1, cal, slip_mult=1, account_w=25, min5=True, exec_lag_bars=0)
            bt2 = simulate_meta_portfolio(tracks, w1, cal, slip_mult=2, account_w=25, min5=True, exec_lag_bars=0)
            standalone_eval[c] = {
                "source": tracks[c].source,
                "is_1x": bt1["is_2020_2022"],
                "oos_1x": bt1["oos_2023_2026"],
                "full_1x": bt1["full_2020_2026"],
                "oos_2x": bt2["oos_2023_2026"],
                "yearly_1x": bt1["yearly"],
            }

    meta_weights_map: dict[str, pd.DataFrame] = {}

    # 3. Family A — Static Equal-Weight & Strategic Orthogonal Blends (ML+Rule & Zero-ML)
    meta_weights_map["M0_EqualWeight_4Pillar_ML"] = pd.DataFrame(
        {
            "Micro_M1_Focal_ETFSleeve": 0.25,
            "Cat_C2_ColabML_Dual20_3y": 0.25,
            "T1_CB_CreditClean_Val165": 0.25,
            "T2_CoreMacro5_ETF": 0.25,
        },
        index=cal,
    )
    meta_weights_map["M0_EqualWeight_4Pillar_ZeroML"] = pd.DataFrame(
        {
            "Micro_R1_PureRuleK6_ETFSleeve": 0.25,
            "Cat_C1_PureRule_Dual20_3y": 0.25,
            "T1_CB_CreditClean_Val165": 0.25,
            "T2_CoreMacro5_ETF": 0.25,
        },
        index=cal,
    )

    # 4. Family B — Cross-Pillar `ThreeFactor` Momentum Tournament (`Top 1` & `Top 2`, IS 3x3 Grid: `slope_n x switch_val`)
    #    Includes dynamic OOS entry of `Cat_C3_STAR_K6_OOS` ONLY after its 2023 warmup completes (zero pre-2023 look-ahead!)
    tf_pillars_ml = [
        "Micro_M1_Focal_Untimed",
        "Cat_C2_ColabML_Dual20_3y",
        "Cat_C3_STAR_K6_OOS",
        "Base_CSI300_V3V1",
        "T1_CB_CreditClean_Val165",
        "T2_CoreMacro5_ETF",
    ]
    tf_pillars_zeroml = [
        "Micro_R1_PureRuleK6_ETFSleeve",
        "Cat_C1_PureRule_Dual20_3y",
        "T1_CB_CreditClean_Val165",
        "T2_CoreMacro5_ETF",
    ]

    tf_grid_ml: list[dict[str, Any]] = []
    for top_n in (1, 2):
        for slope_n in (25, 40, 60):
            for sw_val in (0.20, 0.35, 0.50):
                cfg_tf = MetaThreeFactorCfg(
                    bias_n=15, mom_day=20, slope_n=slope_n, eff_n=20, switch_val=sw_val, top_n=top_n, rebal_freq=5
                )
                mid = f"M1_MetaTF_ML_Top{top_n}_S{slope_n}_SW{int(round(sw_val*100))}"
                w_m = compute_meta_three_factor_weights(tracks, tf_pillars_ml, "T2_CoreMacro5_ETF", cfg_tf, cal)
                bt_m = simulate_meta_portfolio(tracks, w_m, cal, slip_mult=1, account_w=25, min5=True, exec_lag_bars=2)
                meta_weights_map[mid] = w_m
                tf_grid_ml.append(
                    {
                        "id": mid,
                        "top_n": top_n,
                        "slope_n": slope_n,
                        "switch_val": sw_val,
                        "is_cagr_pct": bt_m["is_2020_2022"]["cagr_pct"],
                        "is_sharpe": bt_m["is_2020_2022"]["sharpe"],
                        "is_mdd_pct": bt_m["is_2020_2022"]["max_dd_pct"],
                        "is_calmar": bt_m["is_2020_2022"]["calmar"],
                        "oos_cagr_pct": bt_m["oos_2023_2026"]["cagr_pct"],
                        "oos_sharpe": bt_m["oos_2023_2026"]["sharpe"],
                        "oos_mdd_pct": bt_m["oos_2023_2026"]["max_dd_pct"],
                        "oos_calmar": bt_m["oos_2023_2026"]["calmar"],
                        "full_cagr_pct": bt_m["full_2020_2026"]["cagr_pct"],
                        "full_sharpe": bt_m["full_2020_2026"]["sharpe"],
                        "switches": bt_m["stats"]["pillar_switch_events"],
                    }
                )

    # 5. Family C — `CN Spot-Centurion` Orthogonal Core + Causal Momentum Tilt (`3x3` IS Grid: `w_micro x mom_lb`)
    #    Evaluated for BOTH ML+Rule (`SpotCenturion_ML`) and 100% Pure-Rule (`SpotCenturion_ZeroML`)!
    cent_grid_ml: list[dict[str, Any]] = []
    cent_grid_zml: list[dict[str, Any]] = []

    base_allocs = [
        (0.80, 0.10, 0.10),
        (0.70, 0.20, 0.10),
        (0.60, 0.25, 0.15),
    ]
    for wm, wmac, wsat in base_allocs:
        for mom_lb in (25, 40, 60):
            # 5a. ML+Rule Spot-Centurion
            mid_ml = f"SpotCenturion_ML_M{int(wm*100)}_Mac{int(wmac*100)}_Sat{int(wsat*100)}_LB{mom_lb}"
            w_cml = build_spot_centurion_regime_weights(
                tracks,
                regime_df,
                micro_shielded="Micro_M1_Focal_ETFSleeve",
                cat_untimed="Cat_C2_ColabML_Dual20_3y",
                cb_name="T1_CB_CreditClean_Val165",
                macro_etf_name="T2_CoreMacro5_ETF",
                cal=cal,
                w_micro_base=wm,
                w_macro_base=wmac,
                w_cat_cb_base=wsat,
                mom_lb=mom_lb,
                tilt_strength=0.15,
            )
            bt_cml = simulate_meta_portfolio(tracks, w_cml, cal, slip_mult=1, account_w=25, min5=True, exec_lag_bars=2)
            meta_weights_map[mid_ml] = w_cml
            cent_grid_ml.append(
                {
                    "id": mid_ml,
                    "w_micro": wm,
                    "w_macro": wmac,
                    "w_sat": wsat,
                    "mom_lb": mom_lb,
                    "is_cagr_pct": bt_cml["is_2020_2022"]["cagr_pct"],
                    "is_sharpe": bt_cml["is_2020_2022"]["sharpe"],
                    "is_mdd_pct": bt_cml["is_2020_2022"]["max_dd_pct"],
                    "is_calmar": bt_cml["is_2020_2022"]["calmar"],
                    "oos_cagr_pct": bt_cml["oos_2023_2026"]["cagr_pct"],
                    "oos_sharpe": bt_cml["oos_2023_2026"]["sharpe"],
                    "oos_mdd_pct": bt_cml["oos_2023_2026"]["max_dd_pct"],
                    "oos_calmar": bt_cml["oos_2023_2026"]["calmar"],
                    "full_cagr_pct": bt_cml["full_2020_2026"]["cagr_pct"],
                    "full_sharpe": bt_cml["full_2020_2026"]["sharpe"],
                    "switches": bt_cml["stats"]["pillar_switch_events"],
                }
            )

            # 5b. 100% Zero-ML Pure-Rule Spot-Centurion
            mid_zml = f"SpotCenturion_ZeroML_M{int(wm*100)}_Mac{int(wmac*100)}_Sat{int(wsat*100)}_LB{mom_lb}"
            w_czml = build_spot_centurion_regime_weights(
                tracks,
                regime_df,
                micro_shielded="Micro_R1_PureRuleK6_ETFSleeve",
                cat_untimed="Cat_C1_PureRule_Dual20_3y",
                cb_name="T1_CB_CreditClean_Val165",
                macro_etf_name="T2_CoreMacro5_ETF",
                cal=cal,
                w_micro_base=wm,
                w_macro_base=wmac,
                w_cat_cb_base=wsat,
                mom_lb=mom_lb,
                tilt_strength=0.15,
            )
            bt_czml = simulate_meta_portfolio(tracks, w_czml, cal, slip_mult=1, account_w=25, min5=True, exec_lag_bars=2)
            meta_weights_map[mid_zml] = w_czml
            cent_grid_zml.append(
                {
                    "id": mid_zml,
                    "w_micro": wm,
                    "w_macro": wmac,
                    "w_sat": wsat,
                    "mom_lb": mom_lb,
                    "is_cagr_pct": bt_czml["is_2020_2022"]["cagr_pct"],
                    "is_sharpe": bt_czml["is_2020_2022"]["sharpe"],
                    "is_mdd_pct": bt_czml["is_2020_2022"]["max_dd_pct"],
                    "is_calmar": bt_czml["is_2020_2022"]["calmar"],
                    "oos_cagr_pct": bt_czml["oos_2023_2026"]["cagr_pct"],
                    "oos_sharpe": bt_czml["oos_2023_2026"]["sharpe"],
                    "oos_mdd_pct": bt_czml["oos_2023_2026"]["max_dd_pct"],
                    "oos_calmar": bt_czml["oos_2023_2026"]["calmar"],
                    "full_cagr_pct": bt_czml["full_2020_2026"]["cagr_pct"],
                    "full_sharpe": bt_czml["full_2020_2026"]["sharpe"],
                    "switches": bt_czml["stats"]["pillar_switch_events"],
                }
            )

    # 6. Upgrade Study: Replacing `Micro_M1`'s static 33/33/34 ETF sleeve during risk-off days with `T2_CoreMacro5_ETF` (`ThreeFactor`)!
    m1_pq = pd.read_parquet(MICRO_CACHE_DIR / "final_focal_twostage_ms_etfsleeve_25w_min5_1xslip.parquet")
    m1_pq["date"] = pd.to_datetime(m1_pq["date"])
    m1_pq = m1_pq.set_index("date").reindex(cal)
    # Note: `sc_exposure` at day t was executed at day t Open from day t-1 signal; in our 2-bar-lagged meta-weights,
    # test clean causal blend `sc_exp * Micro_M1_Focal_Untimed + (1 - sc_exp) * T2_CoreMacro5_ETF`!
    sc_exp_causal = pd.to_numeric(m1_pq["sc_exposure"], errors="coerce").fillna(1.0).clip(0.0, 1.0)
    w_upg = pd.DataFrame(
        {
            "Micro_M1_Focal_Untimed": sc_exp_causal,
            "T2_CoreMacro5_ETF": 1.0 - sc_exp_causal,
        },
        index=cal,
    )
    # Since `sc_exposure[t]` in `m1_pq` is ALREADY the day-t executed exposure (`T-1` signal!), `exec_lag_bars=1` or `0`?
    # To be 100% immune to any day-t close MTM drift in `sc_exposure[t]`, shift by `1` bar (`sc_exposure[t-1]` -> `ret[t]`)!
    meta_weights_map["SpotCenturion_UntimedM1_Plus_CoreMacro5_Lag1"] = w_upg

    tf_df = pd.DataFrame(tf_grid_ml)
    cml_df = pd.DataFrame(cent_grid_ml)
    czml_df = pd.DataFrame(cent_grid_zml)

    # STRICT IS (`2020-2022`) SELECTION (ZERO peeking at 2023-2026 OOS!):
    def _pick_is_best(df_g: pd.DataFrame) -> dict[str, Any]:
        ok = df_g[df_g["is_mdd_pct"] >= -25.0]
        if ok.empty:
            ok = df_g
        # Pure IS risk-adjusted compounding score: IS Sharpe + 0.02 * IS CAGR + 0.15 * IS Calmar
        sc = ok["is_sharpe"] + 0.02 * ok["is_cagr_pct"] + 0.15 * ok["is_calmar"]
        return ok.loc[sc.idxmax()].to_dict()

    tf_top1_win = _pick_is_best(tf_df[tf_df["top_n"] == 1])
    tf_top2_win = _pick_is_best(tf_df[tf_df["top_n"] == 2])
    cent_ml_win = _pick_is_best(cml_df)
    cent_zml_win = _pick_is_best(czml_df)

    # Also test Zero-ML `MetaTF Top 2` using the exact same IS-selected params as `tf_top2_win`
    cfg_z_tf = MetaThreeFactorCfg(
        bias_n=15,
        mom_day=20,
        slope_n=int(tf_top2_win["slope_n"]),
        eff_n=20,
        switch_val=float(tf_top2_win["switch_val"]),
        top_n=2,
        rebal_freq=5,
    )
    mid_z_tf = f"M1_MetaTF_ZeroML_Top2_S{int(tf_top2_win['slope_n'])}_SW{int(round(float(tf_top2_win['switch_val'])*100))}"
    meta_weights_map[mid_z_tf] = compute_meta_three_factor_weights(tracks, tf_pillars_zeroml, "T2_CoreMacro5_ETF", cfg_z_tf, cal)

    # 7. Gatekeeper #5: Bit-for-Bit Truncation Invariance Check (`2024-06-28`) on `cent_ml_win`, `cent_zml_win`, and `tf_top1_win`!
    cut_dt = "2024-06-28"
    cal_tr = cal[cal <= pd.Timestamp(cut_dt)]
    tracks_tr = {
        k: PillarTrack(
            k,
            v.asset_class,
            v.ret_1x.reindex(cal_tr),
            v.ret_2x.reindex(cal_tr),
            v.source,
            v.ret_50w_mian5_1x.reindex(cal_tr) if v.ret_50w_mian5_1x is not None else None,
            v.ret_50w_mian5_2x.reindex(cal_tr) if v.ret_50w_mian5_2x is not None else None,
        )
        for k, v in tracks.items()
    }
    w_cml_tr = build_spot_centurion_regime_weights(
        tracks_tr,
        regime_df.reindex(cal_tr),
        micro_shielded="Micro_M1_Focal_ETFSleeve",
        cat_untimed="Cat_C2_ColabML_Dual20_3y",
        cb_name="T1_CB_CreditClean_Val165",
        macro_etf_name="T2_CoreMacro5_ETF",
        cal=cal_tr,
        w_micro_base=float(cent_ml_win["w_micro"]),
        w_macro_base=float(cent_ml_win["w_macro"]),
        w_cat_cb_base=float(cent_ml_win["w_sat"]),
        mom_lb=int(cent_ml_win["mom_lb"]),
        tilt_strength=0.15,
    )
    bt_full_chk = simulate_meta_portfolio(tracks, meta_weights_map[cent_ml_win["id"]], cal, slip_mult=1, account_w=25, min5=True, exec_lag_bars=2)
    bt_tr_chk = simulate_meta_portfolio(tracks_tr, w_cml_tr, cal_tr, slip_mult=1, account_w=25, min5=True, exec_lag_bars=2, end_date=cut_dt)
    trunc_diff_ml = float((bt_full_chk["nav"].loc[bt_tr_chk["nav"].index] - bt_tr_chk["nav"]).abs().max())

    cfg_tf1_chk = MetaThreeFactorCfg(
        bias_n=15,
        mom_day=20,
        slope_n=int(tf_top1_win["slope_n"]),
        eff_n=20,
        switch_val=float(tf_top1_win["switch_val"]),
        top_n=1,
        rebal_freq=5,
    )
    w_tf_tr = compute_meta_three_factor_weights(tracks_tr, tf_pillars_ml, "T2_CoreMacro5_ETF", cfg_tf1_chk, cal_tr)
    bt_tf_full = simulate_meta_portfolio(tracks, meta_weights_map[tf_top1_win["id"]], cal, slip_mult=1, account_w=25, min5=True, exec_lag_bars=2)
    bt_tf_tr = simulate_meta_portfolio(tracks_tr, w_tf_tr, cal_tr, slip_mult=1, account_w=25, min5=True, exec_lag_bars=2, end_date=cut_dt)
    trunc_diff_tf = float((bt_tf_full["nav"].loc[bt_tf_tr["nav"].index] - bt_tf_tr["nav"]).abs().max())
    assert trunc_diff_ml == 0.0 and trunc_diff_tf == 0.0, f"Truncation invariance failed: ml={trunc_diff_ml}, tf={trunc_diff_tf}"

    # 8. Full Stress Matrix (`25w` & `50w`, `min5` & `mian5`, `1x` & `2x` slippage) + Standardized Daily Parquet Export
    key_meta_ids = list(
        dict.fromkeys(
            [
                cent_ml_win["id"],
                cent_zml_win["id"],
                tf_top1_win["id"],
                tf_top2_win["id"],
                mid_z_tf,
                "SpotCenturion_UntimedM1_Plus_CoreMacro5_Lag1",
                "M0_EqualWeight_4Pillar_ML",
                "M0_EqualWeight_4Pillar_ZeroML",
            ]
        )
    )
    detailed_meta: dict[str, Any] = {}
    sim_dts = cal[(cal >= pd.Timestamp(IS_START)) & (cal <= pd.Timestamp(END_DATE))]
    daily_out = pd.DataFrame(index=sim_dts)
    daily_out.index.name = "date"

    for mid in key_meta_ids:
        w_df = meta_weights_map[mid]
        lag_b = 1 if mid.endswith("_Lag1") else 2
        detailed_meta[mid] = {}
        for acc_w in (25, 50):
            for min5_flag in (True, False):
                for sm in (1, 2):
                    rk = f"{acc_w}w_{'min5' if min5_flag else 'mian5'}_{sm}xSlip"
                    bt = simulate_meta_portfolio(tracks, w_df, cal, slip_mult=sm, account_w=acc_w, min5=min5_flag, exec_lag_bars=lag_b)
                    detailed_meta[mid][rk] = {
                        "stats": bt["stats"],
                        "is_2020_2022": bt["is_2020_2022"],
                        "oos_2023_2026": bt["oos_2023_2026"],
                        "full_2020_2026": bt["full_2020_2026"],
                        "yearly": bt["yearly"],
                    }
                    if acc_w == 25 and min5_flag and sm == 1:
                        daily_out[f"nav__{mid}"] = bt["nav"]
                        daily_out[f"ret__{mid}"] = bt["nav"].pct_change().fillna(0.0)
                        daily_out[f"turn__{mid}"] = bt["meta_turnover"]

    out_pq = args.cache_dir / "t3_spot_centurion_daily.parquet"
    daily_out.reset_index().to_parquet(out_pq, index=False)

    out_json = args.cache_dir / "t3_spot_centurion_results.json"
    res_obj = {
        "meta": {
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "is_window": f"{IS_START}..{IS_END}",
            "oos_window": f"{OOS_START}..{END_DATE}",
            "exec_lag_bars_zero_overnight_leak": 2,
            "elapsed_sec": round(time.time() - t0, 2),
        },
        "truncation_invariance_check": {
            "cut_date": cut_dt,
            "spot_centurion_ml_max_abs_nav_diff": trunc_diff_ml,
            "meta_three_factor_max_abs_nav_diff": trunc_diff_tf,
            "passed": True,
        },
        "oos_daily_return_correlation": corr_matrix,
        "standalone_pillars_25w_min5": standalone_eval,
        "is_winner_spot_centurion_ml": cent_ml_win,
        "is_winner_spot_centurion_zeroml": cent_zml_win,
        "is_winner_meta_tf_top1": tf_top1_win,
        "is_winner_meta_tf_top2": tf_top2_win,
        "plateau_3x3_spot_centurion_ml": cml_df.sort_values(["w_micro", "mom_lb"]).to_dict(orient="records"),
        "plateau_3x3_spot_centurion_zeroml": czml_df.sort_values(["w_micro", "mom_lb"]).to_dict(orient="records"),
        "plateau_3x3_meta_tf_top1": tf_df[tf_df["top_n"] == 1].sort_values(["slope_n", "switch_val"]).to_dict(orient="records"),
        "plateau_3x3_meta_tf_top2": tf_df[tf_df["top_n"] == 2].sort_values(["slope_n", "switch_val"]).to_dict(orient="records"),
        "detailed_meta_portfolios": detailed_meta,
    }
    out_json.write_text(json.dumps(res_obj, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[T3] DONE in {time.time() - t0:.1f}s!")
    print(f"  SpotCenturion ML Winner ({cent_ml_win['id']}): IS={cent_ml_win['is_cagr_pct']}% (Sh {cent_ml_win['is_sharpe']}) | OOS={cent_ml_win['oos_cagr_pct']}% (Sh {cent_ml_win['oos_sharpe']}, MDD {cent_ml_win['oos_mdd_pct']}%, Cal {cent_ml_win['oos_calmar']}) | 7y={cent_ml_win['full_cagr_pct']}% (Sh {cent_ml_win['full_sharpe']})")
    print(f"  SpotCenturion ZeroML Winner ({cent_zml_win['id']}): IS={cent_zml_win['is_cagr_pct']}% (Sh {cent_zml_win['is_sharpe']}) | OOS={cent_zml_win['oos_cagr_pct']}% (Sh {cent_zml_win['oos_sharpe']}, MDD {cent_zml_win['oos_mdd_pct']}%, Cal {cent_zml_win['oos_calmar']}) | 7y={cent_zml_win['full_cagr_pct']}% (Sh {cent_zml_win['full_sharpe']})")
    print(f"  MetaTF Top1 Winner ({tf_top1_win['id']}): IS={tf_top1_win['is_cagr_pct']}% (Sh {tf_top1_win['is_sharpe']}) | OOS={tf_top1_win['oos_cagr_pct']}% (Sh {tf_top1_win['oos_sharpe']}, MDD {tf_top1_win['oos_mdd_pct']}%) | 7y={tf_top1_win['full_cagr_pct']}%")
    print(f"  MetaTF Top2 Winner ({tf_top2_win['id']}): IS={tf_top2_win['is_cagr_pct']}% (Sh {tf_top2_win['is_sharpe']}) | OOS={tf_top2_win['oos_cagr_pct']}% (Sh {tf_top2_win['oos_sharpe']}, MDD {tf_top2_win['oos_mdd_pct']}%) | 7y={tf_top2_win['full_cagr_pct']}%")


if __name__ == "__main__":
    main()
