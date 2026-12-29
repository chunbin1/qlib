"""US Vanguard Step 4: Dual-Direction (`SHORT` + `S_Long_CatRev LONG`) Pessimistic 5m Stop+VWAP Builder & Colab GPU 18-Fold Trainer.

Strict PIT & OOS Discipline:
1. All features are strictly causal `<= 09:35:00 ET` (lagged `D-1` daily/regime features, `< 09:25:00 ET` premarket news,
   `09:30` open gap, and `09:30..09:35 ET` first 5m bar). Post-09:35 columns (`09:45`, `10:00`, `morn_*`) are physically dropped.
2. 5m bar-by-bar execution labels (`09:35:00 -> 15:55:00 ET`, with cumulative intraday VWAP starting from the `09:35` bar)
   enforce pessimistic intra-bar ordering:
   protective stop-loss (`low <= stop_px` / `high >= stop_px` with gap-through fill) is ALWAYS checked BEFORE VWAP exit.
3. Exit (VWAP arm/min-time) & ML conviction thresholds are selected STRICTLY on IS (`2018-01-02 .. 2022-12-30`) maximizing
   2x-slippage (`24 bps` round-trip) daily Sharpe, NEVER viewing `2023-2026` OOS.
4. 18-Fold Expanding Walk-Forward (`>= 15` trading-day embargo) trains `LightGBM + CatBoost + 5-seed CenturionEventGateNet`
   for both `SHORT` and `LONG` (`S_Long_CatRev`) on Colab GPU, exports `vanguard_intraday_signals.parquet`
   (never overwriting `centurion_intraday_signals.parquet`), `vanguard_model_meta.json`, and `vanguard_*` live weights.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import io
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
import time
from typing import Any, Sequence
import uuid

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

_QLIB_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_QLIB_REPO_ROOT) not in sys.path:
    sys.path.append(str(_QLIB_REPO_ROOT))

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from catboost import CatBoostRegressor

SEEDS: tuple[int, ...] = (42, 102, 202, 302, 402)
IS_START_YMD = "20180102"
IS_END_YMD = "20221230"
OOS_START_YMD = "20230101"
EMBARGO_TD_DEFAULT = 15
SLIP_RT_1X = 0.0012
SLIP_RT_2X = 0.0024

# Candidate (trail_arm_pct, trail_giveback) legacy grid
TRAIL_GRID: tuple[tuple[float, float], ...] = (
    (0.0, 0.0),      # Hold to 15:55 close (pure protective stop)
    (0.015, 0.45),   # Arm at +1.5% profit, exit on 45% giveback from peak
    (0.020, 0.45),   # Arm at +2.0% profit, exit on 45% giveback from peak
    (0.025, 0.40),   # Arm at +2.5% profit, exit on 40% giveback from peak
    (0.030, 0.40),   # Arm at +3.0% profit, exit on 40% giveback from peak
)

# Candidate (vwap_arm_pct, vwap_min_time) grid evaluated strictly on 2018-2022 IS
VWAP_GRID: tuple[tuple[float, str], ...] = (
    (0.0, "09:40"),     # Hold to 15:55 close (pure protective stop)
    (0.010, "09:40"),   # Arm at +1.0% peak gain, exit on bar close breaching intraday cumulative VWAP
    (0.015, "09:40"),   # Arm at +1.5% peak gain, exit on bar close breaching intraday cumulative VWAP
    (0.015, "10:30"),   # Arm at +1.5% peak gain, VWAP exit active from 10:30 ET
    (0.020, "10:30"),   # Arm at +2.0% peak gain, VWAP exit active from 10:30 ET
    (0.025, "11:30"),   # Arm at +2.5% peak gain, VWAP exit active from 11:30 ET
)

ML_THR_GRID: tuple[float, ...] = (-0.20, 0.0, 0.15, 0.30, 0.50)

SEMI_ANNUAL_TEST_WINDOWS: tuple[tuple[str, str], ...] = (
    ("20180102", "20180629"),
    ("20180702", "20181231"),
    ("20190102", "20190628"),
    ("20190701", "20191231"),
    ("20200102", "20200630"),
    ("20200701", "20201231"),
    ("20210104", "20210630"),
    ("20210701", "20211231"),
    ("20220103", "20220630"),
    ("20220701", "20221230"),
    ("20230103", "20230630"),
    ("20230703", "20231229"),
    ("20240102", "20240628"),
    ("20240701", "20241231"),
    ("20250102", "20250630"),
    ("20250701", "20251231"),
    ("20260102", "20260630"),
    ("20260701", "20261231"),
)

# Strictly <= 09:35:00 ET causal features for SHORT
FEATS_VANGUARD_0935: tuple[str, ...] = (
    "gap_z", "abs_gap_z", "gap_no_news", "rvol5", "cloc5", "b1_z", "rel_b1",
    "vol20", "log_dv20", "beta60", "mom_5d", "mom_20d", "mom_60d", "pos_20d", "tug_5d",
    "fb_sent_20d", "earn_pead_score", "m5_late_early_diff_20d_fill", "m5_amihud_20d_fill",
    "pre_cnt", "pre_qm", "pre_qmin", "pre_qmax", "pre_fbm", "pre_earn", "pre_anal",
    "gap_x_qw", "b1_x_qw",
)

# Strictly <= 09:35:00 ET causal features for LONG (`S_Long_CatRev` catalytic under-reacted breakout)
FEATS_VANGUARD_LONG_0935: tuple[str, ...] = (
    *FEATS_VANGUARD_0935,
    "hammer_strength",
    "dip_oversold",
    "cat_underreact",
    "base_headroom",
    "spy_above_sma200",
    "spy_mom_20d",
    "spx_breadth_50",
)

MKT_COLS_DEFAULT: tuple[str, ...] = (
    "spy_mom_20d", "spy_vol_20d", "qqq_spy_rel_20d", "spx_breadth_50", "spx_cs_disp_20d", "mkt_b1",
)

MONO_SHORT: dict[str, int] = {"pre_qm": -1, "pre_qmin": -1, "gap_no_news": 1}
MONO_LONG: dict[str, int] = {
    "pre_qm": 1,
    "pre_qmin": 1,
    "b1_z": 1,
    "cloc5": 1,
    "pos_20d": -1,
    "mom_20d": -1,
}

REQUIRED_SIGNAL_COLS: tuple[str, ...] = (
    "d", "sym", "side", "open_0940", "ret_exec", "prio", "ml_z",
    "gap", "gap_z", "dv20", "leg_tag", "stop_pct", "trail_arm_pct", "trail_giveback",
    "vwap_arm_pct", "vwap_min_time",
)

REQUIRED_VANGUARD_LIVE_WEIGHTS: tuple[str, ...] = (
    "vanguard_short_lgb.txt",
    "vanguard_short_cat.cbm",
    "vanguard_short_gate_5s.pt",
    "vanguard_long_lgb.txt",
    "vanguard_long_cat.cbm",
    "vanguard_long_gate_5s.pt",
    "vanguard_live_meta.json",
)


def _atomic_to_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    df.to_parquet(tmp, index=False, compression="zstd")
    os.replace(tmp, path)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


class CenturionEventGateNet(nn.Module):
    """Market-gated cross-event attention network trained with differentiable Top-K net-of-cost Sharpe loss."""

    def __init__(self, d_feat: int, d_mkt: int, d_model: int = 32, nhead: int = 4, dropout: float = 0.25):
        super().__init__()
        self.mkt_gate = nn.Sequential(
            nn.Linear(d_mkt, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, d_feat),
        )
        self.in_proj = nn.Linear(d_feat, d_model)
        self.inter_attn = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 1),
        )

    def forward(self, x_b: torch.Tensor, mkt_b: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        w = torch.softmax(self.mkt_gate(mkt_b), dim=-1)
        base = (x_b * w.unsqueeze(1)).sum(dim=-1)
        h = self.in_proj(x_b)
        h_cross = self.inter_attn(h, src_key_padding_mask=pad_mask)
        res = 0.30 * torch.tanh(self.head(h_cross).squeeze(-1))
        return base + res


def cost_aware_topk_loss(
    score: torch.Tensor, y_target: torch.Tensor, valid_mask: torch.Tensor, temp: float = 0.20
) -> torch.Tensor:
    masked_s = score.masked_fill(~valid_mask, -1e9)
    p_top = torch.softmax(masked_s / temp, dim=-1)
    top_ret = (p_top * y_target).sum(dim=-1)
    mean_r = top_ret.mean()
    std_r = top_ret.std(unbiased=False) + 1e-4
    cnt = valid_mask.sum(dim=-1, keepdim=True).clamp(min=1).float()
    s_dm = (score - (score * valid_mask).sum(dim=-1, keepdim=True) / cnt) * valid_mask
    y_dm = (y_target - (y_target * valid_mask).sum(dim=-1, keepdim=True) / cnt) * valid_mask
    valid_ic = valid_mask.sum(dim=-1) >= 2
    denom = torch.sqrt(((s_dm ** 2).sum(dim=-1) * (y_dm ** 2).sum(dim=-1)).clamp(min=0.0) + 1e-12)
    ic_day = torch.where(valid_ic, (s_dm * y_dm).sum(dim=-1) / denom, torch.zeros_like(denom))
    ic_mean = ic_day.sum() / valid_ic.float().sum().clamp(min=1.0)
    return -(mean_r / std_r) - 2.0 * mean_r - 0.5 * ic_mean


def resolve_0935_entry_bar(
    t_arr: Sequence[str] | np.ndarray,
    o_arr: np.ndarray,
    c_arr: np.ndarray,
) -> tuple[int, float, str] | None:
    """Resolve post-09:35 entry bar index & price under right-closed (Bar-End) 5m semantics and LULD pauses.

    - `"09:40"` Bar-End (`[09:35, 09:40) ET`) present -> normal `09:35:00 ET` fill (`"filled_0940"`).
    - `"09:35"` present & `"09:40"` missing (5m LULD pause) -> if `"09:45"` (`[09:40, 09:45) ET`) resumes,
      defer fill to `"09:45"` open (`"filled_0945_luld"`); else mark cancelled `"unfilled"` (`entry_idx = -1`).
    """
    t_idx = {str(tv): idx for idx, tv in enumerate(t_arr)}
    if "09:40" in t_idx:
        i40 = t_idx["09:40"]
        px40 = float(o_arr[i40])
        if np.isfinite(px40) and px40 > 0.0:
            return i40, px40, "filled_0940"
    if "09:35" not in t_idx:
        return None
    if "09:45" in t_idx:
        i45 = t_idx["09:45"]
        px45 = float(o_arr[i45])
        if np.isfinite(px45) and px45 > 0.0:
            return i45, px45, "filled_0945_luld"
    i35 = t_idx["09:35"]
    px_ref = float(c_arr[i35]) if (np.isfinite(c_arr[i35]) and float(c_arr[i35]) > 0.0) else float(o_arr[i35])
    return -1, px_ref, "unfilled"


def simulate_bar_by_bar_stop_and_trail(
    o_arr: np.ndarray,
    h_arr: np.ndarray,
    l_arr: np.ndarray,
    c_arr: np.ndarray,
    start_idx: int,
    stop_pct: float,
    trail_arm_pct: float,
    trail_giveback: float,
    side: str,
) -> float:
    """Simulate pessimistic 5m bar-by-bar protective stop + trailing profit from `start_idx` open to last bar close.

    On every 5m bar `j >= start_idx`:
    1. Check hard protective stop FIRST (`low <= stop_px` for LONG, `high >= stop_px` for SHORT) with gap-through fill.
    2. If trailing stop was ALREADY armed on a prior bar `< j`, check trailing stop hit BEFORE updating peak on bar `j`.
    3. Update peak excursion on bar `j`; if `peak_gain >= trail_arm_pct`, arm/tighten `trail_px`, and if bar `j` close
       already reversed past `trail_px`, exit pessimistically at `bar_close`.
    """
    if start_idx < 0 or start_idx >= len(o_arr):
        return 0.0
    ent = float(o_arr[start_idx])
    if not np.isfinite(ent) or ent <= 0.0:
        return 0.0
    is_short = side.strip().upper() == "SHORT"
    use_trail = float(trail_arm_pct) > 0.0 and 0.0 < float(trail_giveback) < 1.0

    if is_short:
        stop_px = ent * (1.0 + float(stop_pct))
        trough_px = ent
        armed = False
        trail_px = stop_px
        ex = float(c_arr[-1])
        for j in range(start_idx, len(o_arr)):
            bo = float(o_arr[j])
            bh = float(h_arr[j])
            bl = float(l_arr[j])
            bc = float(c_arr[j])
            if bh >= stop_px:
                ex = max(stop_px, bo)
                break
            if use_trail and armed and bh >= trail_px:
                ex = max(trail_px, bo)
                break
            if use_trail:
                if bl < trough_px:
                    trough_px = bl
                peak_gain = 1.0 - trough_px / ent
                if peak_gain >= float(trail_arm_pct):
                    armed = True
                    locked_gain = peak_gain * (1.0 - float(trail_giveback))
                    cand_trail = ent * (1.0 - locked_gain)
                    if cand_trail < trail_px:
                        trail_px = cand_trail
                        if bc >= trail_px:
                            ex = bc
                            break
                        # SHORT same-bar bounce sweep: bullish reversal (bc > bo) OR opened below trail_px
                        # (bo < trail_px) with bh >= trail_px. Bearish bars with bo >= trail_px & bc <= bo
                        # have bh >= bo >= trail_px BEFORE the arming drop and are NOT post-arm bounces.
                        if (bc > bo or bo < trail_px) and bh >= trail_px:
                            ex = trail_px
                            break
        return -(ex / ent - 1.0)

    stop_px = ent * (1.0 - float(stop_pct))
    peak_px = ent
    armed = False
    trail_px = stop_px
    ex = float(c_arr[-1])
    for j in range(start_idx, len(o_arr)):
        bo = float(o_arr[j])
        bh = float(h_arr[j])
        bl = float(l_arr[j])
        bc = float(c_arr[j])
        if bl <= stop_px:
            ex = min(stop_px, bo)
            break
        if use_trail and armed and bl <= trail_px:
            ex = min(trail_px, bo)
            break
        if use_trail:
            if bh > peak_px:
                peak_px = bh
            peak_gain = peak_px / ent - 1.0
            if peak_gain >= float(trail_arm_pct):
                armed = True
                locked_gain = peak_gain * (1.0 - float(trail_giveback))
                cand_trail = ent * (1.0 + locked_gain)
                if cand_trail > trail_px:
                    trail_px = cand_trail
                    if bc <= trail_px:
                        ex = bc
                        break
                    # LONG same-bar pullback sweep: bearish reversal (bc < bo) OR opened above trail_px
                    # (bo > trail_px) with bl <= trail_px. Bullish bars with bo <= trail_px & bc >= bo
                    # have bl <= bo <= trail_px BEFORE the arming rally and are NOT post-arm pullbacks.
                    if (bc < bo or bo > trail_px) and bl <= trail_px:
                        ex = trail_px
                        break
    return ex / ent - 1.0


def simulate_bar_by_bar_stop_and_vwap(
    o_arr: np.ndarray,
    h_arr: np.ndarray,
    l_arr: np.ndarray,
    c_arr: np.ndarray,
    v_arr: np.ndarray,
    t_arr: Sequence[str] | np.ndarray,
    start_idx: int,
    stop_pct: float,
    vwap_arm_pct: float,
    vwap_min_time: str,
    side: str,
) -> float:
    """Simulate pessimistic 5m bar-by-bar protective stop + cumulative intraday VWAP exit.

    Cumulative VWAP is computed causally from bar 0 (`09:35` = `09:30..09:35 ET`) with `cum_v > 0` protection.
    On every 5m bar `j >= start_idx`:
    1. Hard protective stop is ALWAYS checked FIRST (`low <= stop_px` for LONG, `high >= stop_px` for SHORT)
       with gap-through fill (`min(stop_px, bar_open)` / `max(stop_px, bar_open)`).
    2. If VWAP exit was ALREADY armed on a prior bar `< j` and `t_arr[j] >= vwap_min_time`, check bar close
       breaching `vwap[j]` BEFORE updating peak gain on bar `j`.
    3. Update peak excursion on bar `j`; once `peak_gain >= vwap_arm_pct`, arm VWAP exit; if `t_arr[j] >= vwap_min_time`
       and bar `j` close already breached `vwap[j]`, exit pessimistically at `bar_close`.
    """
    if start_idx < 0 or start_idx >= len(o_arr):
        return 0.0
    ent = float(o_arr[start_idx])
    if not np.isfinite(ent) or ent <= 0.0:
        return 0.0

    tp = (np.asarray(h_arr, dtype=np.float64) + np.asarray(l_arr, dtype=np.float64) + np.asarray(c_arr, dtype=np.float64)) / 3.0
    vol = np.maximum(np.asarray(v_arr, dtype=np.float64), 0.0)
    cum_pv = np.cumsum(tp * vol)
    cum_v = np.cumsum(vol)
    vwap = np.where(cum_v > 0.0, cum_pv / np.where(cum_v > 0.0, cum_v, 1.0), np.asarray(c_arr, dtype=np.float64))

    is_short = side.strip().upper() == "SHORT"
    use_vwap = float(vwap_arm_pct) > 0.0
    min_t = str(vwap_min_time or "09:40")

    if is_short:
        stop_px = ent * (1.0 + float(stop_pct))
        trough_px = ent
        armed = False
        ex = float(c_arr[-1])
        for j in range(start_idx, len(o_arr)):
            bo = float(o_arr[j])
            bh = float(h_arr[j])
            bl = float(l_arr[j])
            bc = float(c_arr[j])
            bt = str(t_arr[j])
            if bh >= stop_px:
                ex = max(stop_px, bo)
                break
            if use_vwap and armed and bt >= min_t and bc >= float(vwap[j]):
                ex = bc
                break
            if use_vwap:
                if bl < trough_px:
                    trough_px = bl
                peak_gain = 1.0 - trough_px / ent
                if peak_gain >= float(vwap_arm_pct):
                    armed = True
                    if bt >= min_t and bc >= float(vwap[j]):
                        ex = bc
                        break
        return -(ex / ent - 1.0)

    stop_px = ent * (1.0 - float(stop_pct))
    peak_px = ent
    armed = False
    ex = float(c_arr[-1])
    for j in range(start_idx, len(o_arr)):
        bo = float(o_arr[j])
        bh = float(h_arr[j])
        bl = float(l_arr[j])
        bc = float(c_arr[j])
        bt = str(t_arr[j])
        if bl <= stop_px:
            ex = min(stop_px, bo)
            break
        if use_vwap and armed and bt >= min_t and bc <= float(vwap[j]):
            ex = bc
            break
        if use_vwap:
            if bh > peak_px:
                peak_px = bh
            peak_gain = peak_px / ent - 1.0
            if peak_gain >= float(vwap_arm_pct):
                armed = True
                if bt >= min_t and bc <= float(vwap[j]):
                    ex = bc
                    break
    return ex / ent - 1.0


def add_vanguard_0935_features(df: pd.DataFrame) -> pd.DataFrame:
    """Attach strictly <= 09:35:00 ET derived features without mutating caller DataFrame."""
    out = df.copy()
    pre_cnt = out["pre_cnt"].fillna(0.0) if "pre_cnt" in out.columns else pd.Series(0.0, index=out.index)
    pre_qm = out["pre_qm"].fillna(0.0) if "pre_qm" in out.columns else pd.Series(0.0, index=out.index)
    vol20 = out["vol20"].fillna(0.02) if "vol20" in out.columns else pd.Series(0.02, index=out.index)
    b1_ret = out["b1_ret"].fillna(0.0) if "b1_ret" in out.columns else pd.Series(0.0, index=out.index)
    if "b1_z" not in out.columns:
        out["b1_z"] = (b1_ret / (vol20 + 1e-6)).astype(np.float32)
    b1_z = out["b1_z"].fillna(0.0)
    cloc5 = out["cloc5"].fillna(0.5) if "cloc5" in out.columns else pd.Series(0.5, index=out.index)
    pos_20d = out["pos_20d"].fillna(0.5) if "pos_20d" in out.columns else pd.Series(0.5, index=out.index)

    out["abs_gap_z"] = out["gap_z"].abs().astype(np.float32)
    out["gap_no_news"] = np.where(pre_cnt == 0, out["gap_z"], 0.0).astype(np.float32)
    out["log_dv20"] = np.log1p(out["dv20"].clip(lower=0.0)).astype(np.float32)
    out["gap_x_qw"] = (out["gap_z"] * pre_qm).astype(np.float32)
    out["b1_x_qw"] = (b1_z * pre_qm).astype(np.float32)
    out["hammer_strength"] = (b1_z * cloc5).astype(np.float32)
    out["dip_oversold"] = ((-out["gap_z"]).clip(0.0, 10.0) * (1.0 - pos_20d.clip(0.0, 1.0))).astype(np.float32)
    out["cat_underreact"] = (pre_qm * (1.0 - pos_20d.clip(0.0, 1.0))).astype(np.float32)
    out["base_headroom"] = (1.5 - out["gap_z"]).clip(0.0, 5.0).astype(np.float32)
    return out


def compute_vanguard_trigger_masks(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Compute strictly <= 09:35:00 ET boolean trigger masks for `S1/S2/S3` (SHORT), `S_Long_CatRev` (LONG), and legacy `L_DipHammer`.

    When `"news_ok"` is present and False on a row, `S2`, `L_DipHammer`, and `S_Long_CatRev` are all strictly masked False.
    """
    if "news_ok" in df.columns:
        news_ok = df["news_ok"].fillna(False).astype(bool)
    else:
        news_ok = pd.Series(True, index=df.index, dtype=bool)

    pre_cnt = df["pre_cnt"].fillna(0.0) if "pre_cnt" in df.columns else pd.Series(0.0, index=df.index)
    pre_qm = df["pre_qm"].fillna(0.0) if "pre_qm" in df.columns else pd.Series(0.0, index=df.index)
    pre_qmin = df["pre_qmin"].fillna(0.0) if "pre_qmin" in df.columns else pd.Series(0.0, index=df.index)
    pre_qmax = df["pre_qmax"].fillna(0.0) if "pre_qmax" in df.columns else pd.Series(0.0, index=df.index)
    mom_5d = df["mom_5d"].fillna(0.0) if "mom_5d" in df.columns else pd.Series(0.0, index=df.index)
    pos_20d = df["pos_20d"].fillna(0.5) if "pos_20d" in df.columns else pd.Series(0.5, index=df.index)
    spy_above = df["spy_above_sma200"].fillna(0.0) if "spy_above_sma200" in df.columns else pd.Series(0.0, index=df.index)
    spy_mom20 = df["spy_mom_20d"].fillna(0.0) if "spy_mom_20d" in df.columns else pd.Series(0.0, index=df.index)

    # SHORT legs: S1 excludes gap <= -10% (SEC Rule 201 SSR); S2 requires news_ok
    c_s1 = (pre_cnt > 0) & (pre_qm < -0.30) & (df["gap_z"] < -1.8) & (df["gap"] > -0.10) & (df["b1_ret"] < 0.0)
    c_s2 = news_ok & (df["gap_z"] > 2.2) & (pre_qmax < 0.35) & (mom_5d > 0.02) & (df["b1_ret"] < -0.002)
    c_s3 = (df["gap_z"] > 3.0) & (df["b1_ret"] < -0.003)

    # Legacy LONG leg: L_DipHammer (kept for reference/compat)
    non_bear = (spy_above > -0.03) | (spy_mom20 > 0.0)
    c_l_dip = (
        news_ok
        & non_bear
        & (df["dv20"] >= 5e7)
        & (pos_20d < 0.25)
        & (mom_5d < -0.020)
        & (df["gap_z"] < -0.8)
        & (pre_qmin >= -0.15)
        & (df["b1_ret"] > 0.0030)
        & (df["cloc5"] >= 0.65)
    )

    # Stage 2 LONG leg: S_Long_CatRev (catalyst-backed under-reacted low-base breakout)
    c_s_long = (
        news_ok
        & (df["dv20"] >= 5e7)
        & (pre_cnt > 0.0)
        & (pre_qm >= 0.30)
        & (pre_qmin >= 0.0)
        & (pos_20d < 0.30)
        & (df["gap_z"] <= 1.5)
        & (df["b1_ret"] > 0.0030)
        & (df["cloc5"] >= 0.65)
    )
    return {
        "news_ok": news_ok,
        "c_s1": c_s1.astype(bool),
        "c_s2": c_s2.astype(bool),
        "c_s3": c_s3.astype(bool),
        "c_short": (c_s1 | c_s2 | c_s3).astype(bool),
        "c_l_dip": c_l_dip.astype(bool),
        "c_s_long": c_s_long.astype(bool),
    }


def build_vanguard_walkforward_folds(
    calendar_dates: Sequence[Any],
    *,
    embargo_td: int = EMBARGO_TD_DEFAULT,
    windows: Sequence[tuple[str, str]] = SEMI_ANNUAL_TEST_WINDOWS,
) -> list[tuple[str, str, str]]:
    """Build expanding Walk-Forward folds `(train_end, test_start, test_end)` enforcing `>= embargo_td` trading days.

    Preserves all pre-2027 historical windows verbatim and dynamically extends semi-annually beyond 20261231.
    """
    cal = sorted({str(d).replace("-", "")[:8] for d in calendar_dates if str(d).strip()})
    if len(cal) <= embargo_td + 20:
        raise ValueError(f"Calendar too short ({len(cal)}) for embargo_td={embargo_td}")
    eff_windows = list(windows)
    if windows is SEMI_ANNUAL_TEST_WINDOWS and cal[-1] > "20261231":
        for yr in range(2027, int(cal[-1][:4]) + 1):
            eff_windows.append((f"{yr}0101", f"{yr}0630"))
            eff_windows.append((f"{yr}0701", f"{yr}1231"))
    out: list[tuple[str, str, str]] = []
    for te_s, te_e in eff_windows:
        i_te = next((idx for idx, d in enumerate(cal) if d >= te_s), None)
        if i_te is None or cal[i_te] > te_e or i_te < embargo_td:
            continue
        tr_end = cal[i_te - int(embargo_td)]
        out.append((tr_end, te_s, te_e))
    return out


def enrich_event_panel_with_5m_vwap_grid(
    ev_panel: pd.DataFrame,
    ib_5m_dir: Path,
    *,
    alpaca_5m_dir: Path | None = None,
    vwap_grid: Sequence[tuple[float, str]] = VWAP_GRID,
    max_workers: int = 8,
) -> pd.DataFrame:
    """Attach pessimistic 5m bar-by-bar stop+cumulative-VWAP labels for `vwap_grid` onto `is_event_0940` rows and strip post-09:35 cols."""
    if "is_event_0940" in ev_panel.columns:
        ev = ev_panel[ev_panel["is_event_0940"].fillna(False).astype(bool)].copy()
    else:
        m = (ev_panel["gap_z"].abs() >= 1.1) | (ev_panel["rvol5"] >= 1.6) | (ev_panel["pre_cnt"] > 0)
        ev = ev_panel[m].copy()

    ev["d"] = ev["d"].astype(str).str.replace("-", "", regex=False).str.slice(0, 8)
    ev = ev.sort_values(["d", "sym"]).reset_index(drop=True)
    ev["stop_pct_dec"] = np.maximum(0.025, 2.0 * ev["vol20"].fillna(0.02).to_numpy(dtype=np.float64)).astype(np.float32)

    sh_base = ev["sh_0940_20"].fillna(0.0).to_numpy(dtype=np.float32) if "sh_0940_20" in ev.columns else np.zeros(len(ev), dtype=np.float32)
    lg_base = ev["lg_0940_20"].fillna(0.0).to_numpy(dtype=np.float32) if "lg_0940_20" in ev.columns else np.zeros(len(ev), dtype=np.float32)
    sh_cols = {k: sh_base.copy() for k in range(len(vwap_grid))}
    lg_cols = {k: lg_base.copy() for k in range(len(vwap_grid))}

    open_0940_base = (
        ev["open_0940"].to_numpy(dtype=np.float64).copy()
        if "open_0940" in ev.columns
        else np.full(len(ev), np.nan, dtype=np.float64)
    )
    entry_status_col = (
        ev["entry_status"].astype(str).to_numpy(dtype=object).copy()
        if "entry_status" in ev.columns
        else np.full(len(ev), "filled_0940", dtype=object)
    )

    sym_groups: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    for sym, grp in ev.groupby("sym", sort=False):
        sym_groups.append(
            (
                str(sym),
                grp.index.to_numpy(dtype=np.int64),
                grp["d"].to_numpy(),
                grp["stop_pct_dec"].to_numpy(dtype=np.float64),
            )
        )

    alp_dir = alpaca_5m_dir if alpaca_5m_dir is not None else (ib_5m_dir.parent / "alpaca")

    def _scan_one(item: tuple[str, np.ndarray, np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        sym, row_idxs, d_arr, stp_arr = item
        p = ib_5m_dir / f"{sym}_5m_raw.csv"
        if not p.is_file():
            p = alp_dir / f"{sym}_5m.csv"
        if not p.is_file():
            return None
        try:
            bdf = pd.read_csv(p, usecols=["date", "open", "high", "low", "close", "volume"])
        except Exception:
            return None
        if bdf.empty:
            return None
        d_s = bdf["date"].str.slice(0, 8)
        target_set = set(d_arr.tolist())
        m_d = d_s.isin(target_set)
        if not m_d.any():
            return None
        bdf = bdf.loc[m_d].copy()
        t_s = bdf["date"].str.slice(9, 14)
        # Keep 09:35..15:55 so cumulative VWAP includes the opening 09:30..09:35 bar!
        m_t = (t_s >= "09:35") & (t_s <= "15:55")
        if not m_t.any():
            return None
        bdf = bdf.loc[m_t].copy()
        bdf["d"] = bdf["date"].str.slice(0, 8)
        bdf["t"] = bdf["date"].str.slice(9, 14)

        bars_by_d: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, float, str]] = {}
        for dv, g in bdf.groupby("d", sort=False):
            t_a = g["t"].to_numpy()
            oa_g = g["open"].to_numpy(dtype=np.float64)
            ca_g = g["close"].to_numpy(dtype=np.float64)
            ent_res = resolve_0935_entry_bar(t_a, oa_g, ca_g)
            if ent_res is None:
                continue
            i_ent, ent_px, ent_st = ent_res
            bars_by_d[str(dv)] = (
                oa_g,
                g["high"].to_numpy(dtype=np.float64),
                g["low"].to_numpy(dtype=np.float64),
                ca_g,
                g["volume"].to_numpy(dtype=np.float64),
                t_a,
                int(i_ent),
                float(ent_px),
                str(ent_st),
            )
        if not bars_by_d:
            return None

        n_g = len(vwap_grid)
        sh_mat = np.full((len(row_idxs), n_g), np.nan, dtype=np.float32)
        lg_mat = np.full((len(row_idxs), n_g), np.nan, dtype=np.float32)
        ent_px_arr = np.full(len(row_idxs), np.nan, dtype=np.float64)
        ent_st_arr = np.full(len(row_idxs), "", dtype=object)
        for loc_i, (dv, stp) in enumerate(zip(d_arr, stp_arr)):
            ohlcv = bars_by_d.get(str(dv))
            if ohlcv is None:
                continue
            oa, ha, la, ca, va, ta, i_ent, ent_px, ent_st = ohlcv
            ent_px_arr[loc_i] = ent_px
            ent_st_arr[loc_i] = ent_st
            if ent_st == "unfilled" or i_ent < 0:
                sh_mat[loc_i, :] = 0.0
                lg_mat[loc_i, :] = 0.0
            else:
                for gk, (arm, min_t) in enumerate(vwap_grid):
                    sh_mat[loc_i, gk] = simulate_bar_by_bar_stop_and_vwap(oa, ha, la, ca, va, ta, i_ent, float(stp), arm, min_t, "SHORT")
                    lg_mat[loc_i, gk] = simulate_bar_by_bar_stop_and_vwap(oa, ha, la, ca, va, ta, i_ent, float(stp), arm, min_t, "LONG")
        return row_idxs, sh_mat, lg_mat, ent_px_arr, ent_st_arr

    with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
        for res in pool.map(_scan_one, sym_groups):
            if res is None:
                continue
            r_idx, sh_m, lg_m, ent_px_arr, ent_st_arr = res
            ok_px = np.isfinite(ent_px_arr)
            if ok_px.any():
                open_0940_base[r_idx[ok_px]] = ent_px_arr[ok_px]
            for k_loc, st_v in enumerate(ent_st_arr):
                if st_v:
                    entry_status_col[r_idx[k_loc]] = st_v
            for gk in range(len(vwap_grid)):
                v_sh = sh_m[:, gk]
                ok_sh = np.isfinite(v_sh)
                if ok_sh.any():
                    sh_cols[gk][r_idx[ok_sh]] = v_sh[ok_sh]
                v_lg = lg_m[:, gk]
                ok_lg = np.isfinite(v_lg)
                if ok_lg.any():
                    lg_cols[gk][r_idx[ok_lg]] = v_lg[ok_lg]

    if "open_0940" in ev.columns or np.isfinite(open_0940_base).any():
        ev["open_0940"] = open_0940_base
    ev["entry_status"] = entry_status_col.astype(str)
    ev["is_unfilled"] = (ev["entry_status"] == "unfilled")

    for gk in range(len(vwap_grid)):
        ev[f"ret_sh_vwap_{gk}"] = sh_cols[gk]
        ev[f"ret_lg_vwap_{gk}"] = lg_cols[gk]

    # Physically strip any post-09:35 feature/label columns so downstream training can NEVER access >09:35 features
    forbidden_prefixes = ("morn_",)
    forbidden_exact = {
        "cloc15", "rng15", "b3_ret", "cloc30", "b6_ret", "b3_z", "b6_z", "rel_b3", "rel_b6",
        "mkt_b3", "mkt_b6", "raw_0950", "raw_1005", "sh_0950_20", "lg_0950_20", "sh_1005_20", "lg_1005_20",
        "y_ex_0950", "y_ex_1005", "mkt_0950", "mkt_1005",
    }
    keep_cols = [
        c for c in ev.columns
        if c not in forbidden_exact and not any(c.startswith(p) for p in forbidden_prefixes)
    ]
    return ev[keep_cols].copy()


def enrich_event_panel_with_5m_trail_grid(
    ev_panel: pd.DataFrame,
    ib_5m_dir: Path,
    *,
    alpaca_5m_dir: Path | None = None,
    trail_grid: Sequence[tuple[float, float]] = TRAIL_GRID,
    max_workers: int = 8,
) -> pd.DataFrame:
    """Attach pessimistic 5m bar-by-bar stop+trail labels for `trail_grid` onto `is_event_0940` rows and strip post-09:35 cols."""
    if "is_event_0940" in ev_panel.columns:
        ev = ev_panel[ev_panel["is_event_0940"].fillna(False).astype(bool)].copy()
    else:
        m = (ev_panel["gap_z"].abs() >= 1.1) | (ev_panel["rvol5"] >= 1.6) | (ev_panel["pre_cnt"] > 0)
        ev = ev_panel[m].copy()

    ev["d"] = ev["d"].astype(str).str.replace("-", "", regex=False).str.slice(0, 8)
    ev = ev.sort_values(["d", "sym"]).reset_index(drop=True)
    ev["stop_pct_dec"] = np.maximum(0.025, 2.0 * ev["vol20"].fillna(0.02).to_numpy(dtype=np.float64)).astype(np.float32)

    # Initialize grid columns with baseline protective stop returns (`sh_0940_20` / `lg_0940_20`)
    sh_base = ev["sh_0940_20"].fillna(0.0).to_numpy(dtype=np.float32) if "sh_0940_20" in ev.columns else np.zeros(len(ev), dtype=np.float32)
    lg_base = ev["lg_0940_20"].fillna(0.0).to_numpy(dtype=np.float32) if "lg_0940_20" in ev.columns else np.zeros(len(ev), dtype=np.float32)
    sh_cols = {k: sh_base.copy() for k in range(len(trail_grid))}
    lg_cols = {k: lg_base.copy() for k in range(len(trail_grid))}

    open_0940_base = (
        ev["open_0940"].to_numpy(dtype=np.float64).copy()
        if "open_0940" in ev.columns
        else np.full(len(ev), np.nan, dtype=np.float64)
    )
    entry_status_col = (
        ev["entry_status"].astype(str).to_numpy(dtype=object).copy()
        if "entry_status" in ev.columns
        else np.full(len(ev), "filled_0940", dtype=object)
    )

    sym_groups: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    for sym, grp in ev.groupby("sym", sort=False):
        sym_groups.append(
            (
                str(sym),
                grp.index.to_numpy(dtype=np.int64),
                grp["d"].to_numpy(),
                grp["stop_pct_dec"].to_numpy(dtype=np.float64),
            )
        )

    alp_dir = alpaca_5m_dir if alpaca_5m_dir is not None else (ib_5m_dir.parent / "alpaca")

    def _scan_one(item: tuple[str, np.ndarray, np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        sym, row_idxs, d_arr, stp_arr = item
        p = ib_5m_dir / f"{sym}_5m_raw.csv"
        if not p.is_file():
            p = alp_dir / f"{sym}_5m.csv"
        if not p.is_file():
            return None
        try:
            bdf = pd.read_csv(p, usecols=["date", "open", "high", "low", "close"])
        except Exception:
            return None
        if bdf.empty:
            return None
        d_s = bdf["date"].str.slice(0, 8)
        target_set = set(d_arr.tolist())
        m_d = d_s.isin(target_set)
        if not m_d.any():
            return None
        bdf = bdf.loc[m_d].copy()
        t_s = bdf["date"].str.slice(9, 14)
        m_t = (t_s >= "09:35") & (t_s <= "15:55")
        if not m_t.any():
            return None
        bdf = bdf.loc[m_t].copy()
        bdf["d"] = bdf["date"].str.slice(0, 8)
        bdf["t"] = bdf["date"].str.slice(9, 14)

        bars_by_d: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, float, str]] = {}
        for dv, g in bdf.groupby("d", sort=False):
            t_a = g["t"].to_numpy()
            oa_g = g["open"].to_numpy(dtype=np.float64)
            ca_g = g["close"].to_numpy(dtype=np.float64)
            ent_res = resolve_0935_entry_bar(t_a, oa_g, ca_g)
            if ent_res is None:
                continue
            i_ent, ent_px, ent_st = ent_res
            bars_by_d[str(dv)] = (
                oa_g,
                g["high"].to_numpy(dtype=np.float64),
                g["low"].to_numpy(dtype=np.float64),
                ca_g,
                int(i_ent),
                float(ent_px),
                str(ent_st),
            )
        if not bars_by_d:
            return None

        n_g = len(trail_grid)
        sh_mat = np.full((len(row_idxs), n_g), np.nan, dtype=np.float32)
        lg_mat = np.full((len(row_idxs), n_g), np.nan, dtype=np.float32)
        ent_px_arr = np.full(len(row_idxs), np.nan, dtype=np.float64)
        ent_st_arr = np.full(len(row_idxs), "", dtype=object)
        for loc_i, (dv, stp) in enumerate(zip(d_arr, stp_arr)):
            ohlc = bars_by_d.get(str(dv))
            if ohlc is None:
                continue
            oa, ha, la, ca, i_ent, ent_px, ent_st = ohlc
            ent_px_arr[loc_i] = ent_px
            ent_st_arr[loc_i] = ent_st
            if ent_st == "unfilled" or i_ent < 0:
                sh_mat[loc_i, :] = 0.0
                lg_mat[loc_i, :] = 0.0
            else:
                for gk, (arm, gb) in enumerate(trail_grid):
                    sh_mat[loc_i, gk] = simulate_bar_by_bar_stop_and_trail(oa, ha, la, ca, i_ent, float(stp), arm, gb, "SHORT")
                    lg_mat[loc_i, gk] = simulate_bar_by_bar_stop_and_trail(oa, ha, la, ca, i_ent, float(stp), arm, gb, "LONG")
        return row_idxs, sh_mat, lg_mat, ent_px_arr, ent_st_arr

    with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
        for res in pool.map(_scan_one, sym_groups):
            if res is None:
                continue
            r_idx, sh_m, lg_m, ent_px_arr, ent_st_arr = res
            ok_px = np.isfinite(ent_px_arr)
            if ok_px.any():
                open_0940_base[r_idx[ok_px]] = ent_px_arr[ok_px]
            for k_loc, st_v in enumerate(ent_st_arr):
                if st_v:
                    entry_status_col[r_idx[k_loc]] = st_v
            for gk in range(len(trail_grid)):
                v_sh = sh_m[:, gk]
                ok_sh = np.isfinite(v_sh)
                if ok_sh.any():
                    sh_cols[gk][r_idx[ok_sh]] = v_sh[ok_sh]
                v_lg = lg_m[:, gk]
                ok_lg = np.isfinite(v_lg)
                if ok_lg.any():
                    lg_cols[gk][r_idx[ok_lg]] = v_lg[ok_lg]

    if "open_0940" in ev.columns or np.isfinite(open_0940_base).any():
        ev["open_0940"] = open_0940_base
    ev["entry_status"] = entry_status_col.astype(str)
    ev["is_unfilled"] = (ev["entry_status"] == "unfilled")

    for gk in range(len(trail_grid)):
        ev[f"ret_sh_trail_{gk}"] = sh_cols[gk]
        ev[f"ret_lg_trail_{gk}"] = lg_cols[gk]

    # Physically strip any post-09:35 feature/label columns so downstream training can NEVER access >09:35 features
    forbidden_prefixes = ("morn_",)
    forbidden_exact = {
        "cloc15", "rng15", "b3_ret", "cloc30", "b6_ret", "b3_z", "b6_z", "rel_b3", "rel_b6",
        "mkt_b3", "mkt_b6", "raw_0950", "raw_1005", "sh_0950_20", "lg_0950_20", "sh_1005_20", "lg_1005_20",
        "y_ex_0950", "y_ex_1005", "mkt_0950", "mkt_1005",
    }
    keep_cols = [
        c for c in ev.columns
        if c not in forbidden_exact and not any(c.startswith(p) for p in forbidden_prefixes)
    ]
    return ev[keep_cols].copy()


def _daily_net_sharpe(df: pd.DataFrame, ret_col: str, slip_rt: float = SLIP_RT_2X) -> tuple[float, float, int]:
    if df.empty or ret_col not in df.columns:
        return -999.0, 0.0, 0
    if "is_unfilled" in df.columns:
        unfilled = df["is_unfilled"].fillna(False).astype(bool).to_numpy()
    elif "entry_status" in df.columns:
        unfilled = (df["entry_status"].astype(str) == "unfilled").to_numpy()
    else:
        unfilled = np.zeros(len(df), dtype=bool)
    slip_vec = np.where(unfilled, 0.0, float(slip_rt))
    net = df[ret_col].to_numpy(dtype=np.float64) - slip_vec
    by_d = pd.Series(net).groupby(df["d"].to_numpy()).mean()
    if len(by_d) < 10:
        return -999.0, float(np.mean(net)) if len(net) else 0.0, int(len(df))
    mu = float(by_d.mean())
    sd = float(by_d.std(ddof=0))
    sh = (mu / sd) * math.sqrt(252.0) if sd > 1e-12 else 0.0
    return float(sh), float(np.mean(net)), int(len(df))


def select_is_vwap_configs(
    ev: pd.DataFrame,
    vwap_grid: Sequence[tuple[float, str]] = VWAP_GRID,
    *,
    is_start: str = IS_START_YMD,
    is_end: str = IS_END_YMD,
    slip_rt_2x: float = SLIP_RT_2X,
    long_mode: str = "s_long_catrev",
) -> dict[str, Any]:
    """Select `(vwap_arm_pct, vwap_min_time)` for SHORT and LONG STRICTLY on IS (`is_start .. is_end`)."""
    is_df = ev[(ev["d"] >= is_start) & (ev["d"] <= is_end)].copy()
    masks = compute_vanguard_trigger_masks(is_df)
    sh_df = is_df[masks["c_short"]]
    lg_mask_key = "c_s_long" if long_mode == "s_long_catrev" else "c_l_dip"
    lg_df = is_df[masks[lg_mask_key]]

    best_sh = (0, vwap_grid[0], -999.0, 0.0, 0)
    sh_diagnostics: list[dict[str, Any]] = []
    for gk, cfg in enumerate(vwap_grid):
        col = f"ret_sh_vwap_{gk}"
        if col not in is_df.columns:
            continue
        sh_score, mean_net, cnt = _daily_net_sharpe(sh_df, col, slip_rt=slip_rt_2x)
        sh_diagnostics.append({
            "idx": gk, "arm": cfg[0], "min_time": cfg[1],
            "is_sharpe_2x": round(sh_score, 4), "is_mean_net_2x": round(mean_net, 6), "n": cnt,
        })
        if sh_score > best_sh[2]:
            best_sh = (gk, cfg, sh_score, mean_net, cnt)

    best_lg = (0, vwap_grid[0], -999.0, 0.0, 0)
    lg_diagnostics: list[dict[str, Any]] = []
    for gk, cfg in enumerate(vwap_grid):
        col = f"ret_lg_vwap_{gk}"
        if col not in is_df.columns:
            continue
        lg_score, mean_net, cnt = _daily_net_sharpe(lg_df, col, slip_rt=slip_rt_2x)
        lg_diagnostics.append({
            "idx": gk, "arm": cfg[0], "min_time": cfg[1],
            "is_sharpe_2x": round(lg_score, 4), "is_mean_net_2x": round(mean_net, 6), "n": cnt,
        })
        if lg_score > best_lg[2]:
            best_lg = (gk, cfg, lg_score, mean_net, cnt)

    return {
        "is_window": f"{is_start}..{is_end}",
        "exit_mode": "cumulative_vwap",
        "long_mode": long_mode,
        "short_idx": int(best_sh[0]),
        "short_ret_col": f"ret_sh_vwap_{best_sh[0]}",
        "short_vwap": (float(best_sh[1][0]), str(best_sh[1][1])),
        "short_is_sharpe_2x": round(float(best_sh[2]), 4),
        "short_grid": sh_diagnostics,
        "long_idx": int(best_lg[0]),
        "long_ret_col": f"ret_lg_vwap_{best_lg[0]}",
        "long_vwap": (float(best_lg[1][0]), str(best_lg[1][1])),
        "long_is_sharpe_2x": round(float(best_lg[2]), 4),
        "long_grid": lg_diagnostics,
    }


def select_is_trail_configs(
    ev: pd.DataFrame,
    trail_grid: Sequence[tuple[float, float]] = TRAIL_GRID,
    *,
    is_start: str = IS_START_YMD,
    is_end: str = IS_END_YMD,
    slip_rt_2x: float = SLIP_RT_2X,
) -> dict[str, Any]:
    """Select `(trail_arm_pct, trail_giveback)` for SHORT and LONG STRICTLY on IS (`is_start .. is_end`)."""
    is_df = ev[(ev["d"] >= is_start) & (ev["d"] <= is_end)].copy()
    masks = compute_vanguard_trigger_masks(is_df)
    sh_df = is_df[masks["c_short"]]
    lg_df = is_df[masks["c_l_dip"]]

    best_sh = (0, trail_grid[0], -999.0, 0.0, 0)
    sh_diagnostics: list[dict[str, Any]] = []
    for gk, cfg in enumerate(trail_grid):
        col = f"ret_sh_trail_{gk}"
        if col not in is_df.columns:
            continue
        sh_score, mean_net, cnt = _daily_net_sharpe(sh_df, col, slip_rt=slip_rt_2x)
        sh_diagnostics.append({"idx": gk, "arm": cfg[0], "giveback": cfg[1], "is_sharpe_2x": round(sh_score, 4), "is_mean_net_2x": round(mean_net, 6), "n": cnt})
        if sh_score > best_sh[2]:
            best_sh = (gk, cfg, sh_score, mean_net, cnt)

    best_lg = (0, trail_grid[0], -999.0, 0.0, 0)
    lg_diagnostics: list[dict[str, Any]] = []
    for gk, cfg in enumerate(trail_grid):
        col = f"ret_lg_trail_{gk}"
        if col not in is_df.columns:
            continue
        lg_score, mean_net, cnt = _daily_net_sharpe(lg_df, col, slip_rt=slip_rt_2x)
        lg_diagnostics.append({"idx": gk, "arm": cfg[0], "giveback": cfg[1], "is_sharpe_2x": round(lg_score, 4), "is_mean_net_2x": round(mean_net, 6), "n": cnt})
        if lg_score > best_lg[2]:
            best_lg = (gk, cfg, lg_score, mean_net, cnt)

    return {
        "is_window": f"{is_start}..{is_end}",
        "short_idx": int(best_sh[0]),
        "short_ret_col": f"ret_sh_trail_{best_sh[0]}",
        "short_trail": (float(best_sh[1][0]), float(best_sh[1][1])),
        "short_is_sharpe_2x": round(float(best_sh[2]), 4),
        "short_grid": sh_diagnostics,
        "long_idx": int(best_lg[0]),
        "long_ret_col": f"ret_lg_trail_{best_lg[0]}",
        "long_trail": (float(best_lg[1][0]), float(best_lg[1][1])),
        "long_is_sharpe_2x": round(float(best_lg[2]), 4),
        "long_grid": lg_diagnostics,
    }


def _cs_rank_norm(df: pd.DataFrame, cols: Sequence[str], date_col: str = "d") -> np.ndarray:
    out = np.zeros((len(df), len(cols)), dtype=np.float32)
    if df.empty:
        return out
    grp = df.groupby(date_col)
    for j, c in enumerate(cols):
        rk = grp[c].rank(pct=True)
        out[:, j] = (rk * 2.0 - 1.0).fillna(0.0).to_numpy(dtype=np.float32)
    return out


def _pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _build_3d_batches(
    df: pd.DataFrame, x_mat: np.ndarray, mkt_mat: np.ndarray, y_vec: np.ndarray, date_col: str = "d"
):
    dates = df[date_col].to_numpy()
    _, idx_starts, counts = np.unique(dates, return_index=True, return_counts=True)
    order = np.argsort(idx_starts)
    idx_starts = idx_starts[order]
    counts = counts[order]
    t_days = len(idx_starts)
    n_max = int(counts.max())
    d_feat = x_mat.shape[1]
    d_mkt = mkt_mat.shape[1]

    x_3d = np.zeros((t_days, n_max, d_feat), dtype=np.float32)
    mkt_2d = np.zeros((t_days, d_mkt), dtype=np.float32)
    y_2d = np.zeros((t_days, n_max), dtype=np.float32)
    mask_2d = np.zeros((t_days, n_max), dtype=bool)
    slices = []
    for t, (st, cnt) in enumerate(zip(idx_starts, counts)):
        ed = st + cnt
        x_3d[t, :cnt, :] = x_mat[st:ed]
        mkt_2d[t, :] = mkt_mat[st]
        y_2d[t, :cnt] = y_vec[st:ed]
        mask_2d[t, :cnt] = True
        slices.append((st, ed, cnt))
    return x_3d, mkt_2d, y_2d, mask_2d, slices


def train_5seed_gate(
    tr_df: pd.DataFrame,
    te_df: pd.DataFrame | None,
    x_tr: np.ndarray,
    x_te: np.ndarray | None,
    mkt_tr: np.ndarray,
    mkt_te: np.ndarray | None,
    y_tr: np.ndarray,
    device: torch.device,
    *,
    date_col: str = "d",
    epochs: int = 16,
    save_path: Path | None = None,
) -> np.ndarray:
    x3_tr, m2_tr, y2_tr, v2_tr, _ = _build_3d_batches(tr_df, x_tr, mkt_tr, y_tr, date_col)
    has_te = te_df is not None and x_te is not None and mkt_te is not None and len(te_df) > 0
    if has_te:
        assert te_df is not None and x_te is not None and mkt_te is not None
        x3_te, m2_te, _, v2_te, sl_te = _build_3d_batches(
            te_df, x_te, mkt_te, np.zeros(len(te_df), dtype=np.float32), date_col
        )
        preds_all = np.zeros(len(te_df), dtype=np.float32)
        xt_te = torch.from_numpy(x3_te).float().to(device)
        mt_te = torch.from_numpy(m2_te).float().to(device)
        vt_te = torch.from_numpy(v2_te).to(device)
    else:
        preds_all = np.zeros(0, dtype=np.float32)

    use_bf16 = device.type == "cuda"
    d_feat, d_mkt = x_tr.shape[1], mkt_tr.shape[1]

    xt_tr = torch.from_numpy(x3_tr).float().to(device)
    mt_tr = torch.from_numpy(m2_tr).float().to(device)
    yt_tr = torch.from_numpy(y2_tr).float().to(device)
    vt_tr = torch.from_numpy(v2_tr).to(device)

    t_tr = xt_tr.shape[0]
    bs = 64
    saved_states: list[dict[str, torch.Tensor]] = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        np.random.seed(seed)
        net = CenturionEventGateNet(d_feat, d_mkt, d_model=32, nhead=4, dropout=0.25).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=2e-2)
        net.train()
        for _ in range(epochs):
            perm = torch.randperm(t_tr, device=device)
            for i in range(0, t_tr, bs):
                idx = perm[i : i + bs]
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    sc = net(xt_tr[idx], mt_tr[idx], ~vt_tr[idx])
                    loss = cost_aware_topk_loss(sc.float(), yt_tr[idx], vt_tr[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()

        net.eval()
        state_cpu = {k: v.detach().cpu() for k, v in net.state_dict().items()}
        for pname, tensor in state_cpu.items():
            if not torch.isfinite(tensor).all():
                raise RuntimeError(f"Non-finite parameter {pname!r} detected in CenturionEventGateNet (seed={seed})")
        if save_path is not None:
            saved_states.append(state_cpu)
        if has_te:
            assert te_df is not None
            fold_p = np.zeros(len(te_df), dtype=np.float32)
            with torch.no_grad():
                for i in range(0, xt_te.shape[0], bs):
                    j = min(i + bs, xt_te.shape[0])
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        sc = net(xt_te[i:j], mt_te[i:j], ~vt_te[i:j]).float().cpu().numpy()
                    for loc_t in range(j - i):
                        st, ed, cnt = sl_te[i + loc_t]
                        fold_p[st:ed] = sc[loc_t, :cnt]
            if not np.isfinite(fold_p).all():
                raise RuntimeError(f"Non-finite test predictions detected in CenturionEventGateNet (seed={seed})")
            preds_all += fold_p / len(SEEDS)

    if has_te and not np.isfinite(preds_all).all():
        raise RuntimeError("Non-finite blended predictions detected in train_5seed_gate")
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = save_path.with_name(f".{save_path.name}.tmp.{os.getpid()}")
        torch.save({"d_feat": d_feat, "d_mkt": d_mkt, "states": saved_states}, tmp_path)
        os.replace(tmp_path, save_path)
    return preds_all


def compute_causal_z_for_day(
    hist_df: pd.DataFrame,
    raw_preds: dict[str, np.ndarray],
    cols: tuple[str, str, str],
    *,
    domain_mask: pd.Series | None = None,
    min_days: int = 10,
    weights: tuple[float, float, float] = (0.45, 0.30, 0.25),
) -> np.ndarray:
    """Compute strictly `< target_d` causal expanding Z-score blend for a single live day.

    Uses the EXACT same daily mean / `std().replace(0.0, np.nan)` / `expanding(min_days).mean()`
    normalizer as `compute_causal_expanding_ml_z` so live and offline backtest `ml_z` match to <=1e-6.
    Raises `ValueError` if any historical prediction column is 100% NaN or live predictions are non-finite.
    """
    n_rows = len(next(iter(raw_preds.values()))) if raw_preds else 0
    if n_rows == 0 or hist_df.empty:
        return np.zeros(n_rows, dtype=np.float32)

    ref_df = hist_df[domain_mask.reindex(hist_df.index).fillna(False)] if domain_mask is not None else hist_df
    if ref_df.empty:
        return np.zeros(n_rows, dtype=np.float32)

    blend = np.zeros(n_rows, dtype=np.float32)
    for w, col in zip(weights, cols):
        raw = np.asarray(raw_preds[col], dtype=np.float32)
        if not np.isfinite(raw).all():
            raise ValueError(f"Non-finite live predictions in {col!r}; refusing silent zero fallback")
        if col not in ref_df.columns or not np.isfinite(pd.to_numeric(ref_df[col], errors="coerce").to_numpy()).any():
            raise ValueError(f"Historical prediction column {col!r} has no finite values (broken/NaN model)")
        d_mu = ref_df.groupby("d", sort=True)[col].mean()
        d_sd = ref_df.groupby("d", sort=True)[col].std().replace(0.0, np.nan)
        exp_mu = d_mu.expanding(min_days).mean().ffill()
        exp_sd = d_sd.expanding(min_days).mean().ffill()
        mu_v = float(exp_mu.iloc[-1]) if not exp_mu.empty and pd.notna(exp_mu.iloc[-1]) else float("nan")
        sd_v = float(exp_sd.iloc[-1]) if not exp_sd.empty and pd.notna(exp_sd.iloc[-1]) else float("nan")
        if np.isfinite(mu_v) and np.isfinite(sd_v) and sd_v > 1e-6:
            z = ((raw - np.float32(mu_v)) / np.float32(sd_v + 1e-6)).astype(np.float32)
        else:
            z = np.zeros(n_rows, dtype=np.float32)
        blend += np.float32(w) * z
    return blend


def compute_causal_expanding_ml_z(
    wf_df: pd.DataFrame,
    cols: tuple[str, str, str],
    *,
    domain_mask: pd.Series | None = None,
    min_days: int = 10,
) -> pd.Series:
    """Compute strictly `< d` causal expanding Z-score blend (`0.45*cat + 0.30*lgb + 0.25*gate`).

    Zero lookahead guarantee: day `D`'s mean/std normalizer uses ONLY prior days strictly `< D` (`.shift(1)`).
    Raises `ValueError` if any prediction column is entirely NaN in `ref_df` (never silently masks broken weights as z=0).
    """
    df_sorted = wf_df.sort_values(["d", "sym"]).copy()
    ref_df = df_sorted[domain_mask.reindex(df_sorted.index).fillna(False)] if domain_mask is not None else df_sorted
    weights = (0.45, 0.30, 0.25)
    blend = np.zeros(len(wf_df), dtype=np.float32)

    for w, col in zip(weights, cols):
        if ref_df.empty:
            continue
        if col not in ref_df.columns or not np.isfinite(pd.to_numeric(ref_df[col], errors="coerce").to_numpy()).any():
            raise ValueError(f"Column {col!r} in compute_causal_expanding_ml_z has no finite values (broken/NaN model)")
        d_mu = ref_df.groupby("d", sort=True)[col].mean()
        d_sd = ref_df.groupby("d", sort=True)[col].std().replace(0.0, np.nan)
        exp_mu = d_mu.expanding(min_days).mean().shift(1)
        exp_sd = d_sd.expanding(min_days).mean().shift(1)
        # Map onto all dates (including days missing from ref_df via forward-fill of strictly prior stats)
        all_days = pd.Index(sorted(wf_df["d"].unique()))
        mu_map = exp_mu.reindex(all_days).ffill()
        sd_map = exp_sd.reindex(all_days).ffill()
        raw = wf_df[col].to_numpy(dtype=np.float32)
        mu_v = wf_df["d"].map(mu_map).to_numpy(dtype=np.float32)
        sd_v = wf_df["d"].map(sd_map).to_numpy(dtype=np.float32)
        valid = np.isfinite(mu_v) & np.isfinite(sd_v) & (sd_v > 1e-6)
        z = np.where(valid, (raw - mu_v) / (np.where(valid, sd_v, 1.0) + 1e-6), 0.0).astype(np.float32)
        blend += np.float32(w) * z
    return pd.Series(blend, index=wf_df.index, dtype=np.float32)


def _long_domain_mask(df: pd.DataFrame, long_mode: str = "s_long_catrev") -> pd.Series:
    if "dv20" not in df.columns:
        return pd.Series(False, index=df.index, dtype=bool)
    if long_mode == "l_dip_hammer":
        if "gap_z" not in df.columns:
            return pd.Series(False, index=df.index, dtype=bool)
        return (df["gap_z"] < 0.0) & (df["dv20"] >= 3e7)
    pre_cnt = df["pre_cnt"].fillna(0.0) if "pre_cnt" in df.columns else pd.Series(0.0, index=df.index)
    pre_qm = df["pre_qm"].fillna(0.0) if "pre_qm" in df.columns else pd.Series(0.0, index=df.index)
    return (pre_cnt > 0.0) & (pre_qm >= 0.15) & (df["dv20"] >= 3e7)


def select_is_ml_thresholds(
    wf_df: pd.DataFrame,
    *,
    short_ret_col: str,
    long_ret_col: str,
    thr_grid: Sequence[float] = ML_THR_GRID,
    is_start: str = IS_START_YMD,
    is_end: str = IS_END_YMD,
    slip_rt_2x: float = SLIP_RT_2X,
    long_mode: str = "s_long_catrev",
) -> dict[str, Any]:
    """Select `ml_thr_short` and `ml_thr_long` STRICTLY on IS (`is_start .. is_end`) under 2x slippage."""
    df = wf_df.sort_values(["d", "sym"]).reset_index(drop=True)
    df["ml_z_short"] = compute_causal_expanding_ml_z(
        df, ("pred_cat_short", "pred_lgb_short", "pred_gate_short")
    )
    lg_dom = _long_domain_mask(df, long_mode=long_mode)
    df["ml_z_long"] = compute_causal_expanding_ml_z(
        df, ("pred_cat_long", "pred_lgb_long", "pred_gate_long"), domain_mask=lg_dom
    )

    is_df = df[(df["d"] >= is_start) & (df["d"] <= is_end)].copy()
    masks = compute_vanguard_trigger_masks(is_df)
    sh_is = is_df[masks["c_short"]]
    lg_is = is_df[masks["c_s_long" if long_mode == "s_long_catrev" else "c_l_dip"]]

    best_thr_sh = (float(thr_grid[0]), -999.0, 0)
    sh_thr_grid_diag: list[dict[str, Any]] = []
    for thr in thr_grid:
        sub = sh_is[sh_is["ml_z_short"] >= float(thr)]
        if len(sub) < max(50, int(0.35 * len(sh_is))):
            continue
        sh_val, sh_mu, cnt = _daily_net_sharpe(sub, short_ret_col, slip_rt=slip_rt_2x)
        sh_thr_grid_diag.append({"thr": float(thr), "is_sharpe_2x": round(sh_val, 4), "is_mean_net_2x": round(sh_mu, 6), "n": cnt})
        if sh_val > best_thr_sh[1]:
            best_thr_sh = (float(thr), sh_val, cnt)

    best_thr_lg = (float(thr_grid[0]), -999.0, 0)
    lg_thr_grid_diag: list[dict[str, Any]] = []
    for thr in thr_grid:
        sub = lg_is[lg_is["ml_z_long"] >= float(thr)]
        if len(sub) < max(30, int(0.25 * len(lg_is))):
            continue
        lg_val, lg_mu, cnt = _daily_net_sharpe(sub, long_ret_col, slip_rt=slip_rt_2x)
        lg_thr_grid_diag.append({"thr": float(thr), "is_sharpe_2x": round(lg_val, 4), "is_mean_net_2x": round(lg_mu, 6), "n": cnt})
        if lg_val > best_thr_lg[1]:
            best_thr_lg = (float(thr), lg_val, cnt)

    return {
        "long_mode": long_mode,
        "ml_thr_short": best_thr_sh[0],
        "short_is_sharpe_2x_filtered": round(best_thr_sh[1], 4),
        "short_is_trades": best_thr_sh[2],
        "short_thr_grid": sh_thr_grid_diag,
        "ml_thr_long": best_thr_lg[0],
        "long_is_sharpe_2x_filtered": round(best_thr_lg[1], 4),
        "long_is_trades": best_thr_lg[2],
        "long_thr_grid": lg_thr_grid_diag,
    }


def build_vanguard_signal_table(
    wf_df: pd.DataFrame,
    *,
    short_ret_col: str,
    long_ret_col: str,
    short_trail: tuple[float, float] = (0.0, 0.0),
    long_trail: tuple[float, float] = (0.0, 0.0),
    short_vwap: tuple[float, str] = (0.0, "09:40"),
    long_vwap: tuple[float, str] = (0.0, "09:40"),
    ml_thr_short: float,
    ml_thr_long: float,
    long_mode: str = "s_long_catrev",
) -> pd.DataFrame:
    """Build final strictly causal dual-direction `vanguard_intraday_signals` DataFrame."""
    df = wf_df.sort_values(["d", "sym"]).reset_index(drop=True)
    if "is_event_0940" in df.columns:
        df = df[df["is_event_0940"].fillna(False).astype(bool)].reset_index(drop=True)

    df["ml_z_short"] = compute_causal_expanding_ml_z(
        df, ("pred_cat_short", "pred_lgb_short", "pred_gate_short")
    )
    lg_dom = _long_domain_mask(df, long_mode=long_mode)
    df["ml_z_long"] = compute_causal_expanding_ml_z(
        df, ("pred_cat_long", "pred_lgb_long", "pred_gate_long"), domain_mask=lg_dom
    )

    if "open_0940" not in df.columns:
        df["open_0940"] = (df["open_1d"] * (1.0 + df["b1_ret"].fillna(0.0))).astype(np.float32)
    stop_pct_s = np.maximum(0.025, 2.0 * df["vol20"].fillna(0.02).to_numpy(dtype=np.float64)).astype(np.float32)
    df["stop_pct"] = stop_pct_s

    masks = compute_vanguard_trigger_masks(df)

    # 1. SHORT candidates
    m_sh = masks["c_short"] & (df["ml_z_short"] >= float(ml_thr_short))
    sh_sub = df.loc[m_sh].copy()
    if not sh_sub.empty:
        c_s2_sub = masks["c_s2"].loc[m_sh]
        c_s3_sub = masks["c_s3"].loc[m_sh]
        sh_sub["side"] = "SHORT"
        sh_sub["ml_z"] = sh_sub["ml_z_short"].astype(np.float32)
        sh_sub["ret_exec"] = sh_sub[short_ret_col].astype(np.float32)
        pre_qmin_s = sh_sub["pre_qmin"].fillna(0.0) if "pre_qmin" in sh_sub.columns else 0.0
        sh_sub["prio"] = (
            sh_sub["gap_z"].abs()
            * (1.0 + (-pre_qmin_s).clip(0.0, 1.0))
            * (1.0 + 0.4 * sh_sub["ml_z"].clip(-1.0, 3.0))
        ).astype(np.float32)
        sh_sub["leg_tag"] = np.where(c_s2_sub, "S2_Overheat", np.where(c_s3_sub, "S3_ExtGap", "S1_BadNews"))
        sh_sub["trail_arm_pct"] = np.float32(short_trail[0])
        sh_sub["trail_giveback"] = np.float32(short_trail[1])
        sh_sub["vwap_arm_pct"] = np.float32(short_vwap[0])
        sh_sub["vwap_min_time"] = str(short_vwap[1])

    # 2. LONG candidates (`S_Long_CatRev` default, legacy `L_DipHammer` optional)
    is_catrev = long_mode == "s_long_catrev"
    m_lg = masks["c_s_long" if is_catrev else "c_l_dip"] & (df["ml_z_long"] >= float(ml_thr_long))
    lg_sub = df.loc[m_lg].copy()
    if not lg_sub.empty:
        lg_sub["side"] = "LONG"
        lg_sub["ml_z"] = lg_sub["ml_z_long"].astype(np.float32)
        lg_sub["ret_exec"] = lg_sub[long_ret_col].astype(np.float32)
        if is_catrev:
            pos20_l = lg_sub["pos_20d"].fillna(0.30) if "pos_20d" in lg_sub.columns else pd.Series(0.30, index=lg_sub.index)
            pre_qm_l = lg_sub["pre_qm"].fillna(0.30) if "pre_qm" in lg_sub.columns else pd.Series(0.30, index=lg_sub.index)
            lg_sub["prio"] = (
                (1.5 + 2.0 * pre_qm_l.clip(0.0, 1.0))
                * (1.0 + 3.0 * (0.30 - pos20_l).clip(0.0, 0.30))
                * (1.0 + 25.0 * lg_sub["b1_ret"].clip(0.0, 0.08))
                * (1.0 + 0.4 * lg_sub["ml_z"].clip(-1.0, 3.0))
            ).astype(np.float32)
            lg_sub["leg_tag"] = "S_Long_CatRev"
        else:
            pos20_l = lg_sub["pos_20d"].fillna(0.25) if "pos_20d" in lg_sub.columns else pd.Series(0.25, index=lg_sub.index)
            lg_sub["prio"] = (
                lg_sub["gap_z"].abs()
                * (1.5 + (0.25 - pos20_l).clip(0.0, 0.25) * 4.0)
                * (1.0 + 40.0 * lg_sub["b1_ret"].clip(0.0, 0.10))
                * (1.0 + 0.4 * lg_sub["ml_z"].clip(-1.0, 3.0))
            ).astype(np.float32)
            lg_sub["leg_tag"] = "L_DipHammer"
        lg_sub["trail_arm_pct"] = np.float32(long_trail[0])
        lg_sub["trail_giveback"] = np.float32(long_trail[1])
        lg_sub["vwap_arm_pct"] = np.float32(long_vwap[0])
        lg_sub["vwap_min_time"] = str(long_vwap[1])

    extra_keep = [
        c for c in ("vol20", "b1_ret", "cloc5", "pre_cnt", "pre_qm", "pre_qmin", "pre_qmax", "mom_5d", "pos_20d", "sh_0940_20", "lg_0940_20", "raw_0940")
        if c in df.columns
    ]
    all_cols = list(REQUIRED_SIGNAL_COLS) + [c for c in extra_keep if c not in REQUIRED_SIGNAL_COLS]

    parts = [sub[all_cols] for sub in (sh_sub, lg_sub) if not sub.empty]
    if not parts:
        return pd.DataFrame(columns=all_cols)

    combined = pd.concat(parts, ignore_index=True)
    combined = (
        combined.sort_values(["d", "prio", "sym"], ascending=[True, False, True])
        .drop_duplicates(subset=["d", "sym"], keep="first")
        .reset_index(drop=True)
    )
    return combined


def run_18fold_training_pipeline(
    enriched_panel_path: Path,
    out_dir: Path,
    models_dir: Path,
    *,
    embargo_td: int = EMBARGO_TD_DEFAULT,
    backend_label: str = "",
) -> dict[str, Any]:
    """Execute IS-only trail selection + 18-fold Expanding Walk-Forward (`15d` embargo) + Live Fold export."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    device = _pick_device()
    print(f"[Vanguard-Train] Device={device}, embargo_td={embargo_td}", flush=True)

    ev = pd.read_parquet(enriched_panel_path)
    ev["d"] = ev["d"].astype(str).str.replace("-", "", regex=False).str.slice(0, 8)
    ev = add_vanguard_0935_features(ev).sort_values(["d", "sym"]).reset_index(drop=True)

    feats_short = list(FEATS_VANGUARD_0935)
    feats_long = list(FEATS_VANGUARD_LONG_0935)
    for c in set(feats_short) | set(feats_long):
        if c not in ev.columns:
            ev[c] = 0.0
        ev[c] = ev[c].fillna(0.0).astype(np.float32)

    mkt_cols = [c for c in MKT_COLS_DEFAULT if c in ev.columns]
    if not mkt_cols:
        ev["mkt_b1"] = 0.0
        mkt_cols = ["mkt_b1"]
    mkt_mat = np.clip(ev[mkt_cols].fillna(0.0).to_numpy(dtype=np.float32), -5.0, 5.0)

    # Step 1: Strictly IS (2018-2022) selection of cumulative VWAP (or legacy trail) exit parameters under 2x slippage
    long_mode = "s_long_catrev"
    use_vwap_grid = "ret_sh_vwap_0" in ev.columns and "ret_lg_vwap_0" in ev.columns
    if use_vwap_grid:
        exit_sel = select_is_vwap_configs(
            ev, VWAP_GRID, is_start=IS_START_YMD, is_end=IS_END_YMD, slip_rt_2x=SLIP_RT_2X, long_mode=long_mode
        )
        short_ret_col = str(exit_sel["short_ret_col"])
        long_ret_col = str(exit_sel["long_ret_col"])
        short_vwap = (float(exit_sel["short_vwap"][0]), str(exit_sel["short_vwap"][1]))
        long_vwap = (float(exit_sel["long_vwap"][0]), str(exit_sel["long_vwap"][1]))
        short_trail = (0.0, 0.0)
        long_trail = (0.0, 0.0)
        print(
            f"[Vanguard-IS] Selected SHORT vwap={short_vwap} (IS 2x Sh={exit_sel['short_is_sharpe_2x']}), "
            f"LONG ({long_mode}) vwap={long_vwap} (IS 2x Sh={exit_sel['long_is_sharpe_2x']})",
            flush=True,
        )
    else:
        exit_sel = select_is_trail_configs(ev, TRAIL_GRID, is_start=IS_START_YMD, is_end=IS_END_YMD, slip_rt_2x=SLIP_RT_2X)
        short_ret_col = str(exit_sel["short_ret_col"])
        long_ret_col = str(exit_sel["long_ret_col"])
        short_trail = (float(exit_sel["short_trail"][0]), float(exit_sel["short_trail"][1]))
        long_trail = (float(exit_sel["long_trail"][0]), float(exit_sel["long_trail"][1]))
        short_vwap = (0.0, "09:40")
        long_vwap = (0.0, "09:40")
        print(
            f"[Vanguard-IS] Selected SHORT trail={short_trail} (IS 2x Sh={exit_sel['short_is_sharpe_2x']}), "
            f"LONG trail={long_trail} (IS 2x Sh={exit_sel['long_is_sharpe_2x']})",
            flush=True,
        )

    x_short_all = _cs_rank_norm(ev, feats_short, "d")
    x_long_all = _cs_rank_norm(ev, feats_long, "d")

    folds = build_vanguard_walkforward_folds(ev["d"].unique(), embargo_td=embargo_td)
    mono_short_list = [MONO_SHORT.get(c, 0) for c in feats_short]
    mono_long_list = [MONO_LONG.get(c, 0) for c in feats_long]
    cat_task = "GPU" if device.type == "cuda" else "CPU"
    long_dom_all = _long_domain_mask(ev, long_mode=long_mode).to_numpy()

    oos_chunks: list[pd.DataFrame] = []
    for fi, (tr_e, te_s, te_e) in enumerate(folds):
        m_tr = (ev["d"] <= tr_e).to_numpy()
        m_te = ((ev["d"] >= te_s) & (ev["d"] <= te_e)).to_numpy()
        if m_tr.sum() < 200 or m_te.sum() == 0:
            continue

        tr_df = ev.loc[m_tr].reset_index(drop=True)
        te_df = ev.loc[m_te].reset_index(drop=True)

        # 1) SHORT 18-fold ensemble (LGBM + CatBoost + 5-seed CenturionEventGateNet)
        y_sh = np.clip(tr_df[short_ret_col].to_numpy(dtype=np.float32), -0.10, 0.15)
        lgb_sh = lgb.LGBMRegressor(
            n_estimators=220, learning_rate=0.03, num_leaves=15, min_child_samples=150,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=6.0, reg_lambda=15.0,
            monotone_constraints=mono_short_list, random_state=42 + fi, verbose=-1,
        )
        lgb_sh.fit(x_short_all[m_tr], y_sh)
        cat_sh = CatBoostRegressor(
            iterations=300, learning_rate=0.04, depth=5, l2_leaf_reg=12.0,
            random_seed=42 + fi, verbose=0, task_type=cat_task,
        )
        cat_sh.fit(x_short_all[m_tr], y_sh)
        gate_sh = train_5seed_gate(
            tr_df, te_df, x_short_all[m_tr], x_short_all[m_te], mkt_mat[m_tr], mkt_mat[m_te],
            y_sh - SLIP_RT_1X, device, date_col="d", epochs=16,
        )

        # 2) LONG Catalytic Under-Reacted Breakout (`S_Long_CatRev`) 18-fold ensemble
        m_tr_lg = m_tr & long_dom_all
        if m_tr_lg.sum() < 150:
            m_tr_lg = m_tr
        tr_lg_df = ev.loc[m_tr_lg].reset_index(drop=True)
        y_lg = np.clip(tr_lg_df[long_ret_col].to_numpy(dtype=np.float32), -0.10, 0.15)
        lgb_lg = lgb.LGBMRegressor(
            n_estimators=200, learning_rate=0.03, num_leaves=15, min_child_samples=100,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=6.0, reg_lambda=15.0,
            monotone_constraints=mono_long_list, random_state=542 + fi, verbose=-1,
        )
        lgb_lg.fit(x_long_all[m_tr_lg], y_lg)
        cat_lg = CatBoostRegressor(
            iterations=280, learning_rate=0.04, depth=5, l2_leaf_reg=12.0,
            random_seed=542 + fi, verbose=0, task_type=cat_task,
        )
        cat_lg.fit(x_long_all[m_tr_lg], y_lg)
        gate_lg = train_5seed_gate(
            tr_lg_df, te_df, x_long_all[m_tr_lg], x_long_all[m_te], mkt_mat[m_tr_lg], mkt_mat[m_te],
            y_lg - SLIP_RT_1X, device, date_col="d", epochs=16,
        )

        chunk = te_df.copy()
        chunk["pred_lgb_short"] = lgb_sh.predict(x_short_all[m_te]).astype(np.float32)
        chunk["pred_cat_short"] = np.asarray(cat_sh.predict(x_short_all[m_te]), dtype=np.float32)
        chunk["pred_gate_short"] = gate_sh
        chunk["pred_lgb_long"] = lgb_lg.predict(x_long_all[m_te]).astype(np.float32)
        chunk["pred_cat_long"] = np.asarray(cat_lg.predict(x_long_all[m_te]), dtype=np.float32)
        chunk["pred_gate_long"] = gate_lg
        oos_chunks.append(chunk)
        print(
            f"  [Vanguard Fold {fi+1:2d}/{len(folds)}] tr<={tr_e} | te={te_s}..{te_e} "
            f"(tr_sh={len(tr_df)}, tr_lg={len(tr_lg_df)}, te={len(te_df)}) elapsed={time.time()-t0:.1f}s",
            flush=True,
        )

    wf_preds = pd.concat(oos_chunks, ignore_index=True).sort_values(["d", "sym"]).reset_index(drop=True)
    _atomic_to_parquet(wf_preds, out_dir / "vanguard_preds_wf.parquet")

    # Step 2: Select ML thresholds strictly on IS (2018-2022)
    thr_sel = select_is_ml_thresholds(
        wf_preds,
        short_ret_col=short_ret_col,
        long_ret_col=long_ret_col,
        is_start=IS_START_YMD,
        is_end=IS_END_YMD,
        slip_rt_2x=SLIP_RT_2X,
        long_mode=long_mode,
    )
    ml_thr_short = float(thr_sel["ml_thr_short"])
    ml_thr_long = float(thr_sel["ml_thr_long"])
    print(f"[Vanguard-IS] Selected thresholds: ml_thr_short={ml_thr_short}, ml_thr_long={ml_thr_long}", flush=True)

    # Step 3: Build & export vanguard_intraday_signals.parquet (never touching centurion_intraday_signals.parquet!)
    sig_df = build_vanguard_signal_table(
        wf_preds,
        short_ret_col=short_ret_col,
        long_ret_col=long_ret_col,
        short_trail=short_trail,
        long_trail=long_trail,
        short_vwap=short_vwap,
        long_vwap=long_vwap,
        ml_thr_short=ml_thr_short,
        ml_thr_long=ml_thr_long,
        long_mode=long_mode,
    )
    _atomic_to_parquet(sig_df, out_dir / "vanguard_intraday_signals.parquet")

    # Step 4: Train dynamic Live Fold (strict 15-trading-day embargo before latest panel date) & save vanguard_* weights
    cal_all = sorted(ev["d"].unique())
    live_tr_end = cal_all[max(0, len(cal_all) - 1 - int(embargo_td))]
    m_live_sh = (ev["d"] <= live_tr_end).to_numpy()
    m_live_lg = m_live_sh & long_dom_all
    if m_live_lg.sum() < 150:
        m_live_lg = m_live_sh

    tr_live_sh = ev.loc[m_live_sh].reset_index(drop=True)
    y_live_sh = np.clip(tr_live_sh[short_ret_col].to_numpy(dtype=np.float32), -0.10, 0.15)
    lgb_live_sh = lgb.LGBMRegressor(
        n_estimators=220, learning_rate=0.03, num_leaves=15, min_child_samples=150,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=6.0, reg_lambda=15.0,
        monotone_constraints=mono_short_list, random_state=901, verbose=-1,
    )
    lgb_live_sh.fit(x_short_all[m_live_sh], y_live_sh)
    cat_live_sh = CatBoostRegressor(
        iterations=300, learning_rate=0.04, depth=5, l2_leaf_reg=12.0,
        random_seed=901, verbose=0, task_type=cat_task,
    )
    cat_live_sh.fit(x_short_all[m_live_sh], y_live_sh)
    train_5seed_gate(
        tr_live_sh, None, x_short_all[m_live_sh], None, mkt_mat[m_live_sh], None,
        y_live_sh - SLIP_RT_1X, device, date_col="d", epochs=16,
        save_path=models_dir / "vanguard_short_gate_5s.pt",
    )
    tmp_ls = models_dir / f".vanguard_short_lgb.txt.tmp.{os.getpid()}"
    lgb_live_sh.booster_.save_model(str(tmp_ls))
    os.replace(tmp_ls, models_dir / "vanguard_short_lgb.txt")
    tmp_cs = models_dir / f".vanguard_short_cat.cbm.tmp.{os.getpid()}"
    cat_live_sh.save_model(str(tmp_cs))
    os.replace(tmp_cs, models_dir / "vanguard_short_cat.cbm")

    tr_live_lg = ev.loc[m_live_lg].reset_index(drop=True)
    y_live_lg = np.clip(tr_live_lg[long_ret_col].to_numpy(dtype=np.float32), -0.10, 0.15)
    lgb_live_lg = lgb.LGBMRegressor(
        n_estimators=200, learning_rate=0.03, num_leaves=15, min_child_samples=100,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=6.0, reg_lambda=15.0,
        monotone_constraints=mono_long_list, random_state=902, verbose=-1,
    )
    lgb_live_lg.fit(x_long_all[m_live_lg], y_live_lg)
    cat_live_lg = CatBoostRegressor(
        iterations=280, learning_rate=0.04, depth=5, l2_leaf_reg=12.0,
        random_seed=902, verbose=0, task_type=cat_task,
    )
    cat_live_lg.fit(x_long_all[m_live_lg], y_live_lg)
    train_5seed_gate(
        tr_live_lg, None, x_long_all[m_live_lg], None, mkt_mat[m_live_lg], None,
        y_live_lg - SLIP_RT_1X, device, date_col="d", epochs=16,
        save_path=models_dir / "vanguard_long_gate_5s.pt",
    )
    tmp_ll = models_dir / f".vanguard_long_lgb.txt.tmp.{os.getpid()}"
    lgb_live_lg.booster_.save_model(str(tmp_ll))
    os.replace(tmp_ll, models_dir / "vanguard_long_lgb.txt")
    tmp_cl = models_dir / f".vanguard_long_cat.cbm.tmp.{os.getpid()}"
    cat_live_lg.save_model(str(tmp_cl))
    os.replace(tmp_cl, models_dir / "vanguard_long_cat.cbm")

    # Summarize IS vs OOS candidate metrics (for transparent reporting, never re-selecting!)
    def _summarize_slice(sub: pd.DataFrame) -> dict[str, Any]:
        sh_1x, mu_1x, n = _daily_net_sharpe(sub, "ret_exec", slip_rt=SLIP_RT_1X)
        sh_2x, mu_2x, _ = _daily_net_sharpe(sub, "ret_exec", slip_rt=SLIP_RT_2X)
        return {
            "trades": n,
            "sharpe_1x_12bp": round(sh_1x, 4),
            "mean_net_1x_12bp": round(mu_1x, 6),
            "sharpe_2x_24bp": round(sh_2x, 4),
            "mean_net_2x_24bp": round(mu_2x, 6),
        }

    sig_is = sig_df[(sig_df["d"] >= IS_START_YMD) & (sig_df["d"] <= IS_END_YMD)]
    sig_oos = sig_df[sig_df["d"] >= OOS_START_YMD]
    metrics_summary = {
        "IS_2018_2022": {
            "ALL": _summarize_slice(sig_is),
            "SHORT": _summarize_slice(sig_is[sig_is["side"] == "SHORT"]),
            "LONG": _summarize_slice(sig_is[sig_is["side"] == "LONG"]),
        },
        "OOS_2023_2026": {
            "ALL": _summarize_slice(sig_oos),
            "SHORT": _summarize_slice(sig_oos[sig_oos["side"] == "SHORT"]),
            "LONG": _summarize_slice(sig_oos[sig_oos["side"] == "LONG"]),
        },
    }

    backend_used = backend_label or ("colab-cuda" if device.type == "cuda" else str(device))
    live_meta = {
        "schema_version": "us_vanguard.live_meta.v2",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "backend": backend_used,
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else str(device),
        "embargo_td": int(embargo_td),
        "live_train_end": live_tr_end,
        "latest_panel_date": cal_all[-1],
        "long_mode": long_mode,
        "feats_short": feats_short,
        "feats_long": feats_long,
        "mkt_cols": mkt_cols,
        "ml_thr_short": ml_thr_short,
        "ml_thr_long": ml_thr_long,
        "short_trail_arm_pct": float(short_trail[0]),
        "short_trail_giveback": float(short_trail[1]),
        "long_trail_arm_pct": float(long_trail[0]),
        "long_trail_giveback": float(long_trail[1]),
        "short_vwap_arm_pct": float(short_vwap[0]),
        "short_vwap_min_time": str(short_vwap[1]),
        "long_vwap_arm_pct": float(long_vwap[0]),
        "long_vwap_min_time": str(long_vwap[1]),
    }
    _atomic_write_text(models_dir / "vanguard_live_meta.json", json.dumps(live_meta, indent=2))

    model_meta = {
        "schema_version": "us_vanguard.model_meta.v2",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "backend": backend_used,
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else str(device),
        "long_mode": long_mode,
        "folds": len(folds),
        "embargo_td": int(embargo_td),
        "wf_rows": int(len(wf_preds)),
        "signal_rows": int(len(sig_df)),
        "short_signal_rows": int((sig_df["side"] == "SHORT").sum()),
        "long_signal_rows": int((sig_df["side"] == "LONG").sum()),
        "is_selection": exit_sel,
        "is_threshold_selection": thr_sel,
        "metrics_summary": metrics_summary,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    _atomic_write_text(out_dir / "vanguard_model_meta.json", json.dumps(model_meta, indent=2))
    print(f"[Vanguard-Train] COMPLETE in {model_meta['elapsed_sec']}s: signals={len(sig_df)}", flush=True)
    return model_meta


_COLAB_VANGUARD_KERNEL_CODE = r'''
import json, pathlib, subprocess, sys, tarfile, time

p = pathlib.Path(__REMOTE_DIR_ABS__)
status_p = p / __STATUS_NAME__
try:
    t0 = time.time()
    import torch
    print(f"[Colab-Kernel] torch={torch.__version__} cuda={torch.cuda.is_available()} gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE'}", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lightgbm", "catboost", "pyarrow"], check=True)
    raw = b"".join((p / f"vang_bundle_part_{i:03d}.bin").read_bytes() for i in range(__N_PARTS__))
    bundle_tar = p / "vang_bundle.tar.gz"
    bundle_tar.write_bytes(raw)
    work = p / "work"
    work.mkdir(parents=True, exist_ok=True)
    with tarfile.open(bundle_tar, "r:gz") as tf:
        tf.extractall(work)

    out_cache = p / "out_cache"
    out_models = p / "out_models"
    out_cache.mkdir(parents=True, exist_ok=True)
    out_models.mkdir(parents=True, exist_ok=True)

    gpu_nm = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    be_lbl = "colab-a100-gpu" if "A100" in gpu_nm.upper() else ("colab-l4-gpu" if "L4" in gpu_nm.upper() else "colab-cuda")
    cmd = [
        sys.executable, "-u", str(work / "04_build_and_train_vanguard.py"),
        "--mode", "train-only",
        "--enriched-panel", str(work / "enriched_event_panel.parquet"),
        "--out-dir", str(out_cache),
        "--models-dir", str(out_models),
        "--embargo-td", str(__EMBARGO_TD__),
        "--backend-label", be_lbl,
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"04_build_and_train_vanguard.py exited {rc}")

    out_tar = p / "vanguard_artifacts.tar.gz"
    with tarfile.open(out_tar, "w:gz") as tf:
        for item in sorted(out_cache.iterdir()):
            tf.add(item, arcname=f"cache/{item.name}")
        for item in sorted(out_models.iterdir()):
            tf.add(item, arcname=f"models/{item.name}")
    status_p.write_text(json.dumps({"status": "ok", "rc": 0, "elapsed_sec": round(time.time() - t0, 2)}))
except Exception as e:
    status_p.write_text(json.dumps({"status": "err", "rc": 1, "error": str(e)}))
    raise
'''


def run_colab_18fold_and_install(
    enriched_panel_path: Path,
    out_dir: Path,
    models_dir: Path,
    *,
    preferred_runtime_name: str = "runtimes/r-f5ccc827-4632-49a1-b96e-9933beed97b6",
    embargo_td: int = EMBARGO_TD_DEFAULT,
    release_runtime: bool = True,
) -> dict[str, Any]:
    """Upload enriched <=09:35 event panel to active Colab L4 GPU, run 18-fold + live-fold training, verify & install, and release GPU."""
    repo_root = Path(__file__).resolve().parent.parent
    if str(repo_root) not in sys.path:
        sys.path.append(str(repo_root))

    from cn_data_hub.v2.colab_auto_runtime import (
        ColabAutoRuntime,
        ColabRuntimeHandle,
        _extract_connection_info,
        colab_detect_prefix,
        colab_download_file,
        colab_ensure_dir,
        colab_run_kernel_code,
        colab_upload_bytes_parallel,
        normalize_accelerator_name,
    )

    buf = io.BytesIO()
    script_self = Path(__file__).resolve()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=5) as tf:
        tf.add(enriched_panel_path, arcname="enriched_event_panel.parquet")
        tf.add(script_self, arcname="04_build_and_train_vanguard.py")
    blob = buf.getvalue()
    print(f"[Vanguard-Colab] Packed enriched causal bundle ({len(blob) / 1e6:.2f} MB)", flush=True)

    auto = ColabAutoRuntime(gpu_order=("L4", "T4", "A100"))
    rt_handle: ColabRuntimeHandle | None = None

    # Reuse already-active L4 runtime if available (zero duplicate allocation!)
    active_list = auto._colab_api("GET", "/v1beta/runtimes").get("runtimes") or []
    chosen_item: dict[str, Any] | None = None
    for item in active_list:
        if not isinstance(item, dict):
            continue
        nm = str(item.get("name") or "").strip()
        u_i, t_i = _extract_connection_info(item)
        if nm and u_i and t_i and nm == preferred_runtime_name:
            chosen_item = item
            break
    if chosen_item is None:
        for item in active_list:
            if not isinstance(item, dict):
                continue
            nm = str(item.get("name") or "").strip()
            u_i, t_i = _extract_connection_info(item)
            spec = item.get("runtimeSpec") if isinstance(item.get("runtimeSpec"), dict) else {}
            accel = normalize_accelerator_name(spec.get("accelerator"))
            if nm and u_i and t_i and accel in ("L4", "A100", "T4"):
                chosen_item = item
                break

    try:
        if chosen_item is not None:
            rt_name = str(chosen_item["name"]).strip()
            rt_url, rt_tok = _extract_connection_info(chosen_item)
            spec = chosen_item.get("runtimeSpec") if isinstance(chosen_item.get("runtimeSpec"), dict) else {}
            accel = normalize_accelerator_name(spec.get("accelerator")) or "L4"
            shape = str(spec.get("shape") or "SHAPE_STANDARD")
            auto._secrets.extend([rt_url, rt_tok])
            rt_handle = ColabRuntimeHandle(
                url=rt_url,
                token=rt_tok,
                owned=bool(release_runtime),
                runtime_name=rt_name,
                accelerator=accel,
                shape=shape,
                proxy_url=auto.proxy_url,
                _secrets=list(auto._secrets),
            )
            auto.handle = rt_handle
            if release_runtime:
                auto._install_signal_guards()
            print(f"[Vanguard-Colab] Attached to active Colab GPU runtime ({rt_name} / {accel}, keep={not release_runtime})", flush=True)
        else:
            rt_handle = auto.acquire()
            if release_runtime:
                rt_handle.owned = True

        assert rt_handle is not None
        remote_dir_name = "us_vanguard_18fold_colab"
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            out_tar = td_path / "vanguard_artifacts.tar.gz"
            sess = rt_handle.session()
            prefix = colab_detect_prefix(rt_handle, sess)
            remote_rel = f"{prefix}/{remote_dir_name}" if prefix else remote_dir_name
            remote_abs = f"/content/{remote_dir_name}"
            colab_ensure_dir(rt_handle, sess, remote_rel)

            n_parts = colab_upload_bytes_parallel(
                rt_handle, remote_rel, blob, prefix_name="vang_bundle_part", part_bytes=3 * 1024 * 1024, max_workers=6
            )
            status_name = f".status_vang_{uuid.uuid4().hex[:8]}.json"
            code = (
                _COLAB_VANGUARD_KERNEL_CODE
                .replace("__REMOTE_DIR_ABS__", repr(remote_abs))
                .replace("__STATUS_NAME__", repr(status_name))
                .replace("__N_PARTS__", str(n_parts))
                .replace("__EMBARGO_TD__", str(int(embargo_td)))
            )
            rc = colab_run_kernel_code(
                rt_handle, sess, code, status_rel_path=f"{remote_rel}/{status_name}", timeout_sec=3600
            )
            if rc != 0:
                raise RuntimeError(f"Colab L4 Vanguard 18-fold training failed (rc={rc})")

            colab_download_file(rt_handle, sess, f"{remote_rel}/vanguard_artifacts.tar.gz", out_tar)
            extracted = td_path / "extracted"
            extracted.mkdir(parents=True, exist_ok=True)
            with tarfile.open(out_tar, "r:gz") as tf:
                tf.extractall(extracted)

            # Strictly verify all expected cache + live model artifacts BEFORE atomic install
            req_cache = ("vanguard_intraday_signals.parquet", "vanguard_model_meta.json", "vanguard_preds_wf.parquet")
            for fn in req_cache:
                fp = extracted / "cache" / fn
                if not fp.is_file() or fp.stat().st_size == 0:
                    raise RuntimeError(f"Missing or empty Colab cache artifact: {fn}")
            for fn in REQUIRED_VANGUARD_LIVE_WEIGHTS:
                fp = extracted / "models" / fn
                if not fp.is_file() or fp.stat().st_size == 0:
                    raise RuntimeError(f"Missing or empty Colab live model artifact: {fn}")

            sig_check = pd.read_parquet(extracted / "cache" / "vanguard_intraday_signals.parquet")
            missing_cols = set(REQUIRED_SIGNAL_COLS) - set(sig_check.columns)
            if missing_cols:
                raise RuntimeError(f"vanguard_intraday_signals.parquet missing required cols: {missing_cols}")

            # Verify WF predictions & .pt gate weights contain zero NaNs before atomic install
            wf_check = pd.read_parquet(
                extracted / "cache" / "vanguard_preds_wf.parquet",
                columns=[
                    "pred_cat_short", "pred_lgb_short", "pred_gate_short",
                    "pred_cat_long", "pred_lgb_long", "pred_gate_long",
                ],
            )
            for pcol in wf_check.columns:
                vals = pd.to_numeric(wf_check[pcol], errors="coerce").to_numpy()
                if not np.isfinite(vals).any() or np.isnan(vals).any():
                    raise RuntimeError(f"vanguard_preds_wf.parquet column {pcol!r} contains NaN/non-finite values")
            for pt_name in ("vanguard_short_gate_5s.pt", "vanguard_long_gate_5s.pt"):
                pt_obj = torch.load(extracted / "models" / pt_name, map_location="cpu", weights_only=False)
                for s_idx, st in enumerate(pt_obj.get("states") or []):
                    for pname, tensor in st.items():
                        if not torch.isfinite(tensor).all():
                            raise RuntimeError(f"Non-finite parameter {pname!r} in {pt_name} state[{s_idx}]")

            out_dir.mkdir(parents=True, exist_ok=True)
            models_dir.mkdir(parents=True, exist_ok=True)
            for fn in req_cache:
                src = extracted / "cache" / fn
                tmp_dst = out_dir / f".{fn}.tmp.{os.getpid()}"
                shutil.copy2(src, tmp_dst)
                os.replace(tmp_dst, out_dir / fn)

            # Install weights first, vanguard_live_meta.json last
            ordered_models = [fn for fn in REQUIRED_VANGUARD_LIVE_WEIGHTS if fn != "vanguard_live_meta.json"] + ["vanguard_live_meta.json"]
            for fn in ordered_models:
                src = extracted / "models" / fn
                tmp_dst = models_dir / f".{fn}.tmp.{os.getpid()}"
                shutil.copy2(src, tmp_dst)
                os.replace(tmp_dst, models_dir / fn)

            meta = json.loads((out_dir / "vanguard_model_meta.json").read_text(encoding="utf-8"))
            return meta
    finally:
        if release_runtime and auto.handle is not None:
            auto.handle.owned = True
            deleted = auto.release()
            # Also stop sniper keep-alive via local bridge if running so no new GPU is queued
            try:
                from cn_data_hub.io import load_json
                import requests

                bridge_p = auto.panel_data_dir / "bridge.json"
                if bridge_p.is_file():
                    bridge = load_json(bridge_p, default={})
                    b_url = str(bridge.get("url") or "").strip().rstrip("/")
                    b_tok = str(bridge.get("token") or "").strip()
                    if b_url:
                        hdrs = {"Content-Type": "application/json"}
                        if b_tok:
                            hdrs["X-Antigravity-Token"] = b_tok
                            hdrs["Authorization"] = f"Bearer {b_tok}"
                        s_loc = requests.Session()
                        s_loc.trust_env = False
                        s_loc.proxies = {}
                        s_loc.post(f"{b_url}/api/ai/sniper/stop", headers=hdrs, json={}, timeout=3.0)
            except Exception:
                pass
            print(f"[Vanguard-Colab] Runtime release verified={deleted}", flush=True)


def run_offline_vanguard_pit_audit(
    ev_panel_path: Path,
    apex_panel_path: Path,
    signals_path: Path,
    wf_preds_path: Path | None = None,
) -> dict[str, Any]:
    """Verify `same-day match == 0.0000` on lagged D-1 features, truncation invariance == 0.0, and SSR/schema invariants."""
    ev = pd.read_parquet(ev_panel_path, columns=["d", "sym", "mom_5d", "pos_20d"])
    panel = pd.read_parquet(apex_panel_path, columns=["date", "symbol", "mom_5d", "pos_20d"])
    panel["d"] = pd.to_datetime(panel["date"]).dt.strftime("%Y%m%d")
    sample = (
        ev.dropna(subset=["mom_5d", "pos_20d"])
        .drop_duplicates(["d", "sym"])
        .head(500)
        .merge(panel.rename(columns={"symbol": "sym"}), on=["d", "sym"], how="inner", suffixes=("_ev", "_sameday"))
    )
    same_mom5 = float((np.abs(sample["mom_5d_ev"] - sample["mom_5d_sameday"]) < 1e-7).mean()) if len(sample) else 1.0
    same_pos20 = float((np.abs(sample["pos_20d_ev"] - sample["pos_20d_sameday"]) < 1e-7).mean()) if len(sample) else 1.0

    sig = pd.read_parquet(signals_path)
    missing_cols = sorted(set(REQUIRED_SIGNAL_COLS) - set(sig.columns))
    s1_ssr_violations = int(((sig["leg_tag"] == "S1_BadNews") & (sig["gap"] <= -0.10)).sum())

    trunc_max_diff = 0.0
    trunc_short_diff = 0.0
    trunc_long_diff = 0.0
    eff_wf = wf_preds_path if wf_preds_path is not None else (signals_path.parent / "vanguard_preds_wf.parquet")
    if eff_wf.is_file():
        wf = pd.read_parquet(eff_wf)
        cutoff = "20240628"
        m_cut = wf["d"].astype(str) <= cutoff
        if m_cut.any():
            z_full_s = compute_causal_expanding_ml_z(wf, ("pred_cat_short", "pred_lgb_short", "pred_gate_short"))
            z_trunc_s = compute_causal_expanding_ml_z(wf.loc[m_cut].copy(), ("pred_cat_short", "pred_lgb_short", "pred_gate_short"))
            trunc_short_diff = float(np.max(np.abs(z_full_s.loc[m_cut].to_numpy() - z_trunc_s.to_numpy())))
            if {"pred_cat_long", "pred_lgb_long", "pred_gate_long"}.issubset(wf.columns):
                dom_full = _long_domain_mask(wf, long_mode="s_long_catrev")
                wf_cut = wf.loc[m_cut].copy()
                dom_cut = _long_domain_mask(wf_cut, long_mode="s_long_catrev")
                z_full_l = compute_causal_expanding_ml_z(wf, ("pred_cat_long", "pred_lgb_long", "pred_gate_long"), domain_mask=dom_full)
                z_trunc_l = compute_causal_expanding_ml_z(wf_cut, ("pred_cat_long", "pred_lgb_long", "pred_gate_long"), domain_mask=dom_cut)
                trunc_long_diff = float(np.max(np.abs(z_full_l.loc[m_cut].to_numpy() - z_trunc_l.to_numpy())))
            trunc_max_diff = max(trunc_short_diff, trunc_long_diff)

    return {
        "passed": bool(
            len(sample) >= 50
            and same_mom5 == 0.0
            and trunc_max_diff == 0.0
            and not missing_cols
            and s1_ssr_violations == 0
        ),
        "same_day_match_rate": round(same_mom5, 6),
        "same_day_pos20_match_rate": round(same_pos20, 6),
        "truncation_max_diff": round(trunc_max_diff, 8),
        "truncation_short_max_diff": round(trunc_short_diff, 8),
        "truncation_long_max_diff": round(trunc_long_diff, 8),
        "sample_rows": int(len(sample)),
        "signal_rows": int(len(sig)),
        "short_rows": int((sig["side"] == "SHORT").sum()),
        "long_rows": int((sig["side"] == "LONG").sum()),
        "missing_cols": missing_cols,
        "s1_ssr_violations": s1_ssr_violations,
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="US Vanguard 5m Stop+Trail Builder & Colab L4 18-Fold Trainer")
    parser.add_argument("--mode", choices=("colab-e2e", "build-only", "train-only"), default="colab-e2e")
    parser.add_argument(
        "--event-panel",
        default=str(Path.home() / ".qlib" / "us_hub_v1" / "gold" / "us_centurion" / "intraday_event_panel.parquet"),
    )
    parser.add_argument("--ib-5m-dir", default=str(Path(os.environ.get("CBQ_ROOT", str(Path.home() / "code" / "cb-quant"))).expanduser() / "data" / "ib"))
    parser.add_argument("--enriched-panel", default="")
    parser.add_argument("--out-dir", default=str(Path.home() / ".qlib" / "us_centurion_cache"))
    parser.add_argument("--models-dir", default=str(Path.home() / ".qlib" / "us_centurion_models"))
    parser.add_argument("--runtime-name", default="runtimes/r-f5ccc827-4632-49a1-b96e-9933beed97b6")
    parser.add_argument("--embargo-td", type=int, default=EMBARGO_TD_DEFAULT)
    parser.add_argument("--backend-label", default="")
    parser.add_argument("--keep-runtime", action="store_true", help="Do not delete Colab runtime after training")
    args = parser.parse_args(list(argv) if argv is not None else None)

    out_dir = Path(args.out_dir).expanduser()
    models_dir = Path(args.models_dir).expanduser()

    if args.mode == "train-only":
        if not args.enriched_panel:
            raise ValueError("--mode train-only requires --enriched-panel")
        run_18fold_training_pipeline(
            Path(args.enriched_panel).expanduser(),
            out_dir,
            models_dir,
            embargo_td=args.embargo_td,
            backend_label=args.backend_label,
        )
        return 0

    ev_path = Path(args.event_panel).expanduser()
    if not ev_path.is_file():
        fallback_ev = out_dir / "intraday_event_panel.parquet"
        if fallback_ev.is_file():
            ev_path = fallback_ev
        else:
            raise FileNotFoundError(f"Missing intraday_event_panel.parquet at {ev_path}")

    t0 = time.time()
    print(f"[Vanguard-Build] Loading {ev_path} and scanning 5m bars (09:35..15:55 VWAP) in {args.ib_5m_dir}...", flush=True)
    ev_raw = pd.read_parquet(ev_path)
    enriched = enrich_event_panel_with_5m_vwap_grid(ev_raw, Path(args.ib_5m_dir).expanduser())
    print(f"[Vanguard-Build] Built enriched <=09:35 VWAP panel {enriched.shape} in {time.time() - t0:.1f}s", flush=True)

    if args.mode == "build-only":
        dst = Path(args.enriched_panel).expanduser() if args.enriched_panel else (out_dir / "vanguard_enriched_0935.parquet")
        _atomic_to_parquet(enriched, dst)
        print(f"[Vanguard-Build] Saved {dst}", flush=True)
        return 0

    with tempfile.TemporaryDirectory() as td:
        tmp_enriched = Path(td) / "vanguard_enriched_0935.parquet"
        enriched.to_parquet(tmp_enriched, index=False, compression="zstd")
        meta = run_colab_18fold_and_install(
            tmp_enriched,
            out_dir,
            models_dir,
            preferred_runtime_name=args.runtime_name,
            embargo_td=args.embargo_td,
            release_runtime=not bool(args.keep_runtime),
        )

    apex_panel_p = Path.home() / ".qlib" / "us_hub_v1" / "gold" / "us_apex" / "us_apex_panel.parquet"
    if not apex_panel_p.is_file():
        apex_panel_p = Path.home() / ".qlib" / "us_apex_cache" / "us_apex_panel.parquet"
    if apex_panel_p.is_file():
        audit = run_offline_vanguard_pit_audit(ev_path, apex_panel_p, out_dir / "vanguard_intraday_signals.parquet")
        meta["pit_audit"] = audit
        _atomic_write_text(out_dir / "vanguard_model_meta.json", json.dumps(meta, indent=2))
        print(f"[Vanguard-PIT] Audit result: {json.dumps(audit)}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
