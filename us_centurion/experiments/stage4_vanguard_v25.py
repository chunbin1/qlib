#!/usr/bin/env python3
"""Stage 4 Intraday Dual-Engine V2.5: IB-Native TRAIL/Breakeven Exit + NaN-Free 5-Seed Gate + Opt-IV & AlphaPilot Fusion + Post-Close Backfill.

Strict Isolation & Quant Honesty Guarantees:
1. ZERO production pollution: defaults exclusively to `~/.qlib/us_opt_roadmap/stage4_100cagr/intraday/`.
2. Strictly causal <= 09:35:00 ET features (lagged D-1 daily/Opt-IV/AlphaPilot/Treasury + pre-09:25 ET news + 09:30..09:35 bar).
   All >09:35 columns (`09:45`, `10:00`, `morn_*`, etc.) are physically stripped before training.
3. 100% Pessimistic 5m bar-by-bar IB-native exit simulator (`hold`, `breakeven`, `pct_trail`, `two_stage`, and `vwap` reference):
   - Every bar j >= start_idx checks active stop/trail price FIRST against adverse bar extreme (high for SHORT, low for LONG),
     with pessimistic gap-through fill (`max(eff_stop, open)` for SHORT, `min(eff_stop, open)` for LONG).
   - ONLY after surviving step 1 does it update favorable extreme (low for SHORT, high for LONG) and tighten eff_stop.
   - If the newly tightened eff_stop is already breached by bar j close, it exits pessimistically at bar j close.
4. Numerically bulletproof `cost_aware_topk_loss_v25`:
   - Fixes single-sample-day `sqrt(0)` AND single-day mini-batch / zero-variance `top_ret.std()` NaN gradient explosions.
   - Enforces hard `torch.isfinite` assertions on every model parameter and every WF/live prediction (zero silent NaN->0 masking!).
5. ALL hyperparameters (exit spec, long domain, ML thresholds) are selected STRICTLY on IS (`2018-01-02 .. 2022-12-30`)
   under 2x slippage (`24 bps` round-trip), NEVER viewing `2023-2026` OOS.
6. Self-contained standalone `--mode train-only` ready for one-shot Colab A100 18-fold execution.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Sequence

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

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

DEFAULT_STAGE4_INTRADAY_DIR = Path("~/.qlib/us_opt_roadmap/stage4_100cagr/intraday").expanduser()
DEFAULT_HUB_DIR = Path("~/.qlib/us_hub_v1").expanduser()
DEFAULT_OPT_IV_PATH = Path("~/.qlib/us_opt_roadmap/stage3/processed/opt_iv_panel.parquet").expanduser()
DEFAULT_MARKET_OPT_IV_PATH = Path("~/.qlib/us_opt_roadmap/stage3/processed/market_opt_iv_d1.parquet").expanduser()
DEFAULT_ALPHAPILOT_DIR = Path("~/.qlib/us_opt_roadmap/stage4_100cagr/alphapilot").expanduser()
DEFAULT_IB_5M_DIR = (Path(os.environ.get("CBQ_ROOT", str(Path.home() / "code" / "cb-quant"))).expanduser() / "data" / "ib")
DEFAULT_ALPACA_5M_DIR = (Path(os.environ.get("CBQ_ROOT", str(Path.home() / "code" / "cb-quant"))).expanduser() / "data" / "alpaca")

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

ML_THR_GRID: tuple[float, ...] = (-0.25, -0.10, 0.0, 0.15, 0.30, 0.50)


@dataclass(frozen=True)
class IBExitSpec:
    """100% IB-native executable exit specification (plus Stage-2 VWAP reference)."""

    name: str
    mode: str          # "hold" | "breakeven" | "pct_trail" | "two_stage" | "vwap"
    arm1: float = 0.0  # Profit threshold to arm stage 1 (decimal, e.g. 0.04 = +4.0%)
    param1: Any = 0.0  # breakeven floor / pct_trail trailingPercent / vwap min_time str
    arm2: float = 0.0  # Profit threshold to arm stage 2 (for two_stage)
    param2: float = 0.0  # trailingPercent for stage 2 (or optional floor for pct_trail if > -0.5)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "mode": self.mode,
            "arm1": float(self.arm1),
            "param1": self.param1 if isinstance(self.param1, str) else float(self.param1),
            "arm2": float(self.arm2),
            "param2": float(self.param2),
        }


# Orthogonal IB-native exit grid evaluated STRICTLY on IS 2018-2022 2x slippage
V25_IB_EXIT_GRID: tuple[IBExitSpec, ...] = (
    IBExitSpec("hold_1555",          "hold",      0.0,   0.0,     0.0,   0.0),
    # Conditional Breakeven / Profit-Lock STP (moves IB STP order once profit >= arm1; ZERO fat-tail truncation)
    IBExitSpec("be_a25_f00",         "breakeven", 0.025, 0.000,   0.0,   0.0),
    IBExitSpec("be_a30_f03",         "breakeven", 0.030, 0.003,   0.0,   0.0),
    IBExitSpec("be_a30_f05",         "breakeven", 0.030, 0.005,   0.0,   0.0),
    IBExitSpec("be_a40_f05",         "breakeven", 0.040, 0.005,   0.0,   0.0),
    IBExitSpec("be_a40_f10",         "breakeven", 0.040, 0.010,   0.0,   0.0),
    IBExitSpec("be_a50_f10",         "breakeven", 0.050, 0.010,   0.0,   0.0),
    # IB-native Percentage TRAIL (armed after >= arm1 gain, trailingPercent = param1)
    IBExitSpec("tr_a30_t20",         "pct_trail", 0.030, 0.020,   0.0,  -1.0),
    IBExitSpec("tr_a40_t20",         "pct_trail", 0.040, 0.020,   0.0,  -1.0),
    IBExitSpec("tr_a40_t25",         "pct_trail", 0.040, 0.025,   0.0,  -1.0),
    IBExitSpec("tr_a40_t30",         "pct_trail", 0.040, 0.030,   0.0,  -1.0),
    IBExitSpec("tr_a50_t25",         "pct_trail", 0.050, 0.025,   0.0,  -1.0),
    IBExitSpec("tr_a50_t30",         "pct_trail", 0.050, 0.030,   0.0,  -1.0),
    # Two-stage: Breakeven lock first, then wide TRAIL at large profit
    IBExitSpec("2s_be30f05_tr60t30", "two_stage", 0.030, 0.005,   0.060, 0.030),
    # Stage-2 cumulative VWAP reference (only allowed if explicitly enabled)
    IBExitSpec("vwap_a15_0940",      "vwap",      0.015, "09:40", 0.0,   0.0),
)

EXIT_SPEC_BY_NAME: dict[str, IBExitSpec] = {s.name: s for s in V25_IB_EXIT_GRID}

# Base strictly <= 09:35:00 ET features (Stage 2 foundation)
BASE_FEATS_SHORT_0935: tuple[str, ...] = (
    "gap_z", "abs_gap_z", "gap_no_news", "rvol5", "cloc5", "b1_z", "rel_b1",
    "vol20", "log_dv20", "beta60", "mom_5d", "mom_20d", "mom_60d", "pos_20d", "tug_5d",
    "fb_sent_20d", "earn_pead_score", "m5_late_early_diff_20d_fill", "m5_amihud_20d_fill",
    "pre_cnt", "pre_qm", "pre_qmin", "pre_qmax", "pre_fbm", "pre_earn", "pre_anal",
    "gap_x_qw", "b1_x_qw",
)

BASE_FEATS_LONG_0935: tuple[str, ...] = (
    *BASE_FEATS_SHORT_0935,
    "hammer_strength",
    "dip_oversold",
    "cat_underreact",
    "base_headroom",
    "spy_above_sma200",
    "spy_mom_20d",
    "spx_breadth_50",
)

# Stage 3 strictly D-1 lagged CBOE Opt-IV features (stock + regime)
OPT_IV_STOCK_FEATS: tuple[str, ...] = (
    "opt_beta_dvix_60",
    "opt_beta_vrp_60",
    "opt_beta_term_60",
    "opt_beta_skew_60",
    "opt_rv20_to_vix",
    "opt_beta_dvix_x_vrp",
    "opt_beta_dvix_x_term",
)

OPT_IV_MKT_FEATS: tuple[str, ...] = (
    "opt_vix",
    "opt_vix_term_ratio",
    "opt_vvix",
    "opt_skew",
    "opt_vrp",
    "opt_vrp_z60",
    "opt_vix_z60",
)

# Stage 4 AlphaPilot strictly <= D-1 PIT orthogonal features (already next_td / shift(1) at source)
ALPHAPILOT_STOCK_FEATS: tuple[str, ...] = (
    "ins_csuite_dump_60d",
    "ins_buy_owners_60d",
    "ins_cluster_buy_60d",
    "ins_csuite_buy_60d",
    "ins_net_dollar_to_dv_90d",
    "ins_dip_cluster_buy",
    "sue_raw",
    "sue_std_8q",
    "sue_decay_40d",
    "sue_low_analyst_boost",
    "earn_beat_streak",
    "log_analysts",
    "earn_cycle_window_d1",
    "ats_log_20d",
    "ats_ratio_5_60",
    "ats_ret_corr_20d",
    "retail_frenzy_flag",
    "trade_count_surge_5_60",
    "pit_fragile_score",
    "pit_quality_veto",
)

ALPHAPILOT_MKT_FEATS: tuple[str, ...] = (
    "yc_2s10s",
    "yc_3m10y",
    "d_ust2y_20d",
    "yc_vol_20d",
    "macro_claims_4w_chg",
)

MKT_COLS_BASE: tuple[str, ...] = (
    "spy_mom_20d", "spy_vol_20d", "qqq_spy_rel_20d", "spx_breadth_50", "spx_cs_disp_20d", "mkt_b1",
)

MONO_SHORT_V25: dict[str, int] = {
    "pre_qm": -1,
    "pre_qmin": -1,
    "gap_no_news": 1,
    "pit_fragile_score": 1,
}

MONO_LONG_V25: dict[str, int] = {
    "pre_qm": 1,
    "pre_qmin": 1,
    "b1_z": 1,
    "cloc5": 1,
    "pos_20d": -1,
    "mom_20d": -1,
    "pit_fragile_score": -1,
    "sue_decay_40d": 1,
}

# Compatible with existing cb-quant `us_vanguard_data.py` & `qlib_us_centurion.py` schema + V2.5 IB exit fields
REQUIRED_SIGNAL_COLS: tuple[str, ...] = (
    "d", "sym", "side", "open_0940", "ret_exec", "prio", "ml_z",
    "gap", "gap_z", "dv20", "leg_tag", "stop_pct",
    "trail_arm_pct", "trail_giveback", "vwap_arm_pct", "vwap_min_time",
    "ib_exit_name", "ib_exit_mode", "ib_exit_arm1", "ib_exit_param1",
)

REQUIRED_V25_LIVE_WEIGHTS: tuple[str, ...] = (
    "vanguard_v25_short_lgb.txt",
    "vanguard_v25_short_cat.cbm",
    "vanguard_v25_short_gate_5s.pt",
    "vanguard_v25_long_lgb.txt",
    "vanguard_v25_long_cat.cbm",
    "vanguard_v25_long_gate_5s.pt",
    "vanguard_v25_live_meta.json",
)

FORBIDDEN_POST_0935_PREFIXES: tuple[str, ...] = ("morn_",)
FORBIDDEN_POST_0935_EXACT: frozenset[str] = frozenset({
    "cloc15", "rng15", "b3_ret", "cloc30", "b6_ret", "b3_z", "b6_z", "rel_b3", "rel_b6",
    "mkt_b3", "mkt_b6", "raw_0950", "raw_1005", "sh_0950_20", "lg_0950_20", "sh_1005_20", "lg_1005_20",
    "y_ex_0950", "y_ex_1005", "mkt_0950", "mkt_1005",
})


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


def _strip_forbidden_post_0935_cols(df: pd.DataFrame) -> pd.DataFrame:
    keep = [
        c for c in df.columns
        if c not in FORBIDDEN_POST_0935_EXACT and not any(c.startswith(p) for p in FORBIDDEN_POST_0935_PREFIXES)
    ]
    return df[keep].copy()


# =============================================================================
# 1. Numerically Bulletproof 5-Seed CenturionEventGateNet & Top-K Sharpe Loss
# =============================================================================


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
        # Guard against any all-padded row (would cause softmax(all -inf) = NaN inside attention)
        all_padded = pad_mask.all(dim=-1, keepdim=True)
        safe_pad = torch.where(all_padded, torch.zeros_like(pad_mask), pad_mask)
        w = torch.softmax(self.mkt_gate(mkt_b), dim=-1)
        base = (x_b * w.unsqueeze(1)).sum(dim=-1)
        h = self.in_proj(x_b)
        h_cross = self.inter_attn(h, src_key_padding_mask=safe_pad)
        res = 0.30 * torch.tanh(self.head(h_cross).squeeze(-1))
        out = base + res
        return out.masked_fill(pad_mask, 0.0)


def cost_aware_topk_loss_v25(
    score: torch.Tensor,
    y_target: torch.Tensor,
    valid_mask: torch.Tensor,
    temp: float = 0.20,
) -> torch.Tensor:
    """Numerically stable differentiable Top-K Sharpe + Cross-Sectional IC loss (guaranteed zero NaN gradients).

    Fixes BOTH historical NaN failure modes:
    1) Single-sample day (`cnt == 1`) `sqrt(0)` derivative explosion in cross-sectional Pearson IC;
    2) Single-day mini-batch (`B == 1`) or constant-return batch `sqrt(0)` explosion in `top_ret.std()`.
    """
    score_f = score.float()
    y_f = y_target.float()
    vm = valid_mask.bool()
    has_any = vm.any(dim=-1)

    # Safe softmax in fp32 using -1e4 mask (never overflows temp division)
    safe_s = torch.where(vm, score_f, torch.full_like(score_f, -1e4))
    p_top = torch.softmax(safe_s / float(temp), dim=-1) * vm.float()
    p_top = p_top / p_top.sum(dim=-1, keepdim=True).clamp(min=1e-8)

    top_ret_all = (p_top * y_f).sum(dim=-1)
    if has_any.any():
        top_ret = top_ret_all[has_any]
    else:
        return score_f.sum() * 0.0

    mean_r = top_ret.mean()
    # Smooth variance sqrt prevents d/dx sqrt(0) = inf when batch has 1 day or identical returns!
    var_r = ((top_ret - mean_r) ** 2).mean().clamp(min=0.0)
    std_r = torch.sqrt(var_r + 1e-6) + 1e-4

    # Cross-sectional IC strictly over days with >= 2 valid events
    cnt = vm.sum(dim=-1, keepdim=True).clamp(min=1).float()
    s_mean = (score_f * vm.float()).sum(dim=-1, keepdim=True) / cnt
    y_mean = (y_f * vm.float()).sum(dim=-1, keepdim=True) / cnt
    valid_ic = vm.sum(dim=-1) >= 2

    # Zero out non-IC days BEFORE squaring so gradients never flow through degenerate 1-event rows
    s_dm = torch.where(valid_ic.unsqueeze(-1) & vm, score_f - s_mean, torch.zeros_like(score_f))
    y_dm = torch.where(valid_ic.unsqueeze(-1) & vm, y_f - y_mean, torch.zeros_like(y_f))

    s_ss = (s_dm * s_dm).sum(dim=-1).clamp(min=0.0)
    y_ss = (y_dm * y_dm).sum(dim=-1).clamp(min=0.0)
    denom = torch.sqrt(s_ss * y_ss + 1e-8)
    ic_day = torch.where(valid_ic, (s_dm * y_dm).sum(dim=-1) / denom, torch.zeros_like(denom))
    ic_mean = ic_day.sum() / valid_ic.float().sum().clamp(min=1.0)

    return -(mean_r / std_r) - 2.0 * mean_r - 0.5 * ic_mean


# =============================================================================
# 2. 100% Pessimistic 5m Bar-by-Bar IB-Native Exit Simulator
# =============================================================================


def resolve_0935_entry_bar(
    t_arr: Sequence[str] | np.ndarray,
    o_arr: np.ndarray,
    c_arr: np.ndarray,
) -> tuple[int, float, str] | None:
    """Resolve post-09:35 entry bar index & price under right-closed (Bar-End) 5m semantics and LULD pauses.

    Bar-End timestamp contract (`[H-7]` / `[M-5]`):
      - `"09:35"` = `[09:30:00, 09:35:00) ET` (signal bar).
      - `"09:40"` = `[09:35:00, 09:40:00) ET`; `o_arr[t_idx["09:40"]]` is the `09:35:00 ET` entry open
        (stored in legacy column `open_0940` for downstream schema compatibility).
      - If `"09:35"` traded and `"09:40"` is missing due to a 5-minute LULD volatility halt:
        * If `"09:45"` (`[09:40:00, 09:45:00) ET`, within `[09:40, 09:45]` limit-order validity window)
          resumes with a valid open price, defer execution to `t_idx["09:45"]` (`"filled_0945_luld"`).
        * Otherwise mark order cancelled/unexecuted (`entry_idx = -1`, `"unfilled"`).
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


def simulate_bar_by_bar_ib_exit(
    o_arr: np.ndarray,
    h_arr: np.ndarray,
    l_arr: np.ndarray,
    c_arr: np.ndarray,
    v_arr: np.ndarray,
    t_arr: Sequence[str] | np.ndarray,
    start_idx: int,
    stop_pct: float,
    spec: IBExitSpec,
    side: str,
) -> float:
    """Simulate 100% pessimistic 5m bar-by-bar protective stop + IB-native exit from `start_idx` open to last bar close.

    Pessimistic Intra-Bar Ordering Invariant (audited by `test_stage4_v25_pit.py`):
    For every 5m bar `j >= start_idx`:
      Step 1: Check currently active protective/trailing stop (`eff_stop`) FIRST against bar `j` adverse extreme
              (`high >= eff_stop` for SHORT, `low <= eff_stop` for LONG). Gap-through fills at worse price
              (`max(eff_stop, open)` for SHORT, `min(eff_stop, open)` for LONG).
      Step 2: ONLY after surviving Step 1, update favorable extreme (`low` for SHORT, `high` for LONG) and
              tighten `eff_stop` monotonically (never loosens).
      Step 3: If `eff_stop` was tightened on bar `j` AND bar `j` close already reversed across the new `eff_stop`,
              exit pessimistically at bar `j` close (`bc`).
    """
    if start_idx < 0 or start_idx >= len(o_arr):
        return 0.0
    ent = float(o_arr[start_idx])
    if not np.isfinite(ent) or ent <= 0.0:
        return 0.0

    is_short = side.strip().upper() == "SHORT"
    mode = spec.mode

    if mode == "vwap":
        tp = (np.asarray(h_arr, dtype=np.float64) + np.asarray(l_arr, dtype=np.float64) + np.asarray(c_arr, dtype=np.float64)) / 3.0
        vol = np.maximum(np.asarray(v_arr, dtype=np.float64), 0.0)
        cum_pv = np.cumsum(tp * vol)
        cum_v = np.cumsum(vol)
        vwap = np.where(cum_v > 0.0, cum_pv / np.where(cum_v > 0.0, cum_v, 1.0), np.asarray(c_arr, dtype=np.float64))
        min_t = str(spec.param1 or "09:40")
        arm1 = float(spec.arm1)
        if is_short:
            stop_px = ent * (1.0 + float(stop_pct))
            trough = ent
            armed = False
            ex = float(c_arr[-1])
            for j in range(start_idx, len(o_arr)):
                bo, bh, bl, bc, bt = float(o_arr[j]), float(h_arr[j]), float(l_arr[j]), float(c_arr[j]), str(t_arr[j])
                if bh >= stop_px:
                    ex = max(stop_px, bo)
                    break
                if armed and bt >= min_t and bc >= float(vwap[j]):
                    ex = bc
                    break
                if bl < trough:
                    trough = bl
                if (1.0 - trough / ent) >= arm1:
                    armed = True
                    if bt >= min_t and bc >= float(vwap[j]):
                        ex = bc
                        break
            return -(ex / ent - 1.0)
        stop_px = ent * (1.0 - float(stop_pct))
        peak = ent
        armed = False
        ex = float(c_arr[-1])
        for j in range(start_idx, len(o_arr)):
            bo, bh, bl, bc, bt = float(o_arr[j]), float(h_arr[j]), float(l_arr[j]), float(c_arr[j]), str(t_arr[j])
            if bl <= stop_px:
                ex = min(stop_px, bo)
                break
            if armed and bt >= min_t and bc <= float(vwap[j]):
                ex = bc
                break
            if bh > peak:
                peak = bh
            if (peak / ent - 1.0) >= arm1:
                armed = True
                if bt >= min_t and bc <= float(vwap[j]):
                    ex = bc
                    break
        return ex / ent - 1.0

    arm1 = float(spec.arm1)
    p1 = float(spec.param1) if not isinstance(spec.param1, str) else 0.0
    arm2 = float(spec.arm2)
    p2 = float(spec.param2)

    if is_short:
        eff_stop = ent * (1.0 + float(stop_pct))
        trough = ent
        ex = float(c_arr[-1])
        for j in range(start_idx, len(o_arr)):
            bo, bh, bl, bc = float(o_arr[j]), float(h_arr[j]), float(l_arr[j]), float(c_arr[j])
            # Step 1: Pessimistic stop/trail hit check FIRST
            if bh >= eff_stop:
                ex = max(eff_stop, bo)
                break
            if mode == "hold":
                continue
            # Step 2: Update favorable trough AFTER surviving stop check
            if bl < trough:
                trough = bl
            peak_gain = 1.0 - trough / ent
            new_stop = eff_stop
            if mode == "breakeven":
                if peak_gain >= arm1:
                    cand = ent * (1.0 - p1)
                    if cand < new_stop:
                        new_stop = cand
            elif mode == "pct_trail":
                if peak_gain >= arm1:
                    cand = trough * (1.0 + p1)
                    if p2 > -0.5:
                        cand = min(cand, ent * (1.0 - p2))
                    if cand < new_stop:
                        new_stop = cand
            elif mode == "two_stage":
                if peak_gain >= arm1:
                    cand = ent * (1.0 - p1)
                    if cand < new_stop:
                        new_stop = cand
                if peak_gain >= arm2:
                    cand = trough * (1.0 + p2)
                    if cand < new_stop:
                        new_stop = cand
            # Step 3: Pessimistic intra-bar reversal check against close AND intra-bar bounce sweep.
            # For SHORT:
            #   - (bc > bo and bh >= eff_stop): bullish reversal bar swept upward through eff_stop.
            #   - (bo < eff_stop and bh >= eff_stop): bar opened BELOW eff_stop, so reaching bh >= eff_stop
            #     MUST have crossed eff_stop upward AFTER opening below it (even if bc <= bo).
            #   - Bearish bar with bo >= eff_stop and bc <= bo: bh >= bo >= eff_stop occurs BEFORE the
            #     downward leg that armed eff_stop, so it must NOT be misclassified as a post-arm bounce.
            if new_stop < eff_stop:
                eff_stop = new_stop
                if bc >= eff_stop:
                    ex = bc
                    break
                if (bc > bo or bo < eff_stop) and bh >= eff_stop:
                    ex = eff_stop
                    break
        return -(ex / ent - 1.0)

    eff_stop = ent * (1.0 - float(stop_pct))
    peak = ent
    ex = float(c_arr[-1])
    for j in range(start_idx, len(o_arr)):
        bo, bh, bl, bc = float(o_arr[j]), float(h_arr[j]), float(l_arr[j]), float(c_arr[j])
        # Step 1: Pessimistic stop/trail hit check FIRST
        if bl <= eff_stop:
            ex = min(eff_stop, bo)
            break
        if mode == "hold":
            continue
        # Step 2: Update favorable peak AFTER surviving stop check
        if bh > peak:
            peak = bh
        peak_gain = peak / ent - 1.0
        new_stop = eff_stop
        if mode == "breakeven":
            if peak_gain >= arm1:
                cand = ent * (1.0 + p1)
                if cand > new_stop:
                    new_stop = cand
        elif mode == "pct_trail":
            if peak_gain >= arm1:
                cand = peak * (1.0 - p1)
                if p2 > -0.5:
                    cand = max(cand, ent * (1.0 + p2))
                if cand > new_stop:
                    new_stop = cand
        elif mode == "two_stage":
            if peak_gain >= arm1:
                cand = ent * (1.0 + p1)
                if cand > new_stop:
                    new_stop = cand
            if peak_gain >= arm2:
                cand = peak * (1.0 - p2)
                if cand > new_stop:
                    new_stop = cand
        # Step 3: Pessimistic intra-bar reversal check against close AND intra-bar pullback sweep.
        # For LONG:
        #   - (bc < bo and bl <= eff_stop): bearish reversal bar swept downward through eff_stop.
        #   - (bo > eff_stop and bl <= eff_stop): bar opened ABOVE eff_stop, so reaching bl <= eff_stop
        #     MUST have crossed eff_stop downward AFTER opening above it (even if bc >= bo).
        #   - Bullish bar with bo <= eff_stop and bc >= bo: bl <= bo <= eff_stop occurs BEFORE the
        #     upward leg that armed eff_stop, so it must NOT be misclassified as a post-arm pullback.
        if new_stop > eff_stop:
            eff_stop = new_stop
            if bc <= eff_stop:
                ex = bc
                break
            if (bc < bo or bo > eff_stop) and bl <= eff_stop:
                ex = eff_stop
                break
    return ex / ent - 1.0


# =============================================================================
# 3. Feature Engineering, Orthogonal Fusion & Trigger Domains (Strictly <=09:35)
# =============================================================================


def add_v25_0935_features(df: pd.DataFrame) -> pd.DataFrame:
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


def merge_orthogonal_d1_panels(
    ev: pd.DataFrame,
    *,
    opt_iv_path: Path | None = DEFAULT_OPT_IV_PATH,
    market_opt_iv_path: Path | None = DEFAULT_MARKET_OPT_IV_PATH,
    alphapilot_stock_path: Path | None = None,
    alphapilot_mkt_path: Path | None = None,
    calendar_dates: Sequence[str] | None = None,
    shift_alphapilot_stock_d1: bool = False,
    shift_alphapilot_mkt_d1: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Merge strictly D-1 lagged Opt-IV and AlphaPilot orthogonal panels onto intraday events `d`.

    Notes on PIT alignment:
    - `opt_iv_panel.parquet` & `market_opt_iv_d1.parquet` are ALREADY D-1 shifted at source (`03_build_opt_iv.py`),
      so date `D` contains strictly <= D-1 CBOE IV & 60d rolling betas.
    - `stage4_stock_orth_panel.parquet` aligned to `us_apex_panel.parquet` (end-of-day D features) MUST be shifted
      forward by 1 trading day (`next_tdate_map`) when `shift_alphapilot_stock_d1=True` so intraday morning D only sees <= D-1!
    - `market_treasury_macro_d1.parquet` is D-1 lagged by naming convention (`_d1`); set `shift_alphapilot_mkt_d1=True`
      only if raw EOD dates are supplied.
    """
    out = ev.copy()
    out["d"] = out["d"].astype(str).str.replace("-", "", regex=False).str.slice(0, 8)
    meta: dict[str, Any] = {
        "opt_iv_attached": [],
        "opt_iv_mkt_attached": [],
        "alphapilot_stock_attached": [],
        "alphapilot_mkt_attached": [],
        "shift_alphapilot_stock_d1": bool(shift_alphapilot_stock_d1),
        "shift_alphapilot_mkt_d1": bool(shift_alphapilot_mkt_d1),
    }

    if opt_iv_path is not None and opt_iv_path.is_file():
        oiv = pd.read_parquet(opt_iv_path)
        oiv["d"] = pd.to_datetime(oiv["date"]).dt.strftime("%Y%m%d")
        sym_col = "symbol" if "symbol" in oiv.columns else "sym"
        want_oiv = [c for c in (*OPT_IV_STOCK_FEATS, *OPT_IV_MKT_FEATS) if c in oiv.columns]
        drop_dup = [c for c in want_oiv if c in out.columns]
        if drop_dup:
            out = out.drop(columns=drop_dup)
        oiv_sub = oiv[["d", sym_col] + want_oiv].rename(columns={sym_col: "sym"}).drop_duplicates(["d", "sym"], keep="last")
        out = out.merge(oiv_sub, on=["d", "sym"], how="left")
        meta["opt_iv_attached"] = [c for c in OPT_IV_STOCK_FEATS if c in out.columns]
        meta["opt_iv_mkt_attached"] = [c for c in OPT_IV_MKT_FEATS if c in out.columns]

    # Backfill any market-level Opt-IV missing rows directly from market_opt_iv_d1.parquet (strictly D-1)
    if market_opt_iv_path is not None and market_opt_iv_path.is_file():
        moiv = pd.read_parquet(market_opt_iv_path)
        if "date" in moiv.columns:
            moiv["d"] = pd.to_datetime(moiv["date"]).dt.strftime("%Y%m%d")
        else:
            moiv["d"] = pd.to_datetime(moiv.index).strftime("%Y%m%d")
        want_m = [c for c in OPT_IV_MKT_FEATS if c in moiv.columns]
        moiv_map = moiv.drop_duplicates("d", keep="last").set_index("d")[want_m]
        for mc in want_m:
            mapped = out["d"].map(moiv_map[mc])
            if mc in out.columns:
                out[mc] = out[mc].where(out[mc].notna(), mapped).astype(np.float32)
            else:
                out[mc] = mapped.astype(np.float32)
        meta["opt_iv_mkt_attached"] = sorted(set(meta["opt_iv_mkt_attached"]) | set(want_m))

    # Build trading-day forward shift map if needed
    next_td_map: dict[str, str] = {}
    if calendar_dates:
        cal = sorted({str(x).replace("-", "")[:8] for x in calendar_dates if str(x).strip()})
        next_td_map = {cal[i]: cal[i + 1] for i in range(len(cal) - 1)}

    if alphapilot_stock_path is not None and alphapilot_stock_path.is_file():
        ap = pd.read_parquet(alphapilot_stock_path)
        d_col = "d" if "d" in ap.columns else "date"
        sym_col = "symbol" if "symbol" in ap.columns else "sym"
        ap_d = pd.to_datetime(ap[d_col]).dt.strftime("%Y%m%d") if d_col == "date" else ap[d_col].astype(str).str.replace("-", "", regex=False).str.slice(0, 8)
        want_ap = [c for c in ALPHAPILOT_STOCK_FEATS if c in ap.columns]
        if want_ap:
            ap_sub = ap[[sym_col] + want_ap].copy().rename(columns={sym_col: "sym"})
            ap_sub["d_raw"] = ap_d.to_numpy()
            if shift_alphapilot_stock_d1:
                if not next_td_map:
                    cal_ap = sorted(ap_sub["d_raw"].unique())
                    next_td_map = {cal_ap[i]: cal_ap[i + 1] for i in range(len(cal_ap) - 1)}
                ap_sub["d"] = ap_sub["d_raw"].map(next_td_map)
                ap_sub = ap_sub.dropna(subset=["d"])
            else:
                ap_sub["d"] = ap_sub["d_raw"]
            ap_sub = ap_sub.drop(columns=["d_raw"]).drop_duplicates(["d", "sym"], keep="last")
            drop_dup = [c for c in want_ap if c in out.columns]
            if drop_dup:
                out = out.drop(columns=drop_dup)
            out = out.merge(ap_sub, on=["d", "sym"], how="left")
            for c in want_ap:
                out[c] = out[c].astype(np.float32)
            meta["alphapilot_stock_attached"] = want_ap

    if alphapilot_mkt_path is not None and alphapilot_mkt_path.is_file():
        am = pd.read_parquet(alphapilot_mkt_path)
        if "d" in am.columns:
            am_d = am["d"].astype(str).str.replace("-", "", regex=False).str.slice(0, 8)
        elif "date" in am.columns:
            am_d = pd.to_datetime(am["date"]).dt.strftime("%Y%m%d")
        else:
            am_d = pd.to_datetime(am.index).strftime("%Y%m%d")
        want_am = [c for c in ALPHAPILOT_MKT_FEATS if c in am.columns]
        if want_am:
            am_sub = am[want_am].copy()
            am_sub["d_raw"] = am_d.to_numpy()
            if shift_alphapilot_mkt_d1:
                if not next_td_map:
                    cal_am = sorted(am_sub["d_raw"].unique())
                    next_td_map = {cal_am[i]: cal_am[i + 1] for i in range(len(cal_am) - 1)}
                am_sub["d"] = am_sub["d_raw"].map(next_td_map)
                am_sub = am_sub.dropna(subset=["d"])
            else:
                am_sub["d"] = am_sub["d_raw"]
            am_map = am_sub.drop_duplicates("d", keep="last").set_index("d")[want_am]
            for c in want_am:
                out[c] = out["d"].map(am_map[c]).astype(np.float32)
            meta["alphapilot_mkt_attached"] = want_am

    return out, meta


# Slow 60d/90d Form 4 insider features excluded from intraday `v25_short` to prevent
# tree-split quasi-ticker-ID memorization (previously hijacked 43%~53% of LGB/Cat importance).
V25_SHORT_EXCLUDED_INSIDER_FEATS: frozenset[str] = frozenset({
    "ins_csuite_dump_60d",
    "ins_buy_owners_60d",
    "ins_cluster_buy_60d",
    "ins_csuite_buy_60d",
    "ins_net_dollar_to_dv_90d",
    "ins_dip_cluster_buy",
    "ins_officer_fresh_buy_decay",
})


def resolve_v25_feature_lists(df: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    """Resolve active SHORT, LONG, and MKT feature lists based on available non-null columns.

    `feats_short` strictly excludes slow 60d/90d `ins_*` features (curing tree overfitting on
    intraday 09:40->15:55 targets), while retaining all effective microstructure, Opt-IV, SUE,
    trade-size, and PIT quality-veto features.
    """
    def _has_signal(col: str) -> bool:
        return col in df.columns and bool(pd.to_numeric(df[col], errors="coerce").notna().any())

    opt_stock = [c for c in OPT_IV_STOCK_FEATS if _has_signal(c)]
    opt_mkt = [c for c in OPT_IV_MKT_FEATS if _has_signal(c)]
    ap_stock_all = [c for c in ALPHAPILOT_STOCK_FEATS if _has_signal(c)]
    ap_stock_short = [
        c for c in ap_stock_all
        if c not in V25_SHORT_EXCLUDED_INSIDER_FEATS and not c.startswith("ins_")
    ]
    ap_mkt = [c for c in ALPHAPILOT_MKT_FEATS if _has_signal(c)]

    feats_short = list(dict.fromkeys([*BASE_FEATS_SHORT_0935, *opt_stock, *ap_stock_short]))
    feats_long = list(dict.fromkeys([*BASE_FEATS_LONG_0935, *opt_stock, *ap_stock_all]))
    mkt_cols = list(dict.fromkeys([c for c in MKT_COLS_BASE if c in df.columns] + opt_mkt + ap_mkt))
    if not mkt_cols:
        mkt_cols = ["mkt_b1"]
    return feats_short, feats_long, mkt_cols


def compute_v25_trigger_masks(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Compute strictly <= 09:35:00 ET trigger masks for SHORT (S1/S2/S3) and candidate LONG domains.

    Fail-closed guarantee: whenever `news_ok` is present and False on a row, all news-dependent triggers
    (`c_s2`, `c_long_catrev`, `c_long_catrev_vrp`, `c_long_earn_low`, `c_long_catrev_plus_earn`) are masked False.
    """
    if "news_ok" in df.columns:
        news_ok = df["news_ok"].fillna(False).astype(bool)
    else:
        news_ok = pd.Series(True, index=df.index, dtype=bool)

    pre_cnt = df["pre_cnt"].fillna(0.0) if "pre_cnt" in df.columns else pd.Series(0.0, index=df.index)
    pre_qm = df["pre_qm"].fillna(0.0) if "pre_qm" in df.columns else pd.Series(0.0, index=df.index)
    pre_qmin = df["pre_qmin"].fillna(0.0) if "pre_qmin" in df.columns else pd.Series(0.0, index=df.index)
    pre_qmax = df["pre_qmax"].fillna(0.0) if "pre_qmax" in df.columns else pd.Series(0.0, index=df.index)
    pre_earn = df["pre_earn"].fillna(0.0) if "pre_earn" in df.columns else pd.Series(0.0, index=df.index)
    mom_5d = df["mom_5d"].fillna(0.0) if "mom_5d" in df.columns else pd.Series(0.0, index=df.index)
    pos_20d = df["pos_20d"].fillna(0.5) if "pos_20d" in df.columns else pd.Series(0.5, index=df.index)
    opt_vrp = df["opt_vrp"].fillna(0.0) if "opt_vrp" in df.columns else pd.Series(0.0, index=df.index)
    sue_std = df["sue_std_8q"].fillna(0.0) if "sue_std_8q" in df.columns else pd.Series(0.0, index=df.index)
    ins_buy = df["ins_buy_owners_60d"].fillna(0.0) if "ins_buy_owners_60d" in df.columns else pd.Series(0.0, index=df.index)
    ats_rat = df["ats_ratio_5_60"].fillna(1.0) if "ats_ratio_5_60" in df.columns else pd.Series(1.0, index=df.index)

    # SHORT legs (S1 excludes gap <= -10% SEC Rule 201 SSR; S2 requires news_ok)
    c_s1 = (pre_cnt > 0) & (pre_qm < -0.30) & (df["gap_z"] < -1.8) & (df["gap"] > -0.10) & (df["b1_ret"] < 0.0)
    c_s2 = news_ok & (df["gap_z"] > 2.2) & (pre_qmax < 0.35) & (mom_5d > 0.02) & (df["b1_ret"] < -0.002)
    c_s3 = (df["gap_z"] > 3.0) & (df["b1_ret"] < -0.003)

    # LONG candidate domains (strictly <= 09:35 ET, all compared on IS 2018-2022 2x slippage)
    c_long_catrev = (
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
    c_long_catrev_vrp = c_long_catrev & (opt_vrp > 0.0)
    c_long_earn_low = (
        news_ok
        & (df["dv20"] >= 5e7)
        & (pre_earn > 0.0)
        & (pre_qm >= 0.35)
        & (pre_qmin >= 0.0)
        & (pos_20d < 0.50)
        & (df["gap_z"] <= 2.0)
        & (df["b1_ret"] > 0.0040)
        & (df["cloc5"] >= 0.65)
    )
    c_long_catrev_plus_earn = c_long_catrev_vrp | c_long_earn_low

    # AlphaPilot-enhanced strong-catalyst long domain (active when SUE/Insider/ATS features exist)
    ap_confirm = (sue_std >= 0.5) | (ins_buy >= 1.0) | (ats_rat >= 1.15)
    c_long_ap_catrev = (
        news_ok
        & (df["dv20"] >= 5e7)
        & (pre_cnt > 0.0)
        & (pre_qm >= 0.30)
        & (pre_qmin >= 0.0)
        & (pos_20d < 0.40)
        & (df["gap_z"] <= 1.5)
        & (df["b1_ret"] > 0.0030)
        & (df["cloc5"] >= 0.65)
        & ((opt_vrp > 0.0) | ap_confirm)
    )

    return {
        "news_ok": news_ok.astype(bool),
        "c_s1": c_s1.astype(bool),
        "c_s2": c_s2.astype(bool),
        "c_s3": c_s3.astype(bool),
        "c_short": (c_s1 | c_s2 | c_s3).astype(bool),
        "catrev_base": c_long_catrev.astype(bool),
        "catrev_optvrp": c_long_catrev_vrp.astype(bool),
        "earn_lowbase": c_long_earn_low.astype(bool),
        "catrev_plus_earn": c_long_catrev_plus_earn.astype(bool),
        "ap_catrev": c_long_ap_catrev.astype(bool),
    }


LONG_DOMAIN_CANDIDATES: tuple[str, ...] = (
    "catrev_base",
    "catrev_optvrp",
    "catrev_plus_earn",
    "ap_catrev",
)


def _long_train_domain_mask(df: pd.DataFrame) -> pd.Series:
    if "dv20" not in df.columns:
        return pd.Series(False, index=df.index, dtype=bool)
    pre_cnt = df["pre_cnt"].fillna(0.0) if "pre_cnt" in df.columns else pd.Series(0.0, index=df.index)
    pre_qm = df["pre_qm"].fillna(0.0) if "pre_qm" in df.columns else pd.Series(0.0, index=df.index)
    return (pre_cnt > 0.0) & (pre_qm >= 0.15) & (df["dv20"] >= 3e7)


def build_walkforward_folds(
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


# =============================================================================
# 4. Enrich Event Panel with 5m IB-Native Exit Grid (Stripping >09:35 Cols)
# =============================================================================


def enrich_event_panel_v25(
    ev_panel: pd.DataFrame,
    ib_5m_dir: Path,
    *,
    alpaca_5m_dir: Path | None = None,
    exit_grid: Sequence[IBExitSpec] = V25_IB_EXIT_GRID,
    opt_iv_path: Path | None = DEFAULT_OPT_IV_PATH,
    market_opt_iv_path: Path | None = DEFAULT_MARKET_OPT_IV_PATH,
    alphapilot_stock_path: Path | None = None,
    alphapilot_mkt_path: Path | None = None,
    calendar_dates: Sequence[str] | None = None,
    shift_alphapilot_stock_d1: bool = False,
    shift_alphapilot_mkt_d1: bool = False,
    max_workers: int = 8,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Attach pessimistic 5m IB-native exit grid labels + D-1 orthogonal features onto `is_event_0940` rows and strip >09:35 cols."""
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
    sh_cols = {k: sh_base.copy() for k in range(len(exit_grid))}
    lg_cols = {k: lg_base.copy() for k in range(len(exit_grid))}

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

    sym_groups = [
        (str(sym), grp.index.to_numpy(dtype=np.int64), grp["d"].to_numpy(), grp["stop_pct_dec"].to_numpy(dtype=np.float64))
        for sym, grp in ev.groupby("sym", sort=False)
    ]
    alp_dir = alpaca_5m_dir if alpaca_5m_dir is not None else (ib_5m_dir.parent / "alpaca")

    def _scan_one(item: tuple[str, np.ndarray, np.ndarray, np.ndarray]):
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
        m_d = d_s.isin(set(d_arr.tolist()))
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

        bars_by_d = {}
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

        n_g = len(exit_grid)
        sh_m = np.full((len(row_idxs), n_g), np.nan, dtype=np.float32)
        lg_m = np.full((len(row_idxs), n_g), np.nan, dtype=np.float32)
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
                sh_m[loc_i, :] = 0.0
                lg_m[loc_i, :] = 0.0
            else:
                for gk, spec in enumerate(exit_grid):
                    sh_m[loc_i, gk] = simulate_bar_by_bar_ib_exit(oa, ha, la, ca, va, ta, i_ent, float(stp), spec, "SHORT")
                    lg_m[loc_i, gk] = simulate_bar_by_bar_ib_exit(oa, ha, la, ca, va, ta, i_ent, float(stp), spec, "LONG")
        return row_idxs, sh_m, lg_m, ent_px_arr, ent_st_arr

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
            for gk in range(len(exit_grid)):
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

    for gk, spec in enumerate(exit_grid):
        ev[f"ret_sh_ib_{spec.name}"] = sh_cols[gk]
        ev[f"ret_lg_ib_{spec.name}"] = lg_cols[gk]

    ev, merge_meta = merge_orthogonal_d1_panels(
        ev,
        opt_iv_path=opt_iv_path,
        market_opt_iv_path=market_opt_iv_path,
        alphapilot_stock_path=alphapilot_stock_path,
        alphapilot_mkt_path=alphapilot_mkt_path,
        calendar_dates=calendar_dates,
        shift_alphapilot_stock_d1=shift_alphapilot_stock_d1,
        shift_alphapilot_mkt_d1=shift_alphapilot_mkt_d1,
    )
    ev = _strip_forbidden_post_0935_cols(ev)
    return ev, merge_meta


# =============================================================================
# 5. Strictly IS-Only (2018-2022) Selection of Exit, Long Domain & ML Thresholds
# =============================================================================


def _daily_net_sharpe(df: pd.DataFrame, ret_col: str, slip_rt: float = SLIP_RT_2X) -> tuple[float, float, int]:
    if df.empty or ret_col not in df.columns:
        return -999.0, 0.0, 0
    vals = pd.to_numeric(df[ret_col], errors="coerce").to_numpy(dtype=np.float64)
    ok = np.isfinite(vals)
    if ok.sum() < 10:
        return -999.0, 0.0, int(ok.sum())
    if "is_unfilled" in df.columns:
        unfilled = df["is_unfilled"].fillna(False).astype(bool).to_numpy()[ok]
    elif "entry_status" in df.columns:
        unfilled = (df["entry_status"].astype(str) == "unfilled").to_numpy()[ok]
    else:
        unfilled = np.zeros(int(ok.sum()), dtype=bool)
    slip_vec = np.where(unfilled, 0.0, float(slip_rt))
    net = vals[ok] - slip_vec
    by_d = pd.Series(net).groupby(df["d"].to_numpy()[ok]).mean()
    if len(by_d) < 10:
        return -999.0, float(np.mean(net)), int(ok.sum())
    mu = float(by_d.mean())
    sd = float(by_d.std(ddof=0))
    sh = (mu / sd) * math.sqrt(252.0) if sd > 1e-12 else 0.0
    return float(sh), float(np.mean(net)), int(ok.sum())


def select_is_exit_and_domain_v25(
    ev: pd.DataFrame,
    exit_grid: Sequence[IBExitSpec] = V25_IB_EXIT_GRID,
    *,
    is_start: str = IS_START_YMD,
    is_end: str = IS_END_YMD,
    slip_rt_2x: float = SLIP_RT_2X,
    allow_vwap: bool = False,
    long_domains: Sequence[str] = LONG_DOMAIN_CANDIDATES,
) -> dict[str, Any]:
    """Select SHORT IB exit + LONG (domain, IB exit) STRICTLY on IS (`is_start..is_end`) under 2x slippage.

    Anti-illusion guardrails:
    - By default `allow_vwap=False` restricts selection to 100% IB-native executable orders (`hold`/`breakeven`/`pct_trail`/`two_stage`).
    - Any non-hold exit must achieve `is_mean_net_2x > 0` (prevents selecting an exit with positive daily Sharpe but negative trade expectancy!).
    - LONG domain requires `n >= 200` trades in IS to avoid tiny-sample overfitting.
    """
    is_df = ev[(ev["d"] >= is_start) & (ev["d"] <= is_end)].copy()
    masks = compute_v25_trigger_masks(is_df)
    sh_df = is_df[masks["c_short"]]

    active_grid = [s for s in exit_grid if allow_vwap or s.mode != "vwap"]
    if not active_grid:
        active_grid = [exit_grid[0]]

    # 1. SHORT exit selection (strictly IS 2x)
    sh_diag: list[dict[str, Any]] = []
    best_sh_spec = active_grid[0]
    best_sh_score = -999.0
    for spec in active_grid:
        col = f"ret_sh_ib_{spec.name}"
        if col not in is_df.columns:
            continue
        sh_val, mean_net, cnt = _daily_net_sharpe(sh_df, col, slip_rt=slip_rt_2x)
        sh_diag.append({
            "exit": spec.name, "mode": spec.mode, "arm1": spec.arm1, "param1": spec.param1,
            "is_sharpe_2x": round(sh_val, 4), "is_mean_net_2x": round(mean_net, 6), "n": cnt,
        })
        eligible = (spec.mode == "hold") or (mean_net > 0.0)
        if eligible and sh_val > best_sh_score:
            best_sh_score = sh_val
            best_sh_spec = spec

    # 2. LONG (domain, exit) selection (strictly IS 2x)
    lg_diag: list[dict[str, Any]] = []
    best_lg_domain = long_domains[0]
    best_lg_spec = active_grid[0]
    best_lg_score = -999.0
    for dom in long_domains:
        if dom not in masks:
            continue
        lg_df = is_df[masks[dom]]
        if len(lg_df) < 200:
            continue
        for spec in active_grid:
            col = f"ret_lg_ib_{spec.name}"
            if col not in is_df.columns:
                continue
            sh_val, mean_net, cnt = _daily_net_sharpe(lg_df, col, slip_rt=slip_rt_2x)
            lg_diag.append({
                "domain": dom, "exit": spec.name, "mode": spec.mode,
                "is_sharpe_2x": round(sh_val, 4), "is_mean_net_2x": round(mean_net, 6), "n": cnt,
            })
            # Prefer positive expectancy under 2x slippage; fallback to highest Sharpe if none positive yet (pre-ML)
            rank_score = sh_val if mean_net > 0.0 else (sh_val - 2.0)
            if rank_score > best_lg_score:
                best_lg_score = rank_score
                best_lg_domain = dom
                best_lg_spec = spec

    # True best_lg_sharpe_2x for reporting
    lg_best_sh, lg_best_mu, lg_best_n = _daily_net_sharpe(
        is_df[masks[best_lg_domain]], f"ret_lg_ib_{best_lg_spec.name}", slip_rt=slip_rt_2x
    )

    return {
        "is_window": f"{is_start}..{is_end}",
        "allow_vwap": bool(allow_vwap),
        "short_exit": best_sh_spec.to_dict(),
        "short_ret_col": f"ret_sh_ib_{best_sh_spec.name}",
        "short_is_sharpe_2x": round(float(best_sh_score), 4),
        "short_grid": sh_diag,
        "long_domain": best_lg_domain,
        "long_exit": best_lg_spec.to_dict(),
        "long_ret_col": f"ret_lg_ib_{best_lg_spec.name}",
        "long_is_sharpe_2x": round(float(lg_best_sh), 4),
        "long_is_mean_net_2x": round(float(lg_best_mu), 6),
        "long_is_n": int(lg_best_n),
        "long_grid_top10": sorted(lg_diag, key=lambda r: (r["is_mean_net_2x"] > 0, r["is_sharpe_2x"]), reverse=True)[:10],
    }


def compute_causal_expanding_ml_z(
    wf_df: pd.DataFrame,
    cols: tuple[str, str, str],
    *,
    domain_mask: pd.Series | None = None,
    min_days: int = 10,
    weights: tuple[float, float, float] = (0.45, 0.30, 0.25),
) -> pd.Series:
    """Strictly `< d` causal expanding Z-score blend (`0.45*cat + 0.30*lgb + 0.25*gate`).

    Hard-fails if any prediction column is entirely non-finite (never silently masks NaN models as z=0).
    Uses `.std().replace(0.0, np.nan)` and `.shift(1)` for exact truncation invariance.
    """
    df_sorted = wf_df.sort_values(["d", "sym"]).copy()
    ref_df = df_sorted[domain_mask.reindex(df_sorted.index).fillna(False)] if domain_mask is not None else df_sorted
    blend = np.zeros(len(wf_df), dtype=np.float32)

    for w, col in zip(weights, cols):
        if ref_df.empty:
            continue
        if col not in ref_df.columns:
            raise ValueError(f"Missing prediction column {col!r} in compute_causal_expanding_ml_z")
        ref_vals = pd.to_numeric(ref_df[col], errors="coerce").to_numpy()
        if not np.isfinite(ref_vals).any():
            raise ValueError(f"Column {col!r} has no finite values (broken/NaN model)")
        all_raw = pd.to_numeric(wf_df[col], errors="coerce").to_numpy(dtype=np.float32)
        if np.isnan(all_raw).any() or not np.isfinite(all_raw).all():
            raise ValueError(f"Column {col!r} contains NaN/Inf values; refusing silent zero fallback")

        d_mu = ref_df.groupby("d", sort=True)[col].mean()
        d_sd = ref_df.groupby("d", sort=True)[col].std().replace(0.0, np.nan)
        exp_mu = d_mu.expanding(min_days).mean().shift(1)
        exp_sd = d_sd.expanding(min_days).mean().shift(1)

        all_days = pd.Index(sorted(wf_df["d"].unique()))
        mu_map = exp_mu.reindex(all_days).ffill()
        sd_map = exp_sd.reindex(all_days).ffill()

        mu_v = wf_df["d"].map(mu_map).to_numpy(dtype=np.float32)
        sd_v = wf_df["d"].map(sd_map).to_numpy(dtype=np.float32)
        valid = np.isfinite(mu_v) & np.isfinite(sd_v) & (sd_v > 1e-6)
        z = np.where(valid, (all_raw - mu_v) / (np.where(valid, sd_v, 1.0) + 1e-6), 0.0).astype(np.float32)
        blend += np.float32(w) * z
    return pd.Series(blend, index=wf_df.index, dtype=np.float32)


def compute_causal_z_for_day(
    hist_df: pd.DataFrame,
    raw_preds: dict[str, np.ndarray],
    cols: tuple[str, str, str],
    *,
    domain_mask: pd.Series | None = None,
    min_days: int = 10,
    weights: tuple[float, float, float] = (0.45, 0.30, 0.25),
) -> np.ndarray:
    """Single-day causal expanding Z-score normalizer bit-identical (<=1e-6) to `compute_causal_expanding_ml_z`."""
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
            raise ValueError(f"Non-finite live predictions in {col!r}")
        if col not in ref_df.columns or not np.isfinite(pd.to_numeric(ref_df[col], errors="coerce").to_numpy()).any():
            raise ValueError(f"Historical column {col!r} has no finite values")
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


def select_is_ml_thresholds_v25(
    wf_df: pd.DataFrame,
    *,
    short_ret_col: str,
    long_ret_col: str,
    long_domain: str = "catrev_optvrp",
    thr_grid: Sequence[float] = ML_THR_GRID,
    is_start: str = IS_START_YMD,
    is_end: str = IS_END_YMD,
    slip_rt_2x: float = SLIP_RT_2X,
) -> dict[str, Any]:
    """Select `ml_thr_short` and `ml_thr_long` STRICTLY on IS (`2018-2022`) under 2x slippage.

    Requires positive 2x trade expectancy (`is_mean_net_2x > 0`) for preferred threshold selection.
    """
    df = wf_df.sort_values(["d", "sym"]).reset_index(drop=True)
    df["ml_z_short"] = compute_causal_expanding_ml_z(
        df, ("pred_cat_short", "pred_lgb_short", "pred_gate_short")
    )
    lg_dom = _long_train_domain_mask(df)
    df["ml_z_long"] = compute_causal_expanding_ml_z(
        df, ("pred_cat_long", "pred_lgb_long", "pred_gate_long"), domain_mask=lg_dom
    )

    is_df = df[(df["d"] >= is_start) & (df["d"] <= is_end)].copy()
    masks = compute_v25_trigger_masks(is_df)
    sh_is = is_df[masks["c_short"]]
    lg_is = is_df[masks[long_domain]]

    best_thr_sh = (float(thr_grid[0]), -999.0, 0.0, 0)
    sh_diag: list[dict[str, Any]] = []
    for thr in thr_grid:
        sub = sh_is[sh_is["ml_z_short"] >= float(thr)]
        if len(sub) < max(50, int(0.35 * len(sh_is))):
            continue
        sh_val, sh_mu, cnt = _daily_net_sharpe(sub, short_ret_col, slip_rt=slip_rt_2x)
        sh_diag.append({"thr": float(thr), "is_sharpe_2x": round(sh_val, 4), "is_mean_net_2x": round(sh_mu, 6), "n": cnt})
        if sh_val > best_thr_sh[1]:
            best_thr_sh = (float(thr), sh_val, sh_mu, cnt)

    best_thr_lg = (float(thr_grid[0]), -999.0, -999.0, 0)
    best_lg_rank = -999.0
    lg_diag: list[dict[str, Any]] = []
    for thr in thr_grid:
        sub = lg_is[lg_is["ml_z_long"] >= float(thr)]
        if len(sub) < max(30, int(0.25 * len(lg_is))):
            continue
        lg_val, lg_mu, cnt = _daily_net_sharpe(sub, long_ret_col, slip_rt=slip_rt_2x)
        lg_diag.append({"thr": float(thr), "is_sharpe_2x": round(lg_val, 4), "is_mean_net_2x": round(lg_mu, 6), "n": cnt})
        rank = lg_val if lg_mu > 0.0 else (lg_val - 5.0)
        if rank > best_lg_rank:
            best_lg_rank = rank
            best_thr_lg = (float(thr), lg_val, lg_mu, cnt)

    return {
        "long_domain": long_domain,
        "ml_thr_short": best_thr_sh[0],
        "short_is_sharpe_2x_filtered": round(best_thr_sh[1], 4),
        "short_is_mean_net_2x_filtered": round(best_thr_sh[2], 6),
        "short_is_trades": best_thr_sh[3],
        "short_thr_grid": sh_diag,
        "ml_thr_long": best_thr_lg[0],
        "long_is_sharpe_2x_filtered": round(best_thr_lg[1], 4),
        "long_is_mean_net_2x_filtered": round(best_thr_lg[2], 6),
        "long_is_trades": best_thr_lg[3],
        "long_is_2x_positive_expectancy": bool(best_thr_lg[2] > 0.0 and best_thr_lg[1] > 0.0),
        "long_thr_grid": lg_diag,
    }


# =============================================================================
# 6. Training Engine (18-Fold Expanding Walk-Forward + Dynamic Live Fold)
# =============================================================================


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


def train_5seed_gate_v25(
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
    epochs: int = 18,
    seeds: Sequence[int] = SEEDS,
    save_path: Path | None = None,
) -> np.ndarray:
    """Train 5-seed CenturionEventGateNet with numerically stable loss and hard finite assertions."""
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

    # Keep Transformer + Loss in fp32 for small-batch numerical precision (on A100 this is still <3s/fold!)
    d_feat, d_mkt = x_tr.shape[1], mkt_tr.shape[1]
    xt_tr = torch.from_numpy(x3_tr).float().to(device)
    mt_tr = torch.from_numpy(m2_tr).float().to(device)
    yt_tr = torch.from_numpy(y2_tr).float().to(device)
    vt_tr = torch.from_numpy(v2_tr).to(device)

    t_tr = xt_tr.shape[0]
    bs = 64
    saved_states: list[dict[str, torch.Tensor]] = []

    for seed in seeds:
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))
        net = CenturionEventGateNet(d_feat, d_mkt, d_model=32, nhead=4, dropout=0.25).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=2e-4)
        net.train()
        for _ in range(epochs):
            perm = torch.randperm(t_tr, device=device)
            for i in range(0, t_tr, bs):
                idx = perm[i : i + bs]
                opt.zero_grad(set_to_none=True)
                sc = net(xt_tr[idx], mt_tr[idx], ~vt_tr[idx])
                loss = cost_aware_topk_loss_v25(sc, yt_tr[idx], vt_tr[idx])
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss in CenturionEventGateNet (seed={seed})")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            sched.step()

        net.eval()
        state_cpu = {k: v.detach().cpu() for k, v in net.state_dict().items()}
        for pname, tensor in state_cpu.items():
            if not torch.isfinite(tensor).all():
                raise RuntimeError(f"Non-finite parameter {pname!r} in CenturionEventGateNet (seed={seed})")
        if save_path is not None:
            saved_states.append(state_cpu)

        if has_te:
            assert te_df is not None
            fold_p = np.zeros(len(te_df), dtype=np.float32)
            with torch.no_grad():
                for i in range(0, xt_te.shape[0], bs):
                    j = min(i + bs, xt_te.shape[0])
                    sc = net(xt_te[i:j], mt_te[i:j], ~vt_te[i:j]).float().cpu().numpy()
                    for loc_t in range(j - i):
                        st, ed, cnt = sl_te[i + loc_t]
                        fold_p[st:ed] = sc[loc_t, :cnt]
            if not np.isfinite(fold_p).all():
                raise RuntimeError(f"Non-finite test predictions in CenturionEventGateNet (seed={seed})")
            preds_all += fold_p / float(len(seeds))

    if has_te and not np.isfinite(preds_all).all():
        raise RuntimeError("Non-finite blended predictions detected in train_5seed_gate_v25")
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = save_path.with_name(f".{save_path.name}.tmp.{os.getpid()}")
        torch.save({"d_feat": d_feat, "d_mkt": d_mkt, "states": saved_states, "state_dicts": saved_states}, tmp_path)
        os.replace(tmp_path, save_path)
    return preds_all


def build_v25_signal_table(
    wf_df: pd.DataFrame,
    *,
    short_ret_col: str,
    long_ret_col: str,
    short_exit: IBExitSpec,
    long_exit: IBExitSpec,
    long_domain: str,
    ml_thr_short: float,
    ml_thr_long: float,
    include_long: bool = True,
) -> pd.DataFrame:
    """Build final strictly causal dual-direction `vanguard_intraday_signals` DataFrame."""
    df = wf_df.sort_values(["d", "sym"]).reset_index(drop=True)
    if "is_event_0940" in df.columns:
        df = df[df["is_event_0940"].fillna(False).astype(bool)].reset_index(drop=True)

    df["ml_z_short"] = compute_causal_expanding_ml_z(
        df, ("pred_cat_short", "pred_lgb_short", "pred_gate_short")
    )
    lg_dom = _long_train_domain_mask(df)
    df["ml_z_long"] = compute_causal_expanding_ml_z(
        df, ("pred_cat_long", "pred_lgb_long", "pred_gate_long"), domain_mask=lg_dom
    )

    if "open_0940" not in df.columns:
        df["open_0940"] = (df["open_1d"] * (1.0 + df["b1_ret"].fillna(0.0))).astype(np.float32)
    df["stop_pct"] = np.maximum(0.025, 2.0 * df["vol20"].fillna(0.02).to_numpy(dtype=np.float64)).astype(np.float32)

    masks = compute_v25_trigger_masks(df)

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
        sh_sub["trail_arm_pct"] = np.float32(short_exit.arm1 if short_exit.mode in ("breakeven", "pct_trail", "two_stage") else 0.0)
        sh_sub["trail_giveback"] = np.float32(float(short_exit.param1) if short_exit.mode in ("breakeven", "pct_trail", "two_stage") and not isinstance(short_exit.param1, str) else 0.0)
        sh_sub["vwap_arm_pct"] = np.float32(short_exit.arm1 if short_exit.mode == "vwap" else 0.0)
        sh_sub["vwap_min_time"] = str(short_exit.param1) if short_exit.mode == "vwap" else "09:40"
        sh_sub["ib_exit_name"] = short_exit.name
        sh_sub["ib_exit_mode"] = short_exit.mode
        sh_sub["ib_exit_arm1"] = np.float32(short_exit.arm1)
        sh_sub["ib_exit_param1"] = str(short_exit.param1)

    # 2. LONG candidates
    lg_sub = pd.DataFrame()
    if include_long and long_domain in masks:
        m_lg = masks[long_domain] & (df["ml_z_long"] >= float(ml_thr_long))
        lg_sub = df.loc[m_lg].copy()
        if not lg_sub.empty:
            lg_sub["side"] = "LONG"
            lg_sub["ml_z"] = lg_sub["ml_z_long"].astype(np.float32)
            lg_sub["ret_exec"] = lg_sub[long_ret_col].astype(np.float32)
            pos20_l = lg_sub["pos_20d"].fillna(0.30) if "pos_20d" in lg_sub.columns else pd.Series(0.30, index=lg_sub.index)
            pre_qm_l = lg_sub["pre_qm"].fillna(0.30) if "pre_qm" in lg_sub.columns else pd.Series(0.30, index=lg_sub.index)
            lg_sub["prio"] = (
                (1.5 + 2.0 * pre_qm_l.clip(0.0, 1.0))
                * (1.0 + 3.0 * (0.40 - pos20_l).clip(0.0, 0.40))
                * (1.0 + 25.0 * lg_sub["b1_ret"].clip(0.0, 0.08))
                * (1.0 + 0.4 * lg_sub["ml_z"].clip(-1.0, 3.0))
            ).astype(np.float32)
            lg_sub["leg_tag"] = f"S_Long_{long_domain}"
            lg_sub["trail_arm_pct"] = np.float32(long_exit.arm1 if long_exit.mode in ("breakeven", "pct_trail", "two_stage") else 0.0)
            lg_sub["trail_giveback"] = np.float32(float(long_exit.param1) if long_exit.mode in ("breakeven", "pct_trail", "two_stage") and not isinstance(long_exit.param1, str) else 0.0)
            lg_sub["vwap_arm_pct"] = np.float32(long_exit.arm1 if long_exit.mode == "vwap" else 0.0)
            lg_sub["vwap_min_time"] = str(long_exit.param1) if long_exit.mode == "vwap" else "09:40"
            lg_sub["ib_exit_name"] = long_exit.name
            lg_sub["ib_exit_mode"] = long_exit.mode
            lg_sub["ib_exit_arm1"] = np.float32(long_exit.arm1)
            lg_sub["ib_exit_param1"] = str(long_exit.param1)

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


def _summarize_signal_slice(sub: pd.DataFrame) -> dict[str, Any]:
    sh_1x, mu_1x, n = _daily_net_sharpe(sub, "ret_exec", slip_rt=SLIP_RT_1X)
    sh_2x, mu_2x, _ = _daily_net_sharpe(sub, "ret_exec", slip_rt=SLIP_RT_2X)
    days = int(sub["d"].nunique()) if not sub.empty else 0
    return {
        "trades": n,
        "active_days": days,
        "sharpe_1x_12bp": round(sh_1x, 4),
        "mean_net_1x_12bp": round(mu_1x, 6),
        "sharpe_2x_24bp": round(sh_2x, 4),
        "mean_net_2x_24bp": round(mu_2x, 6),
    }


def run_v25_training_pipeline(
    enriched_panel_path: Path,
    out_dir: Path,
    models_dir: Path,
    *,
    embargo_td: int = EMBARGO_TD_DEFAULT,
    allow_vwap: bool = False,
    epochs: int = 18,
    seeds: Sequence[int] = SEEDS,
    smoke_folds: int = 0,
    backend_label: str = "",
) -> dict[str, Any]:
    """Execute IS-only exit/domain selection + 18-fold Expanding Walk-Forward + Dynamic Live Fold export."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    device = _pick_device()
    print(f"[V2.5-Train] Device={device}, embargo_td={embargo_td}, smoke_folds={smoke_folds}", flush=True)

    ev = pd.read_parquet(enriched_panel_path)
    ev["d"] = ev["d"].astype(str).str.replace("-", "", regex=False).str.slice(0, 8)
    ev = _strip_forbidden_post_0935_cols(ev)
    ev = add_v25_0935_features(ev).sort_values(["d", "sym"]).reset_index(drop=True)

    feats_short, feats_long, mkt_cols = resolve_v25_feature_lists(ev)
    for c in set(feats_short) | set(feats_long) | set(mkt_cols):
        if c not in ev.columns:
            ev[c] = 0.0
        ev[c] = pd.to_numeric(ev[c], errors="coerce").fillna(0.0).astype(np.float32)

    # Standardize market context causally or clip extreme values cleanly (preserving cross-day scale)
    mkt_raw = ev[mkt_cols].to_numpy(dtype=np.float32)
    # Scale large-magnitude CBOE columns (e.g. VIX ~20, SKEW ~135) to O(1) without lookahead
    mkt_scale_div = np.ones(len(mkt_cols), dtype=np.float32)
    for j, mc in enumerate(mkt_cols):
        if mc in ("opt_vix", "opt_vix3m", "opt_vix9d", "opt_vrp"):
            mkt_scale_div[j] = 20.0
        elif mc in ("opt_vvix", "opt_skew"):
            mkt_scale_div[j] = 100.0
    mkt_mat = np.clip(mkt_raw / mkt_scale_div[None, :], -5.0, 5.0).astype(np.float32)

    # Step 1: Strictly IS (2018-2022) selection of IB exit + LONG domain under 2x slippage
    exit_sel = select_is_exit_and_domain_v25(
        ev,
        V25_IB_EXIT_GRID,
        is_start=IS_START_YMD,
        is_end=IS_END_YMD,
        slip_rt_2x=SLIP_RT_2X,
        allow_vwap=allow_vwap,
    )
    short_exit = EXIT_SPEC_BY_NAME[exit_sel["short_exit"]["name"]]
    long_exit = EXIT_SPEC_BY_NAME[exit_sel["long_exit"]["name"]]
    short_ret_col = str(exit_sel["short_ret_col"])
    long_ret_col = str(exit_sel["long_ret_col"])
    long_domain = str(exit_sel["long_domain"])
    print(
        f"[V2.5-IS] Frozen SHORT exit={short_exit.name} (IS 2x Sh={exit_sel['short_is_sharpe_2x']}), "
        f"LONG domain={long_domain} exit={long_exit.name} (IS 2x Sh={exit_sel['long_is_sharpe_2x']}, net={exit_sel['long_is_mean_net_2x']*1e4:+.2f}bp)",
        flush=True,
    )

    x_short_all = _cs_rank_norm(ev, feats_short, "d")
    x_long_all = _cs_rank_norm(ev, feats_long, "d")

    folds = build_walkforward_folds(ev["d"].unique(), embargo_td=embargo_td)
    if smoke_folds > 0:
        folds = folds[-int(smoke_folds):]

    mono_short_list = [MONO_SHORT_V25.get(c, 0) for c in feats_short]
    mono_long_list = [MONO_LONG_V25.get(c, 0) for c in feats_long]
    cat_task = "GPU" if device.type == "cuda" else "CPU"
    long_dom_all = _long_train_domain_mask(ev).to_numpy()

    oos_chunks: list[pd.DataFrame] = []
    for fi, (tr_e, te_s, te_e) in enumerate(folds):
        m_tr = (ev["d"] <= tr_e).to_numpy()
        m_te = ((ev["d"] >= te_s) & (ev["d"] <= te_e)).to_numpy()
        if m_tr.sum() < 200 or m_te.sum() == 0:
            continue

        tr_df = ev.loc[m_tr].reset_index(drop=True)
        te_df = ev.loc[m_te].reset_index(drop=True)

        # 1) SHORT fold ensemble
        y_sh = np.clip(tr_df[short_ret_col].to_numpy(dtype=np.float32), -0.10, 0.15)
        lgb_n_jobs = 4 if device.type == "cuda" else 1
        lgb_sh = lgb.LGBMRegressor(
            n_estimators=220, learning_rate=0.03, num_leaves=15, min_child_samples=150,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=6.0, reg_lambda=15.0,
            monotone_constraints=mono_short_list, random_state=42 + fi, n_jobs=lgb_n_jobs, verbose=-1,
        )
        lgb_sh.fit(x_short_all[m_tr], y_sh)
        cat_sh = CatBoostRegressor(
            iterations=300, learning_rate=0.04, depth=5, l2_leaf_reg=12.0,
            random_seed=42 + fi, verbose=0, task_type=cat_task, allow_writing_files=False,
        )
        cat_sh.fit(x_short_all[m_tr], y_sh)
        gate_sh = train_5seed_gate_v25(
            tr_df, te_df, x_short_all[m_tr], x_short_all[m_te], mkt_mat[m_tr], mkt_mat[m_te],
            y_sh - SLIP_RT_1X, device, date_col="d", epochs=epochs, seeds=seeds,
        )

        # 2) LONG fold ensemble (trained on catalyst positive domain)
        m_tr_lg = m_tr & long_dom_all
        if m_tr_lg.sum() < 150:
            m_tr_lg = m_tr
        tr_lg_df = ev.loc[m_tr_lg].reset_index(drop=True)
        y_lg = np.clip(tr_lg_df[long_ret_col].to_numpy(dtype=np.float32), -0.10, 0.15)
        lgb_lg = lgb.LGBMRegressor(
            n_estimators=200, learning_rate=0.03, num_leaves=15, min_child_samples=100,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=6.0, reg_lambda=15.0,
            monotone_constraints=mono_long_list, random_state=542 + fi, n_jobs=lgb_n_jobs, verbose=-1,
        )
        lgb_lg.fit(x_long_all[m_tr_lg], y_lg)
        cat_lg = CatBoostRegressor(
            iterations=280, learning_rate=0.04, depth=5, l2_leaf_reg=12.0,
            random_seed=542 + fi, verbose=0, task_type=cat_task, allow_writing_files=False,
        )
        cat_lg.fit(x_long_all[m_tr_lg], y_lg)
        gate_lg = train_5seed_gate_v25(
            tr_lg_df, te_df, x_long_all[m_tr_lg], x_long_all[m_te], mkt_mat[m_tr_lg], mkt_mat[m_te],
            y_lg - SLIP_RT_1X, device, date_col="d", epochs=epochs, seeds=seeds,
        )

        chunk = te_df.copy()
        chunk["pred_lgb_short"] = lgb_sh.predict(x_short_all[m_te]).astype(np.float32)
        chunk["pred_cat_short"] = np.asarray(cat_sh.predict(x_short_all[m_te]), dtype=np.float32)
        chunk["pred_gate_short"] = gate_sh.astype(np.float32)
        chunk["pred_lgb_long"] = lgb_lg.predict(x_long_all[m_te]).astype(np.float32)
        chunk["pred_cat_long"] = np.asarray(cat_lg.predict(x_long_all[m_te]), dtype=np.float32)
        chunk["pred_gate_long"] = gate_lg.astype(np.float32)

        for pcol in ("pred_lgb_short", "pred_cat_short", "pred_gate_short", "pred_lgb_long", "pred_cat_long", "pred_gate_long"):
            if not np.isfinite(chunk[pcol].to_numpy()).all():
                raise RuntimeError(f"Fold {fi+1} produced non-finite predictions in {pcol!r}")

        oos_chunks.append(chunk)
        print(
            f"  [V2.5 Fold {fi+1:2d}/{len(folds)}] tr<={tr_e} | te={te_s}..{te_e} "
            f"(tr_sh={len(tr_df)}, tr_lg={len(tr_lg_df)}, te={len(te_df)}) "
            f"gate_lg_std={float(np.std(gate_lg)):.4f} elapsed={time.time()-t0:.1f}s",
            flush=True,
        )

    wf_preds = pd.concat(oos_chunks, ignore_index=True).sort_values(["d", "sym"]).reset_index(drop=True)
    _atomic_to_parquet(wf_preds, out_dir / "vanguard_preds_wf.parquet")

    # Step 2: Select ML thresholds strictly on IS (2018-2022)
    if smoke_folds == 0:
        thr_sel = select_is_ml_thresholds_v25(
            wf_preds,
            short_ret_col=short_ret_col,
            long_ret_col=long_ret_col,
            long_domain=long_domain,
            is_start=IS_START_YMD,
            is_end=IS_END_YMD,
            slip_rt_2x=SLIP_RT_2X,
        )
    else:
        thr_sel = {
            "long_domain": long_domain,
            "ml_thr_short": -0.25,
            "ml_thr_long": 0.0,
            "long_is_2x_positive_expectancy": True,
            "smoke_mode": True,
        }
    ml_thr_short = float(thr_sel["ml_thr_short"])
    ml_thr_long = float(thr_sel["ml_thr_long"])

    # Step 3: Export BOTH Dual-Mode (`vanguard_intraday_signals.parquet`) and Short-Only (`vanguard_v25_short_signals.parquet`)
    sig_dual = build_v25_signal_table(
        wf_preds,
        short_ret_col=short_ret_col,
        long_ret_col=long_ret_col,
        short_exit=short_exit,
        long_exit=long_exit,
        long_domain=long_domain,
        ml_thr_short=ml_thr_short,
        ml_thr_long=ml_thr_long,
        include_long=True,
    )
    sig_short_only = build_v25_signal_table(
        wf_preds,
        short_ret_col=short_ret_col,
        long_ret_col=long_ret_col,
        short_exit=short_exit,
        long_exit=long_exit,
        long_domain=long_domain,
        ml_thr_short=ml_thr_short,
        ml_thr_long=ml_thr_long,
        include_long=False,
    )
    _atomic_to_parquet(sig_dual, out_dir / "vanguard_intraday_signals.parquet")
    _atomic_to_parquet(sig_short_only, out_dir / "vanguard_v25_short_signals.parquet")

    # Step 4: Train dynamic Live Fold (strict 15-td embargo before latest panel date)
    cal_all = sorted(ev["d"].unique())
    live_tr_end = cal_all[max(0, len(cal_all) - 1 - int(embargo_td))]
    m_live_sh = (ev["d"] <= live_tr_end).to_numpy()
    m_live_lg = m_live_sh & long_dom_all
    if m_live_lg.sum() < 150:
        m_live_lg = m_live_sh

    tr_live_sh = ev.loc[m_live_sh].reset_index(drop=True)
    y_live_sh = np.clip(tr_live_sh[short_ret_col].to_numpy(dtype=np.float32), -0.10, 0.15)
    lgb_live_n_jobs = 4 if device.type == "cuda" else 1
    lgb_live_sh = lgb.LGBMRegressor(
        n_estimators=220, learning_rate=0.03, num_leaves=15, min_child_samples=150,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=6.0, reg_lambda=15.0,
        monotone_constraints=mono_short_list, random_state=901, n_jobs=lgb_live_n_jobs, verbose=-1,
    )
    lgb_live_sh.fit(x_short_all[m_live_sh], y_live_sh)
    cat_live_sh = CatBoostRegressor(
        iterations=300, learning_rate=0.04, depth=5, l2_leaf_reg=12.0,
        random_seed=901, verbose=0, task_type=cat_task, allow_writing_files=False,
    )
    cat_live_sh.fit(x_short_all[m_live_sh], y_live_sh)
    train_5seed_gate_v25(
        tr_live_sh, None, x_short_all[m_live_sh], None, mkt_mat[m_live_sh], None,
        y_live_sh - SLIP_RT_1X, device, date_col="d", epochs=epochs, seeds=seeds,
        save_path=models_dir / "vanguard_v25_short_gate_5s.pt",
    )
    tmp_ls = models_dir / f".vanguard_v25_short_lgb.txt.tmp.{os.getpid()}"
    lgb_live_sh.booster_.save_model(str(tmp_ls))
    os.replace(tmp_ls, models_dir / "vanguard_v25_short_lgb.txt")
    tmp_cs = models_dir / f".vanguard_v25_short_cat.cbm.tmp.{os.getpid()}"
    cat_live_sh.save_model(str(tmp_cs))
    os.replace(tmp_cs, models_dir / "vanguard_v25_short_cat.cbm")

    tr_live_lg = ev.loc[m_live_lg].reset_index(drop=True)
    y_live_lg = np.clip(tr_live_lg[long_ret_col].to_numpy(dtype=np.float32), -0.10, 0.15)
    lgb_live_lg = lgb.LGBMRegressor(
        n_estimators=200, learning_rate=0.03, num_leaves=15, min_child_samples=100,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=6.0, reg_lambda=15.0,
        monotone_constraints=mono_long_list, random_state=902, n_jobs=lgb_live_n_jobs, verbose=-1,
    )
    lgb_live_lg.fit(x_long_all[m_live_lg], y_live_lg)
    cat_live_lg = CatBoostRegressor(
        iterations=280, learning_rate=0.04, depth=5, l2_leaf_reg=12.0,
        random_seed=902, verbose=0, task_type=cat_task, allow_writing_files=False,
    )
    cat_live_lg.fit(x_long_all[m_live_lg], y_live_lg)
    train_5seed_gate_v25(
        tr_live_lg, None, x_long_all[m_live_lg], None, mkt_mat[m_live_lg], None,
        y_live_lg - SLIP_RT_1X, device, date_col="d", epochs=epochs, seeds=seeds,
        save_path=models_dir / "vanguard_v25_long_gate_5s.pt",
    )
    tmp_ll = models_dir / f".vanguard_v25_long_lgb.txt.tmp.{os.getpid()}"
    lgb_live_lg.booster_.save_model(str(tmp_ll))
    os.replace(tmp_ll, models_dir / "vanguard_v25_long_lgb.txt")
    tmp_cl = models_dir / f".vanguard_v25_long_cat.cbm.tmp.{os.getpid()}"
    cat_live_lg.save_model(str(tmp_cl))
    os.replace(tmp_cl, models_dir / "vanguard_v25_long_cat.cbm")

    # Verify saved .pt weights are 100% finite
    weight_audit: dict[str, dict[str, int]] = {}
    for pt_name in ("vanguard_v25_short_gate_5s.pt", "vanguard_v25_long_gate_5s.pt"):
        obj = torch.load(models_dir / pt_name, map_location="cpu", weights_only=False)
        tot, nonfin = 0, 0
        for st in obj.get("states") or []:
            for tensor in st.values():
                tot += int(tensor.numel())
                nonfin += int((~torch.isfinite(tensor)).sum().item())
        if nonfin > 0 or tot == 0:
            raise RuntimeError(f"Weight audit failed for {pt_name}: tot={tot}, nonfin={nonfin}")
        weight_audit[pt_name] = {"total_params": tot, "non_finite": nonfin}

    # Summarize IS vs OOS (transparent reporting only — NEVER used for re-selection!)
    sig_is = sig_dual[(sig_dual["d"] >= IS_START_YMD) & (sig_dual["d"] <= IS_END_YMD)]
    sig_oos = sig_dual[sig_dual["d"] >= OOS_START_YMD]
    metrics_summary = {
        "IS_2018_2022": {
            "ALL": _summarize_signal_slice(sig_is),
            "SHORT": _summarize_signal_slice(sig_is[sig_is["side"] == "SHORT"]),
            "LONG": _summarize_signal_slice(sig_is[sig_is["side"] == "LONG"]),
        },
        "OOS_2023_2026": {
            "ALL": _summarize_signal_slice(sig_oos),
            "SHORT": _summarize_signal_slice(sig_oos[sig_oos["side"] == "SHORT"]),
            "LONG": _summarize_signal_slice(sig_oos[sig_oos["side"] == "LONG"]),
        },
    }

    # Also evaluate pure hold_1555 vs selected IB exit on the SAME ML-filtered SHORT/LONG trades for clean ablation
    wf_m = wf_preds.copy()
    wf_m["ml_z_short"] = compute_causal_expanding_ml_z(wf_m, ("pred_cat_short", "pred_lgb_short", "pred_gate_short"))
    wf_m["ml_z_long"] = compute_causal_expanding_ml_z(
        wf_m, ("pred_cat_long", "pred_lgb_long", "pred_gate_long"), domain_mask=_long_train_domain_mask(wf_m)
    )
    m_all = compute_v25_trigger_masks(wf_m)
    ablation_exit: dict[str, Any] = {}
    for period_tag, p_mask in (
        ("IS_2018_2022", (wf_m["d"] >= IS_START_YMD) & (wf_m["d"] <= IS_END_YMD)),
        ("OOS_2023_2026", wf_m["d"] >= OOS_START_YMD),
    ):
        sh_f = wf_m[p_mask & m_all["c_short"] & (wf_m["ml_z_short"] >= ml_thr_short)]
        lg_f = wf_m[p_mask & m_all[long_domain] & (wf_m["ml_z_long"] >= ml_thr_long)]
        ablation_exit[period_tag] = {
            "short_hold_1555": _summarize_signal_slice(sh_f.assign(ret_exec=sh_f["ret_sh_ib_hold_1555"])) if "ret_sh_ib_hold_1555" in sh_f.columns else {},
            "short_selected": _summarize_signal_slice(sh_f.assign(ret_exec=sh_f[short_ret_col])),
            "long_hold_1555": _summarize_signal_slice(lg_f.assign(ret_exec=lg_f["ret_lg_ib_hold_1555"])) if "ret_lg_ib_hold_1555" in lg_f.columns else {},
            "long_selected": _summarize_signal_slice(lg_f.assign(ret_exec=lg_f[long_ret_col])),
        }

    backend_used = backend_label or ("colab-cuda" if device.type == "cuda" else str(device))
    live_meta = {
        "schema_version": "us_vanguard.live_meta.v25",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "backend": backend_used,
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else str(device),
        "embargo_td": int(embargo_td),
        "live_train_end": live_tr_end,
        "latest_panel_date": cal_all[-1],
        "long_domain": long_domain,
        "feats_short": feats_short,
        "feats_long": feats_long,
        "mkt_cols": mkt_cols,
        "mkt_scale_div": [float(x) for x in mkt_scale_div.tolist()],
        "ml_thr_short": ml_thr_short,
        "ml_thr_long": ml_thr_long,
        "short_exit": short_exit.to_dict(),
        "long_exit": long_exit.to_dict(),
        "weight_audit": weight_audit,
    }
    _atomic_write_text(models_dir / "vanguard_v25_live_meta.json", json.dumps(live_meta, indent=2))

    model_meta = {
        "schema_version": "us_vanguard.model_meta.v25",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "backend": backend_used,
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else str(device),
        "folds": len(folds),
        "smoke_folds": int(smoke_folds),
        "embargo_td": int(embargo_td),
        "wf_rows": int(len(wf_preds)),
        "dual_signal_rows": int(len(sig_dual)),
        "short_signal_rows": int((sig_dual["side"] == "SHORT").sum()),
        "long_signal_rows": int((sig_dual["side"] == "LONG").sum()),
        "n_feats_short": len(feats_short),
        "n_feats_long": len(feats_long),
        "n_mkt_cols": len(mkt_cols),
        "feats_short": feats_short,
        "feats_long": feats_long,
        "mkt_cols": mkt_cols,
        "is_selection": exit_sel,
        "is_threshold_selection": thr_sel,
        "metrics_summary": metrics_summary,
        "ablation_exit": ablation_exit,
        "weight_audit": weight_audit,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    _atomic_write_text(out_dir / "vanguard_v25_model_meta.json", json.dumps(model_meta, indent=2))
    print(f"[V2.5-Train] COMPLETE in {model_meta['elapsed_sec']}s: dual={len(sig_dual)} (S={model_meta['short_signal_rows']}, L={model_meta['long_signal_rows']})", flush=True)
    return model_meta


def run_v25_short_clean_training(
    enriched_panel_path: Path,
    out_dir: Path,
    models_dir: Path,
    *,
    embargo_td: int = EMBARGO_TD_DEFAULT,
    short_exit_name: str = "be_a50_f10",
    epochs: int = 18,
    seeds: Sequence[int] = SEEDS,
    smoke_folds: int = 0,
    backend_label: str = "",
) -> dict[str, Any]:
    """Retrain ONLY `v25_short` (18-fold LGB + CatBoost + 5-seed Gate) with ALL slow `ins_*` features removed.

    Outputs:
      - `out_dir/v25_short_clean_preds_wf.parquet`
      - `out_dir/v25_short_clean_signals.parquet` (ml_z >= -0.50 floor)
      - `out_dir/v25_short_clean_diagnostics.json` (IS 2018-2022 & OOS 2023-2026 1x 12bp / 2x 24bp comparison)
      - `models_dir/vanguard_v25_short_{lgb.txt,cat.cbm,gate_5s.pt}` & `vanguard_v25_live_meta.json`
    """
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    device = _pick_device()
    print(
        f"[V2.5-Short-Clean] Device={device}, embargo_td={embargo_td}, exit={short_exit_name}, smoke_folds={smoke_folds}",
        flush=True,
    )

    ev = pd.read_parquet(enriched_panel_path)
    ev["d"] = ev["d"].astype(str).str.replace("-", "", regex=False).str.slice(0, 8)
    ev = _strip_forbidden_post_0935_cols(ev)
    ev = add_v25_0935_features(ev).sort_values(["d", "sym"]).reset_index(drop=True)

    feats_short, _, mkt_cols = resolve_v25_feature_lists(ev)
    leaked_ins = [c for c in feats_short if c.startswith("ins_") or c in V25_SHORT_EXCLUDED_INSIDER_FEATS]
    if leaked_ins:
        raise RuntimeError(f"v25_short clean feature list still contains insider cols: {leaked_ins}")
    print(f"[V2.5-Short-Clean] feats_short={len(feats_short)} (0 ins_* cols), mkt_cols={len(mkt_cols)}", flush=True)

    for c in set(feats_short) | set(mkt_cols):
        if c not in ev.columns:
            ev[c] = 0.0
        ev[c] = pd.to_numeric(ev[c], errors="coerce").fillna(0.0).astype(np.float32)

    mkt_raw = ev[mkt_cols].to_numpy(dtype=np.float32)
    mkt_scale_div = np.ones(len(mkt_cols), dtype=np.float32)
    for j, mc in enumerate(mkt_cols):
        if mc in ("opt_vix", "opt_vix3m", "opt_vix9d", "opt_vrp"):
            mkt_scale_div[j] = 20.0
        elif mc in ("opt_vvix", "opt_skew"):
            mkt_scale_div[j] = 100.0
    mkt_mat = np.clip(mkt_raw / mkt_scale_div[None, :], -5.0, 5.0).astype(np.float32)

    if short_exit_name not in EXIT_SPEC_BY_NAME:
        raise ValueError(f"Unknown short_exit_name: {short_exit_name}")
    short_exit = EXIT_SPEC_BY_NAME[short_exit_name]
    short_ret_col = f"ret_sh_ib_{short_exit.name}"
    if short_ret_col not in ev.columns:
        raise RuntimeError(f"Missing target exit return column {short_ret_col!r} in {enriched_panel_path}")

    x_short_all = _cs_rank_norm(ev, feats_short, "d")
    folds = build_walkforward_folds(ev["d"].unique(), embargo_td=embargo_td)
    if smoke_folds > 0:
        folds = folds[-int(smoke_folds):]

    mono_short_list = [MONO_SHORT_V25.get(c, 0) for c in feats_short]
    cat_task = "GPU" if device.type == "cuda" else "CPU"
    lgb_n_jobs = 4 if device.type == "cuda" else 1

    lgb_gain_acc = np.zeros(len(feats_short), dtype=np.float64)
    cat_imp_acc = np.zeros(len(feats_short), dtype=np.float64)
    oos_chunks: list[pd.DataFrame] = []

    for fi, (tr_e, te_s, te_e) in enumerate(folds):
        m_tr = (ev["d"] <= tr_e).to_numpy()
        m_te = ((ev["d"] >= te_s) & (ev["d"] <= te_e)).to_numpy()
        if m_tr.sum() < 200 or m_te.sum() == 0:
            continue

        tr_df = ev.loc[m_tr].reset_index(drop=True)
        te_df = ev.loc[m_te].reset_index(drop=True)
        y_sh = np.clip(tr_df[short_ret_col].to_numpy(dtype=np.float32), -0.10, 0.15)

        lgb_sh = lgb.LGBMRegressor(
            n_estimators=220, learning_rate=0.03, num_leaves=15, min_child_samples=150,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=6.0, reg_lambda=15.0,
            monotone_constraints=mono_short_list, random_state=42 + fi, n_jobs=lgb_n_jobs, verbose=-1,
        )
        lgb_sh.fit(x_short_all[m_tr], y_sh)
        lgb_gain_acc += np.asarray(lgb_sh.booster_.feature_importance(importance_type="gain"), dtype=np.float64)

        cat_sh = CatBoostRegressor(
            iterations=300, learning_rate=0.04, depth=5, l2_leaf_reg=12.0,
            random_seed=42 + fi, verbose=0, task_type=cat_task, allow_writing_files=False,
        )
        cat_sh.fit(x_short_all[m_tr], y_sh)
        cat_imp_acc += np.asarray(cat_sh.get_feature_importance(), dtype=np.float64)

        gate_sh = train_5seed_gate_v25(
            tr_df, te_df, x_short_all[m_tr], x_short_all[m_te], mkt_mat[m_tr], mkt_mat[m_te],
            y_sh - SLIP_RT_1X, device, date_col="d", epochs=epochs, seeds=seeds,
        )

        chunk = te_df.copy()
        chunk["pred_lgb_short"] = lgb_sh.predict(x_short_all[m_te]).astype(np.float32)
        chunk["pred_cat_short"] = np.asarray(cat_sh.predict(x_short_all[m_te]), dtype=np.float32)
        chunk["pred_gate_short"] = gate_sh.astype(np.float32)
        for pcol in ("pred_lgb_short", "pred_cat_short", "pred_gate_short"):
            if not np.isfinite(chunk[pcol].to_numpy()).all():
                raise RuntimeError(f"Fold {fi+1} produced non-finite predictions in {pcol!r}")

        oos_chunks.append(chunk)
        print(
            f"  [V2.5-Short-Clean Fold {fi+1:2d}/{len(folds)}] tr<={tr_e} | te={te_s}..{te_e} "
            f"(tr={len(tr_df)}, te={len(te_df)}) gate_std={float(np.std(gate_sh)):.4f} el={time.time()-t0:.1f}s",
            flush=True,
        )

    wf_preds = pd.concat(oos_chunks, ignore_index=True).sort_values(["d", "sym"]).reset_index(drop=True)
    _atomic_to_parquet(wf_preds, out_dir / "v25_short_clean_preds_wf.parquet")

    # Causal expanding ml_z_short
    wf_eval = wf_preds.copy()
    if "is_event_0940" in wf_eval.columns:
        wf_eval = wf_eval[wf_eval["is_event_0940"].fillna(False).astype(bool)].reset_index(drop=True)
    wf_eval["ml_z_short"] = compute_causal_expanding_ml_z(
        wf_eval, ("pred_cat_short", "pred_lgb_short", "pred_gate_short")
    )
    masks_all = compute_v25_trigger_masks(wf_eval)

    # Strictly IS (2018-2022) ML threshold selection under 2x slippage
    is_mask = (wf_eval["d"] >= IS_START_YMD) & (wf_eval["d"] <= IS_END_YMD)
    oos_mask = wf_eval["d"] >= OOS_START_YMD
    sh_is = wf_eval[is_mask & masks_all["c_short"]]
    best_thr = (-0.25, -999.0, 0.0, 0)
    thr_grid_diag: list[dict[str, Any]] = []
    if smoke_folds == 0 and not sh_is.empty:
        for thr in ML_THR_GRID:
            sub = sh_is[sh_is["ml_z_short"] >= float(thr)]
            if len(sub) < max(50, int(0.35 * len(sh_is))):
                continue
            sh2, mu2, cnt = _daily_net_sharpe(sub, short_ret_col, slip_rt=SLIP_RT_2X)
            thr_grid_diag.append({"thr": float(thr), "is_sharpe_2x": round(sh2, 4), "is_mean_net_2x": round(mu2, 6), "n": cnt})
            if sh2 > best_thr[1]:
                best_thr = (float(thr), sh2, mu2, cnt)
        ml_thr_short = best_thr[0]
    else:
        ml_thr_short = 0.15

    # Export clean short-only signals (using -0.50 floor for full downstream compatibility)
    if "open_0940" not in wf_eval.columns:
        wf_eval["open_0940"] = (wf_eval["open_1d"] * (1.0 + wf_eval["b1_ret"].fillna(0.0))).astype(np.float32)
    wf_eval["stop_pct"] = np.maximum(0.025, 2.0 * wf_eval["vol20"].fillna(0.02).to_numpy(dtype=np.float64)).astype(np.float32)
    m_sig = masks_all["c_short"] & (wf_eval["ml_z_short"] >= -0.50)
    sh_sig = wf_eval.loc[m_sig].copy()
    if not sh_sig.empty:
        pre_qmin_s = sh_sig["pre_qmin"].fillna(0.0) if "pre_qmin" in sh_sig.columns else 0.0
        sh_sig["side"] = "SHORT"
        sh_sig["ml_z"] = sh_sig["ml_z_short"].astype(np.float32)
        sh_sig["ret_exec"] = sh_sig[short_ret_col].astype(np.float32)
        sh_sig["prio"] = (
            sh_sig["gap_z"].abs()
            * (1.0 + (-pre_qmin_s).clip(0.0, 1.0))
            * (1.0 + 0.4 * sh_sig["ml_z"].clip(-1.0, 3.0))
        ).astype(np.float32)
        sh_sig["leg_tag"] = np.where(
            masks_all["c_s2"].loc[m_sig], "S2_Overheat", np.where(masks_all["c_s3"].loc[m_sig], "S3_ExtGap", "S1_BadNews")
        )
        sh_sig["trail_arm_pct"] = np.float32(short_exit.arm1 if short_exit.mode in ("breakeven", "pct_trail", "two_stage") else 0.0)
        sh_sig["trail_giveback"] = np.float32(float(short_exit.param1) if short_exit.mode in ("breakeven", "pct_trail", "two_stage") and not isinstance(short_exit.param1, str) else 0.0)
        sh_sig["vwap_arm_pct"] = np.float32(short_exit.arm1 if short_exit.mode == "vwap" else 0.0)
        sh_sig["vwap_min_time"] = str(short_exit.param1) if short_exit.mode == "vwap" else "09:40"
        sh_sig["ib_exit_name"] = short_exit.name
        sh_sig["ib_exit_mode"] = short_exit.mode
        sh_sig["ib_exit_arm1"] = np.float32(short_exit.arm1)
        sh_sig["ib_exit_param1"] = str(short_exit.param1)
        sh_sig = (
            sh_sig[list(REQUIRED_SIGNAL_COLS)]
            .sort_values(["d", "prio", "sym"], ascending=[True, False, True])
            .drop_duplicates(subset=["d", "sym"], keep="first")
            .reset_index(drop=True)
        )
    else:
        sh_sig = pd.DataFrame(columns=list(REQUIRED_SIGNAL_COLS))
    _atomic_to_parquet(sh_sig, out_dir / "v25_short_clean_signals.parquet")

    # Train final live fold (15-td embargo before latest panel date)
    cal_all = sorted(ev["d"].unique())
    live_tr_end = cal_all[max(0, len(cal_all) - 1 - int(embargo_td))]
    m_live = (ev["d"] <= live_tr_end).to_numpy()
    tr_live = ev.loc[m_live].reset_index(drop=True)
    y_live = np.clip(tr_live[short_ret_col].to_numpy(dtype=np.float32), -0.10, 0.15)

    lgb_live = lgb.LGBMRegressor(
        n_estimators=220, learning_rate=0.03, num_leaves=15, min_child_samples=150,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=6.0, reg_lambda=15.0,
        monotone_constraints=mono_short_list, random_state=901, n_jobs=lgb_n_jobs, verbose=-1,
    )
    lgb_live.fit(x_short_all[m_live], y_live)
    cat_live = CatBoostRegressor(
        iterations=300, learning_rate=0.04, depth=5, l2_leaf_reg=12.0,
        random_seed=901, verbose=0, task_type=cat_task, allow_writing_files=False,
    )
    cat_live.fit(x_short_all[m_live], y_live)
    gate_path = models_dir / "vanguard_v25_short_gate_5s.pt"
    train_5seed_gate_v25(
        tr_live, None, x_short_all[m_live], None, mkt_mat[m_live], None,
        y_live - SLIP_RT_1X, device, date_col="d", epochs=epochs, seeds=seeds,
        save_path=gate_path,
    )
    tmp_ls = models_dir / f".vanguard_v25_short_lgb.txt.tmp.{os.getpid()}"
    lgb_live.booster_.save_model(str(tmp_ls))
    os.replace(tmp_ls, models_dir / "vanguard_v25_short_lgb.txt")
    tmp_cs = models_dir / f".vanguard_v25_short_cat.cbm.tmp.{os.getpid()}"
    cat_live.save_model(str(tmp_cs))
    os.replace(tmp_cs, models_dir / "vanguard_v25_short_cat.cbm")

    obj = torch.load(gate_path, map_location="cpu", weights_only=False)
    tot_p, nonfin_p = 0, 0
    for st in obj.get("states") or []:
        for tensor in st.values():
            tot_p += int(tensor.numel())
            nonfin_p += int((~torch.isfinite(tensor)).sum().item())
    if nonfin_p > 0 or tot_p == 0:
        raise RuntimeError(f"Weight audit failed for {gate_path}: tot={tot_p}, nonfin={nonfin_p}")

    # IS & OOS 1x (12bp) / 2x (24bp) diagnostics across IS-selected threshold & reference thresholds
    eval_thresholds = sorted({round(float(ml_thr_short), 2), -0.20, 0.0, 0.15})
    metrics_by_thr: dict[str, dict[str, Any]] = {}
    for thr in eval_thresholds:
        key = f"thr_{thr:+.2f}"
        is_sub = wf_eval[is_mask & masks_all["c_short"] & (wf_eval["ml_z_short"] >= thr)].assign(
            ret_exec=lambda d: d[short_ret_col]
        )
        oos_sub = wf_eval[oos_mask & masks_all["c_short"] & (wf_eval["ml_z_short"] >= thr)].assign(
            ret_exec=lambda d: d[short_ret_col]
        )
        metrics_by_thr[key] = {
            "IS_2018_2022": _summarize_signal_slice(is_sub),
            "OOS_2023_2026": _summarize_signal_slice(oos_sub),
        }

    lgb_norm = lgb_gain_acc / max(lgb_gain_acc.sum(), 1e-12)
    cat_norm = cat_imp_acc / max(cat_imp_acc.sum(), 1e-12)
    top_lgb = sorted(
        [(feats_short[i], round(float(lgb_norm[i]), 4)) for i in range(len(feats_short))],
        key=lambda x: x[1], reverse=True,
    )
    top_cat = sorted(
        [(feats_short[i], round(float(cat_norm[i]), 4)) for i in range(len(feats_short))],
        key=lambda x: x[1], reverse=True,
    )

    backend_used = backend_label or ("colab-cuda" if device.type == "cuda" else str(device))
    live_meta = {
        "schema_version": "us_vanguard.live_meta.v25_short_clean",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "backend": backend_used,
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else str(device),
        "embargo_td": int(embargo_td),
        "live_train_end": live_tr_end,
        "latest_panel_date": cal_all[-1],
        "feats_short": feats_short,
        "mkt_cols": mkt_cols,
        "mkt_scale_div": [float(x) for x in mkt_scale_div.tolist()],
        "ml_thr_short": float(ml_thr_short),
        "short_exit": short_exit.to_dict(),
        "excluded_insider_feats": sorted(V25_SHORT_EXCLUDED_INSIDER_FEATS),
        "weight_audit": {"vanguard_v25_short_gate_5s.pt": {"total_params": tot_p, "non_finite": nonfin_p}},
    }
    _atomic_write_text(models_dir / "vanguard_v25_live_meta.json", json.dumps(live_meta, indent=2))

    diag = {
        "schema_version": "us_vanguard.v25_short_clean_diag.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "backend": backend_used,
        "device_name": live_meta["device_name"],
        "folds": len(folds),
        "embargo_td": int(embargo_td),
        "short_exit": short_exit.to_dict(),
        "n_feats_short": len(feats_short),
        "n_ins_feats_short": 0,
        "feats_short": feats_short,
        "mkt_cols": mkt_cols,
        "is_selected_ml_thr_short": float(ml_thr_short),
        "is_thr_grid": thr_grid_diag,
        "metrics_by_threshold": metrics_by_thr,
        "selected_threshold_summary": metrics_by_thr[f"thr_{round(float(ml_thr_short), 2):+.2f}"],
        "ref_prod_thr_0.15_summary": metrics_by_thr["thr_+0.15"],
        "top_lgb_gain_15": top_lgb[:15],
        "top_cat_importance_15": top_cat[:15],
        "weight_audit": live_meta["weight_audit"],
        "elapsed_sec": round(time.time() - t0, 2),
    }
    _atomic_write_text(out_dir / "v25_short_clean_diagnostics.json", json.dumps(diag, indent=2))
    print(
        f"[V2.5-Short-Clean] COMPLETE in {diag['elapsed_sec']}s | "
        f"thr={ml_thr_short:+.2f} OOS={diag['selected_threshold_summary']['OOS_2023_2026']}",
        flush=True,
    )
    return diag


# =============================================================================
# 7. Post-Close Incremental Intraday Signal Archiver (Idempotent 1-Day Appender)
# =============================================================================


def _assign_pre_0925_window_fallback(
    et_dates: Sequence[str],
    et_hms: Sequence[int],
    all_tdates: Sequence[str],
) -> list[str]:
    """Strictly causal `(D-1) 16:00:00 ET .. D 09:25:00 ET` window assignment (self-contained fallback)."""
    cal = sorted(set(str(d) for d in all_tdates))
    import bisect
    out: list[str] = []
    for d_s, hms in zip(et_dates, et_hms):
        idx = bisect.bisect_left(cal, d_s)
        if idx < len(cal) and cal[idx] == d_s:
            if hms <= 92500:
                out.append(cal[idx])
            elif hms >= 160000 and idx + 1 < len(cal):
                out.append(cal[idx + 1])
            else:
                out.append("")
        else:
            # Weekend / holiday -> maps to next trading day pre-open
            out.append(cal[idx] if idx < len(cal) else "")
    return out


def build_post_close_day_events(
    target_d: str,
    *,
    hub_dir: Path = DEFAULT_HUB_DIR,
    ib_5m_dir: Path = DEFAULT_IB_5M_DIR,
    alpaca_5m_dir: Path = DEFAULT_ALPACA_5M_DIR,
    opt_iv_path: Path | None = DEFAULT_OPT_IV_PATH,
    market_opt_iv_path: Path | None = DEFAULT_MARKET_OPT_IV_PATH,
    alphapilot_stock_path: Path | None = None,
    alphapilot_mkt_path: Path | None = None,
    short_exit: IBExitSpec = EXIT_SPEC_BY_NAME["hold_1555"],
    long_exit: IBExitSpec = EXIT_SPEC_BY_NAME["hold_1555"],
    shift_alphapilot_stock_d1: bool = False,
    shift_alphapilot_mkt_d1: bool = False,
) -> pd.DataFrame:
    """Construct strictly causal <=09:35 event rows + actual post-close 5m `ret_exec` for a single trading day `target_d`."""
    td = str(target_d).replace("-", "")[:8]
    w_open = pd.read_parquet(hub_dir / "silver/bars_wide/wide_open.parquet")
    w_close = pd.read_parquet(hub_dir / "silver/bars_wide/wide_close.parquet")
    w_high = pd.read_parquet(hub_dir / "silver/bars_wide/wide_high.parquet")
    w_low = pd.read_parquet(hub_dir / "silver/bars_wide/wide_low.parquet")
    w_vol = pd.read_parquet(hub_dir / "silver/bars_wide/wide_vol.parquet")
    w_mask = pd.read_parquet(hub_dir / "silver/bars_wide/wide_univ_mask.parquet")

    all_tdates = [d.strftime("%Y%m%d") for d in w_open.index]
    if td not in all_tdates:
        raise ValueError(f"target_d={td} not found in wide_open calendar (max={all_tdates[-1]})")
    pos_td = all_tdates.index(td)
    if pos_td < 25:
        raise ValueError(f"Insufficient history prior to {td}")
    prev_td = all_tdates[pos_td - 1]
    dts = w_open.index[pos_td]

    # Strictly D-1 rolling daily stats (sliced up to dts so zero future rows are ever touched!)
    wc_s = w_close.iloc[: pos_td + 1]
    wo_s = w_open.iloc[: pos_td + 1]
    wh_s = w_high.iloc[: pos_td + 1]
    wl_s = w_low.iloc[: pos_td + 1]
    wv_s = w_vol.iloc[: pos_td + 1]

    prev_c = wc_s.shift(1).iloc[-1]
    lret = np.log(wc_s / wc_s.shift(1))
    vol20 = lret.rolling(20, min_periods=10).std().shift(1).iloc[-1]
    dv20 = (wc_s * wv_s).rolling(20, min_periods=10).mean().shift(1).iloc[-1]
    tr = np.maximum(wh_s - wl_s, np.maximum((wh_s - wc_s.shift(1)).abs(), (wl_s - wc_s.shift(1)).abs())) / (wc_s.shift(1) + 1e-9)
    atr14 = tr.rolling(14, min_periods=10).mean().shift(1).iloc[-1]
    spy_lr = lret["SPY"] if "SPY" in lret.columns else lret.mean(axis=1)
    beta60 = (
        lret.rolling(60, min_periods=20).cov(spy_lr)
        .div(spy_lr.rolling(60, min_periods=20).var() + 1e-9, axis=0)
        .clip(0.2, 3.0)
        .shift(1)
        .iloc[-1]
    )

    active_syms = [str(s) for s in w_mask.columns if w_mask.at[dts, s] > 0]

    # Pre-09:25 ET news strictly from finbert_scored.parquet (`pit_ts_utc`)
    nw_map: dict[str, dict[str, float]] = {}
    fb_p = hub_dir / "silver/news/finbert_scored.parquet"
    if fb_p.is_file():
        fb = pd.read_parquet(fb_p, columns=["pit_ts_utc", "symbols_list", "fb_score", "is_earnings", "is_analyst"])
        et_t = pd.to_datetime(fb["pit_ts_utc"], utc=True).dt.tz_convert("America/New_York")
        # Quick prefilter around target_d (prev_td .. td) before window assignment
        d_et = et_t.dt.strftime("%Y%m%d")
        m_win = (d_et >= prev_td) & (d_et <= td)
        if m_win.any():
            sub_fb = fb.loc[m_win].copy()
            sub_et = et_t.loc[m_win]
            hms = (sub_et.dt.hour * 10000 + sub_et.dt.minute * 100 + sub_et.dt.second).to_numpy()
            pre_d = _assign_pre_0925_window_fallback(d_et.loc[m_win].to_numpy(), hms, all_tdates)
            sub_fb["pre_d"] = pre_d
            sub_fb = sub_fb[sub_fb["pre_d"] == td]
            if not sub_fb.empty:
                by_s: dict[str, list[tuple[float, float, float]]] = {}
                for _, nr in sub_fb.iterrows():
                    syms_raw = nr["symbols_list"]
                    if isinstance(syms_raw, (list, np.ndarray)):
                        s_list = [str(x).strip().upper() for x in syms_raw if str(x).strip()]
                    else:
                        s_list = []
                    sc = float(nr["fb_score"]) if pd.notna(nr["fb_score"]) else 0.0
                    ie = float(nr["is_earnings"]) if pd.notna(nr["is_earnings"]) else 0.0
                    ia = float(nr["is_analyst"]) if pd.notna(nr["is_analyst"]) else 0.0
                    for sym in s_list:
                        by_s.setdefault(sym, []).append((sc, ie, ia))
                for sym, vals in by_s.items():
                    arr = [v[0] for v in vals]
                    nw_map[sym] = {
                        "pre_cnt": float(len(arr)),
                        "pre_qm": float(np.mean(arr)),
                        "pre_qmin": float(np.min(arr)),
                        "pre_qmax": float(np.max(arr)),
                        "pre_fbm": float(np.mean(arr)),
                        "pre_earn": float(max(v[1] for v in vals)),
                        "pre_anal": float(max(v[2] for v in vals)),
                    }

    # Scan 5m bars for active symbols on target_d (+ prior 20 days for lagged v5_avg!)
    # `[H-7]` Compute full active-pool equal-weight `mkt_b1` (matching `01_build_centurion_dataset.py:357`),
    # falling back to `spy_b1` ONLY when valid active-pool 09:35 symbol count < 20.
    rows: list[dict[str, Any]] = []
    pool_b1_rets: list[float] = []
    spy_b1 = 0.0
    for spy_sym in ("SPY",):
        sp = ib_5m_dir / f"{spy_sym}_5m_raw.csv"
        if not sp.is_file():
            sp = alpaca_5m_dir / f"{spy_sym}_5m.csv"
        if sp.is_file():
            sb = pd.read_csv(sp, usecols=["date", "open", "close"])
            m_s = (sb["date"].str.slice(0, 8) == td) & (sb["date"].str.slice(9, 14) == "09:35")
            if m_s.any():
                r0 = sb.loc[m_s].iloc[0]
                if float(r0["open"]) > 0:
                    spy_b1 = float(r0["close"]) / float(r0["open"]) - 1.0

    for sym in active_syms:
        v20 = float(vol20.get(sym, np.nan))
        d20 = float(dv20.get(sym, np.nan))
        a14 = float(atr14.get(sym, np.nan))
        pc = float(prev_c.get(sym, np.nan))
        op = float(wo_s.at[dts, sym]) if sym in wo_s.columns else float("nan")
        b60 = float(beta60.get(sym, 1.0))
        if not (np.isfinite(v20) and np.isfinite(d20) and np.isfinite(pc) and np.isfinite(op)):
            continue
        if d20 < 3e7 or v20 < 0.004 or pc < 5.0:
            continue
        gap = op / pc - 1.0
        if abs(gap) >= 0.35:
            continue

        p = ib_5m_dir / f"{sym}_5m_raw.csv"
        if not p.is_file():
            p = alpaca_5m_dir / f"{sym}_5m.csv"
        if not p.is_file():
            continue
        try:
            bdf = pd.read_csv(p, usecols=["date", "open", "high", "low", "close", "volume"])
        except Exception:
            continue
        d_s = bdf["date"].str.slice(0, 8)
        t_s = bdf["date"].str.slice(9, 14)
        # Lagged 20d avg volume on 09:35 bar strictly < td
        b1_hist = bdf[(d_s < td) & (t_s == "09:35")].tail(20)
        v5_avg = float(b1_hist["volume"].mean()) if len(b1_hist) >= 10 else float("nan")

        day_b = bdf[(d_s == td) & (t_s >= "09:35") & (t_s <= "15:55")].copy()
        if day_b.empty:
            continue
        ta = day_b["date"].str.slice(9, 14).to_numpy()
        if ta[0] != "09:35":
            continue
        oa = day_b["open"].to_numpy(dtype=np.float64)
        ha = day_b["high"].to_numpy(dtype=np.float64)
        la = day_b["low"].to_numpy(dtype=np.float64)
        ca = day_b["close"].to_numpy(dtype=np.float64)
        va = day_b["volume"].to_numpy(dtype=np.float64)
        if not (np.isfinite(oa[0]) and oa[0] >= 5.0):
            continue

        b1_ret = ca[0] / oa[0] - 1.0 if oa[0] > 0 else 0.0
        if not np.isfinite(b1_ret) or abs(b1_ret) >= 0.25:
            continue
        pool_b1_rets.append(float(b1_ret))

        cloc5 = (ca[0] - la[0]) / (ha[0] - la[0] + 1e-9)
        rvol5 = (va[0] / (v5_avg + 1e-9)) if np.isfinite(v5_avg) and v5_avg > 0 else 1.0
        gap_z = gap / (v20 + 1e-6)
        b1_z = b1_ret / (v20 + 1e-6)
        stp = max(0.025, 2.0 * v20)
        nw = nw_map.get(sym, {})
        pre_cnt = float(nw.get("pre_cnt", 0.0))

        is_ev = (abs(gap_z) >= 1.1) or (rvol5 >= 1.6) or (pre_cnt > 0.0)
        if not is_ev:
            continue

        ent_res = resolve_0935_entry_bar(ta, oa, ca)
        if ent_res is None:
            continue
        i_ent, ent_px, ent_status = ent_res
        if ent_status == "unfilled" or i_ent < 0:
            ret_sh_hold = 0.0
            ret_lg_hold = 0.0
            ret_sh_sel = 0.0
            ret_lg_sel = 0.0
        else:
            ret_sh_hold = simulate_bar_by_bar_ib_exit(oa, ha, la, ca, va, ta, i_ent, stp, EXIT_SPEC_BY_NAME["hold_1555"], "SHORT")
            ret_lg_hold = simulate_bar_by_bar_ib_exit(oa, ha, la, ca, va, ta, i_ent, stp, EXIT_SPEC_BY_NAME["hold_1555"], "LONG")
            ret_sh_sel = simulate_bar_by_bar_ib_exit(oa, ha, la, ca, va, ta, i_ent, stp, short_exit, "SHORT")
            ret_lg_sel = simulate_bar_by_bar_ib_exit(oa, ha, la, ca, va, ta, i_ent, stp, long_exit, "LONG")

        rows.append({
            "d": td,
            "sym": sym,
            "open_1d": float(op),
            "open_0940": float(ent_px),
            "entry_status": str(ent_status),
            "is_unfilled": bool(ent_status == "unfilled"),
            "prev_c": float(pc),
            "gap": float(gap),
            "gap_z": float(gap_z),
            "vol20": float(v20),
            "atr14": float(a14) if np.isfinite(a14) else 0.02,
            "dv20": float(d20),
            "beta60": float(b60) if np.isfinite(b60) else 1.0,
            "rvol5": float(rvol5),
            "cloc5": float(cloc5),
            "b1_ret": float(b1_ret),
            "b1_z": float(b1_z),
            "rel_b1": 0.0,
            "mkt_b1": 0.0,
            "pre_cnt": pre_cnt,
            "pre_qm": float(nw.get("pre_qm", 0.0)),
            "pre_qmin": float(nw.get("pre_qmin", 0.0)),
            "pre_qmax": float(nw.get("pre_qmax", 0.0)),
            "pre_fbm": float(nw.get("pre_fbm", 0.0)),
            "pre_earn": float(nw.get("pre_earn", 0.0)),
            "pre_anal": float(nw.get("pre_anal", 0.0)),
            "sh_0940_20": np.float32(ret_sh_hold),
            "lg_0940_20": np.float32(ret_lg_hold),
            f"ret_sh_ib_{short_exit.name}": np.float32(ret_sh_sel),
            f"ret_lg_ib_{long_exit.name}": np.float32(ret_lg_sel),
            "ret_sh_ib_hold_1555": np.float32(ret_sh_hold),
            "ret_lg_ib_hold_1555": np.float32(ret_lg_hold),
            "is_event_0940": True,
            "news_ok": True,
        })

    if not rows:
        return pd.DataFrame()
    eff_mkt_b1 = float(np.mean(pool_b1_rets)) if len(pool_b1_rets) >= 20 else float(spy_b1)
    day_df = pd.DataFrame(rows).sort_values("sym").reset_index(drop=True)
    day_df["mkt_b1"] = float(eff_mkt_b1)
    day_df["rel_b1"] = (day_df["b1_ret"] - day_df["beta60"] * float(eff_mkt_b1)).astype(np.float64)

    # Strictly D-1 lagged daily features from us_apex_panel.parquet (`date == prev_td`)
    apex_p = hub_dir / "gold/us_apex/us_apex_panel.parquet"
    if apex_p.is_file():
        want_apex = [
            "date", "symbol", "mom_5d", "mom_10d", "mom_20d", "mom_60d", "pos_20d", "pos_60d",
            "tug_5d", "fb_sent_20d", "earn_pead_score", "m5_late_early_diff_20d_fill", "m5_amihud_20d_fill",
        ]
        import pyarrow.parquet as pq
        avail = set(pq.read_schema(apex_p).names)
        ap_cols = [c for c in want_apex if c in avail]
        ap_df = pd.read_parquet(apex_p, columns=ap_cols)
        ap_df["d_raw"] = pd.to_datetime(ap_df["date"]).dt.strftime("%Y%m%d")
        ap_prev = ap_df[ap_df["d_raw"] == prev_td].drop(columns=["date", "d_raw"]).rename(columns={"symbol": "sym"})
        ap_prev = ap_prev.drop_duplicates("sym", keep="last")
        day_df = day_df.merge(ap_prev, on="sym", how="left")

    # Strictly D-1 lagged market_state (`index == prev_td`)
    mkt_p = hub_dir / "silver/regime/market_state.parquet"
    if mkt_p.is_file():
        ms = pd.read_parquet(mkt_p)
        ms["d_raw"] = pd.to_datetime(ms.index).strftime("%Y%m%d")
        ms_prev = ms[ms["d_raw"] == prev_td]
        if not ms_prev.empty:
            r_ms = ms_prev.iloc[-1]
            for c in ("spy_mom_20d", "spy_vol_20d", "spy_above_sma200", "qqq_spy_rel_20d", "spx_breadth_50", "spx_cs_disp_20d"):
                if c in r_ms.index:
                    day_df[c] = np.float32(r_ms[c])

    # Merge D-1 Opt-IV & AlphaPilot panels
    day_df, _ = merge_orthogonal_d1_panels(
        day_df,
        opt_iv_path=opt_iv_path,
        market_opt_iv_path=market_opt_iv_path,
        alphapilot_stock_path=alphapilot_stock_path,
        alphapilot_mkt_path=alphapilot_mkt_path,
        calendar_dates=all_tdates,
        shift_alphapilot_stock_d1=shift_alphapilot_stock_d1,
        shift_alphapilot_mkt_d1=shift_alphapilot_mkt_d1,
    )
    day_df = add_v25_0935_features(day_df)
    return day_df


def _predict_live_ensemble_single_day(
    day_df: pd.DataFrame,
    feat_cols: Sequence[str],
    mkt_mat_day: np.ndarray,
    lgb_path: Path,
    cat_path: Path,
    gate_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run LGB + CatBoost + 5-seed Gate inference for a single trading day with hard finite checks."""
    x_mat = _cs_rank_norm(day_df, feat_cols, "d")
    m_lgb = lgb.Booster(model_file=str(lgb_path))
    m_cat = CatBoostRegressor()
    m_cat.load_model(str(cat_path))
    p_lgb = m_lgb.predict(x_mat).astype(np.float32)
    p_cat = np.asarray(m_cat.predict(x_mat), dtype=np.float32)

    ckpt = torch.load(gate_path, map_location="cpu", weights_only=False)
    states = list(ckpt.get("states") or [])
    if not states:
        raise RuntimeError(f"Empty gate states in {gate_path}")
    for s_idx, st in enumerate(states):
        for pname, tensor in st.items():
            if not torch.isfinite(tensor).all():
                raise RuntimeError(f"Non-finite parameter {pname!r} in {gate_path.name} state[{s_idx}]")

    xt = torch.from_numpy(x_mat).float().unsqueeze(0)
    mt = torch.from_numpy(mkt_mat_day[0:1]).float()
    pad = torch.zeros((1, len(day_df)), dtype=torch.bool)
    p_gate = np.zeros(len(day_df), dtype=np.float32)
    with torch.no_grad():
        for st in states:
            net = CenturionEventGateNet(int(ckpt["d_feat"]), int(ckpt["d_mkt"]), d_model=32, nhead=4, dropout=0.25)
            net.load_state_dict(st)
            net.eval()
            p_gate += net(xt, mt, pad).squeeze(0).cpu().numpy().astype(np.float32) / float(len(states))

    if not (np.isfinite(p_cat).all() and np.isfinite(p_lgb).all() and np.isfinite(p_gate).all()):
        raise RuntimeError(f"Non-finite single-day predictions from {gate_path.name}")
    return p_cat, p_lgb, p_gate


def append_post_close_intraday_day(
    day_df: pd.DataFrame,
    *,
    out_dir: Path,
    models_dir: Path,
    include_long: bool = True,
) -> dict[str, Any]:
    """Idempotently infer & append a single post-close trading day to isolated `vanguard_preds_wf.parquet` & `vanguard_intraday_signals.parquet`.

    Strict Causal & Idempotency Guarantees:
    - Uses ONLY historical rows strictly `< target_d` from `vanguard_preds_wf.parquet` to compute `ml_z`.
    - Re-running on the same `target_d` overwrites only `d == target_d` cleanly with zero duplicate rows and
      zero mutation of any `< target_d` historical row.
    """
    if day_df.empty:
        return {"status": "empty", "appended_wf_rows": 0, "appended_signal_rows": 0}
    target_d = str(day_df["d"].iloc[0]).replace("-", "")[:8]
    if not (day_df["d"].astype(str).str.replace("-", "").str.slice(0, 8) == target_d).all():
        raise ValueError("append_post_close_intraday_day expects a single trading day")

    meta_p = models_dir / "vanguard_v25_live_meta.json"
    if not meta_p.is_file():
        raise FileNotFoundError(f"Missing live meta {meta_p}")
    live_meta = json.loads(meta_p.read_text(encoding="utf-8"))

    feats_short: list[str] = list(live_meta["feats_short"])
    feats_long: list[str] = list(live_meta["feats_long"])
    mkt_cols: list[str] = list(live_meta["mkt_cols"])
    mkt_scale_div = np.asarray(live_meta.get("mkt_scale_div") or [1.0] * len(mkt_cols), dtype=np.float32)
    short_exit = EXIT_SPEC_BY_NAME[live_meta["short_exit"]["name"]]
    long_exit = EXIT_SPEC_BY_NAME[live_meta["long_exit"]["name"]]
    long_domain = str(live_meta["long_domain"])
    ml_thr_short = float(live_meta["ml_thr_short"])
    ml_thr_long = float(live_meta["ml_thr_long"])

    df_d = add_v25_0935_features(day_df).sort_values("sym").reset_index(drop=True)
    df_d["d"] = target_d
    for c in set(feats_short) | set(feats_long) | set(mkt_cols):
        if c not in df_d.columns:
            df_d[c] = 0.0
        df_d[c] = pd.to_numeric(df_d[c], errors="coerce").fillna(0.0).astype(np.float32)

    mkt_mat_day = np.clip(df_d[mkt_cols].to_numpy(dtype=np.float32) / mkt_scale_div[None, :], -5.0, 5.0).astype(np.float32)

    p_cat_s, p_lgb_s, p_gate_s = _predict_live_ensemble_single_day(
        df_d, feats_short, mkt_mat_day,
        models_dir / "vanguard_v25_short_lgb.txt",
        models_dir / "vanguard_v25_short_cat.cbm",
        models_dir / "vanguard_v25_short_gate_5s.pt",
    )
    p_cat_l, p_lgb_l, p_gate_l = _predict_live_ensemble_single_day(
        df_d, feats_long, mkt_mat_day,
        models_dir / "vanguard_v25_long_lgb.txt",
        models_dir / "vanguard_v25_long_cat.cbm",
        models_dir / "vanguard_v25_long_gate_5s.pt",
    )
    df_d["pred_cat_short"] = p_cat_s
    df_d["pred_lgb_short"] = p_lgb_s
    df_d["pred_gate_short"] = p_gate_s
    df_d["pred_cat_long"] = p_cat_l
    df_d["pred_lgb_long"] = p_lgb_l
    df_d["pred_gate_long"] = p_gate_l

    wf_p = out_dir / "vanguard_preds_wf.parquet"
    sig_p = out_dir / "vanguard_intraday_signals.parquet"
    wf_old = pd.read_parquet(wf_p) if wf_p.is_file() else pd.DataFrame()
    if not wf_old.empty:
        wf_old["d"] = wf_old["d"].astype(str).str.replace("-", "", regex=False).str.slice(0, 8)
    hist_prior = wf_old[wf_old["d"] < target_d].copy() if not wf_old.empty else pd.DataFrame()

    # Strictly causal < target_d Z-score computation
    ml_z_sh = compute_causal_z_for_day(
        hist_prior,
        {"pred_cat_short": p_cat_s, "pred_lgb_short": p_lgb_s, "pred_gate_short": p_gate_s},
        ("pred_cat_short", "pred_lgb_short", "pred_gate_short"),
        min_days=10,
    )
    lg_dom_hist = _long_train_domain_mask(hist_prior) if not hist_prior.empty else None
    ml_z_lg = compute_causal_z_for_day(
        hist_prior,
        {"pred_cat_long": p_cat_l, "pred_lgb_long": p_lgb_l, "pred_gate_long": p_gate_l},
        ("pred_cat_long", "pred_lgb_long", "pred_gate_long"),
        domain_mask=lg_dom_hist,
        min_days=10,
    )

    # Idempotently replace target_d in vanguard_preds_wf.parquet
    if not wf_old.empty:
        wf_keep = wf_old[wf_old["d"] != target_d]
        df_d_aligned = df_d.reindex(columns=list(wf_keep.columns))
        wf_new = pd.concat([wf_keep, df_d_aligned], ignore_index=True)
    else:
        wf_new = df_d.copy()
    wf_new = wf_new.sort_values(["d", "sym"]).drop_duplicates(["d", "sym"], keep="last").reset_index(drop=True)
    _atomic_to_parquet(wf_new, wf_p)

    # Build day signal rows using exact causal ml_z_sh / ml_z_lg
    df_d = df_d.copy()
    df_d["ml_z_short"] = ml_z_sh
    df_d["ml_z_long"] = ml_z_lg
    df_d["stop_pct"] = np.maximum(0.025, 2.0 * df_d["vol20"].fillna(0.02).to_numpy(dtype=np.float64)).astype(np.float32)
    short_ret_col = f"ret_sh_ib_{short_exit.name}"
    long_ret_col = f"ret_lg_ib_{long_exit.name}"
    if short_ret_col not in df_d.columns:
        df_d[short_ret_col] = df_d.get("sh_0940_20", 0.0)
    if long_ret_col not in df_d.columns:
        df_d[long_ret_col] = df_d.get("lg_0940_20", 0.0)

    masks = compute_v25_trigger_masks(df_d)
    parts: list[pd.DataFrame] = []

    m_sh = masks["c_short"] & (df_d["ml_z_short"] >= ml_thr_short)
    if m_sh.any():
        sh_sub = df_d.loc[m_sh].copy()
        sh_sub["side"] = "SHORT"
        sh_sub["ml_z"] = sh_sub["ml_z_short"].astype(np.float32)
        sh_sub["ret_exec"] = sh_sub[short_ret_col].astype(np.float32)
        sh_sub["prio"] = (
            sh_sub["gap_z"].abs()
            * (1.0 + (-sh_sub["pre_qmin"].fillna(0.0)).clip(0.0, 1.0))
            * (1.0 + 0.4 * sh_sub["ml_z"].clip(-1.0, 3.0))
        ).astype(np.float32)
        sh_sub["leg_tag"] = np.where(masks["c_s2"].loc[m_sh], "S2_Overheat", np.where(masks["c_s3"].loc[m_sh], "S3_ExtGap", "S1_BadNews"))
        sh_sub["trail_arm_pct"] = np.float32(short_exit.arm1 if short_exit.mode in ("breakeven", "pct_trail", "two_stage") else 0.0)
        sh_sub["trail_giveback"] = np.float32(float(short_exit.param1) if short_exit.mode in ("breakeven", "pct_trail", "two_stage") and not isinstance(short_exit.param1, str) else 0.0)
        sh_sub["vwap_arm_pct"] = np.float32(short_exit.arm1 if short_exit.mode == "vwap" else 0.0)
        sh_sub["vwap_min_time"] = str(short_exit.param1) if short_exit.mode == "vwap" else "09:40"
        sh_sub["ib_exit_name"] = short_exit.name
        sh_sub["ib_exit_mode"] = short_exit.mode
        sh_sub["ib_exit_arm1"] = np.float32(short_exit.arm1)
        sh_sub["ib_exit_param1"] = str(short_exit.param1)
        parts.append(sh_sub)

    if include_long and long_domain in masks:
        m_lg = masks[long_domain] & (df_d["ml_z_long"] >= ml_thr_long)
        if m_lg.any():
            lg_sub = df_d.loc[m_lg].copy()
            lg_sub["side"] = "LONG"
            lg_sub["ml_z"] = lg_sub["ml_z_long"].astype(np.float32)
            lg_sub["ret_exec"] = lg_sub[long_ret_col].astype(np.float32)
            lg_sub["prio"] = (
                (1.5 + 2.0 * lg_sub["pre_qm"].fillna(0.30).clip(0.0, 1.0))
                * (1.0 + 3.0 * (0.40 - lg_sub["pos_20d"].fillna(0.30)).clip(0.0, 0.40))
                * (1.0 + 25.0 * lg_sub["b1_ret"].clip(0.0, 0.08))
                * (1.0 + 0.4 * lg_sub["ml_z"].clip(-1.0, 3.0))
            ).astype(np.float32)
            lg_sub["leg_tag"] = f"S_Long_{long_domain}"
            lg_sub["trail_arm_pct"] = np.float32(long_exit.arm1 if long_exit.mode in ("breakeven", "pct_trail", "two_stage") else 0.0)
            lg_sub["trail_giveback"] = np.float32(float(long_exit.param1) if long_exit.mode in ("breakeven", "pct_trail", "two_stage") and not isinstance(long_exit.param1, str) else 0.0)
            lg_sub["vwap_arm_pct"] = np.float32(long_exit.arm1 if long_exit.mode == "vwap" else 0.0)
            lg_sub["vwap_min_time"] = str(long_exit.param1) if long_exit.mode == "vwap" else "09:40"
            lg_sub["ib_exit_name"] = long_exit.name
            lg_sub["ib_exit_mode"] = long_exit.mode
            lg_sub["ib_exit_arm1"] = np.float32(long_exit.arm1)
            lg_sub["ib_exit_param1"] = str(long_exit.param1)
            parts.append(lg_sub)

    sig_old = pd.read_parquet(sig_p) if sig_p.is_file() else pd.DataFrame(columns=list(REQUIRED_SIGNAL_COLS))
    if not sig_old.empty:
        sig_old["d"] = sig_old["d"].astype(str).str.replace("-", "", regex=False).str.slice(0, 8)
    target_cols = list(sig_old.columns) if len(sig_old.columns) >= len(REQUIRED_SIGNAL_COLS) else list(REQUIRED_SIGNAL_COLS)

    if parts:
        day_sig = pd.concat(parts, ignore_index=True)
        day_sig = (
            day_sig.sort_values(["d", "prio", "sym"], ascending=[True, False, True])
            .drop_duplicates(subset=["d", "sym"], keep="first")
            .reset_index(drop=True)
        )
        for col in target_cols:
            if col not in day_sig.columns:
                day_sig[col] = np.nan
        day_sig = day_sig[target_cols]
    else:
        day_sig = pd.DataFrame(columns=target_cols)

    sig_keep = sig_old[sig_old["d"] != target_d] if not sig_old.empty else pd.DataFrame(columns=target_cols)
    sig_merged = pd.concat([sig_keep, day_sig], ignore_index=True)
    sig_merged = sig_merged.sort_values(["d", "prio", "sym"], ascending=[True, False, True]).reset_index(drop=True)
    _atomic_to_parquet(sig_merged, sig_p)

    return {
        "status": "ok",
        "d": target_d,
        "appended_wf_rows": int(len(df_d)),
        "appended_signal_rows": int(len(day_sig)),
        "short_signals": int((day_sig["side"] == "SHORT").sum()) if not day_sig.empty else 0,
        "long_signals": int((day_sig["side"] == "LONG").sum()) if not day_sig.empty else 0,
        "mean_ret_exec": round(float(day_sig["ret_exec"].mean()), 6) if not day_sig.empty else 0.0,
    }


# =============================================================================
# 8. Offline PIT & Truncation Invariance Audit
# =============================================================================


def run_v25_pit_audit(
    enriched_panel_path: Path,
    apex_panel_path: Path,
    signals_path: Path,
    wf_preds_path: Path,
    models_dir: Path,
    *,
    raw_cboe_skew_path: Path | None = Path("~/.qlib/us_opt_roadmap/stage3/raw_cboe/SKEW_History.csv").expanduser(),
) -> dict[str, Any]:
    """Comprehensive PIT, zero-NaN weight/prediction, SSR, forbidden-col, and truncation-invariance audit."""
    ev = pd.read_parquet(enriched_panel_path)
    ev["d"] = ev["d"].astype(str).str.replace("-", "", regex=False).str.slice(0, 8)

    forbidden_found = [
        c for c in ev.columns
        if c in FORBIDDEN_POST_0935_EXACT or any(c.startswith(p) for p in FORBIDDEN_POST_0935_PREFIXES)
    ]

    # 1. Same-day leakage check on mom_5d vs us_apex_panel
    panel = pd.read_parquet(apex_panel_path, columns=["date", "symbol", "mom_5d"])
    panel["d"] = pd.to_datetime(panel["date"]).dt.strftime("%Y%m%d")
    sample = (
        ev.dropna(subset=["mom_5d"]).drop_duplicates(["d", "sym"]).head(500)
        .merge(panel.rename(columns={"symbol": "sym"}), on=["d", "sym"], how="inner", suffixes=("_ev", "_sameday"))
    )
    same_mom5 = float((np.abs(sample["mom_5d_ev"] - sample["mom_5d_sameday"]) < 1e-7).mean()) if len(sample) else 1.0

    # 2. Same-day leakage check on Opt-IV SKEW vs raw CBOE same-day SKEW
    same_skew = 0.0
    if raw_cboe_skew_path is not None and raw_cboe_skew_path.is_file() and "opt_skew" in ev.columns:
        sk = pd.read_csv(raw_cboe_skew_path)
        sk.columns = [c.strip().upper() for c in sk.columns]
        sk["d"] = pd.to_datetime(sk["DATE"], format="mixed").dt.strftime("%Y%m%d")
        sk_map = sk.drop_duplicates("d", keep="last").set_index("d")["SKEW"]
        ev_d = ev[["d", "opt_skew"]].dropna().drop_duplicates("d").head(500).copy()
        ev_d["same_raw"] = ev_d["d"].map(sk_map)
        ev_d = ev_d.dropna(subset=["same_raw"])
        if len(ev_d):
            same_skew = float((np.abs(ev_d["opt_skew"] - ev_d["same_raw"]) < 1e-4).mean())

    # 3. Signal schema & SSR check
    sig = pd.read_parquet(signals_path)
    missing_cols = sorted(set(REQUIRED_SIGNAL_COLS) - set(sig.columns))
    s1_ssr_violations = int(((sig["leg_tag"] == "S1_BadNews") & (sig["gap"] <= -0.10)).sum()) if not sig.empty else 0

    # 4. WF predictions finite + truncation invariance check
    wf = pd.read_parquet(wf_preds_path)
    wf["d"] = wf["d"].astype(str).str.replace("-", "", regex=False).str.slice(0, 8)
    nonfinite_preds: dict[str, int] = {}
    for pcol in ("pred_cat_short", "pred_lgb_short", "pred_gate_short", "pred_cat_long", "pred_lgb_long", "pred_gate_long"):
        vals = pd.to_numeric(wf[pcol], errors="coerce").to_numpy()
        nonfinite_preds[pcol] = int((~np.isfinite(vals)).sum())

    cutoff = "20240628"
    m_cut = wf["d"] <= cutoff
    trunc_short_diff = 0.0
    trunc_long_diff = 0.0
    if m_cut.any():
        z_fs = compute_causal_expanding_ml_z(wf, ("pred_cat_short", "pred_lgb_short", "pred_gate_short"))
        z_ts = compute_causal_expanding_ml_z(wf.loc[m_cut].copy(), ("pred_cat_short", "pred_lgb_short", "pred_gate_short"))
        trunc_short_diff = float(np.max(np.abs(z_fs.loc[m_cut].to_numpy() - z_ts.to_numpy())))

        dom_f = _long_train_domain_mask(wf)
        wf_c = wf.loc[m_cut].copy()
        dom_c = _long_train_domain_mask(wf_c)
        z_fl = compute_causal_expanding_ml_z(wf, ("pred_cat_long", "pred_lgb_long", "pred_gate_long"), domain_mask=dom_f)
        z_tl = compute_causal_expanding_ml_z(wf_c, ("pred_cat_long", "pred_lgb_long", "pred_gate_long"), domain_mask=dom_c)
        trunc_long_diff = float(np.max(np.abs(z_fl.loc[m_cut].to_numpy() - z_tl.to_numpy())))
    trunc_max_diff = max(trunc_short_diff, trunc_long_diff)

    # 5. Live .pt weight finiteness check
    nonfinite_weights: dict[str, int] = {}
    for pt_name in ("vanguard_v25_short_gate_5s.pt", "vanguard_v25_long_gate_5s.pt"):
        pt_p = models_dir / pt_name
        if not pt_p.is_file():
            nonfinite_weights[pt_name] = -1
            continue
        obj = torch.load(pt_p, map_location="cpu", weights_only=False)
        nf = 0
        for st in obj.get("states") or []:
            for tensor in st.values():
                nf += int((~torch.isfinite(tensor)).sum().item())
        nonfinite_weights[pt_name] = nf

    passed = (
        len(sample) >= 50
        and same_mom5 == 0.0
        and same_skew <= 0.01  # rare CBOE consecutive identical print allowed <=1%
        and not forbidden_found
        and not missing_cols
        and s1_ssr_violations == 0
        and trunc_max_diff == 0.0
        and all(v == 0 for v in nonfinite_preds.values())
        and all(v == 0 for v in nonfinite_weights.values())
    )
    return {
        "passed": bool(passed),
        "same_day_mom5_match_rate": round(same_mom5, 6),
        "same_day_opt_skew_match_rate": round(same_skew, 6),
        "forbidden_post_0935_cols": forbidden_found,
        "missing_signal_cols": missing_cols,
        "s1_ssr_violations": s1_ssr_violations,
        "truncation_max_diff": round(trunc_max_diff, 8),
        "truncation_short_max_diff": round(trunc_short_diff, 8),
        "truncation_long_max_diff": round(trunc_long_diff, 8),
        "nonfinite_preds": nonfinite_preds,
        "nonfinite_weights": nonfinite_weights,
        "signal_rows": int(len(sig)),
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 4 Intraday Dual-Engine V2.5 Builder, Trainer & Post-Close Backfiller")
    parser.add_argument(
        "--mode",
        choices=("build-only", "train-only", "train-short-only", "post-close-backfill", "audit"),
        required=True,
    )
    parser.add_argument("--short-exit", default="be_a50_f10", help="IB exit spec name for train-short-only mode")
    parser.add_argument("--event-panel", default=str(DEFAULT_HUB_DIR / "gold/us_centurion/intraday_event_panel.parquet"))
    parser.add_argument("--ib-5m-dir", default=str(DEFAULT_IB_5M_DIR))
    parser.add_argument("--alpaca-5m-dir", default=str(DEFAULT_ALPACA_5M_DIR))
    parser.add_argument("--opt-iv-panel", default=str(DEFAULT_OPT_IV_PATH))
    parser.add_argument("--market-opt-iv", default=str(DEFAULT_MARKET_OPT_IV_PATH))
    parser.add_argument("--alphapilot-stock", default=str(DEFAULT_ALPHAPILOT_DIR / "stage4_stock_orth_panel.parquet"))
    parser.add_argument("--alphapilot-mkt", default=str(DEFAULT_ALPHAPILOT_DIR / "market_treasury_macro_d1.parquet"))
    parser.add_argument("--shift-ap-stock-d1", action="store_true", help="Set ONLY if alphapilot stock panel is raw EOD D (not yet D-1 shifted)")
    parser.add_argument("--enriched-panel", default=str(DEFAULT_STAGE4_INTRADAY_DIR / "v25_enriched_0935.parquet"))
    parser.add_argument("--out-dir", default=str(DEFAULT_STAGE4_INTRADAY_DIR / "cache"))
    parser.add_argument("--models-dir", default=str(DEFAULT_STAGE4_INTRADAY_DIR / "models"))
    parser.add_argument("--embargo-td", type=int, default=EMBARGO_TD_DEFAULT)
    parser.add_argument("--allow-vwap", action="store_true")
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--smoke-folds", type=int, default=0, help=">0 runs only last N folds for fast local smoke test")
    parser.add_argument("--backend-label", default="")
    parser.add_argument("--dates", default="", help="Comma-separated or start..end YYYYMMDD dates for post-close-backfill")
    args = parser.parse_args(list(argv) if argv is not None else None)

    out_dir = Path(args.out_dir).expanduser()
    models_dir = Path(args.models_dir).expanduser()
    enriched_p = Path(args.enriched_panel).expanduser()

    if args.mode == "build-only":
        t0 = time.time()
        ev_raw = pd.read_parquet(Path(args.event_panel).expanduser())
        wo_p = DEFAULT_HUB_DIR / "silver/bars_wide/wide_open.parquet"
        cal_dates = [d.strftime("%Y%m%d") for d in pd.read_parquet(wo_p).index] if wo_p.is_file() else None
        ap_s = Path(args.alphapilot_stock).expanduser()
        ap_m = Path(args.alphapilot_mkt).expanduser()
        enriched, merge_meta = enrich_event_panel_v25(
            ev_raw,
            Path(args.ib_5m_dir).expanduser(),
            alpaca_5m_dir=Path(args.alpaca_5m_dir).expanduser(),
            opt_iv_path=Path(args.opt_iv_panel).expanduser(),
            market_opt_iv_path=Path(args.market_opt_iv).expanduser(),
            alphapilot_stock_path=ap_s if ap_s.is_file() else None,
            alphapilot_mkt_path=ap_m if ap_m.is_file() else None,
            calendar_dates=cal_dates,
            shift_alphapilot_stock_d1=bool(args.shift_ap_stock_d1),
        )
        _atomic_to_parquet(enriched, enriched_p)
        build_meta = {
            "built_at": datetime.now(timezone.utc).isoformat(),
            "shape": list(enriched.shape),
            "date_min": str(enriched["d"].min()),
            "date_max": str(enriched["d"].max()),
            "merge_meta": merge_meta,
            "elapsed_sec": round(time.time() - t0, 2),
        }
        _atomic_write_text(enriched_p.with_suffix(".meta.json"), json.dumps(build_meta, indent=2))
        print(f"[V2.5-Build] Saved {enriched_p} shape={enriched.shape} in {build_meta['elapsed_sec']}s", flush=True)
        return 0

    if args.mode == "train-only":
        meta = run_v25_training_pipeline(
            enriched_p,
            out_dir,
            models_dir,
            embargo_td=args.embargo_td,
            allow_vwap=bool(args.allow_vwap),
            epochs=args.epochs,
            smoke_folds=args.smoke_folds,
            backend_label=args.backend_label,
        )
        print(json.dumps(meta["metrics_summary"], indent=2), flush=True)
        return 0

    if args.mode == "train-short-only":
        diag = run_v25_short_clean_training(
            enriched_p,
            out_dir,
            models_dir,
            embargo_td=args.embargo_td,
            short_exit_name=args.short_exit,
            epochs=args.epochs,
            smoke_folds=args.smoke_folds,
            backend_label=args.backend_label,
        )
        print(json.dumps(diag["selected_threshold_summary"], indent=2), flush=True)
        return 0

    if args.mode == "post-close-backfill":
        live_meta = json.loads((models_dir / "vanguard_v25_live_meta.json").read_text(encoding="utf-8"))
        short_exit = EXIT_SPEC_BY_NAME[live_meta["short_exit"]["name"]]
        long_exit = EXIT_SPEC_BY_NAME[live_meta["long_exit"]["name"]]
        w_open = pd.read_parquet(DEFAULT_HUB_DIR / "silver/bars_wide/wide_open.parquet")
        cal = [d.strftime("%Y%m%d") for d in w_open.index]

        if ".." in args.dates:
            ds, de = [x.strip().replace("-", "")[:8] for x in args.dates.split("..", 1)]
            target_dates = [d for d in cal if ds <= d <= de]
        elif args.dates.strip():
            target_dates = [x.strip().replace("-", "")[:8] for x in args.dates.split(",") if x.strip()]
        else:
            wf_cur = pd.read_parquet(out_dir / "vanguard_preds_wf.parquet", columns=["d"])
            mx = str(wf_cur["d"].max())
            target_dates = [d for d in cal if d > mx]

        ap_s = Path(args.alphapilot_stock).expanduser()
        ap_m = Path(args.alphapilot_mkt).expanduser()
        results = []
        for td in target_dates:
            day_df = build_post_close_day_events(
                td,
                hub_dir=DEFAULT_HUB_DIR,
                ib_5m_dir=Path(args.ib_5m_dir).expanduser(),
                alpaca_5m_dir=Path(args.alpaca_5m_dir).expanduser(),
                opt_iv_path=Path(args.opt_iv_panel).expanduser(),
                market_opt_iv_path=Path(args.market_opt_iv).expanduser(),
                alphapilot_stock_path=ap_s if ap_s.is_file() else None,
                alphapilot_mkt_path=ap_m if ap_m.is_file() else None,
                short_exit=short_exit,
                long_exit=long_exit,
                shift_alphapilot_stock_d1=bool(args.shift_ap_stock_d1),
            )
            res = append_post_close_intraday_day(day_df, out_dir=out_dir, models_dir=models_dir, include_long=True)
            results.append(res)
            print(f"[V2.5-Backfill] {td}: {res}", flush=True)
        _atomic_write_text(out_dir / "post_close_backfill_report.json", json.dumps(results, indent=2))
        return 0

    if args.mode == "audit":
        rep = run_v25_pit_audit(
            enriched_p,
            DEFAULT_HUB_DIR / "gold/us_apex/us_apex_panel.parquet",
            out_dir / "vanguard_intraday_signals.parquet",
            out_dir / "vanguard_preds_wf.parquet",
            models_dir,
        )
        _atomic_write_text(out_dir / "v25_pit_audit_report.json", json.dumps(rep, indent=2))
        print(json.dumps(rep, indent=2), flush=True)
        return 0 if rep["passed"] else 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
