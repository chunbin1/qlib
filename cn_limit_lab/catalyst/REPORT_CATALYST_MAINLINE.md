# Sector-Mainline, PIT Earnings Catalyst & Dual-20cm High-Elasticity Engine (`@catalyst`)

> **Scope & Audit Status**: Strictly causal (`<= T` close signals -> `T+1` open execution, `NOTICE_DATE < trade_date` with `0` leaks across `7,565,712` PIT cells), exact `25w` (`¥250,000`) & `50w` (`¥500,000`) RMB single-account shared-cash integer lots (`100sh` Main/ChiNext/ETF, `200+1sh` STAR `SH68*`), strict `T+1` lock, open limit-up unbuyable (`>= prev_close * (1 + lim_pct - 0.002)`), open limit-down unsellable, suspension locks, `万1.1` commission (`最低5元` & `免5`) + `5bp` stock sell stamp duty (`0` on ETF), `1x` (`30bps` RT) & `2x` (`60bps` RT) stock slippage (`10bps` RT ETF), **IS (`2020-01-02..2022-12-30`) selection -> untouched Pure OOS (`2023-01-03..2026-12-14`)**, and verified **bit-for-bit `2024-06-28` Truncation Invariance (`max_abs_nav_diff = 0.0`, `max_abs_npos_diff = 0` across `1,087` days)**.

---

## 1. Executive Scorecard & Honest Answer on the `100%` CAGR Ceiling

### 1.1 Headline IS-Selected Tracks (`25w` / `50w` Exact Integer Lots, `最低5元`, `1x = 30bps` & `2x = 60bps` RT Slippage)

| Track ID | Universe & Board | Alpha / Selection Engine | Regime Mode | Cap | IS CAGR (`20-22`) | Pure OOS CAGR (`23-26`) | OOS MaxDD | OOS Sharpe / Calmar | OOS Turn | Full 7y CAGR (`20-26`) | `2x (60bps)` OOS / 7y CAGR | OOS Corr vs `Bot400` / `CSI300` |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`C0_NaiveBreakout`** *(Negative Control)* | `Dual20_Liq30m` (`SZ30*+SH68*`) | US-style 20d/60d breakout + volume surge + intraday FOMO (`K=5`) | Untimed / Thermometer | `25w` | `-34.79%` / `-22.42%` | **`-55.25%` / `-21.50%`** | `-96.64%` / `-68.10%` | `-1.20` / `-0.57` | `56.3x` | `-47.37%` | `< -60%` | — |
| **`C1_PureRule_Dual20_3y`** *(Primary IS #1 Champion, Zero-ML)* | `Dual20_Lockup3y` (`SZ30*+SH68*`, `>=3y` listed, `>=20M` ADV) | **Zero-ML Two-Stage**: PIT ROE/OCF/NP-Accel + `GAP_MINUS_INTRA` + Low-Frenzy Mainline MineSweep50 (`K=15, B=120`) | `Untimed_Full` *(IS-picked)* | `25w` | **`+56.91%`** *(MDD `-28.15%`, Cal `2.02`)* | **`+11.90%`** | `-46.49%` | `0.50` / `0.26` | **`11.81x`** | **`+29.98%`** *(`5.83x`, Sh `0.97`)* | **`+7.97%` / `+25.60%`** | `0.958` / `0.455` |
| **`C1_PureRule_Dual20_3y`** *(Thermometer + ETF Sleeve)* | `Dual20_Lockup3y` (`SZ30*+SH68*`) | Same Zero-ML `C1` (`K=15, B=120`) | `Thermometer_GoldNasdaq` | `25w` / `50w` | `+15.81%` / `+16.51%` | **`+12.58%` / `+12.60%`** | **`-37.55%` / `-37.39%`** | `0.57` / `0.34` | `28.3x` | `+13.96%` / `+14.27%` | — | **`0.681` / `0.394`** |
| **`C2_ColabML_Dual20_3y`** *(Colab L4 14-Fold ML Champion)* | `Dual20_Lockup3y` (`SZ30*+SH68*`, `>=3y` listed) | **Colab L4 14-Fold Purged GPU Ensemble** (`cat_5d/10d + lgb_huber + mlp`, `>=12td` gap) MineSweep50 (`K=10, B=85, EW=0.25`) | `Untimed_Full` *(IS-picked)* | `25w` | **`+42.99%`** *(MDD `-26.87%`, Cal `1.60`)* | **`+16.15%`** *(`2025: +86.86%`)* | `-46.07%` | **`0.60` / `0.35`** | **`16.63x`** | **`+27.61%`** *(`5.09x`, Sh `0.90`)* | **`+10.51%` / `+21.24%`** | `0.941` / `0.446` |
| **`C2_ColabML_Dual20_3y`** *(Thermometer + ETF Sleeve)* | `Dual20_Lockup3y` (`SZ30*+SH68*`) | Same Colab L4 14-Fold `C2` (`K=10, B=85`) | `Thermometer_GoldNasdaq` | `25w` / `50w` | `+13.18%` / `+13.47%` | **`+16.61%` / `+16.72%`** | **`-30.17%` / `-30.09%`** | **`0.68` / `0.56`** | `32.0x` | `+15.11%` / `+15.30%` | — | **`0.663` / `0.383`** |
| **`C3_STAR_K6_Catalyst`** *(Uncapped STAR Tech-Catalyst)* | `STAR SH688*` (`>=30M` ADV, **`0%` Micro-Cap Overlap**) | **Rolling STAR V4 + 20% PIT ROE/OCF/NP-Accel Catalyst** (`K=6, B=15, max_ind=2, EW=0.25`) | `Thermometer_GoldNasdaq` | `25w` / `50w` | *(Pre-trained `<=2022` OOF)* | **`+18.27%` / `+19.29%`** *(`2026: +26.73%`)* | **`-30.40%` / `-26.72%`** | **`0.69..0.72` / `0.60..0.72`** *(Sortino `1.00`)* | `36.4x` | *(OOS `23-26`)* | **`+10.85%` / `+12.34%`** | **`0.577` / `0.465`** |
| **`C1_PureRule_ExMicro`** *(Hard `0%` Bot800 Overlap)* | `AllA_ExMicro800` (`mv_rank > 800`, `>=40M` ADV) | Zero-ML Two-Stage PIT Catalyst + `GAP_MINUS_INTRA` (`K=15, B=120`) | `Untimed_Full` | `25w` / `50w` | `+17.02%` / `+17.61%` | **`+8.26%` / `+8.35%`** | `-38.32%` | `0.42` / `0.22` | `25.9x` | **`+12.20%` / `+12.49%`** | `-0.13%` / `+0.28%` (`+3.4%..+4.0%` 7y) | `0.928` / `0.497` |
| **`C2_ColabML_ExMicro`** *(Hard `0%` Bot800 Overlap)* | `AllA_ExMicro800` (`mv_rank > 800`, `>=40M` ADV) | Colab L4 14-Fold ML + Catalyst (`K=15, B=120, EW=0.25`) | `Untimed` / `GoldNasdaq` | `50w` | `+24.95%` / `+0.37%` | `+4.32%` / **`+6.25%`** | `-45.94%` / **`-25.81%`** | `0.29` / **`0.38`** | `21.3x` / `33.9x` | **`+13.09%`** / `+3.67%` | `-2.07%` (`+5.54%` 7y) | **`0.632` / `0.386`** |

### 1.2 Can a Standalone Cash-Account Catalyst/Momentum Engine Hit `100%` Multi-Year CAGR Honestly?
- **Single-Year Explosive Upside IS Real (`+80%..+112%/yr`)**: During major growth/tech expansion waves, our strictly causal Dual-20cm (`SZ300*` ChiNext + `SH688*` STAR) engines achieve **`+101.87%` (`2020`, `C1_PureRule_Dual20_3y`)**, **`+112.03%` (`2020`, `C1_PureRule_Dual20_1y`)**, and **`+86.86%` (`2025` Pure OOS, `C2_ColabML_Dual20_3y` — `+78.48%` even under `2x = 60bps` slippage!)**.
- **Full-Cycle (`2023–2026` Pure OOS) Standalone Ceiling Is `+16.6%..+19.3%` (`+27.6%..+30.0%` 7-Year CAGR)**: Over a full 4-year OOS cycle that includes 2024's liquidity crunch and 2026's growth rotation, any honest (`0` look-ahead, `T+1` open execution, limit-up unbuyable) standalone non-micro/Dual-20cm cash strategy caps around **`~17%–19%` OOS CAGR (`~30%` 7y CAGR)**.
- **Why**: In China A-shares (`T+1` lock + retail limit-chasing), chasing obvious `10cm/20cm` daily breakouts (`C0`) suffers severe `T+1` gap-and-crap mean reversion (`turn_20` IC `= -0.0975`, `ind_rel_ret20` IC `= -0.0540`) plus `25%–35%/yr` execution friction. Thus, `@catalyst`'s highest portfolio value is providing **low-correlation (`r = 0.45..0.66`) tech/growth catalyst & Gold/Nasdaq regime-hedged alpha (`2025: +62%..+87%`, `2026 C3: +26.7%`)** for `@t0-multi`'s multi-pillar synthesis alongside `@micro-limit`'s `+40%` OOS micro-cap engine.

---

## 2. Structural Diagnosis: Why STAR (`+16.5%`) & CSI300 (`+20%`) Were Capped — and China A-Share Catalyst Physics

### 2.1 Why Existing STAR V4 & CSI300 V3 Hit a Structural Ceiling
1. **Single-Board Fragmentation & `K=20` Over-Diversification**:
   - Existing STAR V4 traded only `SH688*` with `K=20`, missing `SZ300*` ChiNext hardware/optical-module/AI leaders in `2023` (`C2_ColabML_Dual20_3y` made **`+29.77%` in 2023** and **`+86.86%` in 2025**, whereas `K=20` STAR made `-22.29%` in 2023 and `+16.60%` in 2025).
   - Conversely, in `2026` when semiconductor localization led STAR `SH688*`, concentrated `K=6` STAR + PIT Catalyst (`C3`) delivered **`+41.32%` (`DeadCash`) / `+26.73%` (`GoldNasdaq`)** vs `+23.99%` for `K=20`.
2. **Sitting in `0%` Dead Cash 27%–56% of the Time**:
   - Replacing `0%` dead cash during A-share sentiment freezes with a weekly-sampled causal 100-lot defensive ETF sleeve (`518880.SH` Gold / `513100.SH` Nasdaq-100 / `511010.SH` 5Y CGB) lifted `C3_STAR_K6` Pure OOS CAGR from **`+15.95% -> +18.27%` (`25w`) / `+19.29%` (`50w`)** while cutting MaxDD from **`-36.74% -> -30.40%` (`25w`) / `-26.72%` (`50w`)** (`Calmar 0.43 -> 0.72`).
   - On `C2_ColabML_Dual20_3y`, the same `Thermometer_GoldNasdaq` sleeve slashed Pure OOS MaxDD by **`16.0` percentage points (`-46.07% -> -30.09%`)** while lifting Pure OOS CAGR from **`+16.15% -> +16.72%`**.
3. **Sub-New (`<3y` IPO) Venture Unlock Drag Inside `20cm` Boards**:
   - Comparing `Dual20_Lockup3y` (`listed_days >= 1095`) vs `Dual20_Lockup1y` (`listed_days >= 365`) under identical signals: `C2_ColabML` Pure OOS CAGR jumps from **`+5.49%` (`1y`) -> `+16.15%` (`3y`)** (`C1_PureRule`: `+4.66% -> +11.90%`) because 2021–2022 high-valuation ChiNext/STAR IPOs suffered persistent 3-year pre-IPO venture lockup selling (`解禁减持`) across 2023–2025.

### 2.2 Strict IS (`2020-01-02..2022-12-30` ONLY) Factor Rank-IC Physics (`Dual20` & `All-A`)
All feature directions in `C1` were calibrated **exclusively on `<= 2022-12-30`** before ever running `2023–2026` OOS:

| Factor Family | Causal Factor (`<= T` Close / `NOTICE_DATE < T`) | IS `10d` Rank IC (`2020–2022`) | IS ICIR | Economic Mechanism in China `T+1` A-Shares |
| :--- | :--- | :---: | :---: | :--- |
| **Microstructure Catalyst** | **`GAP_MINUS_INTRA` (`overnight_ret - intra_ret`, 10d)** | **`+0.0495`** | **`+0.42`** | **Institutional / earnings news prices overnight; retail FOMO chases intraday and gets trapped `T+1`!** |
| **Microstructure Trap** | `upper_shadow_5d` `(High - Close)/(High - Low)` | `-0.0651` | `-0.58` | Failed intraday breakouts / `炸板` distribution overhead supply. |
| **Retail Frenzy Trap** | `turn_20` (20d avg turnover rate) | **`-0.0975`** | **`-0.74`** | Extreme retail speculative turnover strongly mean-reverts over 5–20d. |
| **Volatility Trap** | `vol20` (20d realized return std) | `-0.0855` | `-0.63` | High-volatility blow-off tops underperform quiet trend accumulation. |
| **Intra-Sector Catch-Up** | `ind_rel_ret20` (`stock_ret20 - industry_ret20`) | `-0.0540` | `-0.49` | Inside top mainline industries, uncrowded laggards/pullbacks beat `+40%` extended chasers. |
| **PIT Earnings Valuation** | **`pit_ep` (`TTM_NP / circ_mv`, `NOTICE_DATE < T`)** | **`+0.0299`** | **`+0.26`** | Profitable valuation anchor prevents pure story-stock collapse. |
| **PIT Profitability Catalyst** | **`pit_roe_chg` (`YoY ΔROE`, `NOTICE_DATE < T`)** | **`+0.0215`** | **`+0.30`** | Fundamental ROE inflection drives multi-week institutional accumulation. |
| **PIT Cash-Flow Quality** | **`pit_ocf_to_np` (`OCF / |NP|`, `NOTICE_DATE < T`)** | **`+0.0212`** | **`+0.31`** | Real operating cash backing filters accrual manipulation. |
| **PIT Top-Line Growth** | **`pit_rev_yoy` (`Revenue YoY`, `NOTICE_DATE < T`)** | **`+0.0141`** | **`+0.21`** | Top-line expansion confirms genuine sector demand. |
| **PIT Earnings Acceleration** | **`pit_np_accel` (`NP_YoY(Q) - NP_YoY(Q-1)`)** | **`+0.0132`** | **`+0.24`** | Marginal quarterly profit acceleration (`业绩加速`). |
| **Post-Notice Chasing Trap** | `pit_pead_ret_5d` (5d return right after notice) | `-0.0309` | `-0.29` | `见光死` if stock already spiked `+20%..+30%` post-notice; buy uncrowded PEAD! |

---

## 3. Colab NVIDIA L4 14-Fold Walk-Forward Purged ML Diagnostics (`Track C2`)

### 3.1 Strict Expanding Walk-Forward Setup & Hard `>=12` Trading-Day Purge Gap
- **Dataset**: `catalyst_ml_slim_u8.parquet` (`122 MB`, `3,497,233` stock-days x `42` causal PIT fundamental/PEAD, sector-mainline, theme-cluster, overnight/intraday microstructure, and liquidity features; histogram-binned per date with zero cross-date leakage).
- **Hardware**: Trained 100% on dedicated **Google Colab NVIDIA L4 GPU** (`1,880.6s` total wall time across 56 model fits; kernel & runtime deleted immediately after pulling `pred_catalyst_colab_oof.parquet`, `0.0 CU/hr` verified).
- **4 Diverse Model Families per Fold**:
  1. `cat_gpu_5d`: GPU CatBoost Regressor on cross-sectional z-scored `5d` forward open-to-open excess return (`y_5d_cs`).
  2. `cat_gpu_10d`: GPU CatBoost Regressor on `10d` forward open-to-open excess return (`y_10d_cs`) for lower-turnover persistence.
  3. `lgb_huber_5d`: Huber-loss LightGBM Regressor (`reg_sqrt`, L1/L2 regularized).
  4. `mlp_gpu_5d`: PyTorch CUDA Residual Gated MLP (`SiLU + LayerNorm + Dropout(0.25) + CosineAnnealingLR`, Huber loss).
- **Purge Gap Audit**: Because `y_10d` spans `T+1` open to `T+11` open (`11` trading days), every single fold enforces a **hard `12–14` trading-day purge gap** between `train_end -> valid_start` AND between `valid_end -> test_start` (`0` label overlap!).

### 3.2 IS vs Pure OOS Out-of-Fold Predictive Accuracy (`14 / 14` Folds Positive Rank IC!)

| Model / Ensemble | IS Rank IC (`2020–2022`) | IS ICIR | IS `Top5% - EW` (`/5d`) | Pure OOS Rank IC (`2023–2026`) | Pure OOS ICIR | Pure OOS `Top5% - EW` (`/5d`) | Positive Folds |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cat_gpu_5d` | `+0.0708` | `0.589` | `+0.074%` | **`+0.0940`** | `0.574` | `+0.165%` | **`14 / 14`** |
| `cat_gpu_10d` | `+0.0700` | `0.591` | **`+0.119%`** | **`+0.0964`** | **`0.577`** | **`+0.200%`** | **`14 / 14`** |
| `lgb_huber_5d` | `+0.0661` | `0.566` | `+0.045%` | **`+0.0956`** | `0.555` | `+0.118%` | **`14 / 14`** |
| `mlp_gpu_5d` (PyTorch ResGatedMLP) | `+0.0407` | `0.409` | `-0.094%` | **`+0.0890`** | `0.559` | `+0.135%` | **`14 / 14`** |
| **`catalyst_ml_blend`** *(IS-picked `35/25/25/15`)* | **`+0.0688`** | **`0.571`** | `+0.072%` | **`+0.0974`** | **`0.571`** | **`+0.184%`** | **`14 / 14`** |

**Per-Fold Verification (`2020H1..2026H2`)**:
- IS Folds (`train/valid gap = 12..14 td`): `2020H1` (`+0.0578`), `2020H2` (`+0.0703`), `2021H1` (`+0.0691`), `2021H2` (`+0.0481`), `2022H1` (`+0.0802`), `2022H2` (`+0.0996`, IR `1.22`).
- Pure OOS Folds (`train/valid gap = 13..14 td`): `2023H1` (`+0.0821`), `2023H2` (`+0.0895`), `2024H1` (`+0.0813`), `2024H2` (`+0.1307`, Top5% `+0.535%/5d`), `2025H1` (`+0.1194`, Top5% `+0.446%/5d`), `2025H2` (`+0.0708`), `2026H1` (`+0.0223`), `2026H2` (`+0.1602`, `lgb` `+0.1724`, Top5% `+0.937%/5d`).
- **Why Two-Stage ML Mine-Sweep (`ml_pool_rk >= 0.50`) Works**: Strictly on IS (`2020–2022`) inside `Dual20`, `D1..D3` lose `-0.743%/5d` to `-0.290%/5d`, while `D8..D10` all earn `+0.35%..+0.40%/5d` with mild `D10` extreme-tail crowding. Sweeping out the bottom 50% (`D1..D5`) + blow-off limit-breaks while ranking clean survivors on `0.45 * ML + 0.35 * Elasticity + 0.20 * CatalystRule` with a wide tier-matched `hold_buffer=85` cut turnover to `16.6x` and lifted Pure OOS CAGR to **`+16.15%` (`Untimed`) / `+16.72%` (`GoldNasdaq`)**.

---

## 4. Mandatory A-Share Execution Realism Matrix (`25w` vs `50w`, `最低5元` vs `免5`, `1x` vs `2x` Slippage)

All simulations run day-by-day in `catalyst_engine.py::run_catalyst_lot_backtest` with exact shared RMB cash, `100sh` Main/ChiNext/ETF lots, `200sh + 1sh` (`>=200sh`) STAR `SH688*` lots, `T+1` sell lock, open limit-up buy rejection, open limit-down sell lock, halted-stock freeze, and `2%` annual cash interest on uninvested cash:

| Track & Regime | Capital | Comm Rule (`万1.1`) | Stock Slip (RT) | IS CAGR (`20-22`) | Pure OOS CAGR (`23-26`) | OOS MaxDD | OOS Sharpe | OOS Turn | Full 7y CAGR (`20-26`) | Final RMB NAV | Limit-Up Skips / Limit-Down Locks / STAR Lot Skips |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`C1_PureRule_Dual20_3y`** (`Untimed`) | `25w` | `最低5元` | `1x (30bps)` | `+56.91%` | **`+11.90%`** | `-46.49%` | `0.50` | `11.81x` | **`+29.98%`** | `¥1,456,709` | `0` / `42` / `1` |
| **`C1_PureRule_Dual20_3y`** (`Untimed`) | `25w` | `最低5元` | **`2x (60bps)`** | `+51.90%` | **`+7.97%`** | `-46.82%` | `0.40` | `11.78x` | **`+25.60%`** | `¥1,155,709` | `0` / `42` / `1` |
| **`C1_PureRule_Dual20_3y`** (`Untimed`) | `25w` | `免5` | `1x (30bps)` | `+57.05%` | **`+11.93%`** | `-46.53%` | `0.50` | `11.81x` | **`+30.05%`** | `¥1,461,951` | `0` / `42` / `1` |
| **`C1_PureRule_Dual20_3y`** (`Untimed`) | `50w` | `最低5元` | `1x (30bps)` | `+56.96%` | **`+11.89%`** | `-46.52%` | `0.50` | `11.81x` | **`+29.99%`** | `¥2,915,397` | `0` / `42` / `0` |
| **`C1_PureRule_Dual20_3y`** (`Untimed`) | `50w` | `最低5元` | **`2x (60bps)`** | `+51.71%` | **`+8.00%`** | `-46.87%` | `0.40` | `11.79x` | **`+25.55%`** | `¥2,307,975` | `0` / `42` / `1` |
| **`C2_ColabML_Dual20_3y`** (`Untimed`) | `25w` | `最低5元` | `1x (30bps)` | `+42.99%` | **`+16.15%`** | `-46.07%` | **`0.60`** | `16.63x` | **`+27.61%`** | `¥1,273,703` | `0` / `32` / `0` |
| **`C2_ColabML_Dual20_3y`** (`Untimed`) | `25w` | `最低5元` | **`2x (60bps)`** | `+35.59%` | **`+10.51%`** | `-46.34%` | `0.46` | `16.61x` | **`+21.24%`** | `¥904,884` | `0` / `32` / `0` |
| **`C2_ColabML_Dual20_3y`** (`Untimed`) | `25w` | `免5` | `1x (30bps)` | `+43.10%` | **`+16.05%`** | `-46.12%` | `0.59` | `16.64x` | **`+27.59%`** | `¥1,272,218` | `0` / `32` / `0` |
| **`C2_ColabML_Dual20_3y`** (`Untimed`) | `50w` | `最低5元` | `1x (30bps)` | `+42.92%` | **`+16.07%`** | `-46.06%` | `0.59` | `16.65x` | **`+27.54%`** | `¥2,537,623` | `0` / `32` / `0` |
| **`C2_ColabML_Dual20_3y`** (`Untimed`) | `50w` | `最低5元` | **`2x (60bps)`** | `+35.63%` | **`+10.41%`** | `-46.34%` | `0.46` | `16.61x` | **`+21.19%`** | `¥1,804,822` | `0` / `32` / `0` |
| **`C2_ColabML_Dual20_3y`** (`PureCash`) | `25w` | `最低5元` | `1x (30bps)` | `+18.67%` | **`+13.06%`** | **`-25.65%`** | `0.59` | `20.59x` | `+15.44%` | `¥652,309` | `2` / `39` / `0` |
| **`C2_ColabML_Dual20_3y`** (`GoldNasdaq`) | `25w` | `最低5元` | `1x (30bps)` | `+13.18%` | **`+16.61%`** | **`-30.17%`** | **`0.68`** | `31.98x` | `+15.11%` | `¥639,820` | `2` / `39` / `0` |
| **`C2_ColabML_Dual20_3y`** (`GoldNasdaq`) | `50w` | `最低5元` | `1x (30bps)` | `+13.47%` | **`+16.72%`** | **`-30.09%`** | **`0.68`** | `32.09x` | `+15.30%` | `¥1,293,772` | `2` / `39` / `0` |
| **`C3_STAR_K6_Catalyst`** (`GoldNasdaq`) | `25w` | `最低5元` | `1x (30bps)` | — | **`+18.27%`** | **`-30.40%`** | **`0.69`** | `36.42x` | *(OOS)* | `¥468,476` | `1` / `1` / `63` |
| **`C3_STAR_K6_Catalyst`** (`GoldNasdaq`) | `25w` | `最低5元` | **`2x (60bps)`** | — | **`+10.85%`** | **`-33.40%`** | `0.48` | `36.40x` | *(OOS)* | `¥367,981` | `1` / `1` / `69` |
| **`C3_STAR_K6_Catalyst`** (`GoldNasdaq`) | `50w` | `最低5元` | `1x (30bps)` | — | **`+19.29%`** | **`-26.72%`** | **`0.72`** | `35.87x` | *(OOS)* | `¥968,722` | `1` / `1` / `12` |
| **`C3_STAR_K6_Catalyst`** (`GoldNasdaq`) | `50w` | `最低5元` | **`2x (60bps)`** | — | **`+12.34%`** | **`-31.76%`** | `0.53` | `35.82x` | *(OOS)* | `¥772,960` | `1` / `1` / `14` |

> **Lot-Size Finding (`25w` vs `50w` on STAR `200+1sh`)**: Notice on `C3_STAR_K6_Catalyst` (`K=6`, ~`¥41.6k`/slot at `25w` vs ~`¥83.3k`/slot at `50w`), `200`-share minimum STAR board lots for high-priced `¥220+` semiconductor leaders (`寒武纪/海光/源杰`) trigger `63` `star_lot_skips` at `25w` vs only `12` at `50w`, giving `50w` a natural **`+1.02%/yr` CAGR and `+3.68%` MaxDD advantage (`+19.29%`, MDD `-26.72%`, Calmar `0.72`)**! And `最低5元` vs `免5` differs by `< 0.12%/yr` on `C1`/`C2` (`K=10..15`, `¥16k–¥50k` ticket size).

---

## 5. `3x3` Parameter Plateau & Year-by-Year (`2020..2026`) Net Return Breakdown

### 5.1 `3x3` Parameter Neighborhood Plateau (`C1_PureRule_Dual20_3y`, `25w`, `最低5元`, `1x = 30bps`)
Varying `top_m_industries ∈ {25, 40, 60}` x `(top_k, hold_buffer) ∈ {(13, 110), (15, 128), (19, 162)}` around the IS-selected center (`M=40, K=15`):

| `top_m_industries` \ `(top_k, hold_buffer)` | `K = 13` (`B = 110`) | `K = 15` (`B = 128`) | `K = 19` (`B = 162`) |
| :--- | :---: | :---: | :---: |
| **`M = 25` Industries** (Tight Mainline) | IS `+41.88%` \| **OOS `+11.45%`** (Sh `0.49`) \| 7y `+24.33%` | IS `+40.04%` \| **OOS `+11.43%`** (Sh `0.49`) \| 7y `+23.61%` | IS `+39.25%` \| **OOS `+15.24%`** (Sh `0.58`) \| 7y `+25.68%` |
| **`M = 40` Industries** *(IS-Selected Center)* | IS `+44.50%` \| **OOS `+14.08%`** (Sh `0.55`) \| 7y `+26.80%` | IS **`+54.96%`** \| **OOS `+11.02%`** (Sh `0.48`) \| 7y **`+28.70%`** | IS `+42.14%` \| **OOS `+13.78%`** (Sh `0.55`) \| 7y `+25.76%` |
| **`M = 60` Industries** (Broad Mainline) | IS `+44.11%` \| **OOS `+20.95%`** (Sh `0.71`) \| 7y `+31.03%` | IS `+45.16%` \| **OOS `+21.89%`** (Sh `0.74`) \| 7y **`+32.02%`** | IS `+45.01%` \| **OOS `+21.49%`** (Sh `0.74`) \| 7y `+31.71%` |

- **`9 / 9` cells are profitable across IS (`+39.25%..+54.96%`), Pure OOS (`+11.02%..+21.89%`), and Full 7y (`+23.61%..+32.02%`)**! Moreover, strict IS discipline picked `M=40` (`OOS +11.90%`), deliberately **not** cherry-picking `M=60` (`OOS +21.89%`, `7y +32.02%`).

### 5.2 Calendar Year-by-Year Net Return & MaxDD Breakdown (`25w`, `最低5元`, `1x = 30bps`)

| Calendar Year | Period | `C1_PureRule_Dual20_3y` (`Untimed`) | `C2_ColabML_Dual20_3y` (`Untimed`) | `C2_ColabML_Dual20_3y` (`GoldNasdaq`) | `C3_STAR_K6_Catalyst` (`GoldNasdaq`, `25w` / `50w`) | `C1_PureRule_ExMicro` (`0%` Bot800) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`2020`** | IS | **`+101.87%`** *(MDD `-18.4%`)* | **`+80.26%`** *(MDD `-14.5%`)* | `+11.90%` *(MDD `-28.5%`)* | — | `+3.94%` *(MDD `-17.6%`)* |
| **`2021`** | IS | **`+56.07%`** *(MDD `-14.6%`)* | **`+41.35%`** *(MDD `-14.9%`)* | `+19.49%` *(MDD `-19.5%`)* | — | **`+54.96%`** *(MDD `-12.9%`)* |
| **`2022`** | IS | **`+16.43%`** *(MDD `-20.1%`)* | **`+10.11%`** *(MDD `-26.9%`)* | `+6.90%` *(MDD `-23.5%`)* | — | `-2.28%` *(MDD `-29.7%`)* |
| **`2023`** | **Pure OOS** | **`+28.92%`** *(MDD `-10.8%`)* | **`+29.77%`** *(MDD `-12.9%`)* | **`+13.72%`** *(MDD `-13.6%`)* | `-5.92%` / `-4.08%` *(MDD `-23.5%`)* | `+4.17%` *(MDD `-17.6%`)* |
| **`2024`** | **Pure OOS** | `-15.12%` *(MDD `-46.5%`)* | `-9.25%` *(MDD `-46.1%`)* | **`+7.98%`** *(MDD **`-21.9%`**)* | **`+16.80%` / `+18.73%`** *(MDD `-27.5%`)* | `-1.31%` *(MDD `-38.3%`)* |
| **`2025`** | **Pure OOS** | **`+72.31%`** *(MDD `-20.6%`)* | **`+86.86%`** *(MDD `-22.8%`)* | **`+61.92%`** *(MDD `-21.7%`)* | **`+34.57%` / `+36.63%`** *(MDD `-20.2%`)* | **`+33.18%`** *(MDD `-14.7%`)* |
| **`2026`** *(to 12-14)* | **Pure OOS** | `-16.68%` *(MDD `-38.8%`)* | `-17.48%` *(MDD `-38.4%`)* | `-9.95%` *(MDD `-30.2%`)* | **`+26.73%` / `+25.60%`** *(MDD `-26.7%`)* | `+0.11%` *(MDD `-23.8%`)* |

> **Complementary Regime Behavior Across Years**: Notice how `C2_ColabML_Dual20_3y` (`2023: +29.77%`, `2025: +86.86%`) and `C3_STAR_K6_Catalyst` (`2024: +16.80%`, `2025: +34.57%`, **`2026: +26.73%`**) peak in different tech/growth sub-cycles!

---

## 6. Hithink Financial-API & `xtdata` New Data Asset Quantification (`Tracks H1 & H2`)

### 6.1 `Track H1` — Hithink 5-Year Official `320` THS Industry Indices vs `86` PIT `yjbb` Industries (`2022–2026`)
- **Survivor-Bias Discovery & Fix**: Auditing Hithink's static `/api/a-share-index/catalog/ths-stock-list` (`tag=industry`) against our 5,464-stock PIT universe revealed that **5,221 active stocks map cleanly, while `243` delisted A-shares are absent from static 2026 THS constituent endpoints**! Backfilling those `243` delisted stocks via causal PIT `yjbb` `所处行业` (`NOTICE_DATE < T`) eliminated 100% of delisted-stock omission while preserving fine-grained `320`-industry momentum (`mom5 + mom20 + amount_share_surge`).
- **Controlled `2022–2023` IS -> `2024–2026` Pure OOS Comparison** (`25w`, `最低5元`, `1x = 30bps`):
  - `86` PIT `yjbb` Industries: IS (`2022–2023`) `+17.87%` -> **Pure OOS (`2024–2026`) `+7.53%` CAGR** (`Total +22.82%`, `Sharpe 0.38`, `2025: +67.07%`).
  - **`320` Hithink Official THS Industries** (+ PIT delisted backfill): IS (`2022–2023`) `+17.33%` (`MDD -24.20%` vs `-26.35%`) -> **Pure OOS (`2024–2026`) `+9.13%` CAGR (`+1.60%/yr` OOS lift, `Total +28.04%` vs `+22.82%`, `Sharpe 0.42`, `2025: +71.50%`)**! Fine-grained 320-industry mainline gating (`光学光电子`, `半导体设备`, `消费电子`, `IT服务`) sharpens sector-resonance precision once survivor bias is patched.

### 6.2 `Track H2` — Hithink Special-Data `seal_rate` Verification & `09:25` Morning Call-Auction Filtering
1. **`242`-Day Official `seal_rate` Cross-Verification (`2025-12-15..2026-12-14`)**:
   - Comparing our 7-year derived physical `1 - fried_rate_1d` (`raw_high >= prev_raw_close*(1+lim_pct-0.002)` & `~limit_up_close`) against Hithink's official `/api/a-share/special-data/limit-up-statistics` `seal_rate` across `242` trading days yields **Pearson `r = 0.9577`** (`MAD = 6.24%`), validating our 7-year causal `炸板率` sentiment thermometer!
2. **`09:25` Call-Auction Timestamp Audit & `09:25 -> 09:35` Entry Test (`58,080` Auction Events)**:
   - Audited `58,080` rows of `/api/a-share/special-data/call-auction-opportunities` (`2025.12–2026.12`) and `4,205` rows of `call-auction-anomaly-benchmark` (`2024–2026`): **`99.92%` carry `warn_timestamp <= 09:25:05` CST** (`09:20–09:25` auction match), confirming strict pre-open causality before `09:30`/`09:35` continuous trading.
   - **Empirical Impact on Weekly Low-Turnover Mainline Strategies (`C1`)**: Filtering out bearish `09:25` auction warnings (`竞价跌停/大幅低开/炸板预期`) and entering at `09:35` (`+10bp` extra buy slippage) changes `2025.12–2026.12` return by `-0.31%` (same slip) / `-1.39%` (`+10bp` slip) and `2024–2026` 3-year CAGR by `-1.06%/yr` (`+5.74% -> +4.68%`). **Honest Takeaway**: Because `C1`/`C2` explicitly *avoid* high-turnover limit-up blow-off stocks (`turn_20 <= 80% pct`, `roc_1 <= +14.5%`), they almost never buy into retail auction traps (`limit_up_skips = 0..2`), so delaying entry from `09:25` open match to `09:35` pays extra spread without offsetting filter gain. `09:25` auction signals belong specifically to short-horizon (`1–2d`) limit-board strategies, not weekly mainline catalyst holdings.
3. **960-Notice Publish Timestamp Audit & Windows MiniQMT `xtdata` 5m Audit**:
   - Audited `960` Hithink `/api/news/notice/list` earnings notices across `24` representative leaders (`hithink_notice_timestamp_audit.json`): enforcing strict `NOTICE_DATE < trade_date` (first trading day strictly *after* notice date) guarantees **100% zero look-ahead** across both early-morning (`00:00–09:14`) and after-close releases.
   - Audited Windows MiniQMT `xtdata` (`win-gpu` `/mnt/d/DFZQxtqmt_client_test_win64/userdata_mini/datadir/`): confirmed only `86400` (`1d`) bars are cached locally (`0` pre-cached historical 5m stock bars, and `xtdata` omits/zeros delisted stocks); left `qmt_bridge` untouched.

---

## 7. Cross-Pillar Orthogonality & Gatekeeper Verification Summary

### 7.1 Pure OOS (`2023–2026`) Daily Return Correlation Matrix vs Existing Pillars
For `@t0-multi` multi-pillar portfolio synthesis, we export **three standardized regime variants** (`pure_equity_untimed`, `thermometer_purecash`, `thermometer_goldnasdaq`) for every track (`68` total `.parquet` files in `/Users/lee/.qlib/cn_limit_lab_cache/catalyst/`, zero NaNs, exact `(1+ret).cumprod() == nav`):

| Exported Catalyst Track (`25w`, `1x = 30bps`) | OOS CAGR | OOS MaxDD | OOS Sharpe | Corr vs `Bot400_EW` | Corr vs `SmallCap V2` | Corr vs `STAR V4` | Corr vs `CSI300 V3` | Corr vs `SH000300` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`C3_STAR_K6_Catalyst_thermometer_goldnasdaq`** | **`+18.27%`** *(`50w: +19.29%`)* | **`-30.40%`** *(`-26.72%`)* | **`0.69`** *(`0.72`)* | **`0.580`** | **`0.598`** | `0.493` | **`0.465`** | `0.524` |
| **`C2_ColabML_Dual20_3y_thermometer_goldnasdaq`** | **`+16.61%`** *(`50w: +16.72%`)* | **`-30.17%`** *(`-30.09%`)* | **`0.68`** | **`0.663`** | **`0.679`** | **`0.414`** | **`0.383`** | **`0.462`** |
| **`C2_ColabML_Dual20_3y_thermometer_purecash`** | `+13.06%` | **`-25.65%`** | `0.59` | `0.690` | `0.710` | `0.427` | `0.370` | `0.470` |
| **`C2_ColabML_Dual20_3y_pure_equity_untimed`** | **`+16.15%`** *(7y `+27.61%`)* | `-46.07%` | `0.60` | `0.941` | `0.846` | **`0.372`** | **`0.447`** | `0.515` |
| **`C1_PureRule_Dual20_3y_pure_equity_untimed`** | `+11.90%` *(7y **`+29.98%`**)* | `-46.49%` | `0.50` | `0.958` | `0.850` | **`0.373`** | **`0.455`** | `0.529` |
| **`C1_PureRule_ExMicro_thermometer_goldnasdaq`** | `+5.63%` *(`50w: +6.69%`)* | **`-26.62%`** | `0.35` *(`0.40`)* | **`0.640`** | **`0.636`** | `0.447` | `0.400` | `0.512` |

### 7.2 `@verifier` 6-Gatekeeper Compliance Checklist
1. **Zero Look-Ahead / Strict PIT**:
   - `pit_audit`: `7,565,712` populated PIT financial cells, **`0` same-day/future notice leaks**, **`0` report-after-notice violations**; `(Q - 1yr)` YoY comparisons look strictly backward; chronological industry ID assignment guarantees `0.0` truncation drift.
   - `0` backward application of static 2026 `cn_concept` lists; Hithink `320`-industry (`2022–2026`) and `09:25` auction (`2024–2026` / `2025.12–2026.12`) evaluated strictly on verified timestamp windows with `243` delisted stocks backfilled via PIT `yjbb`.
   - Colab L4 14-fold expanding ML enforces **`12–14` trading-day purge gaps** on every `train->valid` and `valid->test` split (`catalyst_colab_metrics.json`).
2. **Bit-for-Bit `2024-06-28` Truncation Invariance (`Stage 7`)**:
   - Truncating raw panels + `yjbb` filings + ETF bars + OOF table at `max_date = "2024-06-28"` and rebuilding `CatalystStore -> FeatureWorkspace -> Signals -> Lot Backtest` from scratch yields **`c1_purerule_max_abs_nav_diff = 0.0`**, **`primary_champion_max_abs_nav_diff = 0.0`**, and **`primary_champion_max_abs_npos_diff = 0`** across all `1,087` trading days (`2020-01-02..2024-06-28`).
3. **Exact Execution Realism & `2x` Slippage Survival**:
   - `25w` & `50w` integer lots (`100sh` Main/ChiNext/ETF, `200+1sh` STAR), `T+1` lock, open limit-up/down locks, `最低5元` & `免5` + `5bp` stock sell stamp (`0` ETF), `2x (60bps)` positive on both `C1_PureRule_Dual20_3y` (`+7.97%` OOS / `+25.60%` 7y), `C2_ColabML_Dual20_3y` (`+10.51%` OOS / `+21.24%` 7y), and `C3_STAR_K6_Catalyst` (`+10.85%..+12.34%` OOS).
4. **Reproducible Code & Artifact Manifest**:
   - Code (`cn_limit_lab/catalyst/`): `catalyst_engine.py`, `fetch_hithink_assets.py`, `build_catalyst_colab_dataset.py`, `train_catalyst_colab.py`, `run_catalyst_on_colab.py`, `run_catalyst_experiments.py`, `evaluate_catalyst_final.py`.
   - Standardized Cache (`/Users/lee/.qlib/cn_limit_lab_cache/catalyst/`): `catalyst_final_summary.json`, `catalyst_colab_metrics.json`, `pred_catalyst_colab_oof.parquet`, `hithink/*.parquet`, and `68` standardized `nav_*.parquet` curves (`0` leaked keys/tokens/URLs anywhere).


---

## 8. Stage 2 `cn_data_hub` v2 Convergence & Single-Column Swap Attribution (`hub_v2_loader.py`)

Following `@verifier` Gatekeeper PASS (`#49`), `cn_limit_lab/catalyst/hub_v2_loader.py` and `verify_hub_v2_parity.py` converge `CatalystStore` 100% onto `/Users/lee/.qlib/hub_v2` via `cn_data_hub.v2.query.HubStore` (`5.60s` full load vs `28.38s` legacy — `5.1x` faster; audit JSON: `/Users/lee/.qlib/cn_limit_lab_cache/catalyst/hub_v2_parity_audit.json`):

1. **Column-Level Parity (`1,928 x 5,464`, `8,879,058` Active Cells / `10,534,592` Total Cells)**:
   - All 11 equity price/volume/MV/listing panels (`raw_open/high/low/close, adj_open/close, vol_shares, amount_yuan, turn_pct, circ_mv, listed_days`): **`max_abs_diff = 0.0`, `active_nan_mismatch = 0`**.
   - All 8 boolean execution & delisting-risk masks (`is_st, exact_pit_fin_risk, limit_up/down_close, limit_up/down_open, touched_limit_up, limit_break_close`): **`0` mismatches across all `84.3M` cells**.
   - `industry_id` mapped via `industry_dict.json` (`128` PIT industries): **`100.0000%` exact name match (`0` mismatches across `8,626,700` cells)**.
   - `fg_pit_fundamental` (`strict first_notice_ts < trade_date`): `pit_ep`, `pit_roe_val`, `pit_roe_chg` have **`pearson_corr = 1.000000` and `mean_abs_diff = 0.0`** on overlapping cells, while `hub_v2` populates **`+1,143,456` additional `pit_roe_chg` stock-days** (`7,139,397` vs `5,995,941`).
2. **Controlled Single-Group Swap Attribution (`25w_min5_1xslip`)**:
   - **Hub Equities + Hub Limits + Hub `exact_pit_fin_risk` + Hub Benchmarks**: **`max_abs_nav_rmb_diff = 0.000000 RMB`** (`0` trade diff) on BOTH **`C1_PureRule_Dual20_3y`** AND **`C3_STAR_K6_Catalyst`**.
   - **Hub `industry_id` (`industry_map`)**: **`max_abs_nav_rmb_diff = 0.000000 RMB`** (`0` trade diff) on **`C1_PureRule_Dual20_3y`**.
   - **Hub `etfs` (`SH518880 / SH513100 / SH511010 / SZ159915`)**: **`max_abs_nav_rmb_diff = 107.30 RMB` (`3.34 bps`)**, **`OOS Δ = 0.00%` (`+18.27% == +18.27%`), `trade_diff = 0`** on **`C3_STAR_K6_Catalyst`**.
   - **Hub Gold `fg_pit_fundamental` (`pit_roe_chg` +1.14M coverage lift)**: **lifts Pure OOS CAGR on BOTH tracks**:
     - **`C1_PureRule_Dual20_3y` (`Hub Silver+GoldPIT`)**: Pure OOS rises **`+11.90% -> +14.43%` (`+2.53%/yr`)** at `25w min5 1x` (`+11.89% -> +14.53%` at `50w mian5 1x`; `2x` slip **`+7.97% -> +10.43%`** at `25w`, **`+8.02% -> +10.52%`** at `50w`), `7y = +27.95%..+28.05%`.
     - **`C3_STAR_K6_Catalyst_GoldNasdaq` (`Hub Silver+GoldPIT+ETFs`)**: Pure OOS rises **`+18.27% -> +20.14%` (`+1.87%/yr`)** at `25w min5 1x` (`+19.31% -> +20.03%` at `50w mian5 1x`; `2x` slip **`+10.85% -> +12.61%`** at `25w`, **`+12.36% -> +12.72%`** at `50w`).
   - **Hub Gold `fg_micro_daily.upper_shadow_1d` definitional note**: Hub Gold defines `upper_shadow_1d = (H - max(O,C)) / (H - L)` (candle-range fraction `[0, 1]`) vs `C1`'s price-normalized `(H - max(O,C)) / C` (`[0, 0.25]`), accounting for `-1.31%` OOS / `-3.59%` 7y if substituted directly (`C1_Hub_FullGoldMicro` `+10.32%` OOS / `+24.19%` 7y). Computing price-normalized upper shadow directly from Hub Silver OHLC (`use_hub_gold_micro=False`) preserves exact price-ratio semantics while reading 100% from `HubStore`.
3. **`2024-06-28` Truncation Invariance Directly Through `HubStore`**:
   - `load_catalyst_store_from_hub(truncate_end_date="2024-06-28")` across `1,087` pre-cut trading days: **`max_abs_nav_rmb_diff = 0.0`** on both `C1_Hub_Silver+GoldPIT` and `C1_Hub_FullGoldMicro` (`passed_bit_for_bit = True`).
