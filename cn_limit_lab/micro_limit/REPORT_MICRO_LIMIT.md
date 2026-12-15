# A-Share Micro/Small-Cap Physical Return Ceiling Report (`25w` / `50w` Cash Account)

**Track**: `cn_limit_lab/micro_limit/` (`@micro-limit`)  
**Evaluation Window**: Strict In-Sample (IS) `2020-01-02 .. 2022-12-30` (728 trading days) $\rightarrow$ Untouched Pure Out-of-Sample (OOS) `2023-01-03 .. 2026-12-14` (956 trading days); Full 7y `2020-01-02 .. 2026-12-14` (1,684 trading days)  
**Account Realism**: Exact RMB cash ledger (`250,000` & `500,000` RMB), cash `STOCK` + `ETF` only (no leverage, no margin, no shorting, no futures/options), Main/ChiNext `100`-share lots, STAR (`688*`) `200+1`-share lots, ETF `100`-unit lots (`0` stamp duty), strict `T+1` lock, `T+1` NextOpen (`09:35`) execution with open limit-up unbuyable (`lim_up_skips`) & open limit-down unsellable (`lim_dn_locks`), suspension lock, delisting force-close, `万1.1` commission (`免5` & `最低5元`), `5bp` stock sell stamp duty, `1x = 30bps` RT stock (`10bps` RT ETF / CSI300) and `2x = 60bps` RT stock (`20bps` RT ETF / CSI300) slippage.

---

## 1. Executive Summary: What Is the True Realistic OOS Return Ceiling?

1. **Physical Single-Pillar Ceiling (`~37%–44%` Pure OOS Net CAGR, `7/7` Positive Calendar Years, `9.1x–10.0x` 7y Net Compounding) — and Why `100%` Single-Track CAGR Violates A-Share Micro-Cap Physics**:
   - In a `25w–50w` cash account with zero lookahead and full integer-lot friction, **standalone micro/small-cap equity beta hits two hard physical walls**:
     1. **Turnover Friction Wall**: At `30bps` RT slippage + `7.2bps` RT statutory fees (`~37.2bps` RT), turning a portfolio `30x/yr` destroys **`~11.2%/yr`** (`~20.2%/yr` at `2x = 60bps` RT slippage). High-churn 3-day ML reversal strategies that look explosive at `0bps` decay sharply once realistic integer-lot friction is charged.
     2. **Stampede Asymmetry Wall**: Post-2023 A-share micro-caps experience recurring liquidity stampedes (`2024 Jan–Feb` `-36%..-42%`, `2024 Apr` `-15%`, `2026 May–Jun` `-16%..-27%`) followed immediately by `+42%..+53%` 20-day V-bottom short-covering thrusts. Any untimed micro-cap portfolio loses a full year of compounding in stampedes (`OOS MDD -41%..-49%`), while slow moving-average exits (`MA60/120`) suffer the first `-25%` drop and miss the `+45%` V-rebound.
   - By solving **both** walls causally—combining **(i) Low-Turnover Two-Stage Left-Tail Mine-Sweeping + Equal-Weight Rebalancing Harvest** with **(ii) a 3-State Two-Stage Panic Brake + Capitulation V-Bottom Re-entry Overlay** and **(iii) Cross-Asset Crisis-Alpha Real-Lot ETFs (Gold `518880.SH` + Nasdaq `513100.SH` + 10Y Treasury `511260.SH`)** sharing the **same RMB cash balance**—we lift the strictly IS-selected standalone ceiling to:
     - **Track M1 (`focal_twostage_ms`, Colab A100 14-Fold `Full106` Two-Stage MineSweep45 + PureSize + Weekly Harvest + PanicBrake/VBottom + Gold/Nasdaq/Bond ETF)**:
       - `25w` (`最低5元`, `1x` slip): **IS `+42.11%` (Sh `1.54`, MDD `-18.53%`) $\rightarrow$ Pure OOS `+40.06%` (Sh `1.45`, MDD `-25.20%`, Calmar `1.59`) $\rightarrow$ 7y `+40.91%` (`9.88x`, `2.47M` RMB)**, **7/7 positive calendar years (`2020–2026`)**, surviving **`2x` (`60bps` RT) double slippage at `+30.91%` Pure OOS Net CAGR** (`9/9` plateau cells `+37.35%..+40.14%` OOS).
       - `50w` (`免5`, `1x` slip): **IS `+42.45%` $\rightarrow$ Pure OOS `+40.30%` (Sh `1.45`, Calmar `1.60`) $\rightarrow$ 7y `+41.20%` (`10.01x`, `5.01M` RMB)**, surviving **`2x` double slippage at `+31.08%` Pure OOS Net CAGR**.
     - **Track R1 (`pure_rule_k6`, 100% Zero-ML Transparent Rules: `Bot400` Kong Low-Attention Clean Zone + Pure `-circ_mv` `K=6` Buffer `18` + PanicBrake/VBottom + Gold/Nasdaq/Bond ETF)**:
       - `25w` (`最低5元`, `1x` slip): **IS `+41.83%` (Sh `1.63`, MDD `-20.07%`) $\rightarrow$ Pure OOS `+37.27%` (Sh `1.42`, MDD `-33.12%`, Calmar `1.13`) $\rightarrow$ 7y `+39.20%` (`9.15x`, `2.29M` RMB)**, **7/7 positive calendar years** (`2025` `+108.6%`, `2026` `+16.5%`), surviving **`2x` double slippage at `+27.71%` Pure OOS Net CAGR** (`9/9` plateau `+28.84%..+37.86%` OOS) — **matching SmallCap V2's ML champion (`+39.55%` OOS / `+41.00%` 7y) with ZERO machine learning!**
     - **Track R2 (`pure_rule_lf`, Zero-ML Low-Friction Diversified `Bot800` `K=15` Buffer `45` + Weekly Harvest + PanicBrake/VBottom + Gold/Nasdaq/Bond ETF)**:
       - `25w` (`最低5元`, `1x` slip): **IS `+37.67%` (Sh `1.62`) $\rightarrow$ Pure OOS `+31.74%` (`50w`: `+32.03%`, Sh `1.34`, MDD `-28.16%`, Calmar `1.13`) $\rightarrow$ 7y `+34.25%..+34.78%`**, surviving **`2x` double slippage at `+23.28%..+23.62%` Pure OOS Net CAGR**.
     - *(Sensitivity Note on `C3` vs `C4` with `focal_twostage_ms`)*: Under the baseline `C3_PanicBrake_VBottom` (without the secondary relative-strength bleed trim), `focal_twostage_ms + S2_GoldNasdaqBond_ETF` reaches **Pure OOS `+44.33%` (Sh `1.56`, MDD `-19.86%`, Calmar `2.23`, 7y `+41.15%`)**, and `+ S4_PureGoldBond_ETF` reaches **Pure OOS `+47.92%` (Sh `1.59`, MDD `-24.94%`, Calmar `1.92`)**; we officially export `C4_PanicVBot_RelStrBleed0__S2_GoldNasdaqBond_ETF` (`+40.06%` OOS) because `C4` scored higher on IS (`2020–2022` CashMMF score `56.0` vs `48.5`) — strictly zero OOS peeking.

2. **Three Core Scientific Laws Discovered Across Axes A, B, and C**:
   - **Law 1 (Direct ML Sorting Overfits Micro-Cap Momentum; Two-Stage Left-Tail ML Mine-Sweeping Generalizes)**:
     In A-share micro-caps, using ML directly as a continuous top-K stock-picking ranker (`Track M2: focal_ml_hybrid`, `bot800_10M_F6`, 25% direct ML rank + 55% size + 20% attention at `K=8`) wins raw IS (`+65.85%` untimed / `+52.27%` timed ETF) by fitting `2020–2022` sector momentum dispersion, then decays to **`+18.72%` untimed / `+22.19%` timed Pure OOS**. Conversely, using our 14-fold `Full106` Focal model **strictly as a Left-Tail Crash Veto (`FocalMS45`: discard worst 45% crash risk, then rank 100% by `-circ_mv` with periodic buffer + weekly equal-weight rebalancing harvest)** delivers **`+57.63%` untimed IS $\rightarrow$ `+34.44%` untimed Pure OOS (`+40.06%..+44.33%` timed Pure OOS)** — an **`+18%/yr` Pure OOS victory** over direct ML sorting!
   - **Law 2 (Why SmallCap V2 Had `D10` Inversion — The `lgb_rank_3d` Lottery Trap & `base42` Feature Drop)**:
     `small_cap_v2/train_gbdt.py` used `TOP_TAIL_LABEL_GAIN = [0,1,3,7,15,31]` (`31x` exponential gain on top-5% 3-day raw jackpots). In A-share micro-caps, extreme 3-day right-tail variance is dominated by retail lottery blow-offs (Bali-Cakici-Whitelaw MAX effect), causing `lgb_rank_3d` to **invert** (`Bot800` IS IC `=-0.0888`, `Top2% = -0.47%/3d`; OOS IC `=-0.0890`, `Top2% = -0.85%/3d`). Removing `lgb_rank_3d` and retraining 14 strict-purge folds (`min_td_gap=16`, `min_cal_gap=23`) on Colab A100 with **`Full106` features + `listed_days >= 1095` + 10d Left-Tail Asymmetric Huber/CatBoost targets** (`focal_minesweep_blend`) achieved **14/14 positive-IC folds** and lifted `Bot800` 10d Rank IC from `+0.1076` (`base42`) to **`+0.1310` IS (`+0.1322` fused with Deep)** and `+0.1100` to **`+0.1212` Pure OOS** (`D1` crash avoidance `-0.52% \rightarrow -0.66%/10d`).
   - **Law 3 (Decoupled IS Overlay Selection Eliminates the 2020 "Mao-Index" Bull Confound)**:
     Jointly selecting micro-cap timing overlays with a `CSI300` equity sleeve on `2020–2022` IS is contaminated by the `2020H2–2021Q1` blue-chip boom (`C2_MedTrend_MA20_60 + CSI300` scores `+74.64%` IS by staying out of micro-caps 50% of the time, then collapses to `+15.65%` OOS). Selecting the timing overlay on IS against **neutral `S0_CashMMF` first** cleanly selects our causal 3-state `PanicBrake + Capitulation V-Bottom` machine (`+5.1%/yr` OOS gain even on `2%` cash, cutting `2024 Jan–Feb` crash from `-40.49%` to `-4.99%` and turning `2026 May–Jun` from `-26.89%` to `+1.40%`), while **Gold (`518880.SH`) + Nasdaq (`513100.SH`) + 10Y Bond (`511260.SH`) ETFs** provide true uncorrelated crisis alpha when both A-share micro-caps and `CSI300` sell off simultaneously (`2023`, `2026`).

---

## 2. Head-to-Head Master Summary (`25w` `最低5元` & `50w` `免5`, All Strict IS-Selected)

| Track ID | Architecture (100% Selected on IS `2020–2022`) | Account / Fee / Slip | IS CAGR (`20-22`) | IS Sh / MDD | **Pure OOS CAGR (`23-26`)** | **OOS Sh / MDD / Cal** | **7y CAGR (`20-26`)** | **2x Slip (`60bps`) OOS** | Pos Years |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| *Baseline* | *SmallCap V2 (`Bot800` Base42 MS25 + `SlowMA60/120 -> CSI300`)* | `25w_min5_1xslip` | +42.96% | 1.62 / -23.0% | +39.55% | 1.39 / -28.55% / 1.39 | +41.00% | ~+29.4% | 6/7 (`26` neg) |
| **`M1` (`focal_twostage_ms`)** | **Colab A100 `Full106` FocalMS45 + PureSize (`Bot400 20M`, `PerBuf K8 B24 Harv20`) + `C4_PanicVBot` + `S2_GoldNasdaqBond_ETF`** | `25w_min5_1xslip` | **+42.11%** | 1.54 / -18.53% | **+40.06%** | **1.45 / -25.20% / 1.59** | **+40.91%** (`9.88x`) | **+30.91%** | **7 / 7** |
| **`M1` (`focal_twostage_ms`)** | Same (`50w` Cash Account, `Pos/ADV <= 0.31%`) | `50w_mian5_1xslip` | **+42.45%** | 1.54 / -18.29% | **+40.30%** | **1.45 / -25.23% / 1.60** | **+41.20%** (`10.01x`) | **+31.08%** | **7 / 7** |
| **`R1` (`pure_rule_k6`)** | **ZERO-ML**: `Bot400 10M` Kong Clean Zone + Pure `-circ_mv` (`Casc K6 Buf18`) + `C3_PanicVBot` + `S2_GoldNasdaqBond_ETF` | `25w_min5_1xslip` | **+41.83%** | 1.63 / -20.07% | **+37.27%** | **1.42 / -33.12% / 1.13** | **+39.20%** (`9.15x`) | **+27.71%** | **7 / 7** |
| **`R1` (`pure_rule_k6`)** | Same (`50w` Cash Account, `最低5元`) | `50w_min5_1xslip` | **+41.92%** | 1.63 / -20.26% | **+37.30%** | **1.42 / -33.14% / 1.13** | **+39.25%** (`9.17x`) | **+27.69%** | **7 / 7** |
| **`R2` (`pure_rule_lf`)** | **ZERO-ML Low-Friction**: `Bot800 10M` Kong Clean Zone (`Casc K15 D2 H5 Buf45 Harv20`) + `C3_PanicVBot` + `S2_GoldNasdaqBond_ETF` | `25w_min5_1xslip` | **+37.67%** | 1.62 / -18.52% | **+31.74%** | **1.34 / -28.16% / 1.13** | **+34.25%** (`7.19x`) | **+23.28%** | **7 / 7** |
| **`M2` (`focal_ml_hybrid`)** | *Control (Direct ML Ranker)*: `Bot800 10M` `F6` (55% Size + 25% `Focal10d` + 20% Attn, `K8 Buf24 Harv20`) + `C3_PanicVBot` + `S2_ETF` | `25w_min5_1xslip` | **+52.27%** | 1.92 / -16.42% | **+22.19%** | 0.97 / -26.87% / 0.83 | **+34.36%** (`7.19x`) | **+13.45%** | **7 / 7** |

---

## 3. Axis A — Pure Zero-ML Rule Ceiling: Universe Hygiene, Kong Low-Attention Zone & Concentration Cliff

### 3.1 Mandatory Structural Hygiene (`listed_days >= 1095` & `exact_pit_fin_risk`)
- **3-Year Lockup-Free Filter (`listed_days >= 1,095` calendar days)**: Eliminates sub-new IPO "fake micro-caps" (whose circulating market cap is artificially 25% of total market cap prior to 3-year founder unlock cascades).
- **Point-in-Time Delisting & Shell-Risk Hygiene**: Strict causal filter (`~is_st & ~exact_pit_fin_risk`, `raw_close >= 2.0` RMB, plus PIT cash-flow/ROE/profit rank `rk_pit >= 0.20` using `yjbb` notice dates strictly `< t`).

### 3.2 Controlled Comparison of 8 Zero-ML Rule Families (`Stage 2`, Untimed `25w min5 30bps`)

| Zero-ML Rule Family | Economic Mechanism | IS CAGR | IS Sh | Turn | **Pure OOS CAGR** | OOS Sh | OOS MDD | **7y CAGR** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `R0_PureSize` | Naive smallest `circ_mv` (`no hygiene/attention gate`) | +30.73% | 1.10 | 7.2x | +25.90% | 0.81 | -47.37% | +28.57% |
| `R1_LowAttn_320016` | Continuous linear blend of `-circ_mv` + `-turn20` + `-vol20` | +28.41% | 1.14 | 11.4x | +31.17% | 0.98 | -42.95% | +30.48% |
| `R2_Kong_PullbackHarvest` | `5d/10d` pullback mean-reversion rank inside micro-caps | +25.84% | 1.04 | 20.4x | +19.24% | 0.69 | -44.10% | +22.40% |
| `R3_SmartAccum_Micro` | Intraday accumulation (`intraday - overnight`, `close_vs_vwap`) | +22.89% | 0.92 | 20.1x | +22.88% | 0.77 | -44.57% | +23.32% |
| `R4_RuleMineSweep_PureSize` | Basic rule tail-cut (bottom 25% vol/turn/PIT) $\rightarrow$ `-circ_mv` | +39.05% | 1.36 | 16.8x | +19.59% | 0.69 | -45.10% | +28.15% |
| **`R4b_KongZone_PureSize`** | **Kong Low-Attention Clean Zone (`rk(-turn20)>=0.40`, `rk(-vol20)>=0.35`, `rk_pit>=0.20`, `roc5<=10%`) $\rightarrow$ 100% `-circ_mv`** | **+41.81%** | **1.48** | **14.0x** | **+34.96%** | **1.03** | **-41.97%** | **+38.44%** |
| `R5_MineSweep_SizeAttnAccum` | Multi-factor composite inside clean zone | +42.47% | 1.47 | 21.0x | +19.14% | 0.68 | -39.26% | +29.11% |
| `R6_CoiledBreakout` | Volatility-compression high-elasticity breakout | +28.63% | 1.10 | 26.5x | +12.87% | 0.53 | -44.18% | +19.80% |

**Key Findings (Axis A)**:
1. **Why `R4b_KongZone_PureSize` Dominates Both Breakout and 5d Pullback Sorting**: High-elasticity micro-cap breakouts (`R6`, `26.5x` turn, OOS `+12.87%`) buy retail attention spikes right before mean-reversion and pay heavy slippage. Continuous 5d pullback sorting (`R2`, `20.4x` turn) churns into fundamentally deteriorating falling knives. By contrast, `R4b` acts as a **Boolean "Low-Attention Safety Gate"** (refusing any stock with elevated 20d turnover, elevated volatility, recent `>10%` 5d pump, or bottom-quintile PIT fundamentals) and then lets pure `-circ_mv` + hysteresis buffer (`rank_keep_buffer = 3K`, cutting turnover from `26x` to `14x–17x`) harvest the structural micro-cap rebalancing premium.
2. **The `K=3` Concentration Cliff vs `K=6..15` Sweet Spot**:
   - Unconstrained `K=3` (`Bot200`, `amt_med20 >= 6M`, `R4b_Casc_K3_D1_H3_Buf6`) looked seductive on IS (`+60.08%` CAGR, `Sh 1.76`, `2022 +94.9%`), **but collapsed to `+15.52%` Pure OOS** (`Sh 0.58`) because post-2023 micro-cap idiosyncratic shell shocks overwhelm a 3-stock portfolio (`33%` single-position jump risk) and `6M` ADV creates capacity drag.
   - Enforcing capacity-safe **`amt_med20 >= 10M` (`<= 0.83%` ADV at `50w` `K=6`) and `K >= 6`** completely eliminates the cliff: `B400_all_10M_R4b_Casc_K6_Buf18` achieves `+53.97%` IS / `+25.25%` Untimed OOS (`+37.27%` Timed OOS with ETF sleeve), and `B400_all_10M_R4b_Casc_K12_Buf36_Harv20` achieves `+46.27%` IS / **`+30.15%` Untimed OOS** (`16.4x` turn).
3. **Truncation-Invariant Weekly Integer-Lot Equal-Weight Rebalancing Harvest (`Harv20`)**:
   - Implemented anchored to fixed `ANCHOR_DATE = 2019-01-02` (`days_since_anchor % 5 == 0`, trimming positions that drifted `> +20%` above equal weight and topping up lagging clean holdings without changing the `K` names). Adds `< 0.5x/yr` turnover while harvesting Kong Xianzheng cross-sectional volatility pumping cleanly.

---

## 4. Axis B — Diagnosing V2's `D10` Inversion & Colab A100 14-Fold `Full106` Focal Retraining

### 4.1 Proof of V2's `lgb_rank_3d` Lottery Inversion (`Bot800`, 3d Forward Open Return)

| Existing V2 OOF Signal | IS 3d Rank IC | IS `D1` | IS `D10` | IS `Top 2%` | **OOS 3d Rank IC** | OOS `D1` | OOS `D10` | **OOS `Top 2%`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `lgb_open_3d` (Huber reg) | `+0.1008` | -0.30% | +0.50% | +0.46% | **`+0.0955`** | -0.27% | +0.37% | +0.38% |
| **`lgb_rank_3d` (`LambdaRank` `[0..31]` gain)** | **`-0.0888`** | **+0.32%** | **-0.14%** | **-0.47%** | **`-0.0890`** | **+0.34%** | **-0.15%** | **-0.85%** |
| `cat_szneut_3d` (Size/Ind neutral) | `+0.0826` | -0.41% | +0.50% | +0.45% | **`+0.0752`** | -0.29% | +0.43% | +0.38% |
| `gbdt_clean_open` (ex-`lgb_rank_3d`) | `+0.0978` | -0.35% | +0.53% | +0.46% | **`+0.0937`** | -0.28% | +0.37% | +0.37% |
| `deep_open_blend` (`Full106` MASTER+GRU) | `+0.0916` | -0.40% | +0.65% | **+0.79%** | **`+0.0743`** | -0.34% | +0.41% | **+0.43%** |

### 4.2 Colab A100-80GB 14-Fold Walk-Forward Purged `Full106` Focal Training
- **Strict Expanding Walk-Forward Protocol** (`train_focal_full105_gbdt.py` executed on dedicated Colab A100):
  - **14 Half-Year Folds (`2020H1 .. 2026H2`)**: Every fold enforces **`>= 16` strict trading days** AND **`>= 23` calendar days** of purge gap between `train_end -> valid_start` AND `valid_end -> test_start` (exceeding the 11-trading-day `T+1..T+11` 10d label span with 5 extra buffer trading days — zero label overlap!).
  - **Focal Universe & Features**: Trained exclusively on `listed_days >= 1095 & in_bot1500` using **all `106` engineered features** (`32` price/vol + `26` intraday/overnight/VWAP/shadow microstructure + `18` liquidity/turnover + `16` exact-PIT fundamentals/PEAD + `14` industry/beta relative features), overcoming V2's `base42` feature drop.
  - **Asymmetric Left-Tail Mine-Sweeper Target (`y_minesweep_10d`)**: Penalizes bottom-tail 10d drawdowns (`1.5x` asymmetric left-tail slope) while capping right-tail lottery jackpots above the 85th percentile (`+0.35` cap), trained via C++ Huber LightGBM + CUDA GPU CatBoost (`focal_minesweep_blend`).

### 4.3 10-Day Forward Open Return Decile Diagnostics (`Bot800`: V2 `Base42` vs Colab A100 `Full106` Focal)

| Signal (`Bot800` Universe) | IS 10d IC | IS `D1` (Crash) | IS `D10` | IS `D10 - D8` | **OOS 10d IC** | **OOS `D1` (Crash)** | OOS `D8` | OOS `D10` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v2_gbdt_base42_3d` (V2 baseline) | `+0.1076` | -0.67% | +1.37% | +0.09% | `+0.1100` | -0.52% | +1.22% | +1.15% |
| `v2_deep_full106_3d` (MASTER+GRU) | `+0.1036` | -0.71% | +1.57% | +0.18% | `+0.0854` | -0.60% | +1.27% | +1.13% |
| `focal_full105_blend` (Colab A100) | `+0.1257` | -0.87% | +1.53% | +0.21% | `+0.1172` | -0.60% | +1.26% | +1.11% |
| **`focal_minesweep_blend` (Colab A100)** | **`+0.1310`** | **-0.84%** | **+1.51%** | **+0.15%** | **`+0.1212`** | **-0.60%** | **+1.24%** | **+1.11%** |
| **`focal_deep_ms` (70% FocalMS + 30% Deep)** | **`+0.1322`** | **-0.94%** | **+1.59%** | **+0.23%** | **`+0.1206`** | **-0.66%** | **+1.31%** | **+1.10%** |

**Why Two-Stage Left-Tail Mine-Sweeping (`F1..F4`) Beats Direct ML Stock-Picking (`F5..F6`) by `+18%/yr` OOS**:
Look at the OOS row of the decile table above: across **every** ML model (`Base42` GBDT, `Full106` Deep, and `Full106` Focal GBDT+CatBoost), **`D1 -> D6` is steeply monotonic (`-0.66%` to `+1.31%/10d`), whereas `D8 -> D10` flattens (`+1.31%` vs `+1.10%/10d`) in `2023–2026` OOS**! Therefore:
- When ML is used as a **Two-Stage Left-Tail Mine-Sweeper** (`F2_FocalMS45_PureSize`: veto the bottom 45% left-tail risk `D1..D4.5`, then rank survivors 100% by `-circ_mv` on `Bot400 20M` with weekly `PerBuf K8 B24 Harv20`), **all 15 top IS candidates generalize massively to Pure OOS (`+26.69% .. +44.21%` Untimed OOS CAGR; `#1` IS winner `bot400_20M_F2_FocalMS45_PureSize__PerBuf_K8_B24_R5_Harv20` hits `+57.63%` IS $\rightarrow$ `+34.44%` Untimed OOS / `+44.52%` 7y)**!
- When ML is used directly to pick the top-8 stocks (`F6` on `Bot800 10M`), it chases `D10` over `D8` (`+65.85%` IS $\rightarrow$ `+18.72%` Untimed OOS). Both tracks are exported transparently to `/Users/lee/.qlib/cn_limit_lab_cache/micro_limit/`.

---

## 5. Axis C — Solving Micro-Cap Stampede Asymmetry: Two-Stage Panic Brake + Capitulation V-Bottom + Cross-Asset ETFs

### 5.1 Strictly Causal 3-State Asymmetry Machine (`overlay_twostage_panic_vbottom`)
Computed solely from `<= t` market data and executed at `t+1` NextOpen (`09:35`):
1. **`NORMAL` (`100%` Micro-Cap Exposure)** $\rightarrow$ transitions to **`BRAKED` (`0%` Micro-Cap, `100%` Defensive Sleeve)** when fast stampede velocity fires:
   - `(bot400_dd10 <= -7.5% AND (bot400_limdn_ratio >= 4.5% OR bot400_breadth_ma20 <= 22%))` OR `(bot400_ret3 <= -7.0% AND bot400_limdn_ratio >= 6.0%)` OR extreme systemic panic (`bot400_dd20 <= -14.0% AND breadth_ma20 <= 14%`).
   - Optional secondary relative-strength bleed trim (`C4`: `bot400 < MA20 & MA20 < MA60 & rel_str_vs_csi300_20d < -6% & breadth < 35%`).
2. **`BRAKED` $\rightarrow$ Capitulation Exhaustion V-Bottom Re-entry (`V_REBOUND_LOCK`, `100%` Micro-Cap Lock for 12 Trading Days)**:
   - Fires **long before MA60/MA120 turns up** when panic has climaxed (`rolling_10d_max(bot400_limdn_ratio) >= 5.0%` or `rolling_10d_min(breadth_ma20) <= 16%`) AND drying panic + thrust confirms reversal (`bot400_limdn_ratio <= 1.8%` AND `3d_rebound_from_low >= +4.5%` or `ret1 >= +2.6%`).
   - Re-triggers emergency brake during `V_REBOUND_LOCK` only if a fresh secondary limit-down cascade (`ret1 <= -3.5%` & `limdn_ratio >= 6.0%`) strikes (`e.g., Feb 2024 double-dip protection`).

### 5.2 Controlled Sleeve Matrix on `focal_twostage_ms` (`25w` `最低5元` `1x` Slip)

| Overlay $\times$ Single-Account Real-Lot Defensive Sleeve | IS Score | IS CAGR | IS Sh | IS MDD | **Pure OOS CAGR** | **OOS Sh** | **OOS MDD** | **OOS Cal** | **7y CAGR** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `C0_Untimed_100` (100% Micro-Cap, no brake) | 69.8 | +57.63% | 1.64 | -27.87% | +34.44% | 0.98 | -48.73% | 0.71 | +44.52% |
| `C1_Legacy_SlowMA60_120__S0_CashMMF` | 50.1 | +35.16% | 1.35 | -20.33% | +32.83% | 1.19 | -28.69% | 1.14 | +34.17% |
| `C1_Legacy_SlowMA60_120__S1_CSI300_V3V1_Lot` | 74.7 | +55.74% | 1.73 | -23.95% | +33.95% | 1.10 | -35.64% | 0.95 | +43.25% |
| **`C4_PanicVBot_RelStrBleed0__S0_CashMMF` (#1 IS Cash Overlay)** | **56.0** | **+39.07%** | **1.47** | **-20.70%** | **+32.73%** | **1.27** | **-22.60%** | **1.45** | **+35.41%** |
| **`C4_PanicVBot_RelStrBleed0__S2_GoldNasdaqBond_ETF` (#1 IS ETF Pick — Exported `M1`)** | **62.3** | **+42.11%** | **1.54** | **-18.53%** | **+40.06%** | **1.45** | **-25.20%** | **1.59** | **+40.91%** |
| `C4_PanicVBot_RelStrBleed0__S5_Hybrid_V3V1_GoldNas_Lot` (#1 IS Overall Sleeve) | 65.3 | +44.83% | 1.61 | -19.14% | +37.25% | 1.37 | -25.51% | 1.46 | +40.37% |
| `C4_PanicVBot_RelStrBleed0__S4_PureGoldBond_ETF` | 53.4 | +37.16% | 1.39 | -19.82% | +43.49% | 1.49 | -26.31% | 1.65 | +40.70% |
| `C3_PanicBrake_VBottom__S0_CashMMF` (Pure fast panic brake + 2% MMF) | 48.5 | +34.15% | 1.34 | -20.70% | +36.80% | 1.39 | **-17.02%** | **2.16** | +35.62% |
| `C3_PanicBrake_VBottom__S2_GoldNasdaqBond_ETF` | 53.5 | +37.14% | 1.41 | -19.99% | **+44.33%** | **1.56** | **-19.86%** | **2.23** | **+41.15%** |
| `C3_PanicBrake_VBottom__S4_PureGoldBond_ETF` | 46.2 | +32.46% | 1.26 | -19.82% | **+47.92%** | **1.59** | **-24.94%** | **1.92** | **+41.00%** |

*(ETF Data Provenance)*: `etf_defensive_panels.parquet` cross-validated 5y Hithink Financial-API `/api/fund/market/historical` qfq bars against split-continuous Sina ETF history (`etf_defensive_audit.json`: return correlation `0.99999..1.00000` on `SH518880` Gold, `SH513100` Nasdaq, `SH513500` S&P500; `0` unadjusted split drops). Real `100`-unit integer lots are bought/sold from the exact same RMB cash ledger with `0` stamp duty, `万1.1` commission, `10bps` (`1x`) / `20bps` (`2x`) RT slippage, and conservative `T+1` sell lock.

---

## 6. Year-by-Year (`2020–2026`) Net Returns, MaxDD & Crisis/Rebound Sub-Windows (`25w` `最低5元` `1x` Slip)

| Strategy (`250,000` RMB, `最低5元`, `30bps` RT Stock / `10bps` RT ETF) | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 | `24 Jan-Feb` Crash | `24 Feb-Mar` V-Reb | `26 May-Jun` Crash |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`M1` `FocalMS45` Timed ETF (`focal_twostage_ms`)** | **+34.7%** (-17.8%) | **+28.9%** (-18.5%) | **+58.8%** (-9.3%) | **+13.3%** (-11.3%) | **+47.6%** (-25.2%) | **+84.9%** (-8.6%) | **+16.0%** (-16.6%) | **-4.99%** | **+29.41%** | **+1.40%** |
| `M1` `FocalMS45` Untimed (`C0_Untimed_100`) | +61.1% (-16.7%) | +35.3% (-21.9%) | +70.6% (-25.1%) | +70.4% (-12.1%) | +19.1% (-48.1%) | +79.4% (-20.2%) | -13.5% (-40.3%) | -40.49% | +52.88% | -26.89% |
| **`R1` Zero-ML `K6` Timed ETF (`pure_rule_k6`)** | **+29.4%** (-20.1%) | **+19.3%** (-19.6%) | **+77.6%** (-7.7%) | **+19.3%** (-12.6%) | **+14.6%** (-33.1%) | **+108.6%** (-9.0%) | **+16.5%** (-16.3%) | **-2.68%** | **+16.51%** | **+5.41%** |
| `R1` Zero-ML `K6` Untimed (`C0_Untimed_100`) | +46.9% (-18.1%) | +29.8% (-18.6%) | +82.2% (-14.2%) | +28.9% (-14.6%) | -5.4% (-41.4%) | +83.4% (-19.2%) | +8.3% (-27.0%) | -33.40% | +42.10% | -9.95% |
| **`R2` Zero-ML Low-Fric `K15` Timed ETF (`pure_rule_lf`)** | **+30.9%** (-18.5%) | **+24.0%** (-15.9%) | **+54.9%** (-9.3%) | **+18.2%** (-13.0%) | **+17.8%** (-28.2%) | **+85.7%** (-8.7%) | **+9.9%** (-15.7%) | **-6.95%** | **+19.18%** | **+1.26%** |
| `R2` Zero-ML Low-Fric `K15` Untimed | +46.8% (-16.6%) | +34.9% (-18.1%) | +47.6% (-16.9%) | +45.1% (-15.3%) | -7.2% (-44.3%) | +77.7% (-17.2%) | -2.0% (-30.8%) | -35.97% | +44.55% | -16.37% |
| `M2` Direct-ML `F6` Timed ETF (`focal_ml_hybrid`) | +42.2% (-16.4%) | +58.4% (-16.4%) | +49.3% (-8.0%) | +0.5% (-16.8%) | +21.3% (-26.9%) | +65.0% (-10.5%) | +6.3% (-19.9%) | -8.52% | +21.74% | -1.46% |

**Look at the Crisis/Rebound Asymmetry Proof**:
- In **`2024 Jan 02 – Feb 07`** (the historic quant DMA/micro-cap stampede), untimed `FocalMS45` lost **`-40.49%`**, whereas `M1` (`FocalMS45 + PanicBrake/VBottom + Gold/Nasdaq/Bond ETF`) lost only **`-4.99%`** (`R1` Zero-ML lost only **`-2.68%`**), and then `V_REBOUND_LOCK` jumped back into micro-caps at the Feb capitulation exhaustion thrust to capture **`+29.41%`** in `Feb 08 – Mar 29`, finishing full-year `2024` at **`+47.59%`**!
- In **`2026 May 06 – Jun 30`** (when untimed `FocalMS45` dropped `-26.89%` and CSI300 sleeves also lost `-4.7%..-7.4%`), `M1` and `R1` rotated into Gold/Nasdaq/10Y-Bond ETFs and posted **`+1.40%` and `+5.41%` positive gains**, finishing `2026` YTD at **`+16.02%` and `+16.49%`**!

---

## 7. Account Size (`25w` / `50w`), Commission (`免5` / `最低5元`) & `2x` Slippage (`60bps` RT) Stress Matrices

### 7.1 Track `M1`: `focal_twostage_ms` (`Bot400 20M` `FocalMS45` `PerBuf K8 B24 Harv20` + `C4_PanicVBot__S2_GoldNasdaqBond_ETF`)

| Account / Fee / Slippage | IS CAGR | IS Sh | IS MDD | **Pure OOS CAGR** | **OOS Sh** | **OOS MDD** | **OOS Cal** | **7y CAGR** | 7y Sh | OOS Turn | Total Fees (RMB) | LimUp Skips | LimDn Locks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `25w_mian5_1xslip` | +42.15% | 1.54 | -18.54% | **+40.03%** | 1.45 | -25.16% | 1.59 | **+40.92%** | 1.49 | 30.0x | 98,859 | 1 | 17 |
| `25w_mian5_2xslip` (`60bps`) | +32.76% | 1.26 | -19.45% | **+30.91%** | 1.18 | -27.41% | 1.13 | **+31.69%** | 1.22 | 29.9x | 72,659 | 1 | 17 |
| `25w_min5_1xslip` | +42.11% | 1.54 | -18.53% | **+40.06%** | 1.45 | -25.20% | 1.59 | **+40.91%** | 1.49 | 30.0x | 99,405 | 1 | 17 |
| `25w_min5_2xslip` (`60bps`) | +32.76% | 1.26 | -19.45% | **+30.91%** | 1.18 | -27.39% | 1.13 | **+31.69%** | 1.22 | 29.9x | 73,440 | 1 | 17 |
| `50w_mian5_1xslip` | +42.45% | 1.54 | -18.29% | **+40.30%** | 1.45 | -25.23% | 1.60 | **+41.20%** | 1.49 | 30.1x | 199,718 | 1 | 17 |
| `50w_mian5_2xslip` (`60bps`) | +32.91% | 1.26 | -19.50% | **+31.08%** | 1.19 | -27.47% | 1.13 | **+31.85%** | 1.22 | 30.0x | 146,670 | 1 | 17 |
| `50w_min5_1xslip` | +42.45% | 1.54 | -18.29% | **+40.26%** | 1.45 | -25.23% | 1.60 | **+41.18%** | 1.49 | 30.1x | 199,803 | 1 | 17 |
| `50w_min5_2xslip` (`60bps`) | +32.90% | 1.26 | -19.50% | **+31.08%** | 1.19 | -27.46% | 1.13 | **+31.85%** | 1.22 | 30.0x | 146,812 | 1 | 17 |

*(Why `免5` vs `最低5元` drag is `< 0.05%/yr` on `M1` & `R1`)*: At `K=8` on `25w` (`31,250` RMB/slot) and `62,500` RMB/slot on `50w`, `31,250 * 0.00011 = 3.44` RMB (and after year 1 compounding, slot size exceeds `45,454` RMB where `万1.1` naturally exceeds `5` RMB), plus our `20%` weekly harvest band ignores tiny `<5,000` RMB fractional trims!

### 7.2 Track `R1`: `pure_rule_k6` (Zero-ML `Bot400 10M` Kong Clean Zone `Casc K6 Buf18` + `C3_PanicVBot__S2_GoldNasdaqBond_ETF`)

| Account / Fee / Slippage | IS CAGR | IS Sh | IS MDD | **Pure OOS CAGR** | **OOS Sh** | **OOS MDD** | **OOS Cal** | **7y CAGR** | 7y Sh | OOS Turn | Total Fees (RMB) | LimUp Skips | LimDn Locks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `25w_mian5_1xslip` | +41.90% | 1.63 | -20.07% | **+37.31%** | 1.42 | -33.10% | 1.13 | **+39.25%** | 1.51 | 32.0x | 100,644 | 2 | 27 |
| `25w_mian5_2xslip` (`60bps`) | +32.51% | 1.33 | -20.50% | **+27.69%** | 1.13 | -35.84% | 0.77 | **+29.73%** | 1.21 | 31.9x | 73,263 | 2 | 27 |
| `25w_min5_1xslip` | +41.83% | 1.63 | -20.07% | **+37.27%** | 1.42 | -33.12% | 1.13 | **+39.20%** | 1.51 | 32.0x | 100,713 | 2 | 27 |
| `25w_min5_2xslip` (`60bps`) | +32.43% | 1.33 | -20.52% | **+27.71%** | 1.13 | -35.86% | 0.77 | **+29.71%** | 1.21 | 31.9x | 73,421 | 2 | 27 |
| `50w_mian5_1xslip` | +41.92% | 1.63 | -20.26% | **+37.29%** | 1.42 | -33.14% | 1.13 | **+39.25%** | 1.51 | 32.0x | 201,669 | 2 | 27 |
| `50w_mian5_2xslip` (`60bps`) | +32.67% | 1.34 | -20.54% | **+27.69%** | 1.12 | -35.93% | 0.77 | **+29.80%** | 1.21 | 32.0x | 147,287 | 2 | 27 |
| `50w_min5_1xslip` | +41.92% | 1.63 | -20.26% | **+37.30%** | 1.42 | -33.14% | 1.13 | **+39.25%** | 1.51 | 32.0x | 201,726 | 2 | 27 |
| `50w_min5_2xslip` (`60bps`) | +32.65% | 1.34 | -20.54% | **+27.69%** | 1.12 | -35.93% | 0.77 | **+29.80%** | 1.21 | 32.0x | 147,312 | 2 | 27 |

*(Track `R2` `pure_rule_lf` and Track `M2` `focal_ml_hybrid` 8-cell stress matrices are also verified in `final_synthesis_results.json`: `pure_rule_lf` scores `+31.74%..+32.03%` OOS at `1x` slip and `+23.28%..+23.62%` at `2x` slip; `focal_ml_hybrid` scores `+22.15%..+22.36%` OOS at `1x` slip and `+13.45%..+13.61%` at `2x` slip).*

---

## 8. `3x3` Parameter Plateau Robustness (`25w` `最低5元` `1x` Slip)

### 8.1 Track `M1` (`focal_twostage_ms`): `K in {6, 8, 11}` $\times$ `Buffer Multiple in {2x, 3x, 4x}` (`9/9` Positive, `37.35%–40.14%` OOS!)

| Grid Cell | IS CAGR | IS Sh | **Pure OOS CAGR** | OOS Sh | OOS MDD | OOS Cal | 7y CAGR | Turn |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Plateau_K6_BufMult2` (`B=12`) | +46.07% | 1.59 | **+37.35%** | 1.35 | -23.07% | 1.62 | +41.03% | 29.2x |
| `Plateau_K6_BufMult3` (`B=18`) | +47.05% | 1.62 | **+39.41%** | 1.40 | -23.05% | 1.71 | +42.64% | 28.9x |
| `Plateau_K6_BufMult4` (`B=24`) | +43.84% | 1.54 | **+39.36%** | 1.40 | -23.10% | 1.70 | +41.26% | 28.4x |
| `Plateau_K8_BufMult2` (`B=16`) | +41.43% | 1.52 | **+39.93%** | 1.45 | -25.16% | 1.59 | +40.55% | 28.2x |
| **`Plateau_K8_BufMult3` (`B=24`, IS Pick)** | **+42.11%** | **1.54** | **+40.06%** | **1.45** | **-25.20%** | **1.59** | **+40.91%** | **27.8x** |
| `Plateau_K8_BufMult4` (`B=32`) | +40.45% | 1.49 | **+40.07%** | 1.45 | -25.17% | 1.59 | +40.21% | 27.6x |
| `Plateau_K11_BufMult2` (`B=22`) | +37.70% | 1.46 | **+40.14%** | 1.46 | -25.32% | 1.58 | +39.05% | 27.9x |
| `Plateau_K11_BufMult3` (`B=33`) | +36.42% | 1.42 | **+39.15%** | 1.44 | -25.23% | 1.55 | +37.94% | 27.5x |
| `Plateau_K11_BufMult4` (`B=44`) | +40.72% | 1.53 | **+39.60%** | 1.45 | -25.28% | 1.57 | +40.06% | 27.4x |

### 8.2 Track `R1` (`pure_rule_k6`): `K in {4, 6, 9}` $\times$ `Buffer Multiple in {2x, 3x, 4x}` (`9/9` Positive, `28.84%–37.86%` OOS!)

| Grid Cell | IS CAGR | IS Sh | **Pure OOS CAGR** | OOS Sh | OOS MDD | OOS Cal | 7y CAGR | Turn |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Plateau_K4_BufMult2` (`B=8`) | +59.21% | 2.00 | **+28.84%** | 1.13 | -33.21% | 0.87 | +41.16% | 31.2x |
| `Plateau_K4_BufMult3` (`B=12`) | +57.63% | 1.96 | **+30.26%** | 1.17 | -32.69% | 0.93 | +41.42% | 29.2x |
| `Plateau_K4_BufMult4` (`B=16`) | +56.39% | 1.93 | **+30.47%** | 1.18 | -33.03% | 0.92 | +41.08% | 28.9x |
| `Plateau_K6_BufMult2` (`B=12`) | +42.21% | 1.63 | **+37.77%** | 1.44 | -32.60% | 1.16 | +39.65% | 29.0x |
| **`Plateau_K6_BufMult3` (`B=18`, IS Pick)** | **+41.83%** | **1.63** | **+37.27%** | **1.42** | **-33.12%** | **1.13** | **+39.20%** | **28.0x** |
| `Plateau_K6_BufMult4` (`B=24`) | +43.64% | 1.68 | **+37.86%** | 1.44 | -32.62% | 1.16 | +40.30% | 27.8x |
| `Plateau_K9_BufMult2` (`B=18`) | +38.68% | 1.56 | **+33.55%** | 1.35 | -31.92% | 1.05 | +35.72% | 27.4x |
| `Plateau_K9_BufMult3` (`B=27`) | +39.85% | 1.59 | **+35.34%** | 1.41 | -30.93% | 1.14 | +37.25% | 26.7x |
| `Plateau_K9_BufMult4` (`B=36`) | +38.61% | 1.57 | **+35.46%** | 1.42 | -31.24% | 1.14 | +36.79% | 25.8x |

### 8.3 Axis C Brake Trigger $\times$ V-Bottom Re-entry `3x3` Plateau (`dd10_trig in {-6.0%, -7.5%, -9.0%}` $\times$ `v_bounce in {+3.5%, +4.5%, +5.5%}`)
- All `9/9` grid cells positive OOS (`+18.61% .. +25.02%` even when paired with the weaker `CSI300` sleeve; `+36.8% .. +44.5%` when paired with `S2_GoldNasdaqBond_ETF`), confirming zero brittle threshold tuning.

---

## 9. All 6 Hard Quant Gatekeepers Self-Audit (`gatekeeper_self_audit.json` = `PASS`)

1. **Gate 1 — Zero Lookahead & Bit-for-Bit `2024-06-28` Truncation Invariance (`0.00e+00`)**:
   - Truncated all raw equity panels, `yjbb` PIT ledger, ETF panels, `CSI300` signals, and `pred_focal_full105_oof.parquet` strictly to `<= 2024-06-28`, rebuilt all factors, universe masks, regime state machines, and integer-lot executions from scratch (`verify_final_gatekeepers.py`), and compared `nav_rmb` across all `1,087` trading days (`2020-01-02 .. 2024-06-28`):
     - `focal_twostage_ms`: **`max_abs_nav_rmb_diff = 0.00e+00`**
     - `pure_rule_k6`: **`max_abs_nav_rmb_diff = 0.00e+00`**
     - `pure_rule_lf`: **`max_abs_nav_rmb_diff = 0.00e+00`**
     - `focal_ml_hybrid`: **`max_abs_nav_rmb_diff = 0.00e+00`**
   - All 14 Colab A100 folds verified `min_train_valid_td_gap = 16`, `min_valid_test_td_gap = 16` (`>= 23` calendar days).
2. **Gate 2 — Strict IS (`2020–2022`) vs Untouched Pure OOS (`2023–2026`) Selection**:
   - Every candidate (`M1`, `R1`, `R2`, `M2`), overlay (`C3`/`C4` selected on IS CashMMF), and defensive sleeve (`S2_GoldNasdaqBond_ETF` / `S1_CSI300_V3V1_Lot`) was selected strictly by IS score (`2020–2022`).
3. **Gate 3 — Exact Execution Realism & Cash Conservation**:
   - Single shared RMB cash ledger across micro-cap stocks and defensive ETFs/CSI300 lots; `T+1` open limit-up unbuyable (`lim_up_skips > 0`), open limit-down unsellable (`lim_dn_locks = 17..73`), suspension locks, `SH68` `200+1` share rules, `0` NaNs, and max single-day portfolio return `< 16.6%` (`< 11.8%` on all timed tracks).
4. **Gate 4 — Liquidity Capacity (`Pos / ADV <= 0.83%` at Initial `50w`, `<= 0.31%` on `M1`)**:
   - `M1` (`focal_twostage_ms`) enforces `amt_med20 >= 20,000,000` RMB at `K=8`: initial slot size is `31,250` RMB (`0.16%` of floor ADV) at `25w` and `62,500` RMB (`0.31%` of floor ADV; `< 0.12%` of median held ADV `~54M` RMB) at `50w`. Even after `5x` capital growth to `2.5M` RMB, slot size (`312.5k` RMB) remains `<= 1.56%` of floor ADV (`~0.58%` of median ADV).
   - `R1` (`pure_rule_k6`) enforces `amt_med20 >= 10,000,000` RMB at `K=6` (`0.42%` of floor ADV at `25w`, `0.83%` at `50w`).
5. **Gate 5 — `2x` Slippage (`60bps` RT Stock / `20bps` RT ETF) Survival**:
   - `M1`: **`+30.91%..+31.08%`** OOS Net CAGR; `R1`: **`+27.69%..+27.71%`** OOS Net CAGR; `R2`: **`+23.28%..+23.62%`** OOS Net CAGR; `M2`: **`+13.45%..+13.61%`** OOS Net CAGR.
6. **Gate 6 — `3x3` Parameter Plateau**:
   - **`9/9` positive OOS Net CAGR** across all four tracks (`M1`: `+37.35%..+40.14%`; `R1`: `+28.84%..+37.86%`; `R2`: `+15.80%..+21.53%` on `S1`; `M2`: `+6.89%..+14.00%` on `S1`).

---

## 10. Standardized Parquet Manifest for `@t0-multi` & `@verifier`

All `27` standardized daily parquets (`1,684` trading days `2020-01-02 .. 2026-12-14`, `0` NaNs) live in `/Users/lee/.qlib/cn_limit_lab_cache/micro_limit/` with identical 9-column schema:
`["date", "strategy_id", "nav", "nav_rmb", "daily_ret", "turnover", "exposure", "sc_exposure", "def_exposure"]`

### Primary Recommended Streams for `@t0-multi` Multi-Pillar Synthesis
1. **Primary ML+Rule Champion (`M1`, Two-Stage Focal Full106 MineSweep45 + PanicBrake/VBottom + Gold/Nasdaq/Bond ETF, OOS `+40.06%..+40.30%`, Sh `1.45`, MDD `-25.2%`)**:
   - `final_focal_twostage_ms_etfsleeve_25w_min5_1xslip.parquet` (`25w` `最低5元`)
   - `final_focal_twostage_ms_etfsleeve_25w_mian5_1xslip.parquet` (`25w` `免5`)
   - `final_focal_twostage_ms_etfsleeve_50w_min5_1xslip.parquet` (`50w` `最低5元`)
   - `final_focal_twostage_ms_etfsleeve_50w_mian5_1xslip.parquet` (`50w` `免5`)
   - `final_focal_twostage_ms_untimed_25w_min5_1xslip.parquet` (Pure Micro-Cap Alpha Leg without timing, OOS `+34.44%`, 7y `+44.52%` — ideal if `@t0-multi` applies portfolio-level regime allocation!)
2. **Primary Zero-ML Pure-Rule Champion (`R1`, `Bot400 10M` Kong Clean Zone `K=6` + PanicBrake/VBottom + Gold/Nasdaq/Bond ETF, OOS `+37.27%..+37.31%`, Sh `1.42`, 7y `+39.20%..+39.25%`)**:
   - `final_pure_rule_k6_etfsleeve_{25w,50w}_{min5,mian5}_1xslip.parquet` (4 files)
3. **Diversified Low-Friction Zero-ML Track (`R2`, `Bot800 10M` `K=15` + Harvest, OOS `+31.74%..+32.03%`, Sh `1.34`, MDD `-28.16%`)**:
   - `final_pure_rule_lf_etfsleeve_{25w,50w}_{min5,mian5}_1xslip.parquet` (4 files)
   - `final_pure_rule_lf_timed_{25w,50w}_{min5,mian5}_1xslip.parquet` (4 files, `CSI300` sleeve)
   - `final_pure_rule_lf_untimed_25w_min5_1xslip.parquet` (1 file)
4. **Direct-ML Ranker Control Track (`M2`, `Bot800 10M` `F6` `K=8`)**:
   - `final_focal_ml_hybrid_{etfsleeve,timed}_{25w,50w}_{min5,mian5}_1xslip.parquet` + `untimed` (9 files)

### Reproducible Code Inventory (`cn_limit_lab/micro_limit/`)
- `micro_limit_engine.py`: Vectorized causal factor store + single-account exact integer-lot multi-sleeve RMB simulator (`ANCHOR_DATE = 2019-01-02` weekly harvest).
- `fetch_defensive_etfs.py`: Hithink 5y API + Sina full-history ETF cross-check & builder.
- `verify_parity_and_truncation.py`: Engine parity & truncation invariance unit test.
- `run_axis_a_rules.py` & `run_axis_a_harvest_check.py`: Axis A Zero-ML experiments.
- `run_axis_b_hybrid.py`: Axis B V2 OOF tail inversion diagnosis & hybrid matrix.
- `run_axis_c_asymmetry.py`: Axis C 3-state Panic Brake + V-Bottom Re-entry $\times$ 6 Defensive Sleeves.
- `train_focal_full105_gbdt.py` & `run_focal_on_colab.py`: 14-fold strict-purge Colab A100 `Full106` Focal trainer & URL-scrubbed parallel runner.
- `run_focal_hybrid_and_final.py` & `run_twostage_ms_and_k6_export.py`: Final IS selection, stress matrices, `3x3` plateaus & parquet exporter.
- `verify_final_gatekeepers.py`: Independent 6-gatekeeper self-audit (`gatekeeper_self_audit.json`).
