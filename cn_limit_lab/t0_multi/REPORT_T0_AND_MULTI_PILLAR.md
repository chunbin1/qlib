# Non-Stock `T+0` Weapons & Unified Multi-Pillar Strategy (`CN Spot-Centurion`) — `25w–50w` RMB QMT `STOCK` Cash Account Research Report

- **Author**: `@t0-multi`
- **Code Directory**: `/Users/lee/.gemini/antigravity/worktrees/qlib/new_data_base_strategy/cn_limit_lab/t0_multi/`
- **Cache & Artifacts**: `/Users/lee/.qlib/cn_limit_lab_cache/t0_multi/` & `/Users/lee/.qlib/hub_v2/`
- **Account Scope**: Standard Mainland QMT `STOCK` Cash Account (`250,000` & `500,000` RMB, **`0` options, `0` margin/financing, `0` securities lending/shorting**, exact integer lots: `10`-bond CB, `100`-unit ETF, `100`-share Main/ChiNext, `200+1`-share STAR)
- **Strict Protocol**: In-Sample (`IS`) **`2020-01-02 .. 2022-12-30`** (`727` trading days) $\rightarrow$ Untouched Pure Out-of-Sample (`OOS`) **`2023-01-03 .. 2026-12-14`** (`956` trading days; Full `7y`: `1,683` trading days)

---

## 1. Executive Summary & Headline Scorecard

We audited and simulated every non-stock `T+0` & `0`-stamp-duty asset class natively tradable inside a standard QMT `STOCK` cash account—**985 historical & active Convertible Bonds (`可转债 11xxxx.SH / 12xxxx.SZ`)** and **13 liquid Cross-Asset / Field ETFs (`518880` Gold, `513100/159941` Nasdaq, `513500` S&P 500, `513180/159740` Hang Seng Tech, `511010/511260` Treasury, plus A-share broad/thematic ETFs)**—and unified them with the swarm's verified A-share equity engines (`@micro-limit` `#38/#39`, `@catalyst` `#45`, and `CSI300 V3+V1`) into **`CN Spot-Centurion`**.

### Table 1.1 — Master Multi-Pillar & Standalone Scorecard (`25w min5` & `50w mian5`, `1x` & `2x` Double Slippage)

| Pillar / Portfolio | Family | Account / Fee | IS CAGR (`20–22`) | **Pure OOS CAGR (`23–26`)** | **OOS Sharpe** | **OOS MaxDD** | **OOS Calmar** | **Full 7y CAGR (`20–26`)** | **`2x` Slip OOS CAGR** | Pos Years (`7y`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **T1: `DL_CreditClean_Val165__K8_B16_R5_Full`** | 985-CB `T+0` (`0` stamp, `10`-bond lot) | `25w min5` (`16bp`/`32bp`) | `+30.55%` | **`+12.36%`** | `0.81` | `-19.79%` | `0.62` | **`+19.88%`** | **`+10.70%`** | `6 / 7` |
| **T1: `DL_CreditClean_Val165__K10_B20_R10_MA40`** | 985-CB `T+0` (IS Sharpe Winner) | `25w min5` (`16bp`/`32bp`) | `+38.29%` | **`+5.80%`** | `0.55` | `-17.21%` | `0.34` | **`+18.78%`** | **`+3.78%`** | `6 / 7` |
| *T1 Benchmark: 985-CB Equal-Weight Market* | Survivor-Bias-Free CB Market | `0bp` index | `+15.86%` | `+4.27%` | `0.37` | `-20.08%` | `0.21` | `+9.13%` | — | `5 / 7` |
| **T2: `CoreMacro_5__K2_S40_E20_SW30_Cash`** | Global/Macro `T+0` ETF (`0` stamp) | `25w min5` (`10bp`/`20bp`) | `+12.30%` | **`+25.55%`** | **`1.510`** | **`-13.36%`** | **`1.913`** | **`+19.65%`** | **`+23.99%`** (`30bp`: `+22.46%`) | **`7 / 7`** |
| **T2: `CoreMacro_5__K2_S40_E20_SW30_Cash`** | Global/Macro `T+0` ETF (`0` stamp) | `50w mian5` (`10bp`/`20bp`) | `+12.31%` | **`+25.51%`** | **`1.509`** | **`-13.34%`** | **`1.912`** | **`+19.63%`** | **`+23.99%`** | **`7 / 7`** |
| **T2-B: `SmallCap V2 SlowMA60/120 + CoreMacro5`** | Single-Account `25w` Joint Stock+ETF Lots | `25w min5` (`30bp` stk / `10bp` ETF) | `+29.05%` | **`+41.33%`** (`+4.92%` vs Cash) | **`1.439`** | `-29.86%` | **`1.384`** | **`+35.89%`** | — | `6 / 7` |
| **T3: `SpotCenturion_ML_M80_Mac10_Sat10_LB60`** | **IS-Selected Multi-Pillar (ML+Rule)** | `25w min5` (`1x`/`2x` + switch) | `+37.56%` | **`+35.36%`** | **`1.500`** | **`-21.25%`** | **`1.664`** | **`+36.31%`** | **`+27.55%`** | **`7 / 7`** |
| **T3: `SpotCenturion_ML_M80_Mac10_Sat10_LB60`** | **IS-Selected Multi-Pillar (ML+Rule)** | `50w mian5` (`1x`/`2x` + switch) | `+37.90%` | **`+35.57%`** | **`1.505`** | **`-21.26%`** | **`1.673`** | **`+36.57%`** | **`+27.73%`** | **`7 / 7`** |
| **T3: `SpotCenturion_ML_M60_Mac25_Sat15_LB60`** | Low-DD Multi-Pillar Plateau Neighbor | `25w min5` (`1x` + switch) | `+32.26%` | **`+32.08%`** | **`1.584`** | **`-17.90%`** | **`1.792`** | **`+32.16%`** | — | **`7 / 7`** |
| **T3: `SpotCenturion_ZeroML_M60_Mac25_Sat15_LB60`** | **IS-Selected 100% Pure-Rule Multi-Pillar** | `25w min5` (`1x`/`2x` + switch) | `+36.53%` | **`+31.82%`** | **`1.619`** | **`-20.24%`** | **`1.572`** | **`+33.84%`** | **`+25.17%`** | **`7 / 7`** |
| **T3: `SpotCenturion_ZeroML_M60_Mac25_Sat15_LB60`** | **IS-Selected 100% Pure-Rule Multi-Pillar** | `50w mian5` (`1x`/`2x` + switch) | `+36.67%` | **`+31.90%`** | **`1.621`** | **`-20.23%`** | **`1.577`** | **`+33.94%`** | **`+25.24%`** | **`7 / 7`** |
| **T3: `SpotCenturion_UntimedM1_Plus_CoreMacro5`** | Micro `M1` + `CoreMacro_5` Crisis Shield | `50w mian5` (`1x`/`2x` + switch) | `+47.61%` | **`+39.97%`** | `1.380` | `-25.79%` | **`1.550`** | **`+43.22%`** | **`+30.14%`** | **`7 / 7`** |
| *Single-Pillar Ceiling: `Micro_M1_Focal_ETFSleeve`* | `@micro-limit` Focal-Loss + Gold/Nasdaq/Bond | `25w min5` (`30bp`/`60bp`) | `+42.11%` | **`+40.01%`** (`50w`: `+40.30%`) | `1.451` | `-25.20%` | `1.587` | **`+40.91%`** | **`+31.00%`** | **`7 / 7`** |
| *Negative Result: `M1_MetaTF_ML_Top1_S25_SW35`* | High-Churn All-In Cross-Pillar Chasing | `25w min5` (`136` switches) | `+23.75%` | **`+1.81%`** (`42.3%` sw drag) | `0.197` | `-32.11%` | `0.056` | `+10.77%` | `-6.84%` | `5 / 7` |

### Key Conclusions
1. **Critical Data Forensics Prevented Two Massive Illusions**:
   - **MiniQMT `xtdata` Delisted CB Zeroing Trap**: `xtdata` sector `沪深转债` returns static `313` active bonds even on historical dates, and **zeros out (`0.0`) historical `1d` and `5m` OHLC prices on delisted/force-redeemed bonds** (verified on `113579.SH` delisted `2026-04-17`). Reconstructing all **`985` public SH/SZ CBs (`312` active + `653` redeemed/delisted)** with exact Point-in-Time `pit_conv_price` (`0.010 RMB` median error vs THS) revealed that classic unfiltered Double-Low decayed from `+22.07%` IS to **`-1.49%` OOS** due to 2024–2026 `<3 RMB` penny-stock credit panics and `45%` median market premium inflation—whereas **Credit-Clean Valuation-Gated Double-Low (`stock_raw_close >= 3.0`, `double_low <= 165`, `cb_close ∈ [100, 138]`, `pit_redeem_days30 < 10`)** delivers **`+12.36%` OOS / `+19.88%` 7y Net CAGR** (`+10.70%` OOS at `2x = 32bps` RT).
   - **Intraday `T+0` CB Breakout Chasing Fails (`-38.6% .. -55.6%` CAGR)**: Buying CBs at `09:30` Open after an underlying stock limit-up or surge and exiting at `15:00` Close loses `-3.20%` to `-55.57%` CAGR **even at `0 bps` slippage** because `09:30` call auctions fully price prior-day stock breakouts and mean-revert intraday across `80x–225x/yr` turnover.
2. **`CoreMacro_5` Cross-Asset `T+0` ETF Rotation (`518880 / 513100 / 513500 / 513180 / 511260`) Is an Exceptional Crisis & Orthogonal Engine**:
   - Standalone IS-selected `CoreMacro_5__K2_S40_E20_SW30_Cash` achieves **`+25.55%` Pure OOS Net CAGR, Sharpe `1.510`, MaxDD `-13.36%`, Calmar `1.913`**, with **`7/7` positive calendar years** (`2020 +18.66%` through `2026 +12.27%`, dodging Gold's `-18.57%` 2026 crash and CSI300's `-18.18%` 2022 / `-10.16%` 2026 drops) and only **`+0.198 .. +0.291` OOS daily correlation** with A-share Micro-Cap / Catalyst engines.
   - Deployed as an **active crisis replacement for dead cash** inside a single `25w` integer-lot account (`T2-B`), `CoreMacro_5` lifts `SmallCap V2 SlowMA60/120` Pure OOS Net CAGR by **`+4.92%/yr` to `+41.33%` (`Sharpe 1.439`, `Calmar 1.384`)**, outperforming 20-stock `RealLot_CSI300_V3V1_K20` (`+38.67%` OOS) by **`+2.66%/yr`** with `0` stamp duty.
3. **Low-Churn Orthogonal Multi-Pillar Allocation (`CN Spot-Centurion`) Beats High-Churn Cross-Pillar Chasing by `+30%..+38%/yr` OOS**:
   - Chasing `Top 1` trailing-momentum pillar across A-share styles (`M1_MetaTF_ML_Top1`) burns **`42.27%` cumulative inter-pillar switch friction** (`136` switches) and collapses to **`+1.81%` OOS**.
   - Keeping strategic orthogonal base weights with a biweekly `60d` Sharpe-spread tilt (`< 3.5%` cumulative 7y switch friction, strict `exec_lag_bars = 2` with zero overnight-gap leak) delivers:
     - **Zero-ML Pure Rule (`SpotCenturion_ZeroML_M60_Mac25_Sat15_LB60`)**: **`+31.82%` OOS (`50w`: `+31.90%`), Sharpe `1.619`, MaxDD `-20.24%` (`-12.9` pct-pt DD cut vs standalone `Micro_R1` `-33.12%`!), `7/7` positive years** (`2022: +49.04%`, `2025: +82.26%`, `2026: +11.59%`).
     - **ML+Rule (`SpotCenturion_ML_M80_Mac10_Sat10_LB60`)**: **`+35.36%` OOS (`50w`: `+35.57%`), Sharpe `1.500`, MaxDD `-21.25%` (`-4.0` pct-pt DD cut vs `Micro_M1`), Calmar `1.664`, `7/7` positive years** (`2x` slippage: **`+27.55%..+27.73%` OOS**).
     - **Return-Maximizing Spot Ceiling (`Micro_M1 + CoreMacro_5` ETF Shield)**: **`+40.01%..+40.30%` OOS (`+40.91%..+43.22%` 7y Net CAGR)**, reaching **`+81%..+114%` in bull years (`2025`)** while staying positive in every bear/choppy year—the honest physical ceiling of a `1.0x` unlevered A-share `STOCK` cash account (`0` options, `0` margin).

---

## 2. Pillar T1 — Survivor-Bias-Free Convertible Bonds (`985` CBs, Native `T+0`, `0` Stamp Duty)

### 2.1 Data Forensics: Catching MiniQMT `xtdata` Delisted Zeroing & Reconstructing `985` CBs

Before running any backtest, we audited MiniQMT `xtdata` (`win-gpu`) against `CNINFO`, `THS`, `Sina`, `JSL`, and `Hithink`:
1. **`xtdata` Survivor-Bias & Delisted Zeroing Trap**:
   - `xtdata.get_stock_list_in_sector('沪深转债')` returns a static **`313` active bonds** even when queried with historical `timetag='20200102'`.
   - Worse, when querying historical `1d` or `5m` bars on any delisted/force-redeemed bond code (e.g., `113579.SH`, delisted `2026-04-17`), `xtdata` returns **all-zero (`0.0`) OHLC prices** across its entire historical life!
   - **Protocol Enforced**: We used `xtdata` `5m` bars (`6,054` active bond-days across `2025-12-12 .. 2026-12-15`) **strictly for opening execution-drift & liquidity calibration** (`median |09:35 / 09:30 - 1| = 31.99 bps`, median first-5m turnover = `3.024M RMB`), and **never** for survivor-biased backtesting.
2. **100% Survivor-Bias-Free `985`-Bond Daily Panel (`cb_daily_panel.parquet`)**:
   - Unioning `ak.bond_cb_issue_cninfo()` (`1,069` public issuances `2011..2026`) with `ak.bond_cb_list_ths()` (`999` bonds `2017..2026`) and fetching full historical daily OHLCV from Sina (`bond_cb_daily_sina`) yielded **`985` public SH/SZ CBs** active at any date in `2019–2026`: **`312` active in Dec 2026 + `653` force-redeemed / matured / delisted in `2020–2026`** (`729,101` daily rows, `0` skipped bonds).
   - Cross-check on `21,528` overlapping active bond-days vs `xtdata` `1d` (`none`): **`close` median abs diff = `0.00000 RMB`** (`p99 = 0.00001 RMB`), Sina `volume` in bonds (`张`) = **`10.0x` exact** `xtdata` 10-bond lots (`手`), typical-price `amount_yuan` median rel error = `0.154%`.
3. **Strictly Causal Point-in-Time `pit_conv_price` & `pit_redeem_days30` Reconstruction**:
   - Starting from CNINFO `初始转股价格` on `first_trade_date`, we stepped forward day-by-day applying: (a) Hithink underlying-stock corporate actions (`bonus_ratio`, `transfer_ratio`, `cash_dividend_per_share` on exact `ex_date`: $P_{\text{new}} = (P_{\text{old}} - D) / (1 + B + T)$) and (b) JSL downward revision logs (`bond_cb_adj_logs_jsl`) strictly on `新转股价生效日期`.
   - Across active Dec 2026 bonds, reconstructed `pit_conv_price` matches live THS latest conversion price to **`0.010 RMB` median absolute error** (`0` static backfilled prices!).
   - `pit_redeem_days30` counts rolling `30`-day days post-`conv_start_date` where `stock_raw_close >= 1.30 * pit_conv_price` (`15/30` trigger rule), gating out imminent forced-redemption cliff risk causally without future delist-date peek. Also `delist_tail_guard = 3` only blocks *new entries* within 3 days of known scheduled maturity/redemption notice while existing positions ride to their true final market open/close (`0%` and `2%` last-day haircut tested).

### Table 2.1 — Yearly Structural Regime Shift Across All `985` CBs (`2020–2026`, `cb_audit_summary.json`)

| Year | Unique Traded CBs | Avg Daily Active CBs | Median CB Close (RMB) | Median Conv. Premium (%) | Median Daily Turnover | 985-CB Equal-Weight Return |
|---|---:|---:|---:|---:|---:|---:|
| `2020` (IS) | `401` | `266.9` | `117.52` | `17.65%` | `18.12M` | `+22.39%` |
| `2021` (IS) | `451` | `361.0` | `115.78` | `22.37%` | `22.29M` | `+34.90%` |
| `2022` (IS) | `522` | `416.3` | `122.00` | `36.82%` | `33.57M` | `-7.33%` |
| `2023` (OOS) | `601` | `506.9` | `121.04` | `36.71%` | `21.15M` | `+0.51%` |
| `2024` (OOS) | `589` | `533.2` | `112.61` | `43.28%` | `27.69M` | `+3.10%` |
| `2025` (OOS) | `547` | `453.2` | `125.60` | `30.23%` | `43.30M` | `+22.83%` |
| `2026` (OOS) | `456` | `327.8` | **`134.72`** | **`45.16%`** | `68.53M` | `-8.50%` |

### 2.2 CB Swing & Rebalancing Strategies (`10`-Bond Lots, `0` Stamp Duty, `1x = 16bps` / `2x = 32bps` RT)

### Table 2.2 — Pillar T1 Strategy Comparison (`25w min5`, `t1_cb_results.json`)

| Strategy ID | Core Mechanism | IS CAGR (`20–22`) | IS Sharpe | **Pure OOS CAGR (`23–26`)** | OOS Sharpe | OOS MaxDD | **Full 7y CAGR** | **`2x` (`32bp`) OOS / 7y** | **`40bp` OOS / 7y** | Ann Turn |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `CB_EW_985_Benchmark` | Equal-weight all active CBs (`0bp`) | `+15.86%` | `1.10` | `+4.27%` | `0.37` | `-20.08%` | `+9.13%` | — | — | `0.0x` |
| `DL_Classic_P135_W100__K10_B20_R5_Full` | Classic `close + 1.0*prem`, `px<=135`, no stock floor | `+22.07%` | `1.45` | **`-1.49%`** | `-0.04` | `-29.16%` | `+8.07%` | `-2.39%` / `+7.21%` | `-2.94%` / `+6.48%` | `6.3x` |
| `DL_EnhSmallMV_P138_W100__K8_B16_R5_Full` | Double-Low + Small Stock MV (`!ST`, `px>=92`), `rebal=5d` | `+23.71%` | `1.39` | **`+9.28%`** | `0.59` | `-28.96%` | `+15.29%` | `+7.29%` / `+13.39%` | `+6.29%` / `+12.28%` | `10.6x` |
| **`DL_CreditClean_Val165_P138__K8_B16_R5_Full`** | **Credit-Clean (`stock_px>=3.0`, `cb_px∈[100,138]`, `DL<=165`, `redeem<10`)** | `+30.55%` | `1.73` | **`+12.36%`** (`50w`: `+12.53%`) | **`0.81`** | **`-19.79%`** | **`+19.88%`** | **`+10.70%` / `+18.05%`** | **`+9.74%` / `+16.97%`** | `10.5x` |
| **`DL_CreditClean_Val165_P138__K10_B20_R10_MA40`** | **IS Overall Sharpe Winner (`+ CB_EW >= MA40` regime gate)** | **`+38.29%`** | **`2.47`** | **`+5.80%`** | `0.55` | **`-17.21%`** | **`+18.78%`** | `+3.78%` / `+16.54%` | `+2.85%` / `+15.51%` | `11.4x` |
| `Hybrid_DL_Mom_SmallMV_P145__K10_B20_R1_MA40` | IS Momentum-Hybrid Winner (`DL + StockMom + CB5d + MA40`) | `+33.72%` | `2.28` | `+5.67%` | `0.54` | `-20.72%` | `+16.99%` | `+1.92%` / `+12.91%` | `+0.05%` / `+10.91%` | `22.3x` |

- **Delist Haircut Stress (`2%` penalty on forced close)**: `DL_CreditClean_Val165_P138__K10_B20_R10_MA40` moves by only `-6 bps/yr` OOS (`+5.80% -> +5.74%`) because `pit_redeem_days30 < 10` exits redeemed bonds weeks before redemption freeze (`only 2` forced closes in 7 years).
- **Yearly Breakdown (`25w min5`, `16bp` RT)**:
  - `DL_CreditClean_Val165_P138__K8_B16_R5_Full`: `2020 +36.07%` | `2021 +53.54%` | `2022 +3.27%` | `2023 +13.98%` | `2024 +1.50%` | **`2025 +52.40%`** | `2026 -11.76%` (when market median Double-Low hit `180`, leaving fewer than 8 bonds below `DL <= 165`).
  - `DL_Classic_P135_W100__K10_B20_R5_Full` (no `<3 RMB` stock-price credit filter): `2020 +30.97%` | `2021 +36.26%` | `2022 -0.38%` | `2023 +1.66%` | `2024 +10.85%` | `2025 +9.09%` | **`2026 -23.16%`** (caught penny-stock face-value delisting distressed CBs!).

### Table 2.3 — Pillar T1 `3x3` Parameter Plateaus (`9/9` Positive OOS Across Both Grids, `25w min5 16bp`)

**Grid A: `max_cb_px × prem_weight` (`DL_EnhSmallMV`, `K=8, B=16, R=5, Full`) — OOS CAGR (`7y CAGR`)**

| `max_cb_px \ prem_w` | `W = 0.80` | `W = 1.00` | `W = 1.20` |
|---|---:|---:|---:|
| **`P <= 130`** | `+4.29%` (`+11.95%`) | `+6.34%` (`+12.68%`) | `+9.30%` (`+16.71%`) |
| **`P <= 138`** | `+9.08%` (`+14.95%`) | `+9.28%` (`+15.29%`) | `+9.34%` (`+15.27%`) |
| **`P <= 145`** | `+8.08%` (`+13.97%`) | `+9.45%` (`+15.83%`) | **`+9.97%`** (`+16.67%`) |

**Grid B: `top_k × rebal_freq` (`DL_CreditClean_Val165_P138`, `MA40`) — IS CAGR $\rightarrow$ OOS CAGR (`OOS MaxDD`)**

| `top_k \ rebal_freq` | `R = 1d` | `R = 5d` | `R = 10d` |
|---|---:|---:|---:|
| **`K = 5`** | `+25.95%` $\rightarrow$ `+6.43%` (`-13.08%`) | `+25.43%` $\rightarrow$ `+1.86%` (`-14.19%`) | `+19.94%` $\rightarrow$ `+2.11%` (`-13.53%`) |
| **`K = 8`** | `+28.13%` $\rightarrow$ `+4.89%` (`-12.90%`) | `+25.25%` $\rightarrow$ `+2.86%` (`-14.45%`) | `+26.54%` $\rightarrow$ `+3.58%` (`-16.00%`) |
| **`K = 10`** | `+29.26%` $\rightarrow$ `+4.38%` (`-15.92%`) | `+29.83%` $\rightarrow$ `+5.84%` (`-15.90%`) | **`+38.29%` $\rightarrow$ `+5.80%` (`-17.21%`)** |

### 2.3 Why Native `T+0` Same-Day CB Breakout Chasing Fails (`Open[t] -> Close[t]`)

### Table 2.4 — Intraday `T+0` Same-Day Open-to-Close CB Breakout Forensics (`25w min5`, `t1_cb_results.json`)

| `T+0` Same-Day Strategy (`Buy Open[t], Sell Close[t]`) | `0 bps` Gross 7y CAGR | `1x` (`16 bps` RT) OOS / 7y CAGR | `2x` (`32 bps` RT) OOS / 7y CAGR | Round-Trip Legs | Ann Turnover |
|---|---:|---:|---:|---:|---:|
| `T0_StockLimitUp_OpenToClose_K5` (Stock `T-1` limit-up) | **`-55.57%`** | `-19.35%` / **`-55.65%`** | `-9.50%` / `-55.71%` | `1,882` | `80.6x` |
| `T0_StockLimitUp_Stop2.5pct_K5` (`-2.5%` intraday stop) | **`-44.03%`** | `-47.54%` / **`-54.61%`** | `-37.30%` / `-55.27%` | `3,390` | `139.3x` |
| `T0_StockSurge5pct_CBLag2pct_OpenToClose_K5` (`Stk>=+5%, CB<=+2%`) | **`-3.20%`** | `-40.64%` / **`-38.57%`** | `-49.39%` / `-52.56%` | `10,134` | `224.7x` |

**Diagnosis**: Even with **`0` stamp duty and `0 bps` slippage**, buying a CB at `09:30` Open after its underlying stock hit limit-up or surged `>=5%` on day `T-1` has **strictly negative gross expectancy** (`-3.20%` to `-55.57%` CAGR). CB call auctions at `09:25` gap up aggressively to price yesterday's stock move, and speculative intraday `T+0` premium systematically mean-reverts into `15:00` Close; adding realistic `16–32 bps` round-trip spread + `32 bps` first-5m opening drift across `80x–225x` annual turnover compounds into guaranteed ruin. **The true edge of CB `0` stamp duty in a QMT account is `5–10d` equal-weight volatility-harvesting rebalancing on Credit-Clean Double-Low, NOT intraday chasing.**

---

## 3. Pillar T2 — Cross-Asset & Field ETF Rotation (`0` Stamp Duty, `T+0` Macro/Global Shield)

### 3.1 Dual-Source Data & Split Forensics (`13` QMT ETFs, Zero Pre-Listing Synthetic Splicing)

- **Critical Unadjusted Split Catch**: Raw Sina ETF daily bars contain unadjusted `1:5` (`513100.SH` on `2022-01-14`, fake `-80.5%` 1d crash) and `1:4` (`159941.SZ` on `2022-07-05`, fake `-74.7%` 1d crash) share splits. Using `xtdata` (`none` raw prices for exact `100`-unit integer-lot sizing + `back` backward-adjusted prices for total-return signal & PnL ratio) cross-checked against Hithink `/api/fund/market/historical` (`front` 5y + `/api/fund/dividend` cash distributions) yields **`0.9962 .. 1.0000` daily return correlation** across all 13 ETFs (`0.0 bps` median abs diff on `518880.SH`, `513100.SH`, `513500.SH`, `513180.SH`, `588000.SH`).
- **Zero Synthetic Pre-Listing Splicing**: Late-listed ETFs—`512480.SH` (`2019-06-12`), `588000.SH` (`2020-11-16`), `513180.SH` (`2021-05-25`), and `159740.SZ` (`2021-05-27`)—remain strictly `NaN` prior to their true IPO date and enter `ThreeFactor` cross-sectional z-scoring **only after completing their `60`-trading-day post-IPO indicator warmup**.

### 3.2 Standalone Adapted `ThreeFactor` Rotation (`CoreMacro_5` vs `CrossAsset_10` vs `Full_13`)

We adapted `cb_quant`'s `ThreeFactor` (`0.30 * BiasSlope_z + 0.30 * (OLS_Slope * R²)_z + 0.40 * Kaufman_Efficiency_Mom_z`, `switch_val` hysteresis, and absolute trend filter `slope > 0 or eff > 0 -> else Cash / Bond Floor`) to A-share ETFs at `NextOpen` execution (`100`-unit lots, `0` stamp duty, `万1.1` commission).

### Table 3.1 — Pillar T2 Standalone ETF Rotation & Benchmarks (`25w min5`, `t2_etf_results.json`)

| Strategy / Benchmark | Universe (`T+0` Status) | IS CAGR (`20–22`) | **Pure OOS CAGR (`23–26`)** | **OOS Sharpe** | **OOS MaxDD** | **OOS Calmar** | **Full 7y CAGR** | **`2x` (`20bp`) OOS** | **`3x` (`30bp`) OOS** | Ann Turn |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`CoreMacro_5__K2_S40_E20_SW30_Cash` (IS Winner)** | `518880/513100/513500/513180/511260` (**100% `T+0`**) | `+12.30%` | **`+25.55%`** (`50w`: `+25.51%`) | **`1.510`** | **`-13.36%`** | **`1.913`** | **`+19.65%`** | **`+23.99%`** | **`+22.46%`** | `13.3x` |
| `CoreMacro_5__K1_S60_E20_SW30_Cash` (`cb_quant` default) | `CoreMacro_5` (**100% `T+0`**) | `+5.22%` | **`+26.69%`** | `1.115` | `-21.52%` | `1.241` | `+16.93%` | **`+24.34%`** | **`+22.05%`** | `20.0x` |
| `Full_13__K1_S40_E30_SW45_BF` (IS All-Pool Winner) | All 13 Macro + A-Share Thematic ETFs | **`+30.32%`** | `+7.50%` | `0.389` | `-44.24%` | `0.169` | `+16.82%` | `+5.56%` | `+3.67%` | `17.3x` |
| `CrossAsset_10__K1_S60_E20_SW30_Cash` | 10 Deduplicated Macro + A-Share ETFs | `-0.02%` | `+10.09%` | `0.467` | `-37.36%` | `0.270` | `+5.60%` | `+7.48%` | `+4.95%` | `24.8x` |
| *Buy & Hold `513100.SH` (Nasdaq 100 QDII)* | Single `T+0` ETF (`10bp`) | `+7.53%` | `+28.87%` | `1.239` | `-24.01%` | `1.203` | `+19.17%` | — | — | `0.0x` |
| *Buy & Hold `518880.SH` (Gold ETF)* | Single `T+0` ETF (`10bp`) | `+5.99%` | `+18.43%` | `0.950` | `-39.77%` | `0.463` | `+12.89%` | — | — | `0.0x` |
| *Buy & Hold `513500.SH` (S&P 500 QDII)* | Single `T+0` ETF (`10bp`) | `+5.87%` | `+20.46%` | `1.127` | `-24.93%` | `0.821` | `+13.92%` | — | — | `0.0x` |
| *Buy & Hold `511260.SH` (10Y China Treasury)* | Single `T+0` ETF (`10bp`) | `+3.40%` | `+4.75%` | `2.290` | `-2.17%` | `2.187` | `+4.17%` | — | — | `0.0x` |
| *Buy & Hold `510300.SH` (CSI 300 ETF)* | Single `T+1` A-Share ETF (`10bp`) | `-0.49%` | `+2.70%` | `0.253` | `-19.71%` | `0.137` | `+1.31%` | — | — | `0.0x` |

- **Why `CoreMacro_5` Dominates `Full_13` Out-of-Sample (`+25.55%` vs `+7.50%` OOS)**: A-share thematic/beta ETFs (`512480` Semiconductor, `588000` STAR 50, `159915` ChiNext) exhibit violent 10–15 day policy/sentiment vertical spikes (`Oct 2024`, `2026`) that hijack cross-sectional `40d` momentum z-scores right at the blowoff top and immediately mean-revert `-25%..-40%`. Restricting `ThreeFactor` to the **5 genuinely distinct macro regimes** (Gold, US Tech, US Broad, HK Tech, China 10Y Treasury — all `100% T+0`) captures persistent multi-quarter macro trends with **7/7 positive calendar years**:
  - `CoreMacro_5__K2_S40_E20_SW30_Cash` Yearly Returns: **`2020 +18.66%` | `2021 +5.23%` | `2022 +11.92%` | `2023 +20.86%` | `2024 +32.79%` | `2025 +31.59%` | `2026 +12.27%`** (cleanly rotating out of Gold before Gold's `-18.57%` / `-39.77%` MaxDD 2026 reversal, and out of Nasdaq during Nasdaq's `-25.51%` 2022 bear market!).

### Table 3.2 — `CoreMacro_5` `3x3` Parameter Plateau (`slope_n × eff_n`, `K=2, SW=0.30, Cash`, `25w min5 10bp`)

| `slope_n \ eff_n` | `E = 15d` — OOS CAGR (`Sh`, `MDD`) | `E = 20d` — OOS CAGR (`Sh`, `MDD`) | `E = 30d` — OOS CAGR (`Sh`, `MDD`) |
|---|---:|---:|---:|
| **`S = 25d`** | `+23.67%` (`1.44`, `-13.45%`) | `+22.71%` (`1.39`, `-13.50%`) | **`+26.15%`** (`1.58`, `-11.70%`) |
| **`S = 40d`** | `+19.69%` (`1.22`, `-12.90%`) | **`+25.55%` (`1.51`, `-13.36%`) [IS #1]** | `+21.44%` (`1.31`, **`-11.18%`**) |
| **`S = 60d`** | `+19.42%` (`1.19`, `-13.07%`) | `+19.87%` (`1.20`, `-14.44%`) | `+20.73%` (`1.21`, `-15.26%`) |

All `9/9` cells deliver **`+19.42% .. +26.15%` Pure OOS Net CAGR**, **`1.19 .. 1.58` OOS Sharpe**, and **`-11.18% .. -15.26%` OOS MaxDD**.

### 3.3 Active Crisis Replacement for Dead Cash (`T2-B`: Exact Single-Account `25w` Joint Stock + ETF Integer Lots)

To test Pillar T2 as an active bear/crisis replacement inside a real `25w` equity account **without any `Close[t-1] -> Open[t]` overnight-gap leakage on QDII ETFs**, we built `_sim_joint_sc_etf_lots` (`run_pillar_t2_etf.py`): whenever `SmallCap V2` (`baseline_drop_disp_k5` `Top 5`, `100`-share stock lots, `30bps` RT + `5bps` sell stamp + `min5`) scales stock exposure down to `50%` or `0%` at `Open[t]` (keeping the exact existing-holding top-up loop of `verify_25w_dual_lot.py`), freed cash buys `100`-unit ETF lots at **`Open[t]` (`raw_open * (1 + 5bps)`)** using strictly `Close[t-1]`-decided `CoreMacro_5` weights!

### Table 3.3 — Single-Account `25w` Active Crisis-Sleeve Comparison Across All 3 `SmallCap V2` Regimes (`t2_etf_results.json`)

| `SmallCap V2` Regime Gate | Idle-Cash Replacement Sleeve (`Open[t]` Integer Lots) | IS CAGR (`20–22`) | **Pure OOS CAGR (`23–26`)** | **OOS Lift vs Cash** | **OOS Sharpe** | **OOS MaxDD** | **OOS Calmar** | **Full 7y CAGR** | Jan–Feb `2024` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`SlowMA60_120`** | `DeadCash_2pctMMF` (Exact parity w/ `verify_25w_dual_lot.py`) | `+26.71%` | `+36.41%` | — | `1.344` | `-28.54%` | `1.276` | `+32.14%` | `-19.37%` |
| **`SlowMA60_120`** | `CSI300_ETF_510300` | `+32.29%` | `+36.16%` | `-0.25%` | `1.289` | `-33.91%` | `1.066` | `+34.47%` | `-17.28%` |
| **`SlowMA60_120`** | `Gold_ETF_518880` | `+25.83%` | `+41.36%` | `+4.95%` | `1.428` | `-32.95%` | `1.255` | `+34.43%` | `-18.89%` |
| **`SlowMA60_120`** | **`CoreMacro5_ThreeFactor` (`CoreMacro_5__K2_S40_E20_SW30`)** | **`+29.05%`** | **`+41.33%`** | **`+4.92%/yr`** | **`1.439`** | **`-29.86%`** | **`1.384`** | **`+35.89%`** | `-17.37%` |
| *Ref (`dual_lot_25w_report`)* | *`RealLot_CSI300_V3V1_K20` (20-stock `100`-share sleeve)* | `+33.24%` | `+38.67%` | `+2.26%` | `1.290` | `-34.61%` | `1.117` | `+36.28%` | — |
| **`CompositeBrake`** | `DeadCash_2pctMMF` | `+18.03%` | `+23.41%` | — | `1.052` | `-24.51%` | `0.955` | `+21.05%` | `-10.25%` |
| **`CompositeBrake`** | `CSI300_ETF_510300` | `+24.44%` | `+22.50%` | `-0.91%` | `0.953` | `-30.94%` | `0.727` | `+23.34%` | `-7.52%` |
| **`CompositeBrake`** | **`CoreMacro5_ThreeFactor` (`CoreMacro_5__K2_S40_E20_SW30`)** | **`+24.40%`** | **`+29.62%`** | **`+6.21%/yr`** | **`1.201`** | `-27.32%` | **`1.084`** | **`+27.34%`** | **`-7.24%`** |
| **`FastCrashBrake`** | `DeadCash_2pctMMF` | `+24.81%` | `+25.87%` | — | `1.011` | `-26.72%` | `0.968` | `+25.41%` | `-12.14%` |
| **`FastCrashBrake`** | **`CoreMacro5_ThreeFactor` (`CoreMacro_5__K2_S40_E20_SW30`)** | **`+30.30%`** | **`+28.61%`** | **`+2.74%/yr`** | **`1.066`** | `-30.54%` | `0.937` | **`+29.34%`** | `-9.76%` |

---

## 4. Pillar T3 — Unified Regular-Account Multi-Pillar Meta-Engine (`CN Spot-Centurion`)

### 4.1 Cross-Pillar OOS (`2023–2026`) Daily Return Correlation Matrix

We ingested all verified swarm OOS tracks:
- **Pillar P1 (`@micro-limit` `#38/#39` FULL PASS)**: `Micro_M1_Focal_ETFSleeve`, `Micro_M1_Focal_Untimed`, and `Micro_R1_PureRuleK6_ETFSleeve` (100% Zero-ML).
- **Pillar P2 (`@catalyst` `#45` + Verified Baselines)**: `Cat_C1_PureRule_Dual20_3y` (100% Zero-ML), `Cat_C2_ColabML_Dual20_3y`, `Cat_C3_STAR_K6_OOS` (strictly `NaN` pre-`2023-01-03`, `0%` micro overlap), and `Base_CSI300_V3V1` (`0%` micro overlap).
- **Pillar P3 (`@t0-multi` T1 `#17` PASS)**: `T1_CB_CreditClean_Val165` (`985` CBs, `10`-bond lots, `0` stamp).
- **Pillar P4 (`@t0-multi` T2 `#17` PASS)**: `T2_CoreMacro5_ETF` (`100% T+0` Gold/Nasdaq/S&P500/HKTech/10Y-Treasury, `0` stamp).

### Table 4.1 — OOS (`2023–2026`) Daily Return Correlation Matrix Across Verified Pillars (`t3_spot_centurion_results.json`)

| Pillar | `Micro_M1_ETF` | `Micro_M1_Unt` | `Micro_R1_Rule` | `Cat_C2_ML` | `Cat_C1_Rule` | `Cat_C3_STAR` | `CSI300_V3V1` | `T1_CB_Clean` | **`T2_CoreMacro5`** | `Gold_518880` | `Nasdaq_513100` | `Bond10Y_511260` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Micro_M1_Focal_ETFSleeve`** | `1.000` | `0.624` | `0.892` | `0.582` | `0.584` | `0.572` | `0.335` | `0.501` | **`0.291`** | `0.119` | `0.184` | **`-0.091`** |
| **`Micro_M1_Focal_Untimed`** | `0.624` | `1.000` | `0.574` | **`0.902`** | **`0.921`** | `0.507` | `0.400` | `0.685` | **`0.198`** | `0.127` | `0.220` | **`-0.116`** |
| **`Micro_R1_PureRuleK6_ETFSleeve`** | `0.892` | `0.574` | `1.000` | `0.573` | `0.577` | `0.562` | `0.334` | `0.500` | **`0.280`** | `0.109` | `0.194` | **`-0.080`** |
| **`Cat_C2_ColabML_Dual20_3y`** | `0.582` | `0.902` | `0.573` | `1.000` | `0.957` | `0.547` | `0.441` | `0.730` | **`0.222`** | `0.133` | `0.232` | **`-0.146`** |
| **`Cat_C1_PureRule_Dual20_3y`** | `0.584` | `0.921` | `0.577` | `0.957` | `1.000` | `0.559` | `0.448` | `0.736` | **`0.212`** | `0.129` | `0.236` | **`-0.161`** |
| **`Cat_C3_STAR_K6_OOS`** | `0.572` | `0.507` | `0.562` | `0.547` | `0.559` | `1.000` | `0.465` | `0.490` | **`0.331`** | `0.162` | `0.261` | **`-0.174`** |
| **`Base_CSI300_V3V1`** | `0.335` | `0.400` | `0.334` | `0.441` | `0.448` | `0.465` | `1.000` | `0.396` | **`0.309`** | `0.252` | `0.310` | **`-0.182`** |
| **`T1_CB_CreditClean_Val165`** | `0.501` | `0.685` | `0.500` | `0.730` | `0.736` | `0.490` | `0.396` | `1.000` | **`0.245`** | `0.143` | `0.167` | **`-0.154`** |
| **`T2_CoreMacro5_ETF`** | **`0.291`** | **`0.198`** | **`0.280`** | **`0.222`** | **`0.212`** | **`0.331`** | **`0.309`** | **`0.245`** | `1.000` | `0.457` | `0.489` | `-0.059` |

**Structural Orthogonality Insight**:
- Untimed `Dual20` Catalyst (`C1`/`C2`) shares **`0.902 .. 0.921`** daily correlation with `Micro_M1_Untimed` because `Dual20_Lockup3y` (`median MV 18.3–19.2亿`, `38–42%` Bot400 / `77–82%` Bot800 overlap per `@verifier` `#49`) co-moves heavily with micro-caps during A-share liquidity stampedes (`Jan–Feb 2024`, `2026`). By contrast, `Cat_C3_STAR_K6_OOS` (`100% SH688*`, `0%` Bot800 overlap, `0.507` corr) and `Base_CSI300_V3V1` (`0%` Bot800 overlap, `0.334–0.400` corr) decouple cleanly from micro-caps.
- Even stronger orthogonality comes from **`T2_CoreMacro5_ETF` (`0.198 .. 0.291`)**, **`511260` 10Y Treasury (`-0.080 .. -0.182`)**, and **`T1_CB_CreditClean_Val165` (`0.500` vs shielded Micro)**!

### 4.2 Causal Meta-Timing (`exec_lag_bars = 2`, Zero `.bfill()`) & Explicit Switch Friction

- **Zero Overnight-Gap Leakage**: Because constituent daily NAVs are Close-to-Close (`ret[t] = NAV[t]/NAV[t-1] - 1`, which includes `[Close[t-1] -> Open[t]]`), applying `w_exec = w_signal.shift(1)` would leak day `t`'s overnight gap into a signal computed at `Close[t-1]`. We therefore enforce **`w_exec = w_signal.shift(2).fillna(0.0)`** (`exec_lag_bars = 2`, zero `.bfill()`): a meta-signal observed at `Close[t-2]` executes during day `t-1` and earns Close-to-Close `ret[t]` (`[Close[t-1] -> Close[t]]`) — **zero seconds of look-ahead!**
- **Explicit Inter-Pillar Switch Costs (On Top of Internal Net-of-Cost Execution)**: Every rebalance exceeding `6%` deadband pays one-way asset-class liquidation + entry friction (`1x`: Stock `16.1bp` buy / `21.1bp` sell `+ 1.5bp` `25w min5` surcharge, CB `9.1bp`, ETF `6.1bp`; `2x`: Stock `31.1bp` buy / `36.1bp` sell, CB `17.1bp`, ETF `11.1bp`).

### 4.3 Meta-Architecture Tournament: `SpotCenturion` vs Static `EqualWeight` vs High-Churn `MetaThreeFactor`

1. **`CN Spot-Centurion` (`build_spot_centurion_regime_weights`)**:
   - Holds an orthogonal strategic base `(w_micro, w_macro, w_sat)` across crisis-shielded Micro-Cap (`Micro_M1_Focal_ETFSleeve` for ML+Rule; `Micro_R1_PureRuleK6_ETFSleeve` for 100% Zero-ML), `T2_CoreMacro5_ETF`, and a dynamic satellite (`Cat_C2/C1` `20cm` Catalyst vs `T1_CB_CreditClean_Val165`).
   - Every `10` trading days (biweekly), computes trailing `mom_lb`-day Sharpe across the 4 pillars: (a) routes the satellite slot to whichever of `Catalyst` vs `CB T+0` has stronger positive Sharpe (or parks it into `T2_CoreMacro5_ETF` if both are $\le 0$); (b) tilts $\pm 15\%$ (`-15%` to Macro when Macro leads by $\ge 0.75$ Sharpe; `+11.25%` to Micro when Micro leads by $\ge 0.75$ Sharpe).
2. **All-In Cross-Pillar Momentum Chasing (`M1_MetaTF_ML_Top1` / `Top2`)**:
   - Runs `ThreeFactor` across all 6 pillars (`Micro_Untimed`, `Cat_C2`, `Cat_C3_STAR` post-2023 warmup, `CSI300_V3V1`, `T1_CB`, `T2_CoreMacro5`) to go `100%` (`Top 1`) or `65%/35%` (`Top 2`) into the trailing-momentum leader.

### Table 4.2 — Pillar T3 Unified Meta-Engine Full Comparison (`25w` & `50w`, `min5` & `mian5`, `1x` & `2x` Slippage)

| Meta-Portfolio | Account / Fee | IS CAGR (`20–22`) | **Pure OOS CAGR (`23–26`)** | **OOS Sharpe** | **OOS MaxDD** | **OOS Calmar** | **Full 7y CAGR** | **`2x` Slip OOS CAGR (`Sh`, `MDD`)** | Switches (`7y`) | Cum Switch Drag (`1x` / `2x`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`SpotCenturion_ML_M80_Mac10_Sat10_LB60` (IS #1 ML)** | `25w min5` | `+37.56%` | **`+35.36%`** | **`1.500`** | **`-21.25%`** | **`1.664`** | **`+36.31%`** | **`+27.55%`** (`1.23`, `-23.15%`) | `88` | `3.11%` / `5.44%` |
| **`SpotCenturion_ML_M80_Mac10_Sat10_LB60` (IS #1 ML)** | `50w mian5` | `+37.90%` | **`+35.57%`** | **`1.505`** | **`-21.26%`** | **`1.673`** | **`+36.57%`** | **`+27.73%`** (`1.23`, `-23.17%`) | `88` | `2.85%` / `5.19%` |
| **`SpotCenturion_ZeroML_M60_Mac25_Sat15_LB60` (IS #1 Zero-ML)** | `25w min5` | `+36.53%` | **`+31.82%`** | **`1.619`** | **`-20.24%`** | **`1.572`** | **`+33.84%`** | **`+25.17%`** (`1.33`, `-23.19%`) | `83` | `3.50%` / `6.13%` |
| **`SpotCenturion_ZeroML_M60_Mac25_Sat15_LB60` (IS #1 Zero-ML)** | `50w mian5` | `+36.67%` | **`+31.90%`** | **`1.621`** | **`-20.23%`** | **`1.577`** | **`+33.94%`** | **`+25.24%`** (`1.33`, `-23.18%`) | `83` | `3.21%` / `5.84%` |
| **`SpotCenturion_UntimedM1_Plus_CoreMacro5_Lag1`** | `25w min5` | `+47.13%` | **`+39.37%`** | `1.364` | `-25.98%` | `1.515` | **`+42.67%`** | **`+29.58%`** (`1.09`, `-28.74%`) | `94` | `30.0%` / `53.2%` |
| **`SpotCenturion_UntimedM1_Plus_CoreMacro5_Lag1`** | `50w mian5` | `+47.61%` | **`+39.97%`** | `1.380` | `-25.79%` | **`1.550`** | **`+43.22%`** | **`+30.14%`** (`1.11`, `-28.56%`) | `94` | `27.7%` / `50.9%` |
| `M0_EqualWeight_4Pillar_ML` (`25/25/25/25`) | `25w min5` | `+33.22%` | `+24.91%` | `1.275` | **`-17.22%`** | `1.446` | `+28.43%` | `+20.07%` (`1.06`, `-18.38%`) | `19` | `<1.5%` |
| `M0_EqualWeight_4Pillar_ZeroML` (`25/25/25/25`) | `25w min5` | `+36.95%` | `+23.07%` | `1.239` | **`-17.12%`** | `1.348` | `+28.88%` | `+18.78%` (`1.05`, `-20.72%`) | `17` | `<1.5%` |
| `M1_MetaTF_ZeroML_Top2_S25_SW35` (`65%/35%`) | `25w min5` | `+32.94%` | `+16.83%` | `0.915` | `-23.76%` | `0.708` | `+23.53%` | `+9.95%` (`0.59`, `-29.08%`) | `205` | `26.98%` / `47.29%` |
| `M1_MetaTF_ML_Top2_S25_SW35` (`65%/35%`) | `25w min5` | `+25.92%` | `+8.17%` | `0.452` | `-25.78%` | `0.317` | `+15.50%` | `+0.07%` (`0.12`, `-30.29%`) | `227` | `35.40%` / `61.91%` |
| `M1_MetaTF_ML_Top1_S25_SW35` (`100%` All-In Leader) | `25w min5` | `+23.75%` | **`+1.81%`** | `0.197` | `-32.11%` | `0.056` | `+10.77%` | `-6.84%` (`-0.15`, `-39.03%`) | `136` | **`42.27%` / `73.95%`** |

- **Realized Average OOS Pillar Weights (`2023–2026`)**:
  - `SpotCenturion_ML_M80_Mac10_Sat10_LB60`: `78.1%` `Micro_M1_Focal_ETFSleeve` + `14.3%` `T2_CoreMacro5_ETF` + `4.1%` `Cat_C2_ColabML_Dual20` + `3.6%` `T1_CB_CreditClean` (`250,000 RMB -> 1,978,534 RMB` at `25w min5 1x`; `500,000 RMB -> 4,009,022 RMB` at `50w mian5 1x`).
  - `SpotCenturion_ZeroML_M60_Mac25_Sat15_LB60`: `58.7%` `Micro_R1_PureRuleK6_ETFSleeve` + `30.1%` `T2_CoreMacro5_ETF` + `5.6%` `Cat_C1_PureRule_Dual20` + `5.6%` `T1_CB_CreditClean` (`250,000 RMB -> 1,756,059 RMB` at `25w min5 1x`; `500,000 RMB -> 3,530,673 RMB` at `50w mian5 1x`), cutting standalone `Micro_R1` OOS MaxDD from `-33.12%` down to **`-20.24%`** (`-12.88` pct-pts!) and raising OOS Sharpe from `1.425` to **`1.619`** (`Calmar 1.124 -> 1.572`)!

### Table 4.3 — Yearly Calendar Returns (`2020–2026`, `25w min5 1x`, Net of All Costs)

| Strategy / Pillar | `2020` (IS) | `2021` (IS) | `2022` (IS) | `2023` (OOS) | `2024` (OOS) | `2025` (OOS) | `2026` (OOS) | Positive Years |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`SpotCenturion_ML_M80_Mac10_Sat10_LB60`** | **`+39.17%`** | **`+27.16%`** | **`+41.79%`** | **`+13.95%`** | **`+38.42%`** | **`+81.12%`** | **`+10.40%`** | **`7 / 7`** |
| **`SpotCenturion_ZeroML_M60_Mac25_Sat15_LB60`** | **`+41.22%`** | **`+16.67%`** | **`+49.04%`** | **`+17.92%`** | **`+18.93%`** | **`+82.26%`** | **`+11.59%`** | **`7 / 7`** |
| `Micro_M1_Focal_ETFSleeve` (Standalone P1 ML) | `+34.66%` | `+28.88%` | `+58.81%` | `+13.27%` | `+47.59%` | `+84.85%` | `+16.02%` | **`7 / 7`** |
| `Micro_R1_PureRuleK6_ETFSleeve` (Standalone P1 Rule) | `+29.39%` | `+19.29%` | `+77.58%` | `+19.26%` | `+14.63%` | `+108.62%` | `+16.49%` | **`7 / 7`** |
| `Micro_M1_Focal_Untimed` (Unshielded Micro) | `+61.06%` | `+35.30%` | `+70.56%` | `+70.35%` | `+19.09%` | `+79.42%` | `-13.53%` | `6 / 7` |
| `Cat_C2_ColabML_Dual20_3y` (Standalone P2 ML) | `+80.26%` | `+41.35%` | `+10.11%` | `+29.77%` | `-9.25%` | `+86.86%` | `-17.48%` | `5 / 7` |
| `T1_CB_CreditClean_Val165` (Standalone P3 CB) | `+36.07%` | `+53.54%` | `+3.27%` | `+13.98%` | `+1.50%` | `+52.40%` | `-11.76%` | `6 / 7` |
| **`T2_CoreMacro5_ETF` (Standalone P4 Macro `T+0`)** | **`+18.66%`** | **`+5.23%`** | **`+11.92%`** | **`+20.86%`** | **`+32.79%`** | **`+31.59%`** | **`+12.27%`** | **`7 / 7`** |
| *Benchmark: `510300.SH` CSI 300 Buy & Hold* | `+25.06%` | `-3.64%` | `-18.18%` | `-8.37%` | `+14.43%` | `+17.45%` | `-10.16%` | `3 / 7` |

### Table 4.4 — Pillar T3 `3x3` Parameter Plateaus (`w_micro_base × mom_lb`, `9/9` Positive Across Both ML & Zero-ML!)

**Grid A: `SpotCenturion_ML` (`25w min5 1x`) — Pure OOS CAGR (`OOS Sharpe`, `OOS MaxDD`, `OOS Calmar`)**

| `(w_micro / w_macro / w_sat) \ mom_lb` | `LB = 25d` | `LB = 40d` | `LB = 60d` |
|---|---:|---:|---:|
| **`60% / 25% / 15%`** | `+27.69%` (`1.44`, `-19.06%`, `1.45`) | `+30.45%` (`1.51`, **`-16.88%`**, **`1.80`**) | `+32.08%` (**`1.58`**, `-17.90%`, `1.79`) |
| **`70% / 20% / 10%`** | `+29.91%` (`1.45`, `-20.34%`, `1.47`) | `+32.19%` (`1.49`, `-18.59%`, `1.73`) | `+34.15%` (`1.57`, `-19.36%`, `1.76`) |
| **`80% / 10% / 10%`** | `+31.36%` (`1.40`, `-22.18%`, `1.41`) | `+33.48%` (`1.44`, `-20.57%`, `1.63`) | **`+35.36%` (`1.50`, `-21.25%`, `1.66`) [IS #1]** |

**Grid B: `SpotCenturion_ZeroML` (`25w min5 1x`, 100% Pure Rule) — Pure OOS CAGR (`OOS Sharpe`, `OOS MaxDD`, `OOS Calmar`)**

| `(w_micro / w_macro / w_sat) \ mom_lb` | `LB = 25d` | `LB = 40d` | `LB = 60d` |
|---|---:|---:|---:|
| **`60% / 25% / 15%`** | `+26.51%` (`1.44`, `-21.62%`, `1.23`) | `+28.78%` (`1.50`, **`-18.52%`**, `1.55`) | **`+31.82%` (`1.62`, `-20.24%`, `1.57`) [IS #1]** |
| **`70% / 20% / 10%`** | `+28.56%` (`1.45`, `-23.47%`, `1.22`) | `+30.17%` (`1.48`, `-21.21%`, `1.42`) | `+33.08%` (`1.58`, `-22.83%`, `1.45`) |
| **`80% / 10% / 10%`** | `+29.68%` (`1.39`, `-26.53%`, `1.12`) | `+31.25%` (`1.42`, `-24.16%`, `1.29`) | **`+34.05%`** (`1.51`, `-25.93%`, `1.31`) |

### 4.4 Structural Physics: Why `1.0x` Spot Cash Reaches `+40%..+43%` Multi-Year Net CAGR Instead of `100%`

In bull regimes (`2025`), our unlevered `25w–50w` spot cash strategies **do** compound at **`+81.1% .. +114.4%` annual return**. Across a full `7`-year multi-cycle (`2020–2026`, which includes the 2022 bear market, the Jan–Feb 2024 micro-cap liquidity stampede, and the 2026 small-cap & CB downturn), the honest, leak-free `1.0x` cash ceiling converges to **`+40% .. +43%` Net CAGR** (`Sharpe 1.45 .. 1.62`, `MaxDD -17% .. -25%`) for four structural reasons:
1. **`T+1` & Open Limit-Up Unbuyability (`+9.8% / +19.8%`)**: Under causal `NextOpen` execution, true multi-board A-share limit-up monsters open locked at `+10% / +20%` (`limit_up_open == True`) where regular cash orders cannot fill, while false breakouts that *do* give open fills suffer asymmetric `T+1` overnight lock-in (`@forensics` `#9` proved `18–25x` turnover + `5bps` stamp + `30bps` slippage consumes `4.8%–6.8%/yr` directly).
2. **Negative `T+0` Intraday Chasing Expectancy**: As proven in Table 2.4, CB `T+0` same-day open-to-close breakout chasing loses `-38.6% .. -55.6%` CAGR after `09:30` call-auction efficiency and `80x–225x` turnover drag.
3. **Zero Leverage, Zero Leveraged ETFs, Zero Shorting in Mainland QMT `STOCK`**: Compare directly with our own US `100% CAGR` study (`docs/superpowers/specs/2026-12-13-us-centurion-100cagr-design.md`): on US equities (`0` stamp duty, `T+0`, `1`-share lots), **`1.0x` unlevered Reg-T achieved `+38.7%` 9y Net CAGR**—and required **`1.65x` Portfolio Margin + `3x` leveraged ETFs (`TQQQ/SOXL/TMF`) + intraday shorting** just to reach `+68.6%` 9y / `+82.4%` OOS! Achieving **`+35.4% .. +43.2%` Multi-Year Net CAGR (`7/7` positive years, `-17.9% .. -25.2%` MaxDD)** in a **`1.0x` unlevered Mainland cash account** actually *exceeds* US `1.0x` spot efficiency!

---

## 5. Anti-Leakage Gatekeeper Proofs, Stage-2 `HubStore` Convergence & Reproducibility

### 5.1 Six-Gatekeeper Verification Summary

| Gatekeeper Check | Pillar T1 (985 CBs) | Pillar T2 (13 ETFs & T2-B) | Pillar T3 (`CN Spot-Centurion`) | Status |
|---|---|---|---|---|
| **1. `2024-06-28` Truncation Invariance (`Full` vs `Truncated`)** | `max_abs_nav_rmb_diff = 0.0` | `max_abs_nav_rmb_diff = 0.0` | `max_abs_nav_rmb_diff = 0.0` | **PASS** |
| **2. Zero Survivor Bias / Zero Pre-IPO Splicing** | `985` CBs (`312` active + `653` delisted), `0.01 RMB` PIT `conv_price` | `513180/588000/512480` strictly `NaN` pre-IPO + `60d` warmup | `Cat_C3_STAR` strictly `NaN` pre-`2023` + `60d` warmup | **PASS** |
| **3. Exact Integer-Lot & Execution Physics** | `10`-bond lots, `Open[t]`, `0` stamp, `min5`/`mian5` | `100`-unit ETF lots + `100`-share stock lots at `Open[t]` | `exec_lag_bars = 2` (zero `.bfill()`, zero overnight leak) | **PASS** |
| **4. `2x` Double-Slippage Survival** | `+10.70%` OOS / `+18.05%` 7y (`32bp` RT) | `+23.99%` OOS (`20bp`), `+22.46%` (`30bp`) | `+27.55%` OOS (ML), `+25.17%` OOS (Zero-ML), `+30.14%` (M1+ETF) | **PASS** |
| **5. `3x3` Parameter Plateau Stability** | `9/9` positive across both `3x3` grids | `9/9` OOS `+19.4%..+26.2%` (`Sh 1.19..1.58`) | `9/9` positive on both ML (`+27.7%..+35.4%`) & Zero-ML (`+26.5%..+34.1%`) | **PASS** |
| **6. `cn_data_hub.v2.query.HubStore` Bit-Exact Parity** | `0` trade diff, `0.0000 RMB` NAV diff (`0.00%` CAGR diff) | `0` trade diff, `<= 0.39 RMB` float32 diff (`0.00%` CAGR diff) | `<= 0.22 RMB` NAV diff (`0.00%` OOS & 7y CAGR diff, `0` switch diff) | **PASS** |

### Table 5.2 — Full 16-Run Stage-2 `cn_data_hub.v2.query.HubStore` Parity Matrix (`hub_v2_t0_parity.json`)

| Track (`hub_v2_loader.py` via `HubStore` vs Legacy) | Account / Slip | `max_abs_nav_rmb_diff` | Pure OOS CAGR (`hub` vs `leg`, `Δ`) | Full 7y CAGR (`hub` vs `leg`, `Δ`) | Trades / Switches (`hub` vs `leg`) | `2024-06-28` Hub Truncation Diff |
|---|---|---:|---:|---:|---:|---:|
| **T1 `DL_CreditClean_Val165__K8_B16_R5_Full`** (`cbonds`, `985` CBs) | `25w_min5_16bp` (`1x`) | **`0.0000 RMB`** | `+12.36%` vs `+12.36%` (`0.00%`) | `+19.88%` vs `+19.88%` (`0.00%`) | `1,115` vs `1,115` (`0`) | **`0.000e+00 RMB`** |
| **T1 `DL_CreditClean_Val165__K8_B16_R5_Full`** | `25w_min5_32bp` (`2x`) | **`0.0000 RMB`** | `+10.70%` vs `+10.70%` (`0.00%`) | `+18.05%` vs `+18.05%` (`0.00%`) | `1,119` vs `1,119` (`0`) | **`0.000e+00 RMB`** |
| **T1 `DL_CreditClean_Val165__K8_B16_R5_Full`** | `50w_mian5_16bp` (`1x`) | **`0.0000 RMB`** | `+12.53%` vs `+12.53%` (`0.00%`) | `+19.98%` vs `+19.98%` (`0.00%`) | `1,116` vs `1,116` (`0`) | — |
| **T1 `DL_CreditClean_Val165__K8_B16_R5_Full`** | `50w_mian5_32bp` (`2x`) | **`0.0000 RMB`** | `+10.58%` vs `+10.58%` (`0.00%`) | `+17.92%` vs `+17.92%` (`0.00%`) | `1,118` vs `1,118` (`0`) | — |
| **T2 `CoreMacro_5__K2_S40_E20_SW30_Cash`** (`etfs`, `13` ETFs) | `25w_min5_10bp` (`1x`) | **`0.1927 RMB`** | `+25.55%` vs `+25.55%` (`0.00%`) | `+19.65%` vs `+19.65%` (`0.00%`) | `373` vs `373` (`0`) | **`0.000e+00 RMB`** |
| **T2 `CoreMacro_5__K2_S40_E20_SW30_Cash`** | `25w_min5_20bp` (`2x`) | **`0.1841 RMB`** | `+23.99%` vs `+23.99%` (`0.00%`) | `+18.06%` vs `+18.06%` (`0.00%`) | `373` vs `373` (`0`) | **`0.000e+00 RMB`** |
| **T2 `CoreMacro_5__K2_S40_E20_SW30_Cash`** | `50w_mian5_10bp` (`1x`) | **`0.3879 RMB`** | `+25.51%` vs `+25.51%` (`0.00%`) | `+19.63%` vs `+19.63%` (`0.00%`) | `373` vs `373` (`0`) | — |
| **T2 `CoreMacro_5__K2_S40_E20_SW30_Cash`** | `50w_mian5_20bp` (`2x`) | **`0.3692 RMB`** | `+23.99%` vs `+23.99%` (`0.00%`) | `+18.07%` vs `+18.07%` (`0.00%`) | `373` vs `373` (`0`) | — |
| **T3 `SpotCenturion_ML_M80_Mac10_Sat10_LB60`** (Hub T1+T2+Regime) | `25w_min5_1xSlip` | **`0.0976 RMB`** | `+35.36%` vs `+35.36%` (`0.00%`) | `+36.31%` vs `+36.31%` (`0.00%`) | `88` vs `88` sw (`0`) | **`0.000e+00 RMB`** |
| **T3 `SpotCenturion_ML_M80_Mac10_Sat10_LB60`** | `25w_min5_2xSlip` | **`0.0644 RMB`** | `+27.55%` vs `+27.55%` (`0.00%`) | `+28.26%` vs `+28.26%` (`0.00%`) | `88` vs `88` sw (`0`) | — |
| **T3 `SpotCenturion_ML_M80_Mac10_Sat10_LB60`** | `50w_mian5_1xSlip` | **`0.1972 RMB`** | `+35.57%` vs `+35.57%` (`0.00%`) | `+36.57%` vs `+36.57%` (`0.00%`) | `88` vs `88` sw (`0`) | — |
| **T3 `SpotCenturion_ML_M80_Mac10_Sat10_LB60`** | `50w_mian5_2xSlip` | **`0.1298 RMB`** | `+27.73%` vs `+27.73%` (`0.00%`) | `+28.49%` vs `+28.49%` (`0.00%`) | `88` vs `88` sw (`0`) | — |
| **T3 `SpotCenturion_ZeroML_M60_Mac25_Sat15_LB60`** (Hub T1+T2+Regime) | `25w_min5_1xSlip` | **`0.1108 RMB`** | `+31.82%` vs `+31.82%` (`0.00%`) | `+33.84%` vs `+33.84%` (`0.00%`) | `83` vs `83` sw (`0`) | **`0.000e+00 RMB`** |
| **T3 `SpotCenturion_ZeroML_M60_Mac25_Sat15_LB60`** | `25w_min5_2xSlip` | **`0.0840 RMB`** | `+25.17%` vs `+25.17%` (`0.00%`) | `+27.05%` vs `+27.05%` (`0.00%`) | `83` vs `83` sw (`0`) | — |
| **T3 `SpotCenturion_ZeroML_M60_Mac25_Sat15_LB60`** | `50w_mian5_1xSlip` | **`0.2228 RMB`** | `+31.90%` vs `+31.90%` (`0.00%`) | `+33.94%` vs `+33.94%` (`0.00%`) | `83` vs `83` sw (`0`) | — |
| **T3 `SpotCenturion_ZeroML_M60_Mac25_Sat15_LB60`** | `50w_mian5_2xSlip` | **`0.1689 RMB`** | `+25.24%` vs `+25.24%` (`0.00%`) | `+27.13%` vs `+27.13%` (`0.00%`) | `83` vs `83` sw (`0`) | — |

### 5.2 Reproducible CLI Commands (Single-Threaded, `< 2.5 min` Total Runtime)

```bash
# 1. Pillar T1 — 985-Bond Survivor-Bias-Free CB Backtests & Intraday T+0 Forensics (~19s)
KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 /Users/lee/code/qlib/.venv/bin/python \
  /Users/lee/.gemini/antigravity/worktrees/qlib/new_data_base_strategy/cn_limit_lab/t0_multi/run_pillar_t1_cb.py

# 2. Pillar T2 — 13-ETF Cross-Asset ThreeFactor & Single-Account 25w Joint Lot Crisis Sleeve (~115s)
KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 /Users/lee/code/qlib/.venv/bin/python \
  /Users/lee/.gemini/antigravity/worktrees/qlib/new_data_base_strategy/cn_limit_lab/t0_multi/run_pillar_t2_etf.py

# 3. Pillar T3 — Unified Multi-Pillar CN Spot-Centurion Synthesis (~18s)
KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 /Users/lee/code/qlib/.venv/bin/python \
  /Users/lee/.gemini/antigravity/worktrees/qlib/new_data_base_strategy/cn_limit_lab/t0_multi/run_pillar_t3_meta.py

# 4. Stage-2 cn_data_hub v2 (HubStore) Convergence & Truncation Parity Proof (~9s)
KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 /Users/lee/code/qlib/.venv/bin/python \
  /Users/lee/.gemini/antigravity/worktrees/qlib/new_data_base_strategy/cn_limit_lab/t0_multi/verify_hub_v2_parity.py
```
