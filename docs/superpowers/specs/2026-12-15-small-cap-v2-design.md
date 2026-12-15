# SmallCap V2 (25w–50w A-Share Small/Micro-Cap Upgrade) — Design & Contract Spec

> **Date**: 2026-12-15
> **Branch**: `qlib` `my-research`
> **Goal**: Upgrade A-share small/micro-cap alpha strategy for **25w–50w capital** (Full A-shares incl. STAR `SH688` + `Main+ChiNext` ablation), delivering BOTH **Track A (Pure Aggressive Alpha)** and **Track B (Standalone Anti-Stampede Core)**, strictly out-of-sample verified on 2020–2026 (14 semi-annual folds, zero look-ahead).

---

## 1. Directories & Artifacts (Strict Ownership)

- Code package: `/Users/lee/code/qlib/small_cap_v2/`
- Cache & datasets: `/Users/lee/.qlib/small_cap_v2_cache/`
- Reports & outputs: `/Users/lee/code/qlib/outputs/small_cap_v2/`
- Existing raw local data (read-only):
  - `/Users/lee/.qlib/qlib_data/cn_data_full/small_cap_cache/panels/*.parquet` (2019-01-02 ~ 2026-12-14, 5,464 stocks)
  - `/Users/lee/.qlib/qlib_data/cn_data_full/small_cap_cache/yjbb/*.parquet` (28 quarters `20191231` ~ `20260930`, 5,851 stocks, with exact `最新公告日期`, `营业总收入-同比增长`, `营业总收入-季度环比增长`, `净利润-同比增长`, `净利润-季度环比增长`, `每股收益`, `每股净资产`, `净资产收益率`, `每股经营现金流量`, `销售毛利率`, `所处行业`)
  - `/Users/lee/.qlib/qlib_data/cn_data_full/small_cap_cache/benchmarks.parquet` (`SH000300`, `SH000852`, `SZ399303`)
  - `/Users/lee/.qlib/models/rolling_small_cap/pred_lgb_5d.parquet` & `pred_lgb_10d.parquet` (V1 baseline OOS predictions)
  - `/Users/lee/.qlib/csi300_v2_cache/v3_live_signals.parquet` & `/Users/lee/code/qlib/outputs/csi300_v2/` (CSI300 V3+V1 for Track B rotation & 3-strategy synergy)

---

## 2. Dataset Schema Contract (`build_dataset.py`)

Outputs under `/Users/lee/.qlib/small_cap_v2_cache/`:
1. `small_cap_v2_dataset.parquet` — flat `pd.DataFrame` sorted by `["date", "code"]` covering **all `in_train2000` rows** (i.e., `tradable & ~is_st & listed_days >= 60 & mv_rank_base <= 2000`, ~3.6M rows across 2019-01-02 ~ 2026-12-14; all features `float32` so file is compact ~350–500 MB!).
   - **Important**: Also save `small_cap_v2_universe_panels.parquet` or keep full-panel lookup via `small_cap_cache/panels` so `backtest_engine.py` has exact next-day prices/limits for any stock even if it temporarily exits `in_train2000` (e.g., grows out of bottom 2000 while held!). Specifically, `build_dataset.py` MUST save `small_cap_v2_exec_panels.npz` or lightweight parquet panels (`adj_open`, `adj_close`, `raw_open`, `raw_close`, `circ_mv`, `amount_yuan`, `is_st`, `limit_up_open`, `limit_down_open`, `limit_up_close`, `limit_down_close`, `listed_days`, `pit_fin_risk`, `elig_safe`, `mv_rank_safe`) OR `backtest_engine.py` reads directly from `small_cap_cache/panels` + derived `adj_open`/`limit_up_open`/`limit_down_open`. To keep contracts airtight, `build_dataset.py` writes `exec_aux_panels/` (tiny parquet files: `adj_open.parquet`, `limit_up_open.parquet`, `limit_down_open.parquet`, `exact_pit_fin_risk.parquet`, `industry_map.parquet`) into `/Users/lee/.qlib/small_cap_v2_cache/exec_aux_panels/`.
2. `small_cap_v2_regime.parquet` — indexed by `date` (`datetime64[ns]`), ~24 strictly causal market & micro-cap crowding/stress features (all computed using information available at close of day `T`):
   - Micro-cap EW (`Bot400` and `Bot1000`, strictly causal `pool.shift(1)`) returns (`1d/5d/10d/20d/60d`), realized vol (`10d/20d/60d`), drawdown from 60d/120d high, `MA20/MA60/MA120` ratios;
   - Cross-market relative strength: `Bot400 / CSI300` (`5d/20d/60d` rel ret), `Bot400 / CSI1000` (`20d` rel ret), `CSI300` vs `MA60`, `CSI1000` vs `MA60`, `GZ2000` vs `MA60`;
   - Micro-cap stress & crowding indicators:
     - `bot400_breadth_ma20`, `bot400_breadth_ma60` (% of Bot400 stocks > MA20 / MA60)
     - `bot400_limdn_ratio`, `bot1000_limdn_ratio` (% hitting limit down today), plus 5d moving average
     - `bot400_limup_ratio` (% hitting limit up today)
     - `bot400_turn_z60`, `bot400_amt_share_z60` (Bot400 share of total A-share turnover — classic micro-cap crowding proxy!)
     - `bot400_cs_disp_20d` (cross-sectional return dispersion in Bot400)
     - `bot400_illiq_z60` (Amihud illiquidity spike — liquidity crunch / stampede detector!)
3. `small_cap_v2_meta.json` — exact feature names grouped by category (`price_vol`, `microstructure`, `liquidity_size`, `pit_fundamental`, `industry_rel`), target names, row counts, yearly coverage, causality check summary.

### Required Columns in `small_cap_v2_dataset.parquet`

- **Metadata / Masks (NEVER used as features; trainers exclude via `NON_FEATURE_EXACT` / prefixes)**:
  - `date` (`datetime64[ns]`), `code` (`str`), `board` (`int8`: 0=main, 1=chinext, 2=star), `industry_id` (`int16`, -1 if unknown)
  - `circ_mv`, `raw_open`, `raw_close`, `adj_open`, `adj_close`, `amount_yuan`, `listed_days`
  - `is_st` (`bool`), `pit_fin_risk` (`bool`), `elig_safe` (`bool`: tradable & ~is_st & listed>=1095 & raw_close>=2.0 & amt_med20>=2e7 & ~pit_fin_risk)
  - `mv_rank_base` (`int32`, rank within `base_elig`), `mv_rank_safe` (`int32`, rank within `elig_safe`, 999999 if not elig_safe)
  - `in_bot400` (`bool`), `in_bot800` (`bool`), `in_bot1500` (`bool`), `in_train2000` (`bool`)
  - `is_limit_up_t1_open`, `is_limit_down_t1_open`, `is_suspended_t1` (`bool`, for diagnostic filtering only — NEVER features!)

- **Feature Groups (~105 strictly causal `float32` features, ALL computed at close of day `T` with zero future access)**:
  1. **Multi-horizon Price, Momentum, Reversal & Volatility (`price_vol`, ~32 dims)**:
     - `roc_1`, `roc_2`, `roc_3`, `roc_5`, `roc_10`, `roc_20`, `roc_40`, `roc_60`, `roc_120`
     - `mom_20_5` (`adj_close.shift(5) / adj_close.shift(20) - 1`, skipping recent 5d reversal!), `mom_60_5`, `mom_60_20`, `mom_120_20`
     - `vol_5`, `vol_10`, `vol_20`, `vol_60`, `vol_ratio_5_20`, `vol_ratio_20_60`
     - `ma_bias_5`, `ma_bias_10`, `ma_bias_20`, `ma_bias_60`
     - `max_dd_20`, `max_dd_60`, `pos_in_hl_5`, `pos_in_hl_20`, `pos_in_hl_60`
     - `skew_20`, `kurt_20`, `pos_days_10`, `pos_days_20`
  2. **Overnight/Intraday Split & VWAP Microstructure Proxies (`microstructure`, ~26 dims)**:
     - Exact `raw_vwap = amount_yuan / vol_shares.replace(0, nan)` (already verified clean in `panels`; clip/guard if ratio to `raw_close` outside `[0.75, 1.25]`)
     - `overnight_ret_1d` (`adj_open / adj_close.shift(1) - 1`), `overnight_ret_5d`, `overnight_ret_20d`
     - `intraday_ret_1d` (`raw_close / raw_open - 1`), `intraday_ret_5d`, `intraday_ret_20d`
     - `overnight_minus_intraday_1d`, `overnight_minus_intraday_5d`, `overnight_minus_intraday_20d`
     - `close_vs_vwap_1d` (`raw_close / raw_vwap - 1`), `close_vs_vwap_5d`, `close_vs_vwap_20d`
     - `vwap_vs_open_1d`, `vwap_vs_open_5d`, `vwap_vs_open_20d`
     - `hl_range_1d`, `hl_range_5d`, `upper_shadow_1d`, `lower_shadow_1d`, `close_pos_in_range_5d`, `close_pos_in_range_20d`
     - `parkinson_vol_20d`, `garman_klass_vol_20d`
     - `up_down_vol_ratio_20d` (upside vs downside semi-variance ratio)
     - `smart_money_daily_5d`, `smart_money_daily_20d` (`|ret_1d| / sqrt(turn_pct + 0.01)` weighted return proxy)
  3. **Liquidity, Turnover, Volume-Price & Size (`liquidity_size`, ~18 dims)**:
     - `log_mv`, `log_price` (`log(raw_close)`), `log_amt_5`, `log_amt_20`, `log_amt_60`
     - `turn_1`, `turn_5`, `turn_20`, `turn_60`, `turn_std_20`, `turn_cv_20` (`turn_std_20 / (turn_20 + 0.05)`)
     - `turn_ratio_5_20`, `turn_ratio_20_60`, `amt_ratio_5_20`
     - `illiq_5`, `illiq_20`, `vol_ret_corr_20`, `amt_ret_corr_20`
  4. **Exact-PIT Fundamentals & PEAD (`pit_fundamental`, ~16 dims)**:
     - Strictly gated by **`NOTICE_DATE < trade_date`** using `yjbb/*.parquet` `最新公告日期` (fallback to statutory date only if `最新公告日期` missing/unparseable; NEVER allow `NOTICE_DATE >= trade_date`!).
     - `pit_ep` (`pit_ann_np / circ_mv`), `pit_bp` (`pit_bps / raw_close`), `pit_sp` (`pit_ann_rev / circ_mv`)
     - `pit_roe_val`, `pit_gross_margin`, `pit_ocf_to_np` (`每股经营现金流量 / max(|每股收益|, 0.05)` clipped `[-5, 5]`), `pit_ocf_yield` (`每股经营现金流量 / raw_close`)
     - `pit_rev_yoy`, `pit_rev_qoq`, `pit_np_yoy`, `pit_np_qoq`
     - `pit_roe_chg` (QoQ / YoY change in ROE), `pit_np_accel` (acceleration in net profit YoY)
     - `pit_days_since_notice` (calendar days since latest `NOTICE_DATE`, clipped `[1, 180]`, log-transformed)
     - `pit_pead_ret_5d` (cumulative stock return from `NOTICE_DATE` to `min(NOTICE_DATE+5, T)` if announced within 40d, else 0 — pure causal post-earnings drift!), `pit_pead_active` (`1.0` if `1 <= days_since_notice <= 20` else `0.0`)
  5. **Industry-Relative, Size-Bucket-Relative & Idiosyncratic Features (`industry_rel`, ~14 dims)**:
     - Causal industry assignment: latest non-null `所处行业` from `yjbb` with `NOTICE_DATE < trade_date` (fallback: earliest available Q1/Q3 industry label strictly forward-filled; note industry sector membership is quasi-static, still enforce causal `ffill`!).
     - `ind_rel_ret_1d`, `ind_rel_ret_5d`, `ind_rel_ret_20d`, `ind_rel_ret_60d` (stock return minus equal-weight industry mean)
     - `ind_mom_5d`, `ind_mom_20d`, `ind_mom_60d` (industry EW momentum)
     - `ind_rel_turn_20d`, `ind_rel_bp`, `ind_rel_roe`
     - `beta_bot1000_20d` (20d rolling beta to EW Bot1000), `idio_vol_20d` (20d residual volatility vs EW Bot1000)
     - `mv_rel_ret_5d`, `mv_rel_ret_20d` (return relative to same size decile inside `train2000`)

- **Targets (Strictly Future-Aligned, NEVER features)**:
  - `adj_open = raw_open * (adj_close / raw_close)` (verified for splits/dividends; guard `raw_close > 0`)
  - `y_1d_open` = `adj_open[T+2] / adj_open[T+1] - 1`
  - `y_3d_open` = `adj_open[T+4] / adj_open[T+1] - 1`
  - `y_5d_open` = `adj_open[T+6] / adj_open[T+1] - 1`
  - `y_10d_open` = `adj_open[T+11] / adj_open[T+1] - 1`
  - `y_5d_close` = `adj_close[T+6] / adj_close[T+1] - 1`
  - Cross-sectional winsorization at `[0.5%, 99.5%]` per date before residualization (only on target construction; each date strictly independent — zero cross-date leakage!):
    - `y_1d_open_szneut`, `y_3d_open_szneut`, `y_5d_open_szneut`: per-date OLS residual of winsorized `y_*_open` against `[1, log_mv]` minus industry median within `in_train2000`.
    - `y_3d_open_soft`: `0.5 * cs_z(y_3d_open) + 0.5 * cs_z(y_3d_open_szneut)`

---

## 3. Walk-Forward Validation & Anti-Leakage Discipline

- **14 Semi-Annual Folds (`2020H1` ~ `2026H2`)**:
  - Test windows: `2020-01-01..2020-06-30`, `2020-07-01..2020-12-31`, ..., `2026-07-01..2026-12-31` (clamped to latest panel date).
  - **Strict Purge Gaps**: `>= 15` trading days strictly between `max(train_date)` and `min(valid_date)`, AND `>= 15` trading days strictly between `max(valid_date)` and `min(test_date)` (`>= 22` calendar days, safely exceeding 10d label horizon!).
  - Fold 1 (`2020H1`): `train = 2019-01-02 .. ~2019-09-10`, `valid = ~2019-10-10 .. ~2019-12-09` (~40 trading days).
  - Fold 2 (`2020H2`): `train = 2019-01-02 .. ~2020-03-01`, `valid = ~2020-03-25 .. ~2020-06-05` (~50 trading days).
  - Folds 3–14 (`2021H1` ~ `2026H2`): expanding `train` from `2019-01-02`, `valid` = ~100–120 trading days preceding `test` minus purge gap.
  - **IS vs OOS Boundary**:
    - `2020–2022` (Folds 1–6) = **IS**: feature ablation, model ensemble weights, and Track B risk-control rule selection.
    - `2023–2026` (Folds 7–14) = **Pure OOS**: untouched final benchmark!

---

## 4. Model Matrix Contracts

### 4.1 GBDT Suite (`train_gbdt.py` → `pred_gbdt_oof.parquet`, `gbdt_metrics.json`)
- Feature preprocessing: per-date cross-sectional rank-percentile `[0, 1]` inside `in_train2000` (plus raw `log_mv` rank), zero cross-date leakage!
- **IS Feature Ablation (2020–2022 only)**: compare `Base42 (legacy features)` vs `Full105 (all 5 groups)` on `lgb_open_3d` and `lgb_szneut_3d`.
- **7 Models across 14 Folds** (2-seed average for LGB, GPU-accelerated CatBoost if CUDA available else CPU):
  1. `lgb_open_1d`: LightGBM Huber on `cs_demean(y_1d_open)` (early-stopped by validation `cs_ic`)
  2. `lgb_open_3d`: LightGBM Huber on `cs_demean(y_3d_open)`
  3. `lgb_open_5d`: LightGBM Huber on `cs_demean(y_5d_open)`
  4. `lgb_szneut_3d`: LightGBM Huber on `y_3d_open_szneut` (pure stock-picking alpha orthogonal to size!)
  5. `lgb_rank_3d`: LightGBM `lambdarank` with **Top-Tail weighted relevance labels** (top 5% = 5, top 10% = 4, top 20% = 3, top 40% = 2, mid = 1, bottom 25% = 0, `eval_at=[20, 50]`) on `y_3d_open_soft` — directly solves D8-peak / D10-drop non-monotonicity!
  6. `cat_open_3d`: CatBoost RMSE on `cs_z(y_3d_open)`
  7. `cat_szneut_3d`: CatBoost RMSE on `cs_z(y_3d_open_szneut)`
- **Fixed Blends** (strictly per-date cross-sectional z-score within `in_train2000`):
  - `gbdt_open_blend` = equal-weight z-score mean of `(lgb_open_1d, lgb_open_3d, lgb_open_5d, lgb_rank_3d, cat_open_3d)`
  - `gbdt_szneut_blend` = equal-weight z-score mean of `(lgb_szneut_3d, lgb_rank_3d, cat_szneut_3d)`

### 4.2 Deep Suite (`train_deep_colab.py` → `pred_deep_oof.parquet`, `deep_metrics.json`)
- **2 Orthogonal Deep Architectures across 14 Folds (Colab A100 GPU, 3 seeds per fold, AMP bf16/fp16)**:
  1. `SmallCapMasterNet` (`master_open`, `master_szneut`):
     - Consumes 20-day sequence `[N, T=20, F]` + Day-T microstructure skip + `small_cap_v2_regime` (24 dims) market/crowding gating!
     - **Scalable Cross-Sectional Attention for N=2000 stocks**: uses **Inducing-Point / Linear-Complexity Cross-Sectional Attention (PMA / Set-Transformer with M=32 learnable market-factor prototypes)** so complexity is $O(N \cdot M)$ instead of $O(N^2)$ — fast and zero OOM on A100 even at $N=2000$!
     - Multi-head outputs: `y_1d_open`, `y_3d_open`, `y_5d_open`, `y_3d_open_szneut`.
     - Loss: `0.30 * Pearson_IC + 0.20 * SoftSpearman_IC + 0.50 * TopTail_ListNet` (with temperature-sharpened Top-20 / Top-50 softmax focusing explicitly on top-decile monotonicity!).
  2. `SmallCapGRUNet` (`gru_open`, `gru_szneut`):
     - 2-layer Bi-GRU over historical `[t-19..t]` + Gated Residual Feature Gate + Day-T skip + Cross-Sectional Latent Demeaning, same Top-Tail composite loss.
- Per-fold train-only fit winsorization (0.5%/99.5%) + mean/std standardization + 0-imputation (zero leakage!).

---

## 5. Backtest, 25w/50w Lot Realism & Dual-Track Evaluation (`backtest_engine.py`, `run_evaluation.py`)

### 5.1 Realistic Execution Modes
- **`NextOpen` (Primary)**:
  - Signal at close of `T` → execute at `raw_open[T+1]` (returns tracked via `adj_open[T+2]/adj_open[T+1] - 1` or mark-to-market close with exact open-execution trade price).
  - **Strict Open-Lock Rules**:
    - Cannot BUY on `T+1` if suspended (`amount <= 0`) OR open-limit-up (`raw_open[T+1] >= prev_raw_close * (1 + lim_pct - 0.002)`).
    - Cannot SELL on `T+1` if suspended OR open-limit-down (`raw_open[T+1] <= prev_raw_close * (1 - lim_pct + 0.002)`).
    - Delisting force-close at last valid trading bar with configurable `delist_haircut` (`0%` and `20%`).
- **`NextClose` (Comparison Parity)**:
  - Exact parity with `small_cap/engine.py` (`T` close signal → `T+1` close execution).

### 5.2 Exact 25w / 50w Integer-Lot Cash Simulator
- Simulates actual RMB portfolio (`capital = 250_000` and `500_000`) with exact cash + integer share holdings:
  - Main Board (`SH60/SZ00`) & ChiNext (`SZ30`): buy in multiples of **100 shares**; sell full position cleanly.
  - STAR Market (`SH68`): buy minimum **200 shares** (then 1-share increment, per SSE STAR rule; if slot budget < `200 * price`, skip stock and carry to next candidate!).
  - Fees: buy `max(min_comm, amt * 0.00011)` + one-way slippage; sell `max(min_comm, amt * 0.00011) + amt * 0.0005` (stamp duty) + one-way slippage. Test BOTH `min_comm = 0` (免5) and `min_comm = 5` (标准最低 5 元) across `0 / 20 / 30 / 50 bps` RT slippage!

### 5.3 Evaluation Matrix (`run_evaluation.py` → `outputs/small_cap_v2/comparison_report.md`)
1. **Decile Monotonicity Diagnostics (`D1..D10` + `Top5%`)**: V1 `pred_lgb_5d` vs V2 GBDT vs V2 Deep vs V2 Fusion across `Bot400`, `Bot800`, `Bot1500` (IS 2020–2022 & OOS 2023–2026).
2. **Track A (Pure Aggressive Alpha — Full-Invested)**:
   - Universe ablation: `Bot400` vs `Bot800` vs `Bot1500`; `All-A (incl. STAR)` vs `Main+ChiNext`.
   - Score blend ablation (selected on IS 2020–2022): `Pure V2 Alpha` vs `V2 Alpha + Size Tilt (70/30, 50/50)` vs `V2 MineSweep + Size`.
   - Execution ablation: `Cascade TopK/DropN/HoldThresh` (`K=15/20/25`, `Drop=2/3`, `Hold=3/5`) vs `Weekly Buffer`; `NextOpen` vs `NextClose`.
   - Stress tests: `0 / 20 / 30 / 50 bps` RT slip, `-20%` delisting haircut, **25w & 50w integer-lot (免5 & ¥5 min)**!
3. **Track B (Standalone Anti-Stampede Core — Target MDD `-20% ~ -25%`)**:
   - Benchmark vs legacy `micro_ml25_k50_slowrot` (`MA60/120 → CSI300`).
   - Test causal IS-selected anti-stampede overlays on top of Track A winner:
     - `B1_CrashBrake`: asymmetric micro-cap crash brake (10d drawdown / limit-down ratio surge / breadth collapse → cut to 20–30%, fast V-reentry above MA10 or breadth rebound)
     - `B2_VolTarget_Crowding`: realized vol targeting + Bot400 turnover-share crowding cap
     - `B3_Composite`: CrashBrake + mild trend filter
   - Defensive sleeve comparison: **Cash / 2% MMF** vs **CSI300 Index** vs **CSI300 V3+V1 Alpha Strategy**!
4. **Portfolio Synergy (2023–2026 OOS)**: `SmallCap V2 (Track A/B)` + `CSI300 V3+V1` (+ `STAR`) correlation, static & dynamic rotation Sharpe/MDD!
