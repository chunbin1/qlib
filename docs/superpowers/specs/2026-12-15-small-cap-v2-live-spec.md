# SmallCap V2 Production Integration Spec (Step 1: `cn_data_hub` + Live Export & Step 2: `cb-quant` + QMT `09:35`)

> **Date**: 2026-12-15
> **Champion Strategy**: `micro_v2_bot800_k20_open_v3rot` — `SmallCap V2 GBDT (base42) Bot800 MineSweep 25% + Size · Cascade K20/D2/H5 · T+1 09:35 NextOpen + SlowMA60/120 → CSI300 V3+V1 K20` (25w 万一免五 verified clean: 7y `+41.00%` / OOS `+39.55%` / Sh `1.39` / MDD `-28.55%`; 50w `+43.30%` / OOS `+41.21%`).
> **Companion Strategies**:
> - `micro_v2_bot800_k20_open_full` (Track A full-invested micro-cap, `def_target = 0.0`)
> - `micro_v2_bot800_k20_open_mmf` (`SlowMA60/120` 100%/70%/35% micro-cap + Cash/MMF, zero CSI300 linkage)
> **Zero Qlib Library Dependency**: All new Step 1 & Step 2 modules use pure Python + Parquet + LightGBM/CatBoost (`0` `import qlib`).

---

## Step 1A: `cn_data_hub` Phase 2 Adapter (`hub-adapter`)

1. **`cn_data_hub/providers/hithink.py` & `cn_data_hub/chain.py`**:
   - Expose `ProviderChain.all_universe() -> dict[str, InstrumentInfo]` (covers Main `SH60/SZ00`, ChiNext `SZ30`, STAR `SH68` via Hithink `/api/meta/tickers/list` with automatic Tencent fallback; preserves `star_universe()` unchanged).
   - Check whether Hithink daily dump / API provides `turnover_rate` or `float_shares`; if present use directly, otherwise cleanly support Tencent `qt.gtimg.cn` / `newfqkline` batch turnover + circ_mv supplement without breaking `RAW_BAR_COLUMNS` or I1.
2. **`cn_data_hub/pipelines/micro_panels.py`** (NEW):
   - Entrypoint: `update_micro_panels(target_date=None, cache_dir=~/.qlib/qlib_data/cn_data_full/small_cap_cache, v2_cache_dir=~/.qlib/small_cap_v2_cache, chain=None, refresh_yjbb=False) -> dict[str, Any]`.
   - Uses `ProviderChain` (Hithink `daily-k-10d` primary + Tencent auto-fallback + 20-stock cross-check + I3 STAR unit guard + I2 multiplicative exchange adjustment) to append ONLY `date > last_panel_date` (strict **I1 No History Rewrite**!) to:
     - `small_cap_cache/panels/{raw_open,raw_close,raw_high,raw_low,adj_close,vol_shares,turn_pct,amount_yuan,float_shares,circ_mv,is_st,limit_up,limit_down,listed_days,pit_bps,pit_roe,pit_ann_rev,pit_ann_np,pit_fin_risk,pit_has_fin}.parquet`
     - `small_cap_cache/benchmarks.parquet` (`SH000300`, `SH000852`, `SZ399303`)
     - `small_cap_v2_cache/exec_aux_panels/{adj_open,limit_up_open,limit_down_open,exact_pit_fin_risk}.parquet`
   - **Quarterly PIT `yjbb` Append-Only Guard**: when `refresh_yjbb=True` (or during Q1/Q2/Q3/Q4 filing windows), fetch latest AkShare `stock_yjbb_em` quarters and strictly preserve **first-seen `NOTICE_DATE`** in an append-only ledger (`first_notice_dates.parquet`) so EastMoney's +1yr comparative overwrite can NEVER mutate historical effective dates (`NOTICE_DATE < trade_date` strictly enforced!).
   - Uses `StoreLock` + atomic `tmp -> fsync -> os.replace` writes.
   - Shadow check: verify against latest 5 trading days of existing `small_cap_cache/panels/` (dry-run / sandbox copy, never mutating live history!).

---

## Step 1B: Live Single-Fold Trainer & Daily Exporter (`gbdt-trainer` + `wingpu-runner`)

1. **`small_cap_v2/export_v2_live.py`** (100% standalone, zero `import qlib`, modeled on `csi300_v2/export_v3_live.py`):
   - **Models (`base42` clean ensemble — 6 model families × 2 seeds `[42, 2024]` = 12 boosters, NO `lgb_rank_3d`!)**:
     - `lgb_open_1d`, `lgb_open_3d`, `lgb_open_5d`, `lgb_szneut_3d` (LightGBM Huber, exact hyperparams & `cs_ic` early stopping from `train_gbdt.py`)
     - `cat_open_3d`, `cat_szneut_3d` (CatBoost RMSE, GPU when `--use-gpu` & CUDA available else CPU)
     - Composite live signals (per-date cross-sectional z-score within `in_train2000`):
       - `gbdt_clean_open = mean(cs_z(lgb_open_1d), cs_z(lgb_open_3d), cs_z(lgb_open_5d), cs_z(cat_open_3d))`
       - `gbdt_clean_szneut = mean(cs_z(lgb_szneut_3d), cs_z(cat_szneut_3d))`
   - **Mode 1: `--train-live-fold`** (refuses local Mac CPU unless `--allow-cpu`, per `qlib/GEMINI.md`!):
     - Reads `/Users/lee/.qlib/small_cap_v2_cache/small_cap_v2_dataset.parquet` & `small_cap_v2_meta.json` (exact `legacy_base42_features` list — 42 features!).
     - Expanding train + ~1-year valid with strict **≥ 16 trading days purge gap** (`train -> valid` AND `valid -> live`, zero leakage!).
     - Validates every model achieves finite positive valid Rank IC (`> 0.03`) before saving atomically to `/Users/lee/.qlib/small_cap_v2_models/`:
       - `lgb_{name}_seed{s}.txt`, `cat_{name}_seed{s}.cbm`, `v2_live_meta.json`.
   - **Mode 2: `--infer`** (fast local CPU daily inference, `< 5s`!):
     - Optional `--update-data` calls `cn_data_hub.pipelines.micro_panels.update_micro_panels()` first; `--skip-fetch` uses existing panels.
     - Computes exact `base42` features from `small_cap_cache/panels/` + `exec_aux_panels/` (verified bit-for-bit parity with `small_cap_v2/build_dataset.py`!).
     - Computes `elig_safe` (`amount > 0`, `~eff_is_st`, `listed_days >= 1095`, `raw_close >= 2.0`, `amt_med20 >= 2e7`, `~exact_pit_fin_risk`), `Bot400`, `Bot800`, and `in_train2000` (`base_elig & ((mv_rank_base <= 2000) | in_bot1500)`).
     - Computes `SlowMA60/120` regime (`bull=1.0`, `neutral=0.70`, `bear=0.35`, `def_target = 1.0 - target_exp`, weekly-sampled `rebal_freq=5` anchored consistently with `backtest_engine.py:overlay_legacy_slow_ma`!).
     - Scores `target_dt`, computes `v2_open_pct = cs_rank_pct(gbdt_clean_open, Bot800)`, `is_v2_mine_25 = (v2_open_pct <= 0.25)`, and `v2_rank` (`1..N` among non-mine `Bot800` sorted ascending by `circ_mv`).
     - Atomically writes:
       - `/Users/lee/code/qlib/outputs/micro_picks/v2_picks_YYYY-MM-DD.csv`
       - `/Users/lee/code/qlib/outputs/micro_picks/v2_picks_YYYY-MM-DD.meta.json`
       - `/Users/lee/.qlib/small_cap_v2_cache/v2_live_signals.parquet` (bootstrapped from 14-fold OOS `pred_gbdt_oof.parquet` up to `2026-12-14` + live daily rows appended with `source="live_fold"`!).
     - Hard guard: raises explicit error if models are missing/corrupt or feature coverage fails (NEVER silently falls back to V1!).
2. **`small_cap_v2/retrain_v2.sh`**: GPU-safe wrapper invoking `export_v2_live.py --train-live-fold` (refuses bare Mac CPU, supports `win-gpu` / Colab).
3. **`small_cap/micro_recommend.py`**:
   - Add `--use-data-hub` flag (defaults to `cn_data_hub.pipelines.micro_panels` when available, gracefully preserving legacy fallback for tests) AND invoke `export_v2_live.generate_v2_picks(skip_fetch=True, ...)` right after V1 picks so existing 17:00 schedules automatically emit fresh V2 picks alongside V1!

---

## Step 2: `cb-quant` Backend, QMT `09:35` Dual-Sleeve Rebalancer & Frontend (`cbq-qmt-engineer` + `cbq-frontend`)

### Exact Strategy Metadata Contract (shared between backend & frontend!)
Add 3 new V2 strategies to `MICRO_CORE_STRATEGIES` (in `qlib_micro.py`) & `MICRO_STRATEGY_SPECS` (in `strategies/qlib_micro.py`):
1. `micro_v2_bot800_k20_open_v3rot` (**Flagship Recommended — 25w 万一免五主力**):
   - `version: "v2"`, `mode: "cascade"`, `topk: 20`, `n_drop: 2`, `hold_thresh: 5`, `pool_size: 800`, `mine_mode: "v2_gbdt_25"`, `mine_drop_pct: 0.25`, `board_scope: "all"`, `execution_timing: "next_open"`, `rebalance_time: "09:35"`, `use_regime: True`, `defensive_mode: "csi300_v3v1_k20"`, `recommended: True`, `tagline: "V2主力·25w优"`
2. `micro_v2_bot800_k20_open_full` (Track A 进攻满仓):
   - Same V2 GBDT `Bot800` `Cascade K20/D2/H5` `NextOpen 09:35`, `use_regime: False`, `defensive_mode: "none"`, `tagline: "V2进攻·满仓"`
3. `micro_v2_bot800_k20_open_mmf` (25w 极简无联动):
   - Same V2 GBDT `Bot800` `Cascade K20/D2/H5` `NextOpen 09:35`, `use_regime: True`, `defensive_mode: "cash_mmf"`, `tagline: "V2稳健·货基"`

### API & Picks Contract (`cb-quant`)
- `GET /api/qlib-micro/picks?strategy=micro_v2_*`:
  - Reads `v2_picks_YYYY-MM-DD.{csv,meta.json}` (strictly refuses silent fallback to V1 `picks_*.csv` — returns 404/error if V2 picks missing!).
  - Returns standard fields PLUS `version: "v2"`, `v2_rank`, `v2_open_pct`, `is_v2_mine_25`, `score_gbdt_clean_open`, `score_gbdt_clean_szneut`, `target_exposure`, `def_target_exposure`, `defensive_mode`, `execution_timing: "next_open"`, `rebalance_time: "09:35"`.
- `uv run cbq backtest run qlib_micro`:
  - Presets `0..4` unchanged (backward compatible); add presets `5, 6, 7` for the 3 new V2 strategies (`CUSTOM_PRESET_ID` bumped to `8`), reading `v2_live_signals.parquet` / `pred_gbdt_oof.parquet` + `exec_aux_panels/` + `v3_live_signals.parquet` cleanly!
- **QMT `09:35` Dual-Sleeve Rebalancer (`qmt_rebalance.py` + `qmt_auto.py`)**:
  - Slot defaults for `micro_v2_*`: `rebalance_time = "09:35"`, `topk = 20`, `n_drop = 2`, `hold_thresh = 5`, `capital_limit = 250_000` (configurable), `budget_pct = 0.98` (or `0.95`).
  - **Hard Guardrails** (matching `v3_v1_open50_top20_hold5`!):
    1. **Zero silent downgrade**: abort draft generation if V2 meta has `degraded=True` or missing `v2_picks` file, OR (when `defensive_mode == "csi300_v3v1_k20"` and `def_target_exposure > 0`) if CSI300 `v3_v1_open50` signal is missing/degraded or its date does not match V2 `signal_date`!
    2. **Zero stale signal consumption**: on scheduled `09:35` morning rebalance, enforce `signal_date > last_rebalance_date` AND `signal_date < today` (max lag 1 trading day).
  - **Dual-Sleeve Integer-Lot Draft Generation (`micro_v2_bot800_k20_open_v3rot`)**:
    - Tracks sleeve membership cleanly (`small_cap` vs `csi300_def` via holdings tag/universe classification) inside a single QMT account!
    - **Small-cap sleeve**: budget = `total_budget * target_exposure` (`100% / 70% / 35%`), Cascade `Top20 / Drop2 / Hold5`, Main/ChiNext 100-share lots, STAR `SH68` 200-share min + 1-share increment (skip unaffordable to next ranked candidate). When `target_exposure` drops (`1.0 -> 0.70 -> 0.35`), trim small-cap holdings in integer lots to free defensive cash!
    - **Defensive `CSI300 V3+V1 K20` sleeve** (when `def_target_exposure > 0`): budget = `total_budget * def_target_exposure`, reads same-day `CSI300 V3+V1` ranked list (`v3_v1_open50_rank`), Cascade `Top20 / Drop2 / Hold5` on defensive positions, buys affordable 100-share lots (200-share STAR if any) and skips any stock whose min-lot exceeds `slot_budget` (exact parity with verified `RealLot_V3V1_K20`!). When `def_target_exposure == 0`, sells all defensive blue chips cleanly at `09:35`!
    - **Safety Redline**: NEVER touch real-money QMT accounts or submit live orders! Only update code, tests, and (optional) paper/sim slot registration template!

### Frontend (`cbq-frontend` — `cb-quant/web/` ONLY)
- Update `QlibMicroPage.tsx` (+ `web/src/pages/qlibMicro/*`) and `QmtCnPage.tsx`:
  - Show V2 strategy badges (`V2主力·25w优`, `09:35 开盘`, `Bot800`), V2 columns (`v2_rank`, `v2_open_pct`, `is_v2_mine_25`), dual-sleeve allocation card (`小微盘 XX% + CSI300 V3+V1 防守 XX%`), and QMT sim slot quick-preset for `micro_v2_bot800_k20_open_v3rot` (`25w` / `09:35`).
  - Run `npm run build` (and `tsc --noEmit`) to verify zero TypeScript/build errors.
