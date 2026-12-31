# Qlib 自研量化架构与跨仓契约地图（Agent Map）

> **权威导航入口**：本文档是 `qlib` 仓库所有自研数据底座、特征工程、Colab 模型重训、每日盘后/早盘推理脚本及 `qlib -> cb-quant` 跨仓磁盘契约的唯一权威活地图。  
> 下游执行与 UI 仓库全景地图见 `cb-quant/docs/architecture/codebase-map.md`。

---

## 1. 双仓定位与所有权边界

| 维度 | `qlib` 仓库（本仓） | `cb-quant` 仓库（下游消费仓） |
| :--- | :--- | :--- |
| **核心职责** | 原始/双时态 PIT 数据湖（`~/.qlib/hub_v2`、`~/.qlib/us_hub_v1`）、特征工程、Colab GPU 多折/实盘折重训、盘后/早盘增量推理、信号健康体检（`~/.qlib/signal_health.json`） | 策略组合引擎、统一回测 CLI（`uv run cbq`）、Web 控制台（`28765` / 测试 `29765`）、美股模拟/实盘调度（`28766`）、A 股 QMT 本地模拟盘 |
| **跨仓耦合方式** | **零进程耦合、纯磁盘契约**：`qlib` 通过崩溃安全原子写盘（`tmp + os.replace` + `StoreLock`/`flock`）产出 Parquet / JSON / CSV / PKL | `cb-quant` 严格**只读**消费 `~/.qlib/**` 与 `qlib/outputs/**`（或按需以带 `timeout` 子进程调用 `qlib` 刷新/查分 CLI） |
| **上游隔离红线** | **严禁无故侵入微软上游 `qlib/` 核心包**及 `docs/{FAQ,advanced,changelog,component,developer,hidden,introduction,reference,start}/` Sphinx 文档骨架 | 正式主仓保持在 `main`，功能开发一律在独立 git worktree 中进行 |

---

## 2. 自研目录全景地图（13 个模块 + `scripts/`）

| 目录 | 市场 | 状态等级 | 核心职责与关键子模块 |
| :--- | :---: | :---: | :--- |
| `us_supercore/` | 美股 | ★ 旗舰主力 | **美股超核 100 四擎体系**：隔夜多头（`overnight` 23 维正交）+ 基本面/产业链景气（`fund_v1` 22 赛道 + `dyn_v2` 30 动态簇）+ 日内 V2.5 去脏空头归档（`post_close`）+ 任意美股按需只读双擎查分（`us_supercore/score_single_ticker.py`）。拆分模块：`us_supercore/_refresh_{common,install,overnight,pipelines,inference,stage5}.py` |
| `us_centurion/` | 美股 | ★ 旗舰主力 | **美股二代四柱 & Vanguard 早盘日内引擎**：`us_centurion/daily_refresh.py` `--mode post_close`（盘后更新 `centurion_ultra_daily.parquet` 与日内归档）与 `--mode morning_0935`（早盘 09:35 ET 实时 5m K 线因果推理，支持 Vanguard V2 双态、V2 纯空、V2.5 49 维抗滑点纯空）。辅助校验：`us_centurion/_post_close_helpers.py` |
| `us_apex/` | 美股 | ★ 线上主力 | **美股单核多头 + 对冲底座**：16 维经济单调约束树（LGB/CatBoost）+ 12 维 5-seed `MASTER-FactorGate` + 可选 CBOE D-1 期权隐波分支（`pred_opt_iv.parquet`）。同时为 `us_supercore` 与 `us_centurion` 提供 `us_apex_panel.parquet` / `market_state.parquet` / `wide_open.parquet` 上游日频面板。拆分模块：`us_apex/_refresh_{common,sync,opt_iv}.py` |
| `us_data_hub/` | 美股 | ★ 数据底座 | **美股统一数据底座（`~/.qlib/us_hub_v1`）与 AlphaPilot US PIT 审计**：`us_data_hub/v1/hub.py` 维护 `silver/`、`gold/` 与兼容软链 `views/`；`us_data_hub/v1/alphapilot_us.py` & `us_data_hub/v1/alphapilot_stage5.py` 执行 SEC Form 4（`filing_date + 1td`）、财报 SUE、美债宏观与退市零幸存者偏差审计 |
| `cn_data_hub/` | A 股 | ★ 数据底座 | **A 股统一数据底座**：① `cn_data_hub/v2/`（**主力双时态数据湖 `~/.qlib/hub_v2`**）：`cn_data_hub/v2/{contract,bitemporal,silver,etf_nav_5m,micro_5m,features,query,legacy_views,cloud,cli}.py`（`cloud.py` 持久化 `.cloud_pushed_manifest.json` 零重复 RPC + 自适应 pacing 与跨分钟 403 退避）；② `v1` 根包（同花顺主源 + 腾讯自动备源 `ProviderChain`，零 BaoStock 硬依赖，支撑 `star_picker` 与 `daily_picker`） |
| `cn_limit_lab/` | A 股 | ★ 旗舰主力 | **Hub-v2 A 股旗舰实盘信号导出与多支柱实验室**：`cn_limit_lab/live_signals.py`（及 `cn_limit_lab/_live_signals_{common,io,micro,macro_star,stage6}.py`）从 `HubStore` 统一导出 `M1`（Focal 两阶段排雷 K6+ETF）、`M2`（5m 微观融合 K6+ETF）、`R1`（零 ML 规则 K6+ETF）、`T2`（跨资产 T+0 ETF 轮动）、`C3`（科创板催化 K6+ETF）、`C4`（Stage 6 双创盲测冠军 `dual20_c4_k12_supercat_etf` K12+外科手术炸板否决+温度计 ETF）；`cn_limit_lab/stage6/` 为 Stage-6 联合整手仿真与 Colab 训练器 |
| `signal_health/` | 跨市场 | ★ 监控底座 | **全市场信号健康体检引擎**：`signal_health/{registry,metrics,runner,_cn_hub_loaders}.py`（`python -m signal_health` 原子产出 `~/.qlib/signal_health.json`，默认覆盖 `us_supercore_overnight` / `us_supercore_short` / `cn_micro_m2` 等主力跨市场策略，同时保留 `dual20_c4_supercat` loader 供 C4 按需启用；同源输出横截面滚动 RankIC / TopK 超额 / 日内扣滑点胜率与因果绿黄红灯；仅真正零 ML 策略使用 `rule_nav`）、`signal_health/live_scores.py`（Append-Only 实盘前向打分账本 `~/.qlib/health_scores/`） |
| `csi300_v2/` | A 股 | 线上主力 | **沪深 300 V2/V3 稳健超额与 Open50/50 实时信号**：`csi300_v2/build_dataset.py`（严格 `NOTICE_DATE < trade_date` PIT）、`csi300_v2/build_v3_intraday_features.py`、`csi300_v2/export_v3_live.py`（产出 `v3_live_signals.parquet` 并回填 `daily_picker` 每日 CSV） |
| `daily_picker/` | A 股 | 线上主力 | **沪深 300 V1 双模型（Alpha158 LGB + 20 因子 Transformer）每日推荐**：`daily_picker/csi300_recommend.py` 盘后增量更新 `cn_data_csi300`、续接 `rolling_2020_2026` / `rolling_2023_2026` OOS 预测并联动 `csi300_v2/export_v3_live.py` |
| `small_cap_v2/` | A 股 | 线上主力 | **小微盘 V2（`base42` 12-booster 09:35 NextOpen 双袖套）**：`small_cap_v2/export_v2_live.py`（及 `small_cap_v2/_export_v2_io.py`）增量产出 `v2_live_signals.parquet` 与 `outputs/micro_picks/v2_picks_YYYY-MM-DD.{csv,meta.json}` |
| `small_cap/` | A 股 | V1 兼容底座 | **小微盘 V1 面板增量更新与选股**：`small_cap/update_micro_data.py` 维护 20 张日频基础面板（`small_cap_cache/panels/`），`small_cap/micro_recommend.py` 产出 V1 `picks_YYYY-MM-DD.csv` 并自动触发 `small_cap_v2` 导出 |
| `star_picker/` | A 股 | V1/OOS 底座 | **科创板排雷选股与 `rolling_star_v2` 续接**：`star_picker/update_star_data.py`、`star_picker/star_recommend.py`（产出 `outputs/star_picks/picks_YYYY-MM-DD.csv` 并续接 `rolling_star_v2/pred_*.pkl` 供 `C3` 与 `signal_health` 消费） |
| `hk_ipo_short/` | 港股 | 研究/看板 | **港股主板次新股解禁与做空（2800.HK 对冲 + 轧空防护）**：`hk_ipo_short/01_fetch_hkex_sfc.py` → `hk_ipo_short/02_fetch_market_and_fin.py` → `hk_ipo_short/03_dump_qlib.py` → `hk_ipo_short/04_train_and_backtest.py` → `hk_ipo_short/05_train_transformer.py`（`--infer-only` 秒级推理导出 `qlib/hk_ipo_short/output/`） |
| `scripts/` | 工具 | 数据/巡检工具 | 数据转储与健康巡检工具集（`scripts/export_cbquant_us_to_qlib.py`、`scripts/check_data_health.py`、`scripts/dump_bin.py`、`scripts/dump_pit.py`）；`scripts/data_collector/` 为微软上游采集器（勿随意改动） |

---

## 3. 生产运行与重训入口矩阵

> [!IMPORTANT]
> 所有生产刷新脚本及拆分模块受 `tests/test_custom_code_quality.py` 硬门禁约束：单文件 `<= 1,800` 行、零裸 `except:`、零静默吞异常、零无时区 `datetime.now()` / `date.today()`、子进程必须显式设置 `timeout=`。

### 3.1 每日盘后 / 早盘 / 按需推理入口

| 时段（显式时区） | 模块 | 生产入口命令 | 并发锁文件 |
| :--- | :--- | :--- | :--- |
| 美股盘后 `16:20+ ET` | `us_apex` | `python us_apex/daily_refresh.py`（同步 IB 日线/新闻 → 增量特征 → Append-Only 树+MASTER+OptIV 推理） | `~/.qlib/us_apex_cache/.daily_refresh.lock` |
| 美股盘后 `16:30+ ET` | `us_supercore` | `python us_supercore/daily_refresh.py --mode all`（或分步 `--mode overnight` / `--mode post_close`） | `~/.qlib/us_supercore_cache/.supercore_refresh.lock` |
| 美股盘后 `16:32+ ET` | `us_centurion` | `python us_centurion/daily_refresh.py --mode post_close --skip-apex-refresh` | `~/.qlib/us_centurion_cache/.daily_refresh.lock` |
| 美股早盘 `09:35 ET` | `us_centurion` | `python us_centurion/daily_refresh.py --mode morning_0935 --as-of YYYY-MM-DD --bars-json <5m.json> --live-strict [--use-v25-short \| --include-vanguard-long \| --use-vanguard-short]` | `~/.qlib/us_centurion_cache/.daily_refresh.lock` |
| 按需实时（只读） | `us_supercore` | `python us_supercore/score_single_ticker.py --symbol <TICKER> [--as-of YYYY-MM-DD] --json` | 严格只读（零写生产面板） |
| A 股盘后 `16:30+ CN_TZ` | `cn_data_hub.v2` | `python -m cn_data_hub.v2.cli sync-daily [--target-date YYYY-MM-DD] [--with-micro-5m]`（含 Silver 日线/ETF/5m 微观 + 106+10 特征增量刷新） | `~/.qlib/hub_v2/.cn_data_hub.lock` |
| A 股盘后 `16:45+ CN_TZ` | `cn_limit_lab` | `python -m cn_limit_lab.live_signals --strategy all [--skip-backtest] --json` | `~/.qlib/hub_v2/models/*/.live_*_preds.lock` |
| A 股盘后 `17:00+ CN_TZ` | `daily_picker` + `csi300_v2` | `python daily_picker/csi300_recommend.py --blend v3_v1_open50` | `~/.qlib/stock_data/baostock_csi300/.cn_data_hub.lock` |
| A 股盘后 `17:05+ CN_TZ` | `star_picker` | `python star_picker/star_recommend.py` | `~/.qlib/qlib_data/cn_data_full/.cn_data_hub.lock` |
| A 股盘后 `17:10+ CN_TZ` | `small_cap` + `small_cap_v2` | `python small_cap/micro_recommend.py`（自动级联导出 V2 `v2_picks_*.csv`） | `~/.qlib/qlib_data/cn_data_full/small_cap_cache/.cn_data_hub.lock` |
| 港股盘后 `HK_TZ` | `hk_ipo_short` | `python hk_ipo_short/05_train_transformer.py --infer-only` | — |
| 盘后汇总体检 | `signal_health` | `python -m signal_health`（各盘后脚本成功后亦会自动触发，设 `QLIB_SKIP_SIGNAL_HEALTH=1` 可跳过） | `~/.qlib/health_scores/.<strategy_id>_live_scores.lock` |

### 3.2 Colab 优先重训入口（严禁在本地 Mac 裸跑多折重训）

- 美股超核 100（基本面 + 动态簇 + Stage-5）：`us_supercore/train_fundamental_colab.py`、`us_supercore/train_dynamic_colab.py`、`us_supercore/experiments/stage5_supercore_colab.py`
- 美股 Centurion / Vanguard 5-seed：`us_centurion/retrain_us_centurion.sh`（底层：`us_centurion/run_centurion_live_on_colab.py`）
- 美股 US Apex 5-seed（H40 + H10）：`us_apex/retrain_us_apex.sh`（底层：`us_apex/retrain_us_apex_live.py --backend colab`）
- A 股 Hub-v2（M1 Focal / C3 催化 / Stage-6）：`cn_limit_lab/micro_limit/retrain_m1.sh`（底层：`cn_limit_lab/micro_limit/export_live_m1_on_colab.py`）、`cn_limit_lab/catalyst/retrain_c3.sh`（底层：`cn_limit_lab/catalyst/run_catalyst_on_colab.py`）、`cn_limit_lab/stage6/colab_trainer.py`
- A 股 CSI300 V3 / V1 实盘折：`csi300_v2/retrain_v3.sh`（底层：`csi300_v2/run_v3_live_on_colab.py`）、`daily_picker/retrain.sh`（底层：`daily_picker/retrain.py`）
- A 股 SmallCap V2 / V1 与科创板实盘折：`small_cap_v2/retrain_v2.sh`（底层：`small_cap_v2/export_v2_live.py --train-live-fold`）、`small_cap/retrain.sh`（底层：`small_cap/retrain.py`）、`star_picker/retrain.sh`（底层：`star_picker/retrain.py`）

---

## 4. `qlib -> cb-quant` 跨仓磁盘产物契约总表

| # | `qlib` 生产模块 | 磁盘产物路径（默认 `~/.qlib/` 或 `qlib/outputs/`） | 关键 Schema / 核心字段契约 | `cb-quant` 只读消费方（`src/cb_quant/`） |
| :-: | :--- | :--- | :--- | :--- |
| 1 | `us_supercore/daily_refresh.py` | `~/.qlib/us_supercore_cache/`（及 `us_hub_v1/views/us_supercore_cache/`）：<br>• `supercore_overnight_signals.parquet`<br>• `supercore_fundamental_signals.parquet`<br>• `supercore_dynamic_signals.parquet`<br>• `supercore_supply_chain_map.json` / `supercore_dynamic_map.json`<br>• `supercore_dynamic_anchors.parquet`<br>• `supercore_v25_short_signals.parquet` / `supercore_intraday_be_signals.parquet`<br>• `supercore_macro_gate_d1.parquet`<br>• `supercore_stage5_signals.parquet` / `supercore_stage5_regime_d1.parquet`<br>• `supercore_model_meta.json` / `supercore_refresh_status.json` | • `overnight`: `date, symbol, z_base_35, z_tree_orth, z_mg_h40, z_mg_h20, score_supercore_ov, is_quality_veto, sue_*, ins_*, ats_*, opt_beta_skew_60`<br>• `fundamental`: `date, symbol, ecosystem_key, score_supercore_fund, z_demand_fund, z_tree_cond, is_blowoff_reversal, demand_cycle_stage`<br>• `dynamic`: `date, symbol, dyn_cluster_id, dyn_cohesion, dyn_lifecycle, score_supercore_dyn`<br>• `v25_short` / `intraday_be`: `d, sym, ml_z_short, prio, open_0940, ret_sh_ib_be_a50_f10, entry_status`<br>• `macro_gate_d1`: `date(index), tsy_yield_10y, tsy_spread_10y2y, tsy_chg_20d_10y, vix_level, vix_term_ratio, macro_regime_flag` | `us/us_supercore.py`<br>`us/us_supercore_{data,scores,panorama,fundamentals}.py`<br>`strategies/us_supercore.py`<br>`api/us_supercore.py` |
| 2 | `us_supercore/score_single_ticker.py` | 子进程 stdout JSON + 只读 SEC 按需缓存 `~/.qlib/us_supercore_cache/sec_on_demand/` | 顶层：`ok, symbol, requested_as_of, effective_signal_date, bar_source, in_core_514, scores{score_supercore_ov, ov_rank_equiv, is_quality_veto, ...}, fundamental{available, score_supercore_fund, ecosystem_key, dynamic_cluster, ...}, intraday_v25` | `us/us_supercore_scores.py`<br>`api/us_supercore.py`（顶栏 `⌘K` 全局查分 API） |
| 3 | `us_centurion/daily_refresh.py` | `~/.qlib/us_centurion_cache/`（及 `us_hub_v1/views/us_centurion_cache/`）：<br>• `centurion_ultra_daily.parquet`<br>• `centurion_intraday_signals.parquet`<br>• `vanguard_intraday_signals.parquet`<br>• `intraday_event_panel.parquet`<br>• `live_v25_short_morning_signals.json`<br>• `live_vanguard_morning_signals.json`<br>• `live_vanguard_short_morning_signals.json`<br>• `live_centurion_morning_signals.json`<br>• `live_morning_signals.json` & `live_post_close_status.json` | • `centurion_ultra_daily`: `date, symbol, ultra_score, apex_h40_z, apex_h10_z, cent_5d_z, raw_vol_20d, raw_log_dv_20d, beta_spy_60`<br>• `*_intraday_signals`: `d, sym, c_s1..c_s3, ml_z/ml_z_short/ml_z_long, prio, open_0940, ret_sh_exec, entry_status, is_unfilled`<br>• `live_*_morning_signals.json`: `as_of, d, source, model_source, use_v25_short, include_vanguard_long, candidates[{symbol, side, trigger, leg_tag, prio, ml_z, entry_px, stop_pct, stop_price, ...}]` | `us/qlib_us_centurion.py`<br>`us/centurion_paper/`<br>`strategies/qlib_us_{centurion,vanguard}.py` |
| 4 | `us_apex/daily_refresh.py` & `us_apex/us_apex_recommend.py` | `~/.qlib/us_apex_cache/` & `us_apex/`：<br>• `us_apex_panel.parquet`<br>• `pred_monotone_trees.parquet`<br>• `pred_master_gate.parquet`<br>• `pred_opt_iv.parquet` & `opt_iv_refresh_status.json`<br>• `market_state.parquet`<br>• `wide_{close,open,high,low,vol}.parquet`<br>• `micro_5m_freshness.json`<br>• `us_apex/latest_recommendation.json` | • `pred_monotone_trees`: `date, symbol, fwd_open_40, fwd_open_1, raw_vol_20d, raw_log_dv_20d, pred_lgb_mono, pred_cat_mono, pred_nofb_mono, pred_no5m_mono`<br>• `pred_master_gate`: `date, symbol, fwd_open_40, pred_master_gate`<br>• `pred_opt_iv`: `date, symbol, pred_lgb_opt_iv, pred_cat_opt_iv, pred_mg_opt_iv, opt_iv_trees_z, opt_iv_mg_z, opt_iv_ens_z`<br>• `latest_recommendation.json`: `as_of, regime, vol_scale, long_gross, short_iwm, bil_weight, gld_weight, degraded, degraded_reasons, positions` | `us/qlib_us_apex.py`<br>`us/us_apex_data.py`<br>`strategies/qlib_us_apex.py` |
| 5 | `us_data_hub/v1/hub.py` | `~/.qlib/us_hub_v1/manifests/manifest.json` + `views/{us_apex_cache,us_centurion_cache,us_supercore_cache}` | `hub_version, updated_at, datasets, views`（统一路径发现，回退兼容旧 `~/.qlib/us_*_cache`） | `us/us_hub_sync/`<br>`us/{us_apex_data,qlib_us_centurion,us_supercore_data}.py` |
| 6 | `cn_data_hub/v2/` | `~/.qlib/hub_v2/`：<br>• `manifests/manifest.json` & `manifests/.cloud_pushed_manifest.json`<br>• `silver/bars_1d/{equities,etfs,benchmarks,cb}/year=*.parquet`<br>• `silver/{micro_5m_daily,etf_5m_daily}/year=*.parquet`<br>• `silver/reference/{calendar,instruments,pit_namechange_st,fundamentals_yjbb,industry_dict}.parquet`<br>• `features/{features_meta.json,fg_*/year=*.parquet}`<br>• `~/.qlib/bronze/bars_5m/` | • `equities`: `date, code, raw_open..adj_close, adj_open, raw_vwap, vol_shares, amount_yuan, turn_pct, float_shares, circ_mv, is_st, limit_up/down, limit_up/down_open, is_suspended, listed_days`<br>• `etf_5m_daily`: `date, code, raw_open_0935/0936/0938/1035, open_0935_halted..open_1035_halted, official_unit_nav_t1, causal_nav_prem_pct`<br>• `fundamentals_yjbb`: `code, report_date, quarter, first_notice_ts, first_notice_ts_safe, revision_seq`（严格双时态防重述穿越）<br>• `.cloud_pushed_manifest.json`: 持久化 `gdrive_file_id` / `gdrive_sha256` / `folders` 缓存，未变更分片零 `gdrive` RPC | `cn/cn_hub_sync.py`<br>`hub_v2/{store,signals,strategies,exporter}.py`<br>`qmt/paper_broker.py`<br>`qmt/qmt_rebalance.py` |
| 7 | `cn_limit_lab/live_signals.py` | `~/.qlib/hub_v2/live_picks/<strategy_key>/`（`micro_m1_focal_k6_etf`, `micro_m2_microsoft_k6_etf`, `micro_r1_rule_k6_etf`, `macro_core5_t0_etf`, `star_c3_k6_catalyst_etf`, `dual20_c4_k12_supercat_etf`）：<br>• `picks_YYYY-MM-DD.csv`<br>• `picks_YYYY-MM-DD.meta.json`<br>• `latest.json` & `backtest_summary.json` & `trades.json` & `meta.json`（C4 Stage6） | • `picks_*.csv`（23 列）：`code, name, asset_type, sleeve, target_weight, score, rank, close, lot_size, regime, stock_exposure, def_exposure, board, buy_eligible, hold_safe, industry_id, def_etf_weight, circ_mv_yi, ret_1d, ret_5d, amt_med20_wan, turn_20d, mine_rank_pct`<br>• `*.meta.json` / `meta.json`: `strategy_key, signal_mode, date, generated_at, degraded, regime, stock_exposure, def_exposure, def_etf_weights, holdings, candidates`（`dual20_c4_k12_supercat_etf` 附 `c4_config`, `frozen_config_sha256`, `oof_date_range`） | `cn/hub_live_picks.py`<br>`hub_v2/{store,signals,strategies,exporter}.py`<br>`cn/qlib_{micro,star}/`<br>`qmt/{paper_broker,qmt_rebalance}.py` |
| 8 | `signal_health/runner.py` & `signal_health/live_scores.py` | • `~/.qlib/signal_health.json`<br>• `~/.qlib/health_scores/<id>.parquet` | • `signal_health.json`: `generated_at, schema_version, summary{core,watch,overall_status}, strategies[{id, market, kind, monitor_level, page_link, status, status_reason, freshness{stale,unavailable}, headline, thresholds, history, transitions, sub_branches}]`（默认含 `us_supercore_overnight`, `us_supercore_short`, `cn_micro_m2` 等主力策略；保留 `dual20_c4_supercat` loader 按需启用）<br>• `<id>.parquet`: `date, symbol, score` + 子分支列 | `cn/signal_health.py`<br>`api/signal_health.py`<br>`cli/commands.py` |
| 9 | `daily_picker/` & `csi300_v2/` | • `qlib/outputs/daily_picks/picks_YYYY-MM-DD.{csv,md}`<br>• `~/.qlib/csi300_v2_cache/v3_live_signals.parquet`<br>• `~/.qlib/models/rolling_{2020_2026,2023_2026}/pred_{lightgbm,transformer}.pkl` | • `picks_*.csv`: V1 排名列 + V3 回填列 `v3_open_score, v3_open_rank, v3_v1_open50_score, v3_v1_open50_rank`<br>• `v3_live_signals.parquet`: `(datetime, instrument)` MultiIndex，含 `v3_zscore_open, v1_zscore70, v3_v1_open_50_50` | `cn/qlib_cn_service/`<br>`strategies/qlib_csi300.py`<br>`qmt/qmt_rebalance.py` |
| 10 | `small_cap_v2/` & `small_cap/` & `star_picker/` | • `qlib/outputs/micro_picks/{v2_,}picks_YYYY-MM-DD.{csv,meta.json,md}`<br>• `~/.qlib/small_cap_v2_cache/v2_live_signals.parquet`<br>• `qlib/outputs/star_picks/picks_YYYY-MM-DD.{csv,meta.json,md}`<br>• `~/.qlib/models/rolling_star_v2/pred_*.pkl` | • `v2_picks_*.csv`: `v2_rank, code, name, circ_mv_yi, v2_open_pct, is_v2_mine_25, score_gbdt_clean_open, target_exposure, def_target_exposure, defensive_mode`<br>• `star_picks/picks_*.csv`: `code, name, close, amount_20d_wan, in_liq30, mine_rank_pct, is_mine_safe, mom60_sharpe, rank_liq30_mom60` | `cn/qlib_{micro,star}/`<br>`strategies/qlib_{micro,star}.py`<br>`qmt/qmt_rebalance.py` |
| 11 | `hk_ipo_short/` | `qlib/hk_ipo_short/{data,output}/`：<br>• `output/summary.json` & `output/transformer_summary.json`<br>• `output/live_signals_{all,food18}[_ensemble].csv`<br>• `output/live_top15_{long,short}[_ensemble].csv` | 候选池行情、SFC 淡仓周报（+7 自然日生效滞后）、6 个月解禁窗口、轧空概率 `live_prob_squeeze` 及 2800.HK 对冲回测净值 | `cn/qlib_hk/`<br>`api/qlib_hk.py` (`#qlib-hk`) |

---

## 5. 五大工程与因果铁律

### 5.1 算力红线（Colab 绝对优先 + macOS 双 OpenMP 防崩）
- **严禁在本地 Mac 运行多折滚动训练、超参网格搜索或全历史特征重算**！重算力任务一律使用 Colab（`agy-colab-panel` 提前排队抢卡并开启保活，拉回产物后**立即 `colab_runtime_delete` 释放**）。
- `win-gpu`（WSL2 `100.66.239.73`）仅在需要访问 Windows 侧 MiniQMT / `xtdata` 或用户明确指定时才连接。
- 本地 Mac 仅允许运行秒级静态检查、AST 门禁和轻量 `tmp_path` 单测：
  - 同时加载 `lightgbm` 与 `torch` 时必须带环境变量 `KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1`（Qlib `kernels=1`，PyTorch DataLoader `n_jobs=0`）；
  - 同进程已加载 `torch` 时，macOS 下 `LGBMRegressor` / `LGBMRanker` 自动限制 `n_jobs=1`，防止双 `libomp.dylib` 多线程 Abort；
  - Apple `mps` 不支持 `float64`，张量搬运必须先 `.float()` 再 `.to(device)`。
- **严禁在 `qlib` 目录内运行 `uv run`**（`qlib` 不使用 `uv.lock`，`uv run` 会意外生成空 `.venv` 与 `uv.lock`）；请直接调用 `/Users/lee/code/qlib/.venv/bin/python`。

### 5.2 Git Worktree 与 Cython 扩展防遮蔽铁律
- 严禁在任何自研脚本中写 `sys.path.insert(0, str(REPO_ROOT))`（一律用 `sys.path.append(str(REPO_ROOT))` 且不硬编码个人绝对路径）。
- 在未编译 Cython 的 git worktree（或存在不同 Python ABI `.so` 的 worktree）中运行依赖 `qlib.data._libs.rolling` 的脚本时，必须使用 `importlib.machinery.EXTENSION_SUFFIXES` 检测当前解释器 ABI 对应的 `rolling{ext}` 是否存在；若不存在，临时从 `sys.path` 移开 worktree 根目录以通过 `.venv` editable finder 预加载已编译的 `qlib.data._libs.rolling`，随后恢复 `sys.path`（标准模板见 `cn_limit_lab/live_signals.py` 与 `star_picker/star_recommend.py`）。

### 5.3 Fail-Closed 与严格时间因果（PIT & Append-Only）
- **零静默降级**：生产推理路径严禁裸 `except:` 或 `except Exception: pass/continue/return`；遇到缺失模型权重、NaN/Inf 权重张量、缺失必填特征列（如 `_infer_fundamental_models_on_dates`、`us_apex_recommend.py` 的 `pred_master_gate.parquet` 与 `zero_ml_rule` 基础列）或滞后上游行情时，**必须立即抛出明确异常（Fail-Closed）**，严禁静默填 `0.0` / 常数 `0.5` 或退回单模型。
- **严格双时态 PIT**：A 股财报严守 `first_notice_ts_safe < trade_date`（东财重述不改写首次披露日）；美股 SEC Form 4 严守 `next_td_strictly_after(filing_date)`（严禁用 `transaction_date`）；港股 SFC 淡仓严守 `report_date + 7d`。
- **实盘分账本 Append-Only**：所有增量预测表（`pred_monotone_trees.parquet`、`pred_master_gate.parquet`、`centurion_*_signals.parquet`、`supercore_*_signals.parquet`、`live_focal_preds.parquet`、`live_star_c3_preds.parquet`、`v2_live_signals.parquet`、`v3_live_signals.parquet`）默认必须 **`keep="first"` Append-Only**，并带 `train_end` / `valid_end + purge` 防倒灌校验，严禁重训新模型回写覆盖历史样本内实盘分。

### 5.4 显式时区、崩溃安全原子写盘与子进程超时
- **显式时区**：全仓 13 个自研目录严禁无时区的 `datetime.now()`、`date.today()`、`datetime.utcnow()`、`pd.Timestamp.now()` / `today()`（由 `tests/test_custom_code_quality.py` AST 门禁全量拦截）。美股统一用 `ZoneInfo("America/New_York")` (`ET`) 或 `timezone.utc`，A 股统一用 `ZoneInfo("Asia/Shanghai")` (`CN_TZ`)，港股统一用 `ZoneInfo("Asia/Hong_Kong")` (`HK_TZ`)。
- **原子写盘**：所有供 `cb-quant` 读取的 Parquet / JSON / CSV / MD / PKL 必须写入同目录含 `PID + TID` 的隐藏临时文件，通过 `os.replace` 原子切换，并在 `except BaseException:` 中 `tmp.unlink(missing_ok=True)` 清理残片，防止 `cbq-live` 读到半截损坏文件。
- **子进程超时**：所有生产 `subprocess.run` / `check_output` 及 SSH/SCP/rsync 调用必须显式设置 `timeout=`（SSH 带 `-o BatchMode=yes -o ConnectTimeout=10`）。

---

## 6. 多 Agent / Swarm 并行分片与提交前门禁

### 6.1 并行分片所有权建议（防同文件踩踏）

| 分片名 | 独占目录 | 共享只读接口 |
| :--- | :--- | :--- |
| `us-core` | `us_supercore/`, `us_centurion/`, `us_apex/`, `us_data_hub/` | `cn_data_hub/io.py`, `signal_health/` |
| `cn-hub-limit` | `cn_data_hub/`, `cn_limit_lab/` | `signal_health/live_scores.py` |
| `cn-pickers-hk` | `csi300_v2/`, `daily_picker/`, `small_cap/`, `small_cap_v2/`, `star_picker/`, `hk_ipo_short/` | `cn_data_hub/` |
| `health-guardrails` | `signal_health/`, `tests/test_custom_code_quality.py`, `docs/AGENT_MAP.md` | 各策略磁盘契约只读 |

### 6.2 提交前必跑验证门禁（秒级完成，零重算力）

```bash
# 1. 静态检查（Ruff 核心规则集 0 违规）
/Users/lee/code/cb-quant/.venv/bin/ruff check --target-version py311 \
  --select E9,F63,F7,F821,F401,F841,B006,B007,B018,B023,B904 \
  us_supercore us_centurion us_apex us_data_hub cn_data_hub cn_limit_lab signal_health \
  star_picker small_cap small_cap_v2 csi300_v2 daily_picker hk_ipo_short tests/test_custom_code_quality.py

# 2. AST 代码质量、显式时区、子进程超时、Worktree Cython 隔离与审计回归门禁
KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  /Users/lee/code/qlib/.venv/bin/python -m pytest -q \
  tests/test_custom_code_quality.py \
  tests/test_batch0_audit_fixes.py \
  tests/test_batch2_audit_fixes.py \
  tests/test_batch3_audit_fixes.py \
  tests/test_batch4_retrain_5s.py \
  signal_health/tests

# 3. 按所改分片运行对应轻量单测（严禁本地触发全量训练，排除真实 SEC 全库慢测）
KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  /Users/lee/code/qlib/.venv/bin/python -m pytest -q \
  us_supercore/tests -k "not real_tickers and not real_sec_data"
```
