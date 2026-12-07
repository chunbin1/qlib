# HKEX IPO & Short-Selling Full-Lifecycle Long-Short Quant Pipeline (`hk_ipo_short`)

本目录包含一套完整的**港股主板次新股全生命周期多空量化数据管道、Qlib 二进制数据集构建脚本、Rolling Walk-Forward 回测与实盘打分框架**。

## 目录结构

| 文件 | 说明 |
| :--- | :--- |
| `01_fetch_hkex_sfc.py` | 抓取 Eastmoney 2018 至今全部港股主板 IPO 清单（零未来筛选）+ 港交所官方历史可卖空指定证券名单 CSV（增量）+ SFC 每周官方淡仓 CSV（增量并记录有效周） |
| `02_fetch_market_and_fin.py` | 并发抓取 Yahoo Finance 日线与 Eastmoney 历史财报，按港股官方交易日历对齐；财报按 `DATE_TYPE_CODE` 区分年报（+95 天，兼容非 12-31 财年）与中/季报（+65 天），SFC 滞后 +7 天并区分缺失与零淡仓，持有期停牌/退市按最后可成交价兜底 |
| `03_dump_qlib.py` | 将特征面板导出为标准 Qlib 二进制数据库 `~/.qlib/qlib_data/hk_ipo_short/`（含 `hk_ipo_all`、`hk_consumer`、`hk_food18` 三个股票池） |
| `04_train_and_backtest.py` | 直接从 Qlib 二进制库读取特征，跑 2021 至今严格滚动样本外回测（45 天 Embargo 隔离期、无未来行情准入过滤），对比 Rule Scorecard / Ridge / Shallow LightGBM / SqueezeGuard |
| `05_train_transformer.py` | 在相同 `has_seq` 样本集上训练 Apple MPS / CUDA 20 日时序 Pre-LN Transformer（横截面 IC+MSE 联合损失）并评估与 LightGBM 的 50/50 融合与 SqueezeGuard 效果 |
| `tests/test_pit_pipeline.py` | 回归测试：覆盖非 12-31 财年年报滞后、SFC +7d 滞后与缺失区分、可卖空 as-of、停牌/退市无幸存者偏差与完整 20D 轧空窗口口径 |

## 一键运行

从 Qlib 仓库根目录执行（默认 `--as-of` 为当天，也可显式指定历史日期）：

```bash
cd hk_ipo_short
KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 ../.venv/bin/python 01_fetch_hkex_sfc.py
KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 ../.venv/bin/python 02_fetch_market_and_fin.py
KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 ../.venv/bin/python 03_dump_qlib.py
KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 ../.venv/bin/python 04_train_and_backtest.py
KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 ../.venv/bin/python 05_train_transformer.py
```

## 运行单元测试

```bash
KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 .venv/bin/python hk_ipo_short/tests/test_pit_pipeline.py
```

## Point-in-Time 与回测口径说明

- **研究域无前瞻**：包含 2018 年至今全部港股主板 IPO，`is_shortable` 仅作为时点特征与空头腿交易资格约束。
- **财报滞后**：根据东财 `DATE_TYPE_CODE` / `REPORT_TYPE`，年报（`001`）及未知类型一律滞后 `+95` 自然日，中报/季报滞后 `+65` 自然日（覆盖 3-31 / 6-30 等非日历年结港股）。
- **停牌与退市退出规则**：选股日全集不使用 `fwd_ret_20d.notna()` 过滤；若标的在持有期 `[t+1..t+21]` 内停牌或数据终止，按期间最后一个可观测收盘价结算并标记 `early_exit_20d=1`；若 `t+1` 停牌无法建仓，则该槽位按 `0%` 现金处理且不扣交易成本。
- **轧空标签完整窗口**：`fwd_max_squeeze_20d` 严格要求完整 20 个交易日（`min_periods=20`），末段不足 20 日一律记为 `NaN`。
