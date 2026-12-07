# HKEX IPO & Short-Selling Full-Lifecycle Long-Short Quant Pipeline (`hk_ipo_short`)

本目录包含一套完整的**港股主板次新股（含近三年食品/消费新股）全生命周期多空量化数据管道、Qlib 二进制数据集构建脚本、Rolling Walk-Forward 回测与实盘打分框架**。

## 目录结构

| 文件 | 说明 |
| :--- | :--- |
| `01_fetch_hkex_sfc.py` | 抓取 Eastmoney 2018–2026 港股主板 IPO 清单 + 港交所官方历史可卖空指定证券名单 CSV + 香港证监会（SFC）每周可申报淡仓 CSV |
| `02_fetch_market_and_fin.py` | 并发抓取 Yahoo Finance 复权日线 + Eastmoney 历史财报（严格按年报 +95天、中报 +65天做 Point-in-Time 滞后对齐），生成 29 维无未来函数特征面板 |
| `03_dump_qlib.py` | 将特征面板导出为标准 Qlib 二进制数据库 `~/.qlib/qlib_data/hk_ipo_short/`（含 `hk_ipo_all`、`hk_consumer`、`hk_food18` 三个股票池） |
| `04_train_and_backtest.py` | 直接从 Qlib 二进制库读取特征，跑 2021–2026 严格滚动样本外回测（45 天 Embargo 隔离期），对比 Rule Scorecard / Ridge / Shallow LightGBM / LightGBM + Squeeze-Guard，并生成最新交易日实盘多空信号 |
| `output/` | 回测统计摘要（`summary.json`）、特征重要性（`feature_importance.csv`）、净值明细与最新实盘多空榜单 |

## 一键运行

```bash
cd /Users/lee/code/qlib/hk_ipo_short
KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 ../.venv/bin/python 01_fetch_hkex_sfc.py
KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 ../.venv/bin/python 02_fetch_market_and_fin.py
KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 ../.venv/bin/python 03_dump_qlib.py
KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 ../.venv/bin/python 04_train_and_backtest.py
```

## 在 Qlib 中直接读取

```python
import qlib
from qlib.data import D

qlib.init(provider_uri="~/.qlib/qlib_data/hk_ipo_short")
df = D.features(
    D.instruments("hk_consumer"),
    ["$close", "$is_shortable", "$days_to_unlock_6m", "$sfc_si_chg_4w", "$ep_ttm", "$ni_yoy"],
    start_time="2024-01-01",
    end_time="2026-12-07",
)
```

## 接入 `cb-quant` 的建议方式

1. 每日盘后定时跑完 `01` → `04` 脚本，直接读取 `output/live_top15_long.csv`、`output/live_top15_short.csv` 与 `output/live_signals_food18.csv`。
2. 在 `cb-quant` 盘前风控环节，对空头候选列表调用 IB 港股借券费率与可借股数检查（过滤年化借券费率 > 12% 或无券源标的），并通过 `cb-quant/src/cb_quant/notify.py` 推送飞书多空信号卡片。
