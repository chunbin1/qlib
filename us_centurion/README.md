# US Centurion (`us_centurion/`) 模型层说明与后续演进交接指引

> **架构边界**：本目录属于 `qlib` 离线研究与模型训练层（`my-research` 分支），仅负责严格 PIT 因果数据集构建、Colab L4 GPU 18 折 Expanding Walk-Forward 训练、以及只读信号/权重导出；所有策略回测、IB 模拟盘调度、API 与前端看板均在 `cb-quant` 仓库实现（零 ML 运行时依赖）。  
> **最后更新**：2026-12-13（与 `cb-quant/docs/us_centurion_roadmap.md` 同步）

---

## 一、文件职责与数据契约

| 文件 | 职责说明 |
|---|---|
| `01_build_centurion_dataset.py` | 构建严格无前瞻（PIT）日内事件数据集：`D-1` 滞后日线特征、`America/New_York` 截断 `< 09:25 ET` 盘前新闻（含周末/节假日归并）、`<=09:40` 事件隔离（剔除 `morn_cnt`-only）、逐根 5m K 线悲观止损穿价标签。 |
| `02_train_centurion_colab.py` | 在 Colab L4 GPU 上训练 18 折半年期 Expanding Walk-Forward 模型（CatBoost + 单调 LightGBM + PyTorch `CenturionEventGateNet`，含 15 日 Purge Embargo）；支持 `--only-live-fold --models-dir` 仅重导出最新折叠权重供日常增量推理使用。 |
| `03_export_and_audit.py` | 原子写入（`.tmp` + `replace`）因果扩展 Z 分数日内信号 `centurion_intraday_signals.parquet`（剔除 `gap <= -10%` SSR 限空样本）、`centurion_ultra_daily.parquet` 及 `pit_audit_report.json`。 |
| `daily_refresh.py` | 每日增量刷新管线：`post_close` 刷新 `us_apex_cache` 并增量追加 `> max_hist_d` 交易日后触发导出；`morning_0935 --live-strict --bars-json` 严格校验美东当日首根 5m 实时行情并原子写入 `live_morning_signals.json`。 |
| `tests/test_centurion_pit.py` | 时序因果回归单测（验证 `same-day match rate == 0.0000` 及 `morning_0935` 因果路径；使用 `tempfile.TemporaryDirectory()` 隔离输出，严禁覆写生产缓存）。 |

### 只读共享契约目录
- **信号包目录**：`~/.qlib/us_centurion_cache/`（`centurion_intraday_signals.parquet`, `centurion_ultra_daily.parquet`, `pit_audit_report.json`, `live_morning_signals.json`）
- **实时折叠权重目录**：`~/.qlib/us_centurion_models/`（`cat_0940.cbm`, `lgb_0940.txt`, `gate_0940_5s.pt`, `cat_h5.cbm`, `lgb_h5.txt`, `centurion_live_meta.json`）

---

## 二、macOS 本地校验命令

macOS 上同时加载 `lightgbm` 与 `torch` 必须传入 OpenMP 环境变量，避免线程死锁或崩溃：

```bash
cd /Users/lee/code/qlib
KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 /Users/lee/code/qlib/.venv/bin/python us_centurion/tests/test_centurion_pit.py
```

验收期望输出包含：
- `PIT lag check passed: same-day match rate = 0.0000`
- `ALL CENTURION PIT TESTS PASSED.`

---

## 三、模型层后续演进任务（对齐 `cb-quant/docs/us_centurion_roadmap.md`）

1. **阶段一（实时 09:35 `--bars-json` 对接）**：
   - 配合 `cb-quant/src/cb_quant/centurion_paper.py`，打通美东 `09:35:05 ET` 自动抓取 IB/Alpaca 首根 5m K 线与 `< 09:25 ET` 盘前新闻，传入 `daily_refresh.py morning_0935 --live-strict --bars-json` 自动化产出当日 `live_morning_signals.json (source == "live_bars_json")`。
2. **阶段二（牛熊双态日内催化：新增 `S_Long` 强利好突破腿）**：
   - 当前仅做空腿在 `2023–2026` 牛市退化至 `+3.27%`（Sharpe `0.26`）。需在 `01_build_centurion_dataset.py` 中新增严格因果 `S_Long` 触发腿（`pre_qm > +0.50`、`1.5 < gap_z < 4.0`、`b1_ret > +0.3%`、市场状态灯非熊市）及做多方向逐根 5m 悲观止损标签（`bar_low <= stop_px` 按 `min(stop_px, bar_open)` 止损），并在 Colab L4 上重跑完整 18 折 Walk-Forward（IS `2018–2022` 冻结超参），冲击全周期 `>= 100%` CAGR 与 `>= 1.50` OOS Sharpe。
3. **阶段三（5m 盘中移动止盈 / VWAP 出场标签）**：
   - 在 `01_build_centurion_dataset.py` 中按 5m K 线悲观先后顺序加入 Trailing Stop 与 VWAP 反抽止盈标签评估，配合 `cb-quant` 限价/`Adaptive` 算法单攻克 `2×` 双倍滑点门禁（`Sharpe >= 1.20`）。
