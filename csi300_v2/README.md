# CSI 300 进攻稳健主力（V3+V1 Open50/50）架构与运维手册

> **最后更新**：2026-12-14（对应 `qlib` `my-research` 分支与 `cb-quant` `main` 分支）  
> **定位**：A 股沪深 300 进攻稳健主力策略（`v3_v1_open50_top20_hold5`），已接入 `cb-quant` 回测引擎、前端看板与 QMT 模拟盘。

---

## 一、核心投资逻辑（为什么比原版 V1 更强、更稳？）

原版线上主力 `v1 zscore70 (Top20 / Drop2 / 锁仓 5 天 · 收盘调仓)` 有两大结构性短板：
1. **风格单一风险**：`v1` 70% 权重压在纯日线量价 Transformer 上，天然偏向**低波 / 低换手 / 高 BP 反转**。在 2025H2 成长/高 Beta 科技行情切换期，单模型 5 日 Rank IC 倒挂至 `-0.0329`，全年跑输基准 `-20.0%`。
2. **执行时点错位**：T 日 15:00 收盘算出的短周期量价信号，以前要等到 **T+1 尾盘（14:25–14:55）** 才成交，整整滞后一个交易日，白白错过了 T+1 白天盘中最丰厚的短期兑现收益。

**V3+V1 Open50/50 通过三板斧针对性破局：**
1. **目标与执行对齐（`y_1d_open` + 次日 `09:35` 开盘调仓）**：V3 专门预测「`T+1 开盘买入 → T+2 开盘卖出`」收益，把 T 日盘后信号前移到 T+1 早盘落地，吃掉原本漏掉的盘中 Alpha。
2. **两代异构模型 `50/50` ZScore 互补**：V1 与 V3 日均选股排名相关性仅 **`0.468`**（V1 擅长熊市/震荡市低波反转，V3 在 2025H2 成长切换期 `y_1d_open` IC 达 `+0.0465`，为 V1 的 3 倍）。融合故意采用**截面 Z-Score**（而非均匀 Rank），用于在 `Top20` 集中持仓中保留头部高确信度的尾部权重。
3. **Cascade 顺延锁仓（`Top20 / Drop2 / 锁仓 5 天`）**：等权持有 20 只，单日最多淘汰 2 只，新买入强制锁仓 5 个交易日防反复洗出；被锁仓的标的顺延至已满 5 天且得分最低者，同时严格封顶 20 个槽位（杜绝旧版 Qlib 原生 `hold_thresh` 槽位溢出 Bug）。

---

## 二、全链路五层架构

```text
[1. 严格 PIT 数据与 111 维特征层]
   动态无偏差沪深300 (667只历史成分) + 东财原始公告日 PIT 财报 + 微结构代理
        │
        ▼
[2. 两代 5 模型异构信号融合层]
   ├── V1 支线 (50%)：0.7 · Z(Transformer 20因子) + 0.3 · Z(LightGBM Alpha158)
   └── V3 支线 (50%)：0.5 · Z(lgb_open_1d) + 0.5 · Z(MasterV3 + GRUV3)
        │  最终合成：Score_T = 0.5 · Z(V1_z70) + 0.5 · Z(V3_open)
        ▼
[3. 离线/云端训练与只读信号契约（qlib → cb-quant 零 ML 依赖解耦）]
   Colab 半年滚动训练单折权重 (~6 min) → 本地每日 CPU 增量推理 (~12 s)
   原子写入 ~/.qlib/csi300_v2_cache/v3_live_signals.parquet 与 picks_YYYY-MM-DD.csv
        │
        ▼
[4. 组合构建层（cb-quant 通用引擎）]
   Cascade Top20 / Drop2 / 锁仓 5 天 + 涨跌停/停牌拦截（覆盖主板 ±10% 与 68*/300/301/302 ±20%）
        │
        ▼
[5. QMT 模拟盘自动调度与硬风控层]
   17:00 主选股同步出 V1+V3 → 17:15 错峰复用 → 次日 09:35 开盘自动调仓
```

### 1. 严格 PIT 数据与 111 维特征（`build_dataset.py` + `build_v3_intraday_features.py`）
- **股票池**：2015–2026 动态无幸存者偏差沪深 300（667 只历史进出成分股）。
- **特征分组（共 111 维，已在 2020–2022 样本内严格消融胜出）**：
  - **去冗余量价（61 维）**：精选 Alpha158（含 Transformer 20 因子）+ 动量、偏度、下行波动；
  - **流动性与市值（10 维）**：真实换手率、5d/20d 换手放大比、Amihud 非流动性、对数流通市值；
  - **严格 PIT 基本面与 PEAD（11 维）**：EP、BP、ROE、毛利率、经营现金流/净利、营收与净利同比/环比、公告后天数与漂移，严格按东财原始 **`NOTICE_DATE < trade_date`** 门控（`0.0%` 当日泄露）；
  - **V3 微结构代理与相对强弱（29 维）**：Parkinson / Garman-Klass 波动率、上下行半方差偏度、隔夜 vs 日内收益拆分、收盘相对 VWAP 位置（经 `align_vwap_to_adj_ohlc` 统一复权尺度，防 2026-12-08/14+ `$vwap` 尺度跳变）、行业相对收益/动量与特质波动率。

### 2. 两代 5 模型异构信号（`export_v3_live.py`）
- **V1 支线（50%）**：`v1_zscore70 = 0.7 · cs_z(Transformer) + 0.3 · cs_z(LightGBM)`。
- **V3 支线（50%）**：`v3_zscore_open = 0.5 · cs_z(lgb_open_1d) + 0.5 · cs_z(mean(cs_z(master_v3_open), cs_z(gru_v3_open)))`：
  - `lgb_open_1d`（2 种子均值）：LightGBM Huber 损失直击 `y_1d_open`（2023–2026 OOS Rank IC **`+0.0560`**）；
  - `MasterV3ShortNet`（3 种子均值）：22 维大盘状态门控 + 300 只股票截面自注意力 + Top-20 尾部排序/IC 复合损失 + `y_5d_neut` 中性化辅助头防风格崩盘；
  - `GRUV3ShortNet`（3 种子均值）：20 日时序 Bi-GRU + 残差门控，与树模型低相关互补。

### 3. 训练防泄露纪律
- **14 折回测（2020H1–2026H2）**：每折 Expanding Window 在 `train → valid` 与 `valid → test` 之间强制保留 **`≥ 15–16` 交易日 Purge Gap**（覆盖多日标签），缩尾与标准化严格仅在训练集拟合。
- **当前线上实盘折（`~/.qlib/csi300_v2_models/`）**：`train` `2015-01-05..2025-10-10` → 16 交易日隔离 → `valid` `2025-11-04..2026-11-04` → 16 交易日隔离 → `live >= 2026-11-27`。验证集 IC：`lgb_open_1d +0.0629`、`MasterV3ShortNet +0.0397`、`GRUV3ShortNet +0.0331`。

---

## 三、核心回测与压测结论（14 折严格无泄露，零样本外调参）

> 详细 100+ 组压测数据见 `outputs/csi300_v2/v3_comparison_report.md` 与 `outputs/csi300_v2/comparison_report.md`。

| 策略（2023–2026 样本外 · 基准 `+0.75%`） | `0bp` 净收益 | `+5bp` 滑点 | **`+10bp` (2×滑点)** | **50万 / 100万一手 (`Open+5bp`)** | Sharpe / IR (`0bp`) | 最大回撤 / 超额回撤 | 7年 (`20–26`) | 2025 超额 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 原线上主力：`v1 zscore70` Cascade Top20/h5 (`Close`) | `+31.3%` | `+19.5%` | `+8.8%` | `+24.2% / +21.2%` | `0.52 / 0.59` | `-22.2% / -32.7%` | `+89.3%` | `-20.0%` |
| **🔥 进攻稳健主力：`V3+V1 Open50/50` Cascade Top20/h5 (`NextOpen`)** | **`+93.8%`** | **`+76.2%`** | **`+60.2%`** | **`+68.6% / +73.5%`** | **`0.99 / 1.33`** | **`-19.6% / -15.5%`** | **`+203.4%`** | **`+5.5%` (7/7年+)** |
| 备选低换手纯 V3：`gbdt_close` CVXPY (`λ=1.0, ±5%`, TO `5.5%`) | `+47.6%` | `+43.5%` | `+40.0%` | `+45.0% / +41.5%` | `0.75 / 0.87` | `-21.8% / -18.6%` | `+89.5%` | `-0.2%` |
| 备选低回撤绝对收益：纯 V2 CVXPY + 广度灯 (`2%` 货基, TO `5.5%`) | `+34.1%` | `+30.7%` | `+27.5%` | `+34.1% / +33.0%` | `0.80 / 0.50` | **`-10.1%` (Cal `0.81`)** | `+58.0%` | `-1.7%` |

- `V3+V1 Open50/50` 逐年超额（7/7 个自然年全正）：`2020 +24.0%` | `2021 +21.9%` | `2022 +11.2%` | `2023 +4.6%` | `2024 +23.9%` | `2025 +5.5%` | `2026 +40.1%`。
- 独立因果回归测试（`csi300_v2/tests/` + `daily_picker/test_csi300_recommend.py`）：`69 passed`。

---

## 四、每日模拟盘自动运行流程与硬风控

模拟盘槽位已在 `cb-quant/private/qmt_qlib.db` 注册启用：
- **策略键**：`v3_v1_open50_top20_hold5`（`blend=v3_v1_open50`, `topk=20`, `n_drop=2`, `hold_thresh=5`, `capital_limit=1,000,000`, `budget_pct=0.95`）
- **每日时间轴**：
  1. **T 日 `17:00`**：主沪深 300 选股拉取最新行情、生成 V1 信号，并自动调用 `csi300_v2/export_v3_live.py`（本地 CPU 推理 ~12s）富化当日 V3+V1 信号至 `v3_live_signals.parquet` 与 `picks_YYYY-MM-DD.csv`。
  2. **T 日 `17:15`**：新槽位错峰运行，校验当日 V3 信号已新鲜落盘后**直接复用**（不重复拉 BaoStock、不触发锁冲突）。
  3. **T+1 日 `09:35`**：QMT 模拟盘读取昨日收盘信号，经两条硬护栏后自动生成最多 2 卖 2 买开盘调仓单：
     - **禁静默降级**：V3 信号缺失或发生降级警告时直接报错中止，绝不静默退回单模型 V1 下单；
     - **禁消费旧信号**：定时早盘调仓强制校验 `signal_date > last_rebalance_date` 且 `signal_date < today`、滞后不超过 1 个交易日，防止上游选股失败导致重复消费旧信号。

---

## 五、定期维护与风险边界

### 1. 半年滚动重训（当前状态说明）
- **已实现**：`csi300_v2/export_v3_live.py` 已内置完整可复现的 `--train-live-fold` 训练入口（默认拒绝在无 `--allow-cpu` 的本地 CPU 上误跑，遵循 `qlib/GEMINI.md` 算力分配铁律），并写入 `~/.qlib/csi300_v2_models/v3_live_meta.json`。
- **尚未自动化**：目前 `cb-quant` 的一键重训按钮与过期提示仍只对接 V1（`daily_picker/retrain.sh` 与 `model_meta.json`），**V3 半年重训暂未接入自动定时调度或 UI 过期提醒**，需要每半年手动（或委托 Agent 抢 Colab GPU）执行一次：
  ```bash
  # 在 Colab GPU 上运行（约 6 分钟，训完下载至 ~/.qlib/csi300_v2_models/ 并释放实例）：
  python csi300_v2/export_v3_live.py --train-live-fold --data-dir /content/data --models-dir /content/out

  # 拉回权重到本地后，轻量刷新实时信号（约 12 秒）：
  KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 .venv/bin/python csi300_v2/export_v3_live.py --infer
  ```

### 2. 风险边界
1. **满仓纯多头 Beta 风险**：本策略未叠加大盘择时降仓，极端熊市仍会承受 `-15% ~ -20%` 绝对回撤（其优势在于稳定跑赢基准与超额回撤减半）。
2. **早盘开盘滑点监控**：模拟盘运行初期需重点跟踪 `09:35` 真实撮合价相对 09:30 开盘价的实际滑点。
3. **文件目录一览**：
   - `csi300_v2/build_dataset.py` — V2 动态 PIT 数据集与大盘状态面板
   - `csi300_v2/build_v3_intraday_features.py` — V3 29 维微结构代理与短周期标签
   - `csi300_v2/train_gbdt.py` / `train_gbdt_v3_short.py` — 14 折树模型与线性基线
   - `csi300_v2/train_deep_colab.py` / `train_deep_v3_colab.py` / `run_on_colab.py` — Colab GPU 深度模型训练与远程调度
   - `csi300_v2/export_v3_live.py` — 实盘单折训练、每日增量推理与原子导出
   - `csi300_v2/backtest_dual_track.py` / `backtest_v3_comparison.py` / `report_comparison.py` — 双轨回测、CVXPY 优化与压测报告
   - `csi300_v2/tests/` — PIT、防泄露、NextOpen 因果与实盘导出回归测试套件
