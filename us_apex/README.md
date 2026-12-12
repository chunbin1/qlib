# US Apex：美股多模态 Qlib 自适应多空策略

基于 **Microsoft Qlib**、**远程 RTX 4070 Ti SUPER GPU FinBERT 语义推理**、**656 只美股 5 分钟微观结构降维**与**可微 Top-K 组合损失 `MASTER-FactorGate`** 打造的美股量化策略体系。

全流程严格遵守**零幸存者偏差**（动态 `SPX ∪ NDX` 历任成分含 Alpaca 退市股，2015–2026 共 784 段动态区间）、**零未来函数**（新闻严格按美东 `16:00` 截断、滚动 Walk-Forward 强制留足 `42` 个交易日 Embargo 隔离期）、**可交易执行口径**（`t` 日收盘出信号、`t+1` 日开盘成交、退市按最后可观测价结算）。

---

## 一、9 年样本外核心战绩（2018-01 ~ 2026-11，严格 `open[t+1]` 成交）

基准成本：股票单边 `6 bps`（5 bp 滑点 + 1 bp IB 佣金）、ETF 对冲单边 `2 bps`、空头融券与融资拖累 `0.85%/年`、净杠杆融资 `5.5%/年`。

| 策略形态 / 基准 | 扣费年化 (CAGR) | 9 年累计收益 | 年化波动 | 夏普比率 | 最大回撤 | 卡玛比率 | 股票年换手 | 对 SPY Beta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **纯多头 Top-15（流动性加权，单股≤12%）** | **`+28.36%`** | **`+826.2%`** | `31.5%` | `+0.95` | `-40.45%` | `0.70` | `867%` | `+1.33` |
| **纯多头 Top-15（等权 EW）** | `+22.59%` | `+514.8%` | `27.8%` | `+0.87` | `-35.62%` | `0.63` | `941%` | `+1.15` |
| **旗舰自适应多空（DV12%, `IWM` 对冲, `tv=22%`）** | **`+24.47%`** | **`+604.0%`** | `23.1%` | **`+1.06`** | `-29.29%` | `0.84` | `1722%` | `+0.53` |
| **旗舰稳健降波版（DV12%, `IWM` 对冲, `tv=16%`）** | **`+22.05%`** | — | `19.4%` | **`+1.13`** | **`-23.56%`** | — | — | — |
| **旗舰自适应多空（DV12%, `QQQ+IWM` 混合对冲）** | `+22.18%` | `+496.5%` | `21.6%` | `+1.03` | `-27.26%` | `0.81` | `1722%` | `+0.51` |
| **纯 Beta 中性（`vs IWM`, DV12%）** | **`+14.37%`** | `+231.0%` | `26.1%` | `+0.64` | `-43.69%` | `0.33` | `867%` | **`-0.10`** |
| **5 因子正交核心（Zero-ML 自适应）** | `+22.50%` | `+510.8%` | `22.0%` | `+1.03` | **`-19.90%`** | **`1.13`** | `2033%` | `+0.46` |
| `SPY` 基准 | `+13.31%` | `+204.8%` | `18.2%` | `+0.78` | `-32.07%` | `0.42` | — | `+1.00` |
| `SPMO`（标普动量 ETF） | `+16.42%` | `+288.0%` | `22.5%` | `+0.79` | `-28.40%` | `0.58` | — | `+1.07` |
| `QQQ` 基准 | `+17.83%` | `+331.8%` | `23.3%` | `+0.82` | `-36.69%` | `0.49` | — | `+1.18` |

### 2018–2026 分年度净收益对照

| 年份 | 自适应旗舰 (`IWM`) | 自适应 (`QQQ+IWM`) | 纯 Beta 中性 | 纯多头 Top-15 | `SPY` | `QQQ` | `SPMO` |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2018 | **`+13.5%`** | `+11.1%` | `+10.3%` | `+1.0%` | `-5.9%` | `-3.0%` | `-5.9%` |
| 2019 | `+28.9%` | `+25.2%` | `+11.3%` | `+38.1%` | `+31.8%` | `+40.9%` | `+26.5%` |
| 2020 | `+32.2%` | `+29.4%` | `+36.2%` | **`+73.5%`** | `+16.8%` | `+45.6%` | `+26.5%` |
| 2021 | `+35.5%` | `+31.3%` | `+11.2%` | `+37.7%` | `+31.9%` | `+31.1%` | `+25.9%` |
| 2022 | **`-15.0%`** | **`-11.4%`** | **`-1.1%`** | `-24.9%` | `-18.7%` | `-33.2%` | `-12.6%` |
| 2023 | `+29.5%` | `+22.8%` | `+23.4%` | `+46.0%` | `+24.6%` | `+51.0%` | `+17.9%` |
| 2024 | **`+56.1%`** | `+50.7%` | `+28.8%` | **`+62.4%`** | `+26.5%` | `+29.1%` | `+49.7%` |
| 2025 | **`+36.7%`** | `+34.0%` | `+14.3%` | `+35.1%` | `+18.2%` | `+21.3%` | `+26.1%` |
| 2026 | **`+14.3%`** | **`+14.8%`** | `-1.1%` | **`+15.4%`** | `+5.4%` | `+4.8%` | `+5.2%` |

---

## 二、核心创新与消融实证

1. **三层数据净化与 GPU NLP**：
   - 客观清洗 IB 反向合股脏价（`open/close > 50,000` 且 `vol < 1,000`，拦截 `PARA` 1,014 条假价行）；
   - 从 757,760 条 Benzinga 新闻中剔除模板水文与 bot 作者，用 `ProsusAI/finbert`（RTX 4070 Ti SUPER FP16）完成 **515,874 条**硬新闻语义打分，构造 `fb_sent_20d`、`fb_sent_accel`、`anal_fb_60d` 与 `earn_pead_score`（强利好财报 20 日超额 `+37.1 bps`，强利空财报 10 日超额 `-50.0 bps`）；
   - 从 656 只 5 分钟 K 线提炼严格日内计算、无跨日复权污染的 `m5_amihud_20d`（`Top20-Bot20` 年化价差 `12.44%`）与 `m5_late_early_diff_20d`（`t=+4.7`）。
2. **经济单调约束 Qlib 树模型 + 可微 Top-K `MASTER-FactorGate`**：
   - **关键发现**：美股右尾呈强幂律分布，直接做常规 MSE 回归或二分类极易过拟合高波动彩票股；加上严格经济学单调约束（`LGB_Mono`、`Cat_Mono`）并用可微 Top-K 组合损失 + 宏观门控训练 `MASTER-FactorGate`（Top-15 年化 `+17.93%`，Spread `+10.63%`），最后与 5 因子正交核心做 **Linear + Tree + Transformer 混合融合（`US_Apex_Flagship`）**，全面超越任一单模型。
3. **消融与压力测试结论**：
   - 去掉 FinBERT（`NoFinBERT_LGB`）：自适应年化从 `+19.98%` 降至 `+16.21%`（`-3.77%/年`）；
   - 去掉 `GLD` 避险（纯 `BIL`）：年化 `+23.56%`（夏普 `+1.03`）；
   - **2× 成本压力**（股票 12 bps / ETF 4 bps / 空头 1.50%）：年化 **`+22.55%`（夏普 `+1.00`）**；
   - **3× 成本压力**（股票 20 bps / ETF 6 bps / 空头 2.00%）：年化 **`+20.32%`（夏普 `+0.92`）**；
   - **次日收盘延迟成交（`close[t+1]`）**：年化 **`+24.44%`（夏普 `+1.07`）**。

---

## 三、文件结构与一键运行

| 文件 | 用途 |
|---|---|
| `01_build_universe_and_news_input.py` | 构建动态 `SPX ∪ NDX` 宽表、清洗 `PARA`、聚合 5m 微观结构、导出待打分硬新闻 |
| `02_run_finbert_gpu.py` | 在 `win-gpu` RTX 4070 Ti SUPER 上跑 `ProsusAI/finbert` 批量语义推理 |
| `03_build_features_and_dump_qlib.py` | 构造 81 个多模态因子、导出 Qlib 二进制库 `~/.qlib/qlib_data/us_apex/` 并跑因子体检 |
| `04_train_monotone_qlib.py` | 从 Qlib 库读取数据，18 折滚动训练单调约束 `LGB_Mono` / `Cat_Mono` 及消融模型 |
| `05_train_master_gate_gpu.py` | 批量 3D `MASTER-FactorGate`（Market-Guided Softmax Gate + Cross-Stock Attention + Top-K 组合损失） |
| `06_backtest_and_stress.py` | 月频选股 + 日频波动率目标 + Beta 匹配动态对冲回测、消融、压力测试与参数高地 |
| `us_apex_recommend.py` / `run.sh` | 一键生成最新交易日市场状态、目标杠杆、Top-15 做多清单与 `IWM` 对冲比例 |
| `tests/test_us_apex_pit.py` | PIT 零前瞻、脏数据拦截、退市结算与单股权重上限回归单测 |

### 每日实盘选股命令
```bash
./us_apex/run.sh
# 指定历史信号日：
./us_apex/run.sh --as-of 2026-12-09 --target-vol 0.20
```

### 运行 PIT 回归单测
```bash
KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 /Users/lee/code/qlib/.venv/bin/python us_apex/tests/test_us_apex_pit.py
```

### 远程 `win-gpu` 防断连复训命令（含 `tmux` 守护与 SSH 保活重试）
```bash
# 上传数据与脚本（带心跳保活）
scp -o ServerAliveInterval=15 -o ServerAliveCountMax=5 ~/.qlib/us_apex_cache/us_apex_panel.parquet ~/.qlib/us_apex_cache/market_state.parquet us_apex/05_train_master_gate_gpu.py win-gpu:~/code/qlib/us_apex_gpu/

# 在 tmux 会话中后台运行（断网不丢进度）
ssh -o ServerAliveInterval=15 -o ServerAliveCountMax=5 win-gpu "tmux kill-session -t apex_gpu 2>/dev/null || true; tmux new-session -d -s apex_gpu '~/code/qlib/.venv/bin/python -u ~/code/qlib/us_apex_gpu/05_train_master_gate_gpu.py > ~/code/qlib/us_apex_gpu/train.log 2>&1'"

# 查看进度 & 完成后拉回预测
ssh win-gpu "tail -n 20 ~/code/qlib/us_apex_gpu/train.log"
scp win-gpu:~/code/qlib/us_apex_gpu/pred_master_gate.parquet ~/.qlib/us_apex_cache/
```

---

### 2026-12-12 迭代实验 A & B 留档（含面向后续 AI 的交接报告）
- **深度复盘与交接报告**：[`us_apex/experiments/2026-12-12_EXP_A_B_AI_HANDOFF.md`](./experiments/2026-12-12_EXP_A_B_AI_HANDOFF.md)（包含整股 IB 终审总表、`A1_5seed + (rf=10, b=15)` 胜出结论、`Qwen2.5-3B` 全历史新闻解耦悖论归因、WSL2 显存换页/`bf16`+分块/Prefix KV-Cache 踩坑手册，以及本机 `~/.qlib/us_apex_exp/` 52.7 万条全量数据复用索引）
- **原始文本报告**：[`us_apex/experiments/reports/`](./experiments/reports/)（`exp_a_report.txt`、`stage_b1_report.txt`、`exp_b_full_report.txt`、`cbq_whole_share_report.txt`）
