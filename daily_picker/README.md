> **状态标注（V1 生产兼容层与历史离线研究边界）**
> - **现役生产入口**：`csi300_recommend.py`（沪深 300 V1 + `--blend` 融合导出，与 `csi300_v2/export_v3_live.py` 协同）与 `retrain.py`（已接入同源 `VwapScaleAlignProcessor`）。
> - **已迁移策略**：科创板现役策略已迁移至 `star_picker/` 与 Hub-v2 旗舰 `cn_limit_lab.live_signals`（`star_c3_k6_catalyst_etf`）。
> - **历史离线研究**：`backtest_rolling.py`、`backtest_star_*.py`、`train_star_*.py`、`evaluate_factors.py` 仅作离线复盘，不直接驱动线上实盘。

# A股沪深300每日选股工具（Qlib）

基于 `my-research` 分支在无幸存者偏差动态沪深 300 成分股池上验证过的两套模型（**Transformer 20 因子** + **LightGBM Alpha158**），提供每日盘后一键增量拉数、双模型打分与调仓建议。

---

## 目录结构

```text
daily_picker/
├── README.md              # 本说明文档
├── run.sh                 # 每日选股一键运行入口（自动配置 macOS OpenMP 环境变量与 .venv）
├── retrain.sh             # 每半年滚动重训一键入口（优先调用 win-gpu，不可达自动降级本地）
├── retrain.py             # 严格防泄露滚动重训脚本（自动归档旧权重、写入 model_meta.json 并刷新推荐）
├── csi300_recommend.py    # 增量数据更新 + 双模型综合评分推理 + 报告生成
├── backtest_ensemble.py   # 静态双模型综合评分回测对比脚本（2023–2026 & 2020–2022）
├── backtest_rolling.py    # 8 折每半年滚动重训 vs 静态训练严格无泄露对比回测脚本
├── holdings.example.txt   # 当前持仓模板（复制为 holdings.txt 即可开启调仓对比）
└── models/                # 本地固化的已训练模型权重与元数据（目录已忽略，不进 git）
    ├── model_meta.json
    ├── archive/
    ├── csi300_transformer/params.pkl
    └── csi300_lightgbm/params.pkl
```

每日生成的报告自动保存在仓库根目录 `outputs/daily_picks/`：
- `outputs/daily_picks/picks_YYYY-MM-DD.md`：可读性强的选股推荐报告
- `outputs/daily_picks/picks_YYYY-MM-DD.csv`：沪深 300 全部成分股打分与排名明细

---

## 每日一键运行

在仓库根目录执行：

```bash
./daily_picker/run.sh
```

常用参数：

```bash
# 跳过拉数，直接用本地最新数据重跑打分（约 20 秒）
./daily_picker/run.sh --skip-fetch

# 切换综合评分方式（默认 zscore70；Top20 集中持仓推荐 rank50）
./daily_picker/run.sh --blend rank50 --topk 20 --n-drop 2

# 仅运行单模型（transformer 或 lightgbm）
./daily_picker/run.sh --model transformer

# 仅使用 BaoStock 官方日线，不用腾讯盘后补齐
./daily_picker/run.sh --no-tencent-patch

# 指定自定义持仓文件并调整策略参数
./daily_picker/run.sh --holdings daily_picker/holdings.txt --topk 50 --n-drop 5
```

---

## 每半年一键滚动重训（防止长期模型衰减）

基于严格防未来泄露（8 折 Expanding Window，每折保留 ≥7 自然日且 ≥3 交易日标签 Purge Gap）的 2023–2026 回测对比，定期重训可显著消除树模型在 3–4 年后的 Alpha 衰减（2026 年滚动 `LightGBM` 收益 `+3.81%` vs 静态 `-13.54%`，滚动 `ZScore 70/30` 年化超额 `+28.76%` / IR `2.20` vs 静态 `+18.54%` / IR `1.44`）。

推荐每半年执行一次：

```bash
# 默认优先探测 win-gpu（RTX 4070 Ti SUPER）训练 Transformer，本地训练 LightGBM，自动备份旧权重并刷新当日推荐
./daily_picker/retrain.sh

# 强制全部在本地 Mac 运行（不连接远程 GPU）
./daily_picker/retrain.sh --local

# 仅更新权重与 model_meta.json，不自动刷新当日推荐
./daily_picker/retrain.sh --no-refresh-picks
```

重训完成后会自动：
1. 归档旧权重到 `daily_picker/models/archive/<YYYYMMDD_HHMMSS>/`；
2. 写入新权重到 `daily_picker/models/csi300_{transformer,lightgbm}/params.pkl`（并同步备份到 `~/.qlib/models/`）；
3. 写入 `daily_picker/models/model_meta.json`（`csi300_recommend.py` 推理时自动读取其中的 `fit_start_time` / `fit_end_time` 保证 `RobustZScoreNorm` 100% 严格对齐）。

---

## 推荐运行时间与交易节奏

### 1. 脚本运行时间：每个交易日 15:05 之后（不要在盘中跑）
- **15:05 – 18:00**：A 股收盘定稿后即可运行。脚本会先用 BaoStock 增量更新到最新官方交易日，若当日官方日线尚未入库，自动调用腾讯盘后收盘价补齐并严格按后复权连续对齐（自动处理除权除息与科创板成交量单位）；下次运行时一旦 BaoStock 官方数据到位会自动覆写，保证历史库干净。
- **18:00 之后**：BaoStock 当日官方日线通常已入库，此时直接全量走官方数据。
- **避免盘中（9:30 – 15:00）运行**：量价因子依赖完整日线收盘价与全天成交量，盘中运行会导致量价特征失真。

### 2. 对应的调仓下单时间：下一交易日（T+1）尾盘
- **为什么是 T+1 尾盘**：模型训练标签为 `Ref($close, -2) / Ref($close, -1) - 1`（用 T 日收盘特征预测 T+1 收盘买入 → T+2 收盘卖出的收益），回测撮合价也是 `deal_price: close`。
- **最贴合回测的窗口**：**T+1 日 14:45 – 14:55** 卖出调出标的、买入新进标的。
- **若习惯早盘（9:35 – 10:00）下单**：也可以执行，但会引入 T 日收盘到 T+1 开盘的隔夜跳空错位。

### 3. 调仓频率建议
- **标准口径**：每个交易日收盘后运行，按 `TopkDropout(topk=50, n_drop=5)` 每日最多轮换 5 只（日均双边换手约 20%）。
- **低换手省心口径**：参考 `docs/RESEARCH_NOTES.md`，加入「最短持有 5 天」规则后日均换手可降至约 12.5%，Transformer 仍保持 `+7.45%` 扣费年化超额，LightGBM 反而由 `+5.83%` 升至 `+7.70%`。可按需每 3–5 个交易日收盘后调一次。

---

## 开启自动买卖调仓建议（可选）

将当前持仓复制并编辑为 `daily_picker/holdings.txt`（该文件已在 `.gitignore` 中忽略，不会提交到 git）：

```bash
cp daily_picker/holdings.example.txt daily_picker/holdings.txt
```

每行填写一个持仓代码（支持 `601328` 或 `SH601328` 格式），再运行 `./daily_picker/run.sh`，报告第五节会自动按 `TopkDropout` 规则给出「建议卖出 / 建议买入」清单。

---

## 内置模型与双模型融合回测表现（动态无偏差沪深300，万一免五费率）

| 策略 (`topk=50, n_drop=5`，除非注明) | 2023–2026 总收益 | 2023–2026 年化超额 / IR | 2023–2026 最大回撤 | 2020–2022 总收益 | 2020–2022 年化超额 / IR | 2020–2022 最大回撤 |
|---|---:|---|---:|---:|---|---:|
| Transformer（单模型，20 因子） | `+45.57%` | `+8.86%` / `0.98` | `-16.57%` | `+19.59%` | `+7.30%` / `0.94` | `-21.77%` |
| LightGBM（单模型，158 因子） | `+23.38%` | `+5.83%` / `0.59` | `-29.63%` | `+24.22%` | `+9.46%` / `1.06` | `-31.77%` |
| **双模型 `ZScore 70/30`（默认主榜）** | **`+53.89%`** | **`+10.46%` / `1.20`** | **`-16.45%`** | `+28.75%` | `+9.95%` / `1.33` | **`-23.20%`** |
| **双模型 `Rank 50/50`** | `+44.57%` | `+8.98%` / `1.04` | `-17.59%` | **`+49.64%`** | **`+15.07%` / `1.89`** | `-24.35%` |
| **双模型 `Rank 50/50`（`Top20, Drop2`）** | **`+70.30%`** | **`+13.71%` / `1.11`** | `-18.59%` | `+28.91%` | `+10.69%` / `0.93` | `-27.50%` |

> 风险提示：历史超额建立在分散持仓（`topk=50` 或双模型 `topk=20`）前提下，极度集中持仓（如 `topk=10`）会显著放大收益方差与回撤；模型纯基于历史量价特征，实盘需结合流动性、涨跌停与个股突发公告综合把关。
