# A 股统一数据底座（`cn_data_hub` v1）架构文档

> [!NOTE]
> 本文档记录 `cn_data_hub` v1（`ProviderChain` 同花顺主源 + 腾讯备源，支撑 `star_picker` 与 `daily_picker`）架构。A 股双时态列式数据湖（`cn_data_hub/v2/`，`~/.qlib/hub_v2`）及全仓自研模块契约总表请优先查阅 [`docs/AGENT_MAP.md`](./AGENT_MAP.md)，日常运维命令见 [`docs/cn_data_hub_runbook.md`](./cn_data_hub_runbook.md)。

---

## 1. 建设背景：解决了哪些真实痛点？

改造前，A 股日频数据分散在 3 套独立脚本与 2 套存储格式中，存在明显的单点故障和口径隐患：

| 旧管道 | 原数据源 | 暴露出的问题 |
| :--- | :--- | :--- |
| **科创板**（`star_picker/update_star_data.py`） | BaoStock（主）+ 腾讯单日快照（备） | BaoStock 出口 IP 被封 `10001011`；腾讯补丁连续性校验错误锚定 `official_end_date` 而非最后写入日，连续两天断更直接卡死在 T-2 |
| **CSI300**（`daily_picker/csi300_recommend.py`） | BaoStock（主）+ 腾讯单日快照（备） | 同样依赖 BaoStock，导致 12 月成分股调仓冻结；**更隐蔽的实盘隐患**：旧腾讯补丁将 `vwap` 写成后复权放大值（如茅台 `11840.87` vs 历史 BaoStock 原始 `1543.96`），直接污染 Alpha158 特征 |
| **小微盘**（`small_cap/update_micro_data.py`） | 腾讯 `newfqkline` + `qt.gtimg.cn` + AkShare | 独立维护一套复权与量纲逻辑，与前两者无法复用 |

**本次架构优化的目标**：
1. 建设统一的 A 股日频数据接入与校准底座 `cn_data_hub`，**彻底移除 BaoStock 硬依赖**；
2. 接入 **同花顺 Financial-API（主）+ 腾讯 `newfqkline`（自动备源）+ AkShare 中证指数（成分股）+ Tushare（可选插槽）**；
3. 严守**历史逐字节不变（零重训、零重跑回测）**与**生产隔离（零触碰 `small_cap_v2` 并发研究与现网数据目录）**；
4. 配套独立 **Shadow 沙箱回放对账系统**，切流前用真实数据逐项验证数值、复权、量纲与成分股。

---

## 2. 总体分层架构

`cn_data_hub` 采用清晰的 **4 层解耦架构**：上游数据源可插拔替换，中间层统一校准与熔断，下游管道按既有格式物化，老模型与 `cb-quant` 无需改动即可无缝消费。

```mermaid
flowchart TB
    subgraph L1["1. 多源接入层（cn_data_hub/providers/）"]
        P1["HithinkProvider（主源）<br/>daily-k-10d / adjustment-factors<br/>tickers / index / historical-batch"]
        P2["TencentProvider（零Key备源）<br/>newfqkline / qt.gtimg.cn<br/>row[6] 除权 / 688范围扫描"]
        P3["CSIndexProvider<br/>AkShare 中证指数 CSI300 成分股"]
        P4["TushareProvider（可选插槽）<br/>FakeProvider（离线单测）"]
    end

    subgraph L2["2. 调度、校验与校准核心（cn_data_hub/）"]
        C1["ProviderChain（chain.py）<br/>按能力路由 / 自动故障转移<br/>20股交叉校验 / head_fill & tail_fill"]
        C2["标准契约与护栏<br/>schema.py（统一RAW帧）<br/>codes.py（板块与量纲）<br/>calendar.py（终态/盘中判定）<br/>universe.py（ST/新股发现）"]
        C3["复权与原子IO<br/>adjust.py（交易所乘法除权公式）<br/>io.py（StoreLock + tmp/fsync/replace）"]
    end

    subgraph L3["3. 物化管道与沙箱对账（pipelines/ & shadow/）"]
        PL1["star_full.py<br/>科创板 Qlib .day.bin + instruments"]
        PL2["csi300_csv.py<br/>CSI300 CSV + raw vwap + Qlib dump"]
        SH["shadow/ 沙箱回放对账<br/>只读拷贝 -> 回退锚点 -> 重放 -> 逐字节Diff"]
    end

    subgraph L4["4. 下游消费者（保持 CLI 与格式 100% 兼容）"]
        D1["star_picker/（科创板选股）"]
        D2["daily_picker/（CSI300 V1 & V3 选股）"]
        D3["cb-quant 定时调度 & QMT 模拟盘"]
        D4["Phase 2 预留：small_cap / small_cap_v2"]
    end

    P1 & P2 & P3 & P4 --> C1
    C1 --> C2 --> C3
    C3 --> PL1 & PL2
    PL1 & PL2 -.沙箱验证.-> SH
    PL1 --> D1 --> D3
    PL2 --> D2 --> D3
    C3 -.Phase 2 平滑接入.-> D4
```

---

## 3. 多源路由、故障转移与自愈机制

### 3.1 按能力（`Capability`）分源矩阵

通过 `CN_DATA_HUB_PROVIDERS` 可自由覆盖优先级，默认链路如下：

| 能力 | 主数据源 | 备源 1 | 备源 2 |
| :--- | :--- | :--- | :--- |
| **终态日线（`daily_bars`）** | 同花顺 `daily-k-10d` Parquet Dump（缺口 ≤ 7 交易日，2.24s 全 A 股）；长缺口自动切 `historical-batch` / `daily-k` | 腾讯 `newfqkline/get`（并发拉取，科创板 ~4.4s） | Tushare（配置 `TUSHARE_TOKEN` 时生效） |
| **除权除息参考价（`preclose`）** | 同花顺 `adjustment-factors` 全历史 Dump（0.87s） | 腾讯 `row[6]` 分红送转解析 | 腾讯 `qfq` 比值兜底（显式打标 `qfq_fallback`） |
| **交易日历（`trading_days`）** | 由 `daily_bars` 链路确认的 `SH000300` 终态日线 | — | — |
| **当日盘后临时快照（`snapshots`）** | 腾讯 `qt.gtimg.cn`（严格校验 `ts >= 15:00`） | 同花顺快照 | — |
| **科创板股票池 / ST / 上市日期** | 同花顺 `/api/meta/tickers/list` | 腾讯 `qt.gtimg.cn` `688/689` 批量扫描（0.37s） | — |
| **CSI300 成分股** | AkShare `index_stock_cons_csindex("000300")`（0.35s） | 本地旧 `instruments/csi300.txt`（标记 `stale=True`） | — |

### 3.2 `ProviderChain` 的四重可靠性保障
1. **自动熔断与降级**：同花顺未配 Key、认证失败（`2001/2003/2004`）或限流退避失败（`4001`）时，自动标记为不健康并无缝切换腾讯源；`3002`（数据未落库）返回未就绪并允许走备源。
2. **20 股交叉校验（Cross-Check）**：当主备源均可用时，每次拉取随机抽样最多 20 只标的比对重叠日期的 `close`（容差 `1e-4`）与 `volume`（容差 `1e-3`）。若不一致比例超过 `10%`，触发 `provider_disagreement` 告警并整批改用备源重拉，防止单源脏数据入库。
3. **头部与尾部缺口自愈（`head_fill` / `tail_fill`）**：
   - `tail_fill`：主源缺个别票或最新一天数据时，仅对缺失标的向下一源补拉；
   - `head_fill`：针对长假或 6–9 天断更场景，强制检查每只票首行是否覆盖请求起点（且同花顺 10 日 Dump 仅在 `dump_min <= start` 且存在 `start` 前种子行时启用），防止历史窗口头部被静默截断。
4. **安全脱敏**：所有异常堆栈、告警与日志统一剥离 `HITHINK_FINANCE_API_KEY` 与 S3 预签名 URL（`https://...` 替换为 `<url>`），凭据只从环境变量或 `~/.config/hithink-finance/credentials.env` 读取。

---

## 4. 标准契约与 6 大核心不变量（零重训的根本原因）

所有 Provider 输出必须通过 `schema.validate_raw_bars()` 标准化为统一原始帧 `RAW_BAR_COLUMNS`：
- **价格**：原始未复权价（元，`float64`）；
- **成交量 `volume`**：全市场统一为**股（shares）**，不再混用“股”与“手”；
- **成交额 `amount`**：统一为**元**；
- **溯源列**：`source`、`preclose_source`（`exchange` / `prev_close` / `corp_action` / `qfq_fallback` / `ipo`）、`is_final`。

在此基础上，系统强制执行 **6 大不变量**：

| 编号 | 不变量名称 | 工程实现与防护意义 |
| :---: | :--- | :--- |
| **I1** | **绝不改写历史（No History Rewrite）** | 仅追加 `date > anchor` 的新交易日；锚点及之前的所有 `.day.bin` / CSV 历史行逐字节保持不变，确保旧模型特征与历史回测 100% 复现 |
| **I2** | **交易所乘法除权连续性** | 除权参考价严格按沪深交易所公式计算并半入至分：`round_half_up((prev_close - div + rights_px * rights_ps) / (1 + bonus + rights), 2)`；通过 `factor[t] = factor[t-1] * (prev_raw_close / preclose)` 拼接，彻底避免腾讯加法后复权造成的收益率畸变 |
| **I3** | **科创板股/手量纲护栏** | 不信任任何单源隐含单位，统一校验 `vwap = amount / volume` 是否落在 `[low, high]` 区间（含容差）；若出现 100 倍偏移自动纠正或将该股标为失败，保证 0 笔量纲翻转 |
| **I4** | **盘中隔离与终态锚点修复** | `Asia/Shanghai` 15:00 前严格过滤当日盘中 K 线；15:00–15:35 允许写入带标记的临时快照，15:35 后拉取终态正式日线覆盖。连续性校验统一锚定**磁盘最后写入日**而非 `official_end_date`，根治连续多日补丁断链 |
| **I5** | **CSI300 原始 `vwap` 不变量** | CSI300 存储中 OHLC 按后复权链条延续（`factor=1.0`），但 **`vwap` 始终保持原始未复权 `amount / shares`**，与历史 BaoStock 口径完全对齐，修复旧补丁导致的茅台 `11840` 特征跳变 |
| **I6** | **锚点缺失硬熔断 + 原子落盘** | 若上游返回的数据缺失 `anchor_date` 行（空重叠）或锚点收盘价偏差过大，立即以 `anchor_missing` 中止该股写入、保留旧文件并冻结 `official_end_date`，绝不盲目拼接 |

---

## 5. 每日更新执行时序（Fetch-Then-Commit）

为了杜绝“半途网络中断导致目录写花”，两条管道均采用**先全量拉取校验、再加锁原子提交**的两阶段流程：

```mermaid
sequenceDiagram
    participant Cron as cb-quant / 人工触发
    participant Pipe as Pipeline (star_full / csi300_csv)
    participant Chain as ProviderChain (Hithink -> Tencent)
    participant Lock as StoreLock (.cn_data_hub.lock)
    participant Disk as 本地 Qlib 存储 (原子替换)

    Cron->>Pipe: 触发更新 (target_date)
    Note over Pipe,Chain: Phase A：无锁全量拉取与校验（不碰磁盘）
    Pipe->>Chain: 1. 拉取交易日历 / 股票池 / 成分股
    Pipe->>Chain: 2. 批量拉取未复权日线 + 除权因子
    Chain-->>Pipe: 20股交叉校验 + head/tail 自愈 + 统一 RAW 帧
    Pipe->>Pipe: 3. 执行 I2/I3/I5/I6 校准与锚点核验

    Note over Pipe,Disk: Phase B：加锁原子提交（毫秒~秒级）
    Pipe->>Lock: 获取 fcntl 排他文件锁（防并发写冲突）
    Lock-->>Pipe: 写入 commit_in_progress 标记（支持崩溃自动恢复）
    Pipe->>Disk: 逐文件 tmp -> fsync -> os.replace 写 .bin / .csv / instruments / meta
    Disk-->>Pipe: 清除 commit_in_progress 并更新 official_end_date
    Pipe->>Lock: 释放锁并返回兼容统计字典
```

---

## 6. 模块目录全景

```text
cn_data_hub/
├── __init__.py                 # 公共入口导出 (ProviderChain, RAW_BAR_COLUMNS)
├── schema.py                   # 标准 RAW 帧、Snapshot、InstrumentInfo、Constituents 与校验
├── codes.py                    # SH/SZ/688/689/300/BJ 代码标准化与板块/涨跌停规则
├── calendar.py                 # 交易日历确认、15:00/15:35 盘后终态判定
├── adjust.py                   # 交易所除权公式、Qlib 乘法因子链、CSI300 hfq+raw_vwap 链
├── universe.py                 # 科创板股票池融合、ST 标记、新股 IPO 6日准入队列
├── io.py                       # fcntl StoreLock、tmp->fsync->os.replace 原子写与 .day.bin 读写
├── chain.py                    # ProviderChain：路由、故障转移、20股交叉校验、head/tail 自愈
├── providers/
│   ├── base.py                 # Provider 协议、Capability 枚举与统一异常体系
│   ├── hithink.py              # 同花顺 Financial-API（10d/全量 Dump + 除权 Dump + 批量历史 + 元信息）
│   ├── tencent.py              # 腾讯 newfqkline/get + qt.gtimg.cn + row[6] 除权解析
│   ├── csindex.py              # AkShare 中证指数 CSI300 成分股
│   ├── tushare.py              # Tushare Pro 可选插槽
│   └── fake.py                 # 确定性 FakeProvider（供全套离线单测使用）
├── pipelines/
│   ├── star_full.py            # 科创板增量物化管道（接管 star_picker/update_star_data.py）
│   └── csi300_csv.py           # CSI300 增量物化管道（接管 daily_picker/csi300_recommend.py）
├── shadow/
│   ├── sandbox.py              # 只读拷贝生产库至 ~/.qlib/cn_data_hub_shadow/ 并回退锚点
│   ├── diff.py                 # 逐字节 I1、价格/因子/量纲、raw vwap、8 只除权回放对账器
│   └── __main__.py             # CLI: python -m cn_data_hub.shadow
└── tests/                      # 255 条自动化单测与回归测试（零联网即可跑通）
```

---

## 7. Shadow 沙箱验证与分阶段演进路线

### 已通过的真实沙箱门禁（`2026-12-03` → `2026-12-14` 双源实测）
- **自动化测试**：`255 passed, 2 skipped`（opt-in 联网冒烟测试开启后同样全绿）。
- **科创板（STAR）**：617 只标的（含新股 `SH688845` 及补齐 `SH689009`）；锚点前 **6,230 个 `.day.bin` 逐字节完全一致**；`2026-12-14` 成功自愈（616 只有行情、`SH688130` 停牌、`failed_codes=[]`）。
- **CSI300**：294 只公共成分股收盘价 100% 一致；刷新 12 月最新 300 只中证成分股；修复生产 12-08..12-14 的 `hfq-vwap` 脏行（茅台 12-14 恢复原始 `1543.96`）。
- **除权回放（8/8）**：3 只科创板（`688617`/`688036`/`688271`）与 5 只 CSI300（`600519`/`600036`/`601318`/`600900`/`000858`）全部精确复现交易所除权跳变。

### 分阶段上线计划
- **Phase 1（已完成开发与沙箱验收，待合入切流）**：
  - 将 `feat/cn-data-hub` 合入 `my-research`；
  - 做好 APFS 写时复制快照备份后，切流接管 `star_picker` 与 `daily_picker/csi300_recommend.py`（无需重训任何现有模型）。
- **Phase 2（等 `small_cap_v2` 研究阶段稳定后平滑推进）**：
  - 为 `small_cap/update_micro_data.py` 与 `small_cap_v2` 接入只读 Parquet 适配层，复用同一套 `ProviderChain`（同花顺全市场 10 日 Dump 一次拉完全 A 股 5,500+ 只，耗时从分钟级降至数秒级），最终形成全 A 股完全统一的“一次采集、多策略共享”数据底座。
