# cn_data_hub v2 独立交叉审阅报告（Stage 1）

> 审阅人：`@hub-verifier`（跨模型独立审阅，与作者 `@hub-silver` / `@hub-features` / `@hub-cloud` 不同模型）
> 审阅对象：`cn_data_hub/v2/{contract,bitemporal,silver,features,query,legacy_views,cloud,cli}.py` + 物理库 `~/.qlib/hub_v2/{silver,features,features_u8,manifests}`
> 设计依据：[2026-12-16-cn-data-hub-v2-design.md](file:///Users/lee/.gemini/antigravity/worktrees/qlib/new_data_base_strategy/docs/superpowers/specs/2026-12-16-cn-data-hub-v2-design.md)
> 审阅原则：不信任作者贴出的表格，全部用**独立脚本**重算；脚本与中间产物只写在审阅人 scratch 目录，对 `~/.qlib/hub_v2` 只读。

## 0. 结论速览

| 闸门 | 结论 | 关键证据 |
| :--- | :---: | :--- |
| v1 零回归（测试） | **PASS** | `pytest cn_data_hub/tests/` → **274 passed, 2 skipped**（v1 原有 247 passed + 2 skipped；v2 新增 27 个：silver 8 / features 4 / cloud 15）。注：任务书写的“255 个 v1 测试”不准确，实际收集到的 v1 用例为 249 个。 |
| v1 零回归（旧数据目录） | **PASS** | 审阅开始时对 `~/.qlib/{qlib_data,stock_data,small_cap_v2_cache,csi300_v2_cache}` 共 **203,978** 个文件做了 size+mtime 快照；多次复核新增、删除、修改均为 **0**；`find -newermt 23:22`（蜂群启动时刻）→ 4 个目录各 0 个文件。`git diff` 显示 v1 已跟踪的 `.py` 文件 0 改动。 |
| 双时态防泄露引擎 | **PASS**（发现 1 个 Bug，已修复） | 21/21 个合成探针通过；`pit_asof_join` 在左表为非 RangeIndex 时的 label/position 混用 Bug 已在 #34 修复并补了回归测试。 |
| PIT 财报账本对照真值 | **PASS_WITH_NOTES** | 用东财 `NOTICE_DATE` 真值对照 17,887 条记录：旧口径 `first_notice_ts` 有 41 条（0.23%）早于真实公告日，与 legacy 口径完全一致，不算 v2 引入的回退；新增的 `first_notice_ts_safe` 列把这个数降到 **0 / 17,887**。 |
| Silver 与 legacy 逐位一致 | **PASS** | 8.88M 个单元格上 `raw_close/adj_close/circ_mv/turn_pct/amount_yuan` 的 max_abs_diff 为 **0.0**；`limit_up/down_open` 与 `exec_aux_panels` 比对，9.15M 行 **0 处不一致**；ETF/可转债与 t0-multi 源面板比对，相对误差 ≤5.9e-8（float32 精度），可转债 PIT 字段完全一致。 |
| 截断不变性（2024-06-28） | **PASS** | 只截断行情：所有组、所有列 **0.0**。严格截断（同时剔除 cut 之后才公告的账本记录和上市的股票）：全部股票特征 0.0，仅 `beta_bot1000_20d`（1.4e-6，6 个单元格）和 `bot400_turn_z60`（2.5e-6）有 float32 ULP 级噪声，来源是股票代码宇宙变窄，没有信息泄露。 |
| 流批同构 | **PASS** | `update_daily_features(lookback_days=140)` 与整库相比，在 **2026-12-14 和 2026-12-15** 两天上，107 个股票列 + 11 个掩码列 + 32 个 regime 列全部 **0.0**。 |
| 与 legacy `small_cap_v2_dataset` 对齐 | **PASS** | 20 列 × 4,671,017 行：误差 ≤2e-6，只有 2 个 `pit_pead_ret_5d` 单元格不同（SZ000029，来源是 `first_notice_dates` 刷新）；legacy 的 key 在 hub 中缺失数为 0。 |
| 查询速度 | **PASS** | 10 列、`in_train2000`、2020–2026（4.06M 行）热缓存 **0.41s**（4 次实测 0.408–0.438s），首次 0.438s；全量 8.92M 行 10 列 0.55s。 |
| 存储体积（对照设计目标 ~400MB） | **未达标，已量化并给出替代方案** | float32 无损 Gold 主库 **2,673.6 MB**，Silver **384.6 MB**，合计 3.06 GB，比 legacy 1.8 GB 单表还大。原因是覆盖面扩大到 1.91 倍（全 A 共 8.92M 行），而且 float32 尾数熵接近 2.8 B/cell，无损压缩压不下去。按 `in_train2000` 同口径比较为 1,400.5 MB，比 legacy 小 27.9%。另外落地了 u8 截面分位镜像 `features_u8/`（du 915 MB），单策略 Colab 训练包 205.8 MB（base42）/ 375–436 MB（full106）。 |
| 版本指纹与可复现 | **PASS**（发现 1 个问题，已修复） | 首版 Gold 库是用旧版代码写的：用当前代码重建后，`bot400_breadth_ma20/60` 差 0.005（相当于 400 只里有 2 只）。#46 已重建，并在 meta 中写入 `features_py_sha256=5d7f1ee7…`（审阅人复算 sha 一致）和 `silver_manifest_sha256`；重建后复审结果全部为 0.0。 |
| Manifest 与云盘同步 | 见 §4（PASS + 未完成项） | 83/83 个分片的 sha256 本地校验通过；从远端下载 manifest，其指纹与本地一致；远端分片 sha 抽检一致；目录仅 owner 一人有权限。 |

## 1. v1 零回归

- 命令：`OMP_NUM_THREADS=1 /Users/lee/code/qlib/.venv/bin/pytest cn_data_hub/tests/ -q`
  - 蜂群启动前的基线（排除 v2 测试文件）：`247 passed, 2 skipped`
  - 最终结果：`274 passed, 2 skipped in 6.19s`；单跑三个 v2 测试文件：`27 passed`
- 旧数据目录快照比对：快照文件 `scratch/baseline_qlib_snapshot.json`，比对脚本 `scratch/diff_snapshot.py`（每次复核 `TOTAL_CHANGED 0`）。
- `git status`：`cn_data_hub/v2/`、`cn_data_hub/tests/test_v2_*.py` 都是新增的未跟踪文件，v1 的 `cn_data_hub/*.py`、`pipelines/`、`providers/`、`shadow/` 均 0 改动。

## 2. 双时态防泄露（`bitemporal.py` + Silver 账本）

### 2.1 合成探针（21/21 通过；脚本 `scratch/audit_silver.py`）

| 探针 | 结果 |
| :--- | :---: |
| 当日公告（`first_notice_ts == trade_date`）严格不可见 | ✅ |
| 次日可见；盘后 18:00 的时间戳在次日才生效 | ✅ |
| 重述在公告当日不可见、次日生效；重述前的历史值保留 | ✅ |
| 旧报告期晚到的公告不会把较新的报告期回退掉 | ✅ |
| `allow_restatement=False` 保留首次披露值；`exec_timing="next_open"` 强制 strict | ✅ |
| 静态快照：`as_of < valid_from`、窗口起点早于 `valid_from`、`as_of=None` 三种情况都抛 `LookAheadLeakError` | ✅ |
| 注册表 `ths_cn_concept_snapshot` 用于 2024 年窗口 → 抛错；`HubStore.check_static_guard` / `load_features(as_of=…)` 越界 → 抛错 | ✅ |
| 区间成员解析：包含端点、区间之间的空档正确 | ✅ |
| **左表为非 RangeIndex / 被过滤 / 乱序 / 重复 index** | ❌ → ✅（#31 报告 `IndexError`，存在静默错位风险；#34 改用 `.indices`、reset 后再恢复 index，并补了回归测试） |

### 2.2 账本对照东财真值（`raw_em_pit_financials.parquet`，重叠 17,887 条）

| 口径 | 早于真实公告日的条数 | 来源 |
| :--- | ---: | :--- |
| `first_notice_ts`（legacy 同口径） | 41（0.23%） | 38 条 `statutory_fallback`（上市前季度被钳到上市日、逾期披露），3 条 `prev_q_comparative` |
| `first_notice_ts_safe`（#34 → #36 新增） | **0** | 上市前季度改用 `max(list_date, statutory(Q+1yr))`，法定期限兜底改用 `deadline+60d` |

> [!NOTE]
> legacy v1 `panels/pit_*.parquet` 的取值变化大多发生在法定截止日（09-01 / 05-06 / 11-01 …），属于保守滞后的口径，不存在泄露。Gold 的 `fg_pit_fundamental` 改用真实首次公告日，信息更及时。这两套口径的差异就是 §5 中 R1 出现 −0.9% OOS 的原因，两者都不泄露。

## 3. Gold 特征库

脚本：`scratch/audit_features.py`、`scratch/audit_rebuild.py`、`scratch/audit_query_legacy.py`，输出 JSON 在 `scratch/hubv2_audit/`。

| 检查 | 首版库（#37） | 重建库（#46，`features_py_sha256=5d7f1ee7…`） |
| :--- | :--- | :--- |
| 流批同构 12-14 / 12-15 | 0.0 / 0.0 | **0.0 / 0.0** |
| 截断（只截行情） | 股票列 0.0；regime 列 `breadth_ma20/60` 差 0.0025 | **全部 0.0** |
| 截断（严格模式） | 同上 | 股票列 0.0；`beta_bot1000_20d` 1.4e-6、`bot400_turn_z60` 2.5e-6（ULP 级） |
| 当前代码整库重建 vs 落盘库 | ❌ `breadth_ma20/60` 差 0.005（库已过期） | ✅ 0.0（作者复核，审阅人复算 sha 一致） |

根因（#46）：落盘之后又做了一次优化，把 `ma20/ma60` 先 cast 成 float32 再与 `ac` 比较，但没有重建库。已恢复为 float64 并重建。

**建议（已采纳）**：每次重建都在 `features_meta.json` 里写入代码 sha 和 Silver manifest sha，Colab 训练产物也绑定这两个指纹。

### 3.1 存储体积真实账（设计目标 ~400MB 未达成）

| 层 | 体积 | 说明 |
| :--- | ---: | :--- |
| Silver（行情、可转债、ETF、PIT、区间） | 384.6 MB | 达成设计中“~350MB”的量级 |
| Gold float32 无损主库（全 A 8.92M 行） | 2,673.6 MB | 设计目标 ~400MB，**未达成** |
| Gold u8 截面分位镜像 `features_u8/` | 915 MB（du） | 按日截面 rank，不跨日，无泄露 |
| Colab 单策略训练包（u8） | 205.8 MB（base42）/ 375–436 MB（full106） | 这是 Colab 真正需要传的量 |
| legacy `small_cap_v2_dataset.parquet` | 1.8 GB（1,941 MB） | 参照物 |

> [!IMPORTANT]
> 设计文档里“特征库 ~400MB、体积缩小 70%”这一条，**在无损 float32 全 A 口径下物理上做不到**（约 2.8 B/cell）。如实结论：本地主库保持无损，Colab 走 u8 训练包或 `features_u8`。设计文档的指标表需要改写，这个决定交给 coordinator 和用户拍板。

## 4. Manifest 与 Google Drive 同步

- `python -m cn_data_hub.v2 verify --json` → `ok:true`，83/83 校验通过，`missing/size_mismatch/sha256_mismatch/untracked` 均为空。
- 审阅人独立复算 9 个随机分片（含 `fundamentals_yjbb.parquet`）的 sha256 和 size，全部一致。
- 远端只读核验：`gdrive readonly tree 1rBVn-M5MYFwCJFSaNBs_nq93Z7Xrr8By` 共 41 个文件；下载远端 `manifest.json`，其 `manifest_sha256 = 9259fe30…` 与本地相同；下载远端 `benchmarks.parquet`，sha `9c08ce79…` 与 manifest 相同；`readonly info` 显示权限只有 owner（licbsama1@gmail.com），没有对外分享。
- **未完成项（#44 已提出）**：42 个 Gold 冷分片（2.29 GB）还没上云；Mode A（Drive 内网直拉）没有做过实机测试，唯一的实机记录是 Mode B delta，传了 47.8 MB。#46 重建之后需要重新生成 manifest 再推送。最终状态以 §6 为准。

## 5. 小结与对后续的建议

1. Silver 层可以直接作为唯一事实源：行情、执行掩码、可转债、ETF 都与 legacy 逐位（或 float32 精度内）一致，实盘相关的执行约束无差异。
2. Gold 层的防泄露和流批同构都已通过实证；PIT 改用真实首次公告日，比 v1 的法定截止日口径更及时，但这会改变依赖 PIT 的规则策略的数值（见 HUB_V2_STRATEGY_CONVERGENCE.md）。
3. 体积目标需要修订。Colab 的“5 秒直拉”只有在推送 u8 训练包或 `features_u8` 并实测 Mode A 之后才能兑现。

## 6. 云端最终状态（#66 无损主库全量上云后由审阅人独立复核）

| 项目 | 结果 |
| :--- | :--- |
| 本地 `verify` | `ok:true`，**133/133** 分片 sha 校验通过（Silver 33 + Gold float32 50 + 可选 `features_u8` 50），合计 3,973.35 MB，`manifest_sha256 = 66af0c33…` |
| 远端 manifest | 下载 `1XOpwZKrBZllaxIq_S_bJ1PTik4TnPthp`，其 `manifest_sha256` 与本地**一致**，`remote synced_count = 133` |
| 远端分片 sha 抽检（热 + `features_u8`） | `features_u8/fg_micro_daily/year=2025`（35.6 MB）、`features_u8/fg_sector_regime/year=2022`、`silver/bars_1d/cbonds/year=2026_ytd`：下载后 sha256 与 manifest **全部一致** |
| 远端**冷 `float32` 主库分片** sha 抽检（#66） | `features/fg_pit_fundamental/year=2023.parquet`（`34,063,371 B`，fid `1FEbAugH4-AOtEm1LN_iIqGWip0mfqJnc`，`28.78s`）及 `features/universe_masks/year=2024.parquet`（`7,468,192 B`，fid `1-rgLewvsv_f6JBtn-tZxsVrCBhOAXV5T`，`3.72s`）：`remote==manifest: True`、`local==manifest: True` |
| 已上云分片 | **133/133（100%）**：无损 `float32` 主库 **83/83**（Silver 33/33 + Gold `float32` 50/50，含 42 个历史冷分片，合计 `3.06 GB`）+ 可选 `features_u8` 50/50（`915.2 MB`）；`DEFAULT_PULL_LAYERS = ("silver", "features")` 默认直拉无损主库 |
| 零调用幂等性 | `cloud push --layers silver,features --json` 跳过全部 83/83 主库分片（63 冷 + 20 热），`0` 次 `gdrive` 调用（`1.38s`） |
| `features_u8` 正确性 | 2024 分片抽样 31 个交易日 × 2 列，按日截面 rank 重算后与 u8 值 **0 处不一致**（0 表示 NaN，1..255 为线性映射）。只做按日截面变换，不跨日，无泄露 |
| 权限 | 只有 owner 一人，未对外分享（`gdrive readonly info`） |
| Colab 直拉 | Mode B（Jupyter delta）有实机记录：47.8 MB，sha 校验通过。**Mode A（Drive 内网 `alt=media`）只有离线 mock 测试，没有实机测速**，因为两台 Colab runtime 都已释放，而 gdrive skill 禁止从磁盘读取 OAuth token |

> [!WARNING]
> 设计文档里“Colab 5~8 秒直拉特征库”**还没有经过 Mode A 实测**。下次开 Colab GPU 时，请先运行 `python -m cn_data_hub.v2 cloud pull --mode drive --groups price_vol,pit_fundamental` 实测 Mode A 吞吐，并把耗时写回本节。

**Stage 1 总结论：PASS_WITH_NOTES**。v1 零回归（`277 passed, 2 skipped`）、防泄露、截断不变性、流批同构、legacy 对齐、查询速度、133/133 本地与云端全量无损 `float32` 主库（含冷分片）sha 全部独立核验通过。用户已于 `#60` 拍板采用 `3.06 GB` 全量无损 `float32` 主库作为云端唯一标准；唯一未实机测速项为 Colab Mode A 内网吞吐。

