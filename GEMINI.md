# Qlib 项目工作流与工程铁律（Antigravity 自动加载）

> **开工必读地图**：所有自研目录职责、盘后/早盘/Colab 重训入口及 `qlib -> cb-quant` 跨仓 Parquet/JSON 契约，一律先查 [`docs/AGENT_MAP.md`](docs/AGENT_MAP.md)（下游执行与 UI 仓库地图见 `cb-quant/docs/architecture/codebase-map.md`）。

## 1. 算力分配铁律（Colab 绝对优先，禁止本地跑重任务）
- **不要用本地 Mac 跑重算力任务，除非任务非常简单**（如轻量数据检查、AST 静态门禁、几十秒内可完成的 `tmp_path` 单元测试）。
- 凡涉及多折滚动训练（LightGBM / CatBoost / PyTorch）、大规模特征消融与超参搜索、重型组合回测等高负载任务，**一律优先使用 Colab**（通过 `agy-colab-panel` 申请 GPU/高配 CPU 实例，任务结束后立即调用 `colab_runtime_delete` 释放避免浪费 CU）；`win-gpu` 仅在需要访问 Windows MiniQMT / `xtdata` 或用户明确指定时才连接。
- **提前抢卡 + 后台保活**：一旦确认后续需要训练，立刻提前调用 `colab_sniper_start` 排队抢 GPU 实例并开启保活（`keep_alive_enabled`），拉回产物后第一时间释放。
- **macOS 本地运行轻量脚本/单测注意事项**：
  - 同时加载 `lightgbm` 与 `torch` 时必须加 `KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1`（`qlib.init(..., kernels=1)`，PyTorch `n_jobs=0`）；
  - **严禁在 `qlib` 仓库内运行 `uv run`**（`qlib` 不使用 `uv.lock`，会误建空 `.venv` 与 `uv.lock`），请直接调用 `/Users/lee/code/qlib/.venv/bin/python`。

## 2. 所有权边界与 Worktree 隔离红线
- 功能开发与质量加固在独立 git worktree 中进行，**严禁无故侵入微软上游 `qlib/` 核心框架包及 `docs/{FAQ,advanced,...}` Sphinx 文档骨架**，严禁在测试中污染 `~/.qlib/` 生产缓存。
- **严禁 `sys.path.insert(0, str(REPO_ROOT))`**（统一用 `sys.path.append` 且禁硬编码个人绝对路径）；依赖 `qlib.data._libs.rolling` 的脚本必须按 `importlib.machinery.EXTENSION_SUFFIXES` 预加载已编译的 Cython 扩展，防止未编译 worktree 遮蔽 `.venv`。

## 3. Fail-Closed、严格时间因果与原子 I/O 铁律
- **Fail-Closed**：生产刷新与实时推理严禁裸 `except:` 或 `except Exception: pass/continue/return`；缺失权重/特征列、NaN/Inf 权重或滞后行情必须直接抛错阻断，严禁静默填 `0.0` / 常数 `0.5` 或退回单模型。
- **硬编码零隐瞒（有写死必主动明示）**：严禁静默写死标的/行业/合约映射表、固定汇率、占位常数或兜底种子表；凡代码中存在写死（hardcoded）项，必须在回复中主动逐项向用户说明白。
- **严格 PIT 与 Append-Only 账本**：所有实盘预测表默认 `keep="first"` Append-Only，严禁重训回写覆盖 `<= train_end` / `<= valid_end + purge` 的样本内日期；财报/股东/淡仓数据严守真实披露日滞后生效。
- **显式时区与崩溃安全写盘**：全自研目录禁用无时区 `datetime.now()` / `date.today()` / `pd.Timestamp.now()`（统一显式 `ET` / `CN_TZ` / `HK_TZ` / `UTC`）；所有落盘文件必须采用同目录 `PID+TID` 临时文件 + `os.replace`（异常时 `unlink` 清理残片），所有子进程调用必须带显式 `timeout=`。

## 4. 提交前必跑门禁（简体中文提交信息）
1. Ruff 静态检查：`ruff check --select E9,F63,F7,F821,F401,F841,B006,B007,B018,B023,B904 <自研目录> tests/test_custom_code_quality.py`（0 违规，生产入口及拆分模块 `<= 1,800` 行）。
2. 质量与因果门禁单测：`KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 /Users/lee/code/qlib/.venv/bin/python -m pytest -q tests/test_custom_code_quality.py tests/test_batch0_audit_fixes.py tests/test_batch2_audit_fixes.py tests/test_batch3_audit_fixes.py tests/test_batch4_retrain_5s.py signal_health/tests` 及所改模块单测。
