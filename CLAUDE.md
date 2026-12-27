# Qlib 自研量化代码库协作规范（CLAUDE.md）

> **开工必读地图**：修改任何自研模块、刷新脚本或核对跨仓数据前，请先阅读 [`docs/AGENT_MAP.md`](docs/AGENT_MAP.md)（完整列出 13 个自研模块职责、盘后/早盘/Colab 重训入口及 `qlib -> cb-quant` 11 路磁盘 Parquet/JSON 契约）。

## 1. 双仓边界与上游隔离
- `qlib` 负责数据底座（`~/.qlib/hub_v2`、`~/.qlib/us_hub_v1`）、特征工程、Colab 模型重训、每日盘后/早盘增量推理与信号健康体检（`~/.qlib/signal_health.json`）；下游 `cb-quant` 只读消费落盘产物负责回测、UI 与实盘/模拟盘执行。
- **不侵入上游**：严禁无故修改微软上游 `qlib/` 核心包与 Sphinx 官方文档目录；严禁在单测中修改或污染 `~/.qlib/` 生产数据目录（测试一律用 `tmp_path` 隔离）。

## 2. 算力与本地环境红线
- **Colab 绝对优先**：多折滚动训练、超参搜索、大规模特征重算一律上 Colab GPU/高配 CPU（提前抢卡保活，训练结束拉回产物后**立即释放实例**），严禁打满本地 Mac CPU/内存。
- **本地 Mac 运行约定**：
  - 严禁在 `qlib` 仓库运行 `uv run`（本仓不使用 `uv.lock`），直接使用 `/Users/lee/code/qlib/.venv/bin/python`。
  - 同时加载 `lightgbm` 与 `torch` 必须加环境变量 `KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1`（Qlib `kernels=1`，PyTorch `n_jobs=0`；`mps` 张量先 `.float()`）。
  - 严禁 `sys.path.insert(0, str(REPO_ROOT))`；在未编译 worktree 中导入 `qlib` 前需按 `importlib.machinery.EXTENSION_SUFFIXES` 预加载 `.venv` 已编译的 `qlib.data._libs.rolling`。

## 3. 代码质量、时间因果与原子写盘规范
- **Fail-Closed**：生产路径零裸 `except:`、零静默 `except Exception: pass/continue/return`；缺失权重/特征列、非有限预测值或滞后数据必须显式抛错，严禁静默填 `0.0` / `0.5` 或单模型降级。
- **严格因果与 Append-Only**：严格遵循真实披露日 PIT 滞后；所有实盘预测账本默认 `keep="first"` Append-Only，并拦截 `<= train_end` / `<= valid_end + purge` 的样本内回写。
- **显式时区与原子落盘**：全自研目录禁用无时区 `datetime.now()` / `date.today()` / `pd.Timestamp.now()`（统一显式 `ET` / `CN_TZ` / `HK_TZ` / `UTC`）；所有落盘文件使用 `PID+TID` 临时文件 + `os.replace`（`except BaseException` 清理 `.tmp`），所有 `subprocess` 调用显式带 `timeout=`；生产脚本及拆分模块控制在 `<= 1,800` 行。

## 4. 提交前必跑验证（回复与提交信息统一使用简体中文）
```bash
/Users/lee/code/cb-quant/.venv/bin/ruff check --target-version py311 \
  --select E9,F63,F7,F821,F401,F841,B006,B007,B018,B023,B904 \
  us_supercore us_centurion us_apex us_data_hub cn_data_hub cn_limit_lab signal_health \
  star_picker small_cap small_cap_v2 csi300_v2 daily_picker hk_ipo_short tests/test_custom_code_quality.py

KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  /Users/lee/code/qlib/.venv/bin/python -m pytest -q \
  tests/test_custom_code_quality.py tests/test_batch0_audit_fixes.py \
  tests/test_batch2_audit_fixes.py tests/test_batch3_audit_fixes.py \
  tests/test_batch4_retrain_5s.py signal_health/tests
```
