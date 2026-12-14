# Qlib 项目工作流规则

## 算力分配铁律（禁止本地跑重任务）
- **不要用本地 Mac 跑重算力任务，除非任务非常简单**（如轻量数据检查、单折冒烟测试、几十秒内可完成的脚本或单元测试）。
- 凡涉及多折滚动训练（包括 LightGBM / CatBoost / PyTorch 深度学习）、大规模特征消融与超参搜索、重型组合优化回测等高 CPU/GPU 负载任务，**一律优先使用 Colab**（通过 `agy-colab-panel` 申请 GPU 或高配 CPU 实例，任务结束后立即调用 `colab_runtime_delete` 释放避免浪费 CU），或在远程 `win-gpu` 服务器运行，严禁长时间打满本地 Mac CPU/内存。
- **提前抢卡 + 后台保活**：一旦确认后续需要训练（在写代码、构建数据集或跑前置审计的同时），**立刻提前调用 `colab_sniper_start` 排队抢 GPU 实例并开启保活（`keep_alive_enabled`）**，避免数据与代码就绪后再干等机房分配；训练完成并拉回产物后第一时间 `colab_runtime_delete` 释放。
- 本地仅运行轻量脚本时，若同时加载 `lightgbm` 与 `torch`，需加 `KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1`（`qlib.init(..., kernels=1)`，`n_jobs=0`）。
