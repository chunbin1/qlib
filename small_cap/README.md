# `small_cap/`（V1 历史/兼容目录说明）

> **状态标注：历史研究 / 兼容底座（非首选生产入口）**

- **现役生产入口**：
  - 微盘旗舰信号（`micro_m1_focal_k6_etf`、`micro_m2_focal_k6_etf`、`micro_r1_rule_k6_etf`）：统一由 **`cn_limit_lab.live_signals`**（读取 `~/.qlib/hub_v2` 的 `HubStore` 单一真源）生成。
  - SmallCap V2 兼容与训练流水线：位于 **`small_cap_v2/`**（`export_v2_live.py`、`build_dataset.py`、`train_gbdt.py`）。
- **本目录定位**：
  - 保留 V1 早期研究脚本（`research_v1~v4`）、旧版滚动模型训练（`train_rolling_lgb.py`）以及向后兼容导出工具（`micro_recommend.py`、`export_backtests.py`、`build_dataset.py`、`update_micro_data.py`）。
  - 所有通用微观制度规则（如涨跌停板与 `2026-07-06` 主板 ST 10% 规则）已统一收口至 `cn_data_hub.codes`。
