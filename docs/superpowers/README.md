# Superpowers 历史设计规格归档（Specs Archive）

> [!WARNING]
> **历史归档，勿作现行实现依据**：本目录下的文档为各阶段立项时的历史设计规格（Specs），部分早期路径或参数已被后续迭代演进取代。**现行自研目录职责、入口脚本与 `qlib -> cb-quant` 跨仓磁盘契约一律以 [`docs/AGENT_MAP.md`](../AGENT_MAP.md) 为准。**

## 归档索引

- [`specs/2026-12-16-cn-data-hub-v2-design.md`](specs/2026-12-16-cn-data-hub-v2-design.md) — `cn_data_hub` v2 双时态列式数据湖（`~/.qlib/hub_v2` Silver + Features + `HubStore` + 云端同步）立项设计规格。
- [`specs/2026-12-15-small-cap-v2-design.md`](specs/2026-12-15-small-cap-v2-design.md) — 小微盘 V2（106 维零幸存者偏差 PIT 数据集、GBDT/深度模型与整手回测引擎）立项设计规格。
- [`specs/2026-12-15-small-cap-v2-live-spec.md`](specs/2026-12-15-small-cap-v2-live-spec.md) — 小微盘 V2 实盘折导出（`base42` 12-booster `export_v2_live.py`）与 QMT `09:35` 双袖套联调历史规格。
