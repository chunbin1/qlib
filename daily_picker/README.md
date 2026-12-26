# `daily_picker/`（沪深 300 V1 推荐与历史离线研究入口说明）

> **状态标注：生产兼容层（`csi300_recommend.py`）+ 历史研究脚本**

- **现役生产边界**：
  - `daily_picker/csi300_recommend.py`：承担沪深 300 V1 选股与 `--blend` 融合导出（与 `csi300_v2/export_v3_live.py` 协同），日常数据底座由 `cn_data_hub` 维护。
  - `daily_picker/retrain.py`：沪深 300 V1 滚动重训入口（已接入与推理同源的 `VwapScaleAlignProcessor`）。
  - 科创板现役策略已迁移至 **`star_picker/`** 与 Hub-v2 旗舰 **`cn_limit_lab.live_signals`（`star_c3_k6_catalyst_etf`）**。
- **历史离线研究脚本**：
  - `backtest_rolling.py`、`backtest_star_*.py`、`train_star_*.py`、`evaluate_factors.py` 等仅用于历史离线复盘与因子消融，不直接驱动线上实盘。
