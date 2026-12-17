"""跨策略通用信号健康体检引擎（Qlib 侧只读产物生成器）。

遵循「注册表白名单 + 标准 JSON 契约」原则：
- 新增 ML / 事件 / 规则策略只需在 registry.py 添加配置项（Opt-in），无需改动 cb-quant 前后端；
- 新 ML 策略每日推理末尾调用 `append_live_scores(...)` 即可持续积累全截面打分用于滚动 IC。
"""

from .live_scores import DEFAULT_LIVE_SCORES_DIR, append_live_scores, load_live_scores

__all__ = [
    "DEFAULT_LIVE_SCORES_DIR",
    "append_live_scores",
    "load_live_scores",
]
