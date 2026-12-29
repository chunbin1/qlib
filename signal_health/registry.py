"""信号健康监控白名单注册表（Opt-in 声明式配置）。

如何接入一个新策略：
1. 横截面 ML 策略：每日推理末尾调用 `append_live_scores(strategy_id, date, df)`，
   再在 DEFAULT_REGISTRY 添加一条 `loader="generic_cross_section"` 配置即可；
2. 事件 / 日内腿：在 DEFAULT_REGISTRY 添加一条 `loader="generic_event_intraday"` 配置；
3. 纯规则净值策略：在 DEFAULT_REGISTRY 添加一条 `loader="hub_v2_nav"`（或走 cb-quant 侧自动聚合）；
4. 不想监控的策略：不加入注册表，或将 `enabled=False`；
5. 不想触发顶栏红黄灯报警的策略：设置 `monitor_level="watch"`。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

Market = Literal["cn", "us", "hk"]
HealthKind = Literal["ml_cross_section", "event_intraday", "rule_nav"]
MonitorLevel = Literal["core", "watch"]


@dataclass(frozen=True)
class StrategyHealthSpec:
    id: str
    name: str
    market: Market
    kind: HealthKind
    monitor_level: MonitorLevel = "core"
    enabled: bool = True
    page_link: str = ""
    description: str = ""
    loader: str = "generic_cross_section"
    params: dict[str, Any] = field(default_factory=dict)


DEFAULT_REGISTRY: tuple[StrategyHealthSpec, ...] = (
    # ================= A 股主力（Core & Watch） =================
    StrategyHealthSpec(
        id="cn_csi300_v3v1",
        name="A股 · 沪深300 旗舰选股 (V3+V1)",
        market="cn",
        kind="ml_cross_section",
        monitor_level="core",
        page_link="qlib-cn",
        description="同源消费 v3_live_signals.parquet（50% V3 Open + 50% V1），评估口径 T+1开盘→T+2开盘",
        loader="csi300_v3v1",
        params={
            "signals_path": "~/.qlib/csi300_v2_cache/v3_live_signals.parquet",
            "horizon_days": 1,
            "top_k": 20,
            "min_cross_section": 50,
        },
    ),
    StrategyHealthSpec(
        id="cn_micro_m1",
        name="A股 · 小微盘排雷主力 (M1)",
        market="cn",
        kind="ml_cross_section",
        monitor_level="core",
        page_link="qlib-micro",
        description="Hub-v2 106因子两阶段排雷+低换手微盘模型（focal_minesweep_blend），评估口径 T+1开盘→T+6开盘",
        loader="generic_cross_section",
        params={
            "oof_path": "~/.qlib/cn_limit_lab_cache/micro_limit/pred_focal_full105_oof.parquet",
            "date_col": "date",
            "symbol_col": "code",
            "score_col": "focal_minesweep_blend",
            "sub_branches": [
                ("lgb_asym_5d", "LGB Asym 5d", "focal_lgb_asym_5d"),
                ("cat_asym_5d", "Cat Asym 5d", "focal_cat_asym_5d"),
                ("lgb_minesweep_10d", "LGB 排雷 10d", "focal_lgb_minesweep_10d"),
                ("cat_minesweep_10d", "Cat 排雷 10d", "focal_cat_minesweep_10d"),
            ],
            "market_prices": "cn",
            "horizon_days": 5,
            "top_k": 20,
            "min_cross_section": 50,
            "freshness_picks_dir": "~/.qlib/hub_v2/live_picks/micro_m1_focal_k6_etf",
        },
    ),
    StrategyHealthSpec(
        id="cn_micro_m2",
        name="A股 · 小微盘 5m 排雷旗舰 (M2 MicroSoft)",
        market="cn",
        kind="ml_cross_section",
        monitor_level="watch",
        page_link="qlib-micro",
        description="同源融合 85% Full106 Focal 日线排雷 + 15% 零ML 8因子5m微观左尾排雷塔（<80%覆盖自动回退 FocalMS），评估口径 T+1开盘→T+6开盘",
        loader="micro_m2_microsoft",
        params={
            "oof_path": "~/.qlib/cn_limit_lab_cache/micro_limit/pred_focal_full105_oof.parquet",
            "live_focal_path": "~/.qlib/hub_v2/models/micro_m1_focal_live/live_focal_preds.parquet",
            "hub_root": "~/.qlib/hub_v2",
            "w_daily": 0.85,
            "w_5m": 0.15,
            "min_coverage": 0.80,
            "horizon_days": 5,
            "top_k": 20,
            "min_cross_section": 50,
        },
    ),
    StrategyHealthSpec(
        id="cn_star_c3",
        name="A股 · 科创板催化主力 (C3)",
        market="cn",
        kind="ml_cross_section",
        monitor_level="core",
        page_link="qlib-star",
        description="科创板线上三模型集成 v4_sig（star_plus_5d / dual20_plus_20d / dual20_pure_5d），评估口径 T+1开盘→T+6开盘",
        loader="star_c3_v4",
        params={
            "models_dir": "~/.qlib/models/rolling_star_v2",
            "horizon_days": 5,
            "top_k": 20,
            "min_cross_section": 50,
            "freshness_picks_dir": "~/.qlib/hub_v2/live_picks/star_c3_k6_catalyst_etf",
        },
    ),
    StrategyHealthSpec(
        id="cn_dual20_c4",
        name="A股 · 双创 Stage 6 冠军 (C4 SuperCat)",
        market="cn",
        kind="ml_cross_section",
        monitor_level="watch",
        page_link="qlib-star",
        description="双创 SZ300*+SH688*(>=3y) CleanFlow+5m微观多周期专家融合（60% 10d + 40% 5d，Stage 6 盲测冠军），评估口径 T+1开盘→T+6开盘",
        loader="dual20_c4_supercat",
        params={
            "oof_path": "~/.qlib/cn_opt_roadmap/stage6_experiments/c4_stage6_oof.parquet",
            "frozen_config_path": "~/.qlib/cn_opt_roadmap/stage6_experiments/frozen_cn_stage6_is_config.json",
            "live_c4_path": "~/.qlib/hub_v2/models/dual20_c4_live/live_c4_dual20_preds.parquet",
            "hub_root": "~/.qlib/hub_v2",
            "horizon_days": 5,
            "top_k": 20,
            "min_cross_section": 50,
        },
    ),
    StrategyHealthSpec(
        id="cn_macro_t2",
        name="A股 · 全球跨资产 ETF 轮动 (T2)",
        market="cn",
        kind="rule_nav",
        monitor_level="core",
        page_link="qlib-micro",
        description="纯规则跨资产 ETF 趋势轮动（零 ML 依赖），监控滚动超额与回撤历史分位",
        loader="hub_v2_nav",
        params={
            "summary_path": "~/.qlib/hub_v2/live_picks/macro_core5_t0_etf/backtest_summary.json",
            "strategy_key": "macro_core5_t0_etf",
            "bench_field": "csi300_nav",
            "freshness_picks_dir": "~/.qlib/hub_v2/live_picks/macro_core5_t0_etf",
        },
    ),
    StrategyHealthSpec(
        id="cn_micro_r1",
        name="A股 · 小微盘纯规则对照 (R1)",
        market="cn",
        kind="rule_nav",
        monitor_level="watch",
        page_link="qlib-micro",
        description="零 ML 低关注度+PIT 财务排雷对照策略（默认仅观察，不触发顶栏警报）",
        loader="hub_v2_nav",
        params={
            "summary_path": "~/.qlib/hub_v2/live_picks/micro_r1_rule_k6_etf/backtest_summary.json",
            "strategy_key": "micro_r1_rule_k6_etf",
            "bench_field": "micro_ew_nav",
            "freshness_picks_dir": "~/.qlib/hub_v2/live_picks/micro_r1_rule_k6_etf",
        },
    ),
    # ================= 美股主力（Core & Watch） =================
    StrategyHealthSpec(
        id="us_supercore_overnight",
        name="美股 · 超核100 隔夜多头 (SuperCore)",
        market="us",
        kind="ml_cross_section",
        monitor_level="core",
        page_link="us-supercore",
        description="第4代美股超核100隔夜多头（Stage5 融合 / Overnight 23维正交引擎），结合 us_hub_v1 宽表评估 T+1开盘→T+21开盘",
        loader="us_supercore_overnight",
        params={
            "signal_paths": [
                "~/.qlib/us_supercore_cache/supercore_stage5_signals.parquet",
                "~/.qlib/us_supercore_cache/supercore_overnight_signals.parquet",
                "~/.qlib/us_hub_v1/gold/us_supercore/supercore_stage5_signals.parquet",
                "~/.qlib/us_hub_v1/gold/us_supercore/supercore_overnight_signals.parquet",
            ],
            "horizon_days": 20,
            "top_k": 20,
            "min_cross_section": 50,
        },
    ),
    StrategyHealthSpec(
        id="us_supercore_short",
        name="美股 · 超核100 日内做空腿 (V2.5 / BE)",
        market="us",
        kind="event_intraday",
        monitor_level="watch",
        page_link="us-supercore",
        description="超核100日内催化做空短腿（supercore_intraday_be / supercore_v25_short），监控扣滑点单笔边际与触发腿分化",
        loader="us_supercore_short",
        params={
            "signal_paths": [
                "~/.qlib/us_supercore_cache/supercore_intraday_be_signals.parquet",
                "~/.qlib/us_supercore_cache/supercore_v25_short_signals.parquet",
                "~/.qlib/us_hub_v1/gold/us_supercore/supercore_intraday_be_signals.parquet",
                "~/.qlib/us_hub_v1/gold/us_supercore/supercore_v25_short_signals.parquet",
            ],
            "ret_cols": ["ret_exec", "ret_sh_ib_be_a50_f10", "ret_sh_exec"],
            "leg_cols": ["trigger", "leg_tag", "side"],
            "slip_buffer": 0.0015,
        },
    ),
    StrategyHealthSpec(
        id="us_apex_long",
        name="美股 · US Apex 多空选股",
        market="us",
        kind="ml_cross_section",
        monitor_level="core",
        page_link="qlib-us",
        description="线上生产 apex_score（50% ZeroML规则锚 + 25% MasterGate + 25% Monotone树），评估口径 T+1开盘→T+21开盘",
        loader="us_apex_prod",
        params={
            "monotone_path": "~/.qlib/us_hub_v1/gold/us_apex/pred_monotone_trees.parquet",
            "gate_path": "~/.qlib/us_hub_v1/gold/us_apex/pred_master_gate.parquet",
            "panel_path": "~/.qlib/us_hub_v1/gold/us_apex/us_apex_panel.parquet",
            "horizon_days": 20,
            "top_k": 20,
            "min_cross_section": 50,
        },
    ),
    StrategyHealthSpec(
        id="us_centurion_short_wf",
        name="美股 · Centurion 日线选股",
        market="us",
        kind="ml_cross_section",
        monitor_level="core",
        page_link="qlib-centurion",
        description="线上生产 s_ultra 融合打分（ZeroML + Master H40/H10 + Mono树 + H5短周期树），评估口径 T+1开盘→T+11开盘",
        loader="us_centurion_ultra",
        params={
            "pred_path": "~/.qlib/us_hub_v1/gold/us_centurion/preds_short_wf.parquet",
            "horizon_days": 10,
            "top_k": 20,
            "min_cross_section": 50,
        },
    ),
    StrategyHealthSpec(
        id="us_centurion_intraday",
        name="美股 · Centurion 早盘做空腿",
        market="us",
        kind="event_intraday",
        monitor_level="watch",
        page_link="qlib-centurion",
        description="09:40 催化事件做空短腿（S1/S2/S3），默认仅观察并监控滑点安全边际",
        loader="us_centurion_intraday",
        params={
            "signal_path": "~/.qlib/us_hub_v1/gold/us_centurion/centurion_intraday_signals.parquet",
            "ret_col": "sh_0940_15",
            "slip_buffer": 0.0015,
        },
    ),
    StrategyHealthSpec(
        id="us_vanguard_intraday",
        name="美股 · Vanguard 日内短腿",
        market="us",
        kind="event_intraday",
        monitor_level="watch",
        page_link="qlib-centurion",
        description="Vanguard 50k 高攻日内催化腿（S1/S2），默认仅观察，监控扣滑点单笔边际",
        loader="generic_event_intraday",
        params={
            "signal_path": "~/.qlib/us_hub_v1/gold/us_centurion/vanguard_intraday_signals.parquet",
            "date_col": "d",
            "ret_col": "ret_exec",
            "leg_col": "leg_tag",
            "slip_buffer": 0.0015,
        },
    ),
)
