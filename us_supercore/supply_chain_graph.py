"""Fine-grained US Supply Chain & Demand Ecosystem Graph (`us_supercore.supply_chain_graph`).

Covers all 514 active SuperCore pool symbols (plus 192 historical pool symbols = 706 total)
across 22 fine-grained supply-chain ecosystems (far finer than 11 GICS sectors), with
explicit `upstream`, `downstream`, and `peers` relationships, plus company-name / ETF
keyword fallback for 14,300+ out-of-pool US equities.

Exports atomic JSON to:
  - `~/.qlib/us_supercore_cache/supercore_supply_chain_map.json`
  - `~/.qlib/us_hub_v1/gold/us_supercore/supercore_supply_chain_map.json`
  - `~/.qlib/us_hub_v1/views/us_supercore_cache/supercore_supply_chain_map.json` (symlink)
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from us_data_hub.v1.hub import (
    DEFAULT_US_HUB_ROOT,
    LEGACY_SUPERCORE_CACHE,
    SUPERCORE_FILE_MAP,
)

SCHEMA_VERSION = "us_supercore.supply_chain_map.v2"

# Explicit PIT effective-date gate for Generative-AI cross-industry supply-chain bindings
# (post-NVDA May 2023 Q1 FY24 data-center CapEx inflection; prevents 2023-2026 AI power/HBM/800G
# cross-sector bindings from leaking backward into 2018-2022 historical backtests).
AI_REGIME_VALID_FROM = "2023-06-01"
PRE_AI_REGIME_VALID_TO = "2023-05-31"
MSTR_BTC_TREASURY_VALID_FROM = "2020-08-11"

# Post-2022 IPO / spin-off listing floor dates for curated nodes (prevents pre-listing phantom edges)
SYMBOL_LISTED_FROM: dict[str, str] = {
    "GEHC": "2023-01-04",
    "KVUE": "2023-05-04",
    "ARM": "2023-09-14",
    "VLTO": "2023-10-02",
    "ALAB": "2024-03-20",
    "RDDT": "2024-03-21",
    "SOLV": "2024-04-01",
    "GEV": "2024-04-02",
    "NBIS": "2024-10-21",
    "CRWV": "2025-03-28",
}

# PIT date-bounded symbol -> ecosystem regime transitions:
# - MSTR pivoted from traditional BI enterprise software to Bitcoin leveraged treasury on 2020-08-11.
# - Commercial/industrial HVAC, electrical equipment & engineering contractors belonged to traditional
#   GICS Industrials (`industrial_automation`) prior to 2023-06-01, before converging with utilities/nuclear
#   into the AI data-center power & liquid-cooling ecosystem (`power_grid_nuclear`).
_AI_POWER_INDUSTRIAL_CONVERGENCE_SYMS: tuple[str, ...] = (
    "VRT", "ETN", "PWR", "EME", "FIX", "HUBB", "GNRC",
    "TT", "CARR", "LII", "JCI", "EMR", "AYI", "VNT",
)

SYMBOL_ECOSYSTEM_HISTORY: dict[str, tuple[tuple[str | None, str | None, str], ...]] = {
    "MSTR": (
        (None, "2020-08-10", "enterprise_saas"),
        (MSTR_BTC_TREASURY_VALID_FROM, None, "fintech_payments"),
    ),
    **{
        _s: (
            (None, PRE_AI_REGIME_VALID_TO, "industrial_automation"),
            (AI_REGIME_VALID_FROM, None, "power_grid_nuclear"),
        )
        for _s in _AI_POWER_INDUSTRIAL_CONVERGENCE_SYMS
    },
    "GEV": (
        (None, PRE_AI_REGIME_VALID_TO, "industrial_automation"),
        ("2024-04-02", None, "power_grid_nuclear"),
    ),
}

# ---------------------------------------------------------------------------
# 22 Fine-Grained Supply Chain Ecosystems (+ 1 ETF fallback ecosystem)
# ---------------------------------------------------------------------------

ECOSYSTEM_DEFS: dict[str, dict[str, Any]] = {
    "memory_storage": {
        "label": "存储芯片与数据中心存储",
        "pre_ai_label": "存储芯片与企业级存储",
        "demand_focus": "AI 服务器 HBM / 企业级 SSD / 近线硬盘需求、DRAM/NAND 合约与现货价周期、云厂 CapEx 拉动",
        "ai_regime_valid_from": AI_REGIME_VALID_FROM,
        "upstream": ["LRCX", "AMAT", "KLAC", "ASML", "TER", "SNPS"],
        "downstream": ["MSFT", "GOOGL", "AMZN", "META", "NVDA", "AVGO", "DELL", "ORCL", "SMCI", "AAPL"],
        "pre_ai_downstream": ["HPQ", "HPE", "CSCO"],
        "edge_valid_from": {
            "downstream": {
                "NVDA": AI_REGIME_VALID_FROM,
                "AVGO": AI_REGIME_VALID_FROM,
                "SMCI": AI_REGIME_VALID_FROM,
                "ORCL": AI_REGIME_VALID_FROM,
            },
        },
        "peers": [
            "MU", "WDC", "STX", "SNDK", "NTAP", "PSTG",
        ],
    },
    "ai_compute_logic": {
        "label": "AI 算力芯片、逻辑芯片与 EDA",
        "pre_ai_label": "逻辑芯片、模拟芯片与 EDA",
        "demand_focus": "AI GPU/ASIC 算力部署、晶圆代工与先进封装产能、超大规模云厂资本开支与推理渗透率",
        "ai_regime_valid_from": AI_REGIME_VALID_FROM,
        "upstream": ["ASML", "LRCX", "AMAT", "KLAC", "SNPS", "CDNS", "TER", "MU"],
        "downstream": ["MSFT", "GOOGL", "AMZN", "META", "ORCL", "DELL", "SMCI", "TSLA", "AAPL", "CRWV", "NBIS"],
        "pre_ai_downstream": ["HPQ", "HPE", "CSCO"],
        "edge_valid_from": {
            "upstream": {"MU": AI_REGIME_VALID_FROM},
            "downstream": {
                "ORCL": AI_REGIME_VALID_FROM,
                "SMCI": AI_REGIME_VALID_FROM,
                "CRWV": SYMBOL_LISTED_FROM["CRWV"],
                "NBIS": SYMBOL_LISTED_FROM["NBIS"],
            },
            "peers": {
                "ARM": SYMBOL_LISTED_FROM["ARM"],
                "ALAB": SYMBOL_LISTED_FROM["ALAB"],
            },
        },
        "peers": [
            "NVDA", "AMD", "AVGO", "INTC", "QCOM", "ARM", "MRVL", "TXN", "ADI",
            "NXPI", "MCHP", "ON", "MPWR", "SWKS", "ALAB", "SNPS", "CDNS", "Q",
            # Historical / popular out-of-pool peers
            "TSM", "GFS", "QRVO", "XLNX", "MXIM", "ANSS",
        ],
    },
    "semi_equipment": {
        "label": "半导体设备与精密检测仪器",
        "demand_focus": "晶圆厂 WFE 资本开支、HBM 与先进制程扩产周期、光刻/刻蚀/量测设备在手订单",
        "upstream": ["LIN", "APD", "GLW", "APH", "TEL", "COHR", "ROK", "AME"],
        "downstream": ["NVDA", "MU", "INTC", "AMD", "TXN", "ADI", "WDC", "SNDK"],
        "peers": [
            "ASML", "LRCX", "AMAT", "KLAC", "TER", "KEYS", "TDY", "NDSN",
            "IPGP", "FLIR",
        ],
    },
    "networking_optical": {
        "label": "光通信、AI 服务器与高速互联",
        "pre_ai_label": "通信设备、光器件与企业服务器",
        "demand_focus": "800G/1.6T 光模块、AI 集群以太网交换机、高速连接器与 AI 服务器整机交付节奏",
        "ai_regime_valid_from": AI_REGIME_VALID_FROM,
        "upstream": ["AVGO", "NVDA", "MRVL", "MU", "ALAB", "TXN", "ADI", "LRCX"],
        "downstream": ["MSFT", "GOOGL", "AMZN", "META", "ORCL", "TMUS", "VZ", "T", "CRWV"],
        "pre_ai_upstream": ["INTC"],
        "pre_ai_downstream": ["CMCSA"],
        "edge_valid_from": {
            "upstream": {
                "NVDA": AI_REGIME_VALID_FROM,
                "MU": AI_REGIME_VALID_FROM,
                "ALAB": SYMBOL_LISTED_FROM["ALAB"],
            },
            "downstream": {
                "ORCL": AI_REGIME_VALID_FROM,
                "CRWV": SYMBOL_LISTED_FROM["CRWV"],
            },
        },
        "peers": [
            "ANET", "CSCO", "APH", "GLW", "COHR", "LITE", "CIEN", "DELL", "SMCI",
            "HPE", "HPQ", "AAPL", "JBL", "FLEX", "TEL", "FFIV", "CDW", "MSI",
            "ZBRA", "GRMN", "AKAM", "VRSN",
            "JNPR", "XRX",
        ],
    },
    "hyperscale_cloud": {
        "label": "超大规模云与 AI 算力基建",
        "pre_ai_label": "云计算基础设施与数据中心 REITs",
        "demand_focus": "AI 云工作负载增速、数据中心 CapEx 资本回报率、算力集群与电力机柜上架率",
        "ai_regime_valid_from": AI_REGIME_VALID_FROM,
        "upstream": ["NVDA", "AVGO", "MU", "ANET", "VRT", "CEG", "VST", "GEV", "ETN"],
        "pre_ai_upstream": ["INTC", "AMD", "CSCO", "DELL"],
        "downstream": ["NOW", "CRM", "PLTR", "CRWD", "DDOG", "PANW", "SHOP", "UBER", "NFLX", "APP"],
        "edge_valid_from": {
            "upstream": {
                "NVDA": AI_REGIME_VALID_FROM,
                "MU": AI_REGIME_VALID_FROM,
                "VRT": AI_REGIME_VALID_FROM,
                "CEG": AI_REGIME_VALID_FROM,
                "VST": AI_REGIME_VALID_FROM,
                "GEV": SYMBOL_LISTED_FROM["GEV"],
                "ETN": AI_REGIME_VALID_FROM,
            },
            "downstream": {
                "PLTR": AI_REGIME_VALID_FROM,
                "APP": AI_REGIME_VALID_FROM,
            },
            "peers": {
                "CRWV": SYMBOL_LISTED_FROM["CRWV"],
                "NBIS": SYMBOL_LISTED_FROM["NBIS"],
            },
        },
        "peers": [
            "MSFT", "GOOGL", "GOOG", "AMZN", "META", "ORCL", "CRWV", "NBIS",
            "EQIX", "DLR", "IRM", "AMT", "CCI", "SBAC",
        ],
    },
    "cybersecurity": {
        "label": "网络安全与零信任安全",
        "demand_focus": "企业安全预算占 IT 支出比重、合同负债/RPO 订单增速与平台整合留存率",
        "ai_regime_valid_from": AI_REGIME_VALID_FROM,
        "upstream": ["MSFT", "AMZN", "GOOGL", "NVDA", "ANET", "CSCO"],
        "edge_valid_from": {
            "upstream": {"NVDA": AI_REGIME_VALID_FROM},
        },
        "downstream": ["JPM", "BAC", "UNH", "WMT", "ACN", "IBM", "LMT", "V"],
        "peers": [
            "PANW", "CRWD", "FTNT", "GEN", "LDOS", "AXON",
            "ZS", "OKTA", "CHKP", "SYMC", "NET", "S",
        ],
    },
    "enterprise_saas": {
        "label": "企业软件、AI 应用与 IT 服务",
        "pre_ai_label": "企业软件、SaaS 与 IT 咨询服务",
        "demand_focus": "企业软件席位与 AI Agent 变现、递延收入/合同负债增速、IT 咨询订单转化",
        "ai_regime_valid_from": AI_REGIME_VALID_FROM,
        "upstream": ["MSFT", "AMZN", "GOOGL", "ORCL", "NVDA", "DDOG"],
        "edge_valid_from": {
            "upstream": {"NVDA": AI_REGIME_VALID_FROM},
        },
        "downstream": ["JPM", "WMT", "UNH", "HD", "PG", "CAT", "BAC", "COST"],
        "peers": [
            "CRM", "NOW", "ADBE", "INTU", "PLTR", "DDOG", "WDAY", "ADSK", "PTC",
            "TYL", "FICO", "VEEV", "ROP", "GDDY", "ACN", "IBM", "CTSH", "IT",
            "ADP", "PAYX", "BR", "CSGP", "TRI", "VRSK", "EFX", "FDS", "TRMB",
            "SNOW", "MDB", "TEAM", "DOCU", "ZM", "EPAM", "PAYC", "DAY", "CDAY",
            "DXC", "CTXS", "SPLK", "RHT", "CERN", "CA", "RHI", "HRB", "NLSN",
        ],
    },
    "consumer_internet_media": {
        "label": "互联网平台、电商、数字广告与流媒体",
        "demand_focus": "数字广告投放 ROI、平台 GMV 与订单增速、订阅 ARPU 及流媒体盈利拐点",
        "ai_regime_valid_from": AI_REGIME_VALID_FROM,
        "upstream": ["AMZN", "GOOGL", "MSFT", "META", "NVDA", "V", "MA"],
        "edge_valid_from": {
            "upstream": {"NVDA": AI_REGIME_VALID_FROM},
            "peers": {"RDDT": SYMBOL_LISTED_FROM["RDDT"]},
        },
        "downstream": ["WMT", "PG", "KO", "NKE", "MCD", "COST", "SBUX"],
        "peers": [
            "NFLX", "DIS", "UBER", "DASH", "ABNB", "BKNG", "EXPE", "SHOP", "EBAY",
            "MELI", "PDD", "APP", "TTD", "RDDT", "TTWO", "LYV", "TKO", "SKYD",
            "FOX", "FOXA", "NWS", "NWSA", "OMC", "TMUS", "VZ", "T", "CMCSA",
            "CHTR", "ECHO",
            "BABA", "JD", "BIDU", "NTES", "TCOM", "SE", "SPOT", "RBLX", "EA",
            "ATVI", "ETSY", "MTCH", "TRIP", "SIRI", "WBD", "IPG", "LUMN", "VOD",
            "DISH", "DISCK", "TWTR", "TWX", "VIAB", "VIAC", "CBS", "SNI", "LBTYK",
            "QVCA", "VSNT",
        ],
    },
    "power_grid_nuclear": {
        "label": "电力电网、核电、液冷与数据中心能源",
        "pre_ai_label": "传统公用事业与电力燃气网络",
        "demand_focus": "AI 数据中心电力缺口、变压器/液冷/燃机积压订单、长期核电 PPA 与电网 CapEx",
        "ai_regime_valid_from": AI_REGIME_VALID_FROM,
        "upstream": ["FCX", "NUE", "STLD", "CAT", "HON", "ROK", "APH"],
        "pre_ai_upstream": ["XOM", "CVX", "EQT", "BKR", "GE"],
        "downstream": ["MSFT", "AMZN", "GOOGL", "META", "ORCL", "EQIX", "DLR", "CRWV"],
        "pre_ai_downstream": ["CAT", "DE", "DOW", "NUE", "WMT", "HD", "PLD"],
        "edge_valid_from": {
            "upstream": {"APH": AI_REGIME_VALID_FROM},
            "downstream": {
                "MSFT": AI_REGIME_VALID_FROM,
                "AMZN": AI_REGIME_VALID_FROM,
                "GOOGL": AI_REGIME_VALID_FROM,
                "META": AI_REGIME_VALID_FROM,
                "ORCL": AI_REGIME_VALID_FROM,
                "EQIX": AI_REGIME_VALID_FROM,
                "DLR": AI_REGIME_VALID_FROM,
                "CRWV": SYMBOL_LISTED_FROM["CRWV"],
            },
            "peers": {
                **{_s: AI_REGIME_VALID_FROM for _s in _AI_POWER_INDUSTRIAL_CONVERGENCE_SYMS},
                "GEV": SYMBOL_LISTED_FROM["GEV"],
            },
        },
        "peers": [
            "VRT", "GEV", "ETN", "CEG", "VST", "NRG", "NEE", "PWR", "EME", "FIX",
            "HUBB", "GNRC", "FSLR", "TT", "CARR", "LII", "JCI", "EMR", "SO", "DUK",
            "AEP", "D", "EXC", "SRE", "PEG", "XEL", "ED", "WEC", "ES", "DTE",
            "EIX", "ETR", "FE", "PPL", "AEE", "CMS", "CNP", "EVRG", "LNT", "NI",
            "PCG", "PNW", "ATO", "AWK",
            "AES", "ENPH", "SEDG", "SCG", "AYI", "VNT",
        ],
    },
    "defense_aerospace": {
        "label": "国防军工、航空航天与商业太空",
        "demand_focus": "国防预算与军品积压订单、商用航发售后维修周期、商业航天发射频次",
        "upstream": ["HWM", "TDG", "APH", "TDY", "TXT", "STLD", "NUE", "TXN"],
        "downstream": ["DAL", "UAL", "LUV", "FDX", "UPS", "NOC", "LMT"],
        "peers": [
            "LMT", "RTX", "NOC", "GD", "LHX", "GE", "BA", "TDG", "HWM", "HII",
            "TXT", "HON", "HONA", "RKLB", "SPCX",
            "RTN", "LLL", "HRS", "COL", "AMTM", "ARNC",
        ],
    },
    "industrial_automation": {
        "label": "工业自动化、重型机械、基建与物流",
        "demand_focus": "北美制造业回流与基建投资、经销商库存周转、货运量与在手设备订单",
        "upstream": ["NUE", "STLD", "FCX", "LIN", "APD", "SHW", "PPG", "DD"],
        "downstream": ["DHI", "LEN", "PHM", "NVR", "PWR", "WMT", "AMZN", "HD"],
        "peers": [
            "CAT", "DE", "URI", "CMI", "PCAR", "ROK", "PH", "ITW", "DOV", "IR", "IEX",
            "AME", "XYL", "PNR", "OTIS", "AOS", "ALLE", "SWK", "SNA", "FAST",
            "GWW", "FERG", "BLDR", "MAS", "VMC", "MLM", "CRH", "FER", "J", "FTV",
            "VLTO", "MMM", "CTAS", "ROL", "RSG", "WM", "WAB", "UNP", "NSC", "CSX",
            "UPS", "FDX", "FDXF", "JBHT", "ODFL", "CHRW", "EXPD", "DAL", "UAL", "LUV",
            "AAL", "ALK", "KSU", "FLR", "FLS", "FBIN", "MHK", "WHR", "SRCL", "LEG",
            "POOL", "SOLS",
        ],
    },
    "oil_gas": {
        "label": "油气开采、炼化、中游管道与油服",
        "demand_focus": "原油与天然气供需紧平衡、炼厂裂解价差、LNG 出口与中游管输负荷",
        "ai_regime_valid_from": AI_REGIME_VALID_FROM,
        "upstream": ["SLB", "HAL", "BKR", "CAT", "NUE", "LIN", "APD"],
        "downstream": ["DAL", "UAL", "DOW", "LYB", "UPS", "FDX", "CEG", "VST"],
        "edge_valid_from": {
            "downstream": {
                "CEG": AI_REGIME_VALID_FROM,
                "VST": AI_REGIME_VALID_FROM,
            },
        },
        "peers": [
            "XOM", "CVX", "COP", "EOG", "OXY", "DVN", "FANG", "APA", "EQT", "EXE",
            "TPL", "SLB", "HAL", "BKR", "MPC", "VLO", "PSX", "KMI", "WMB", "OKE", "TRGP",
            "HES", "PXD", "MRO", "CTRA", "DINO", "FTI", "NOV", "HP", "RRC", "ANDV",
            "BHGE", "COG", "CXO", "NBL", "XEC",
        ],
    },
    "materials_chemicals": {
        "label": "基础材料、特种化工、金属与包装",
        "demand_focus": "铜/锂/工业气体景气周期、化工装置开工率与价差、下游制造与建筑补库",
        "ai_regime_valid_from": AI_REGIME_VALID_FROM,
        "upstream": ["XOM", "CVX", "EQT", "SLB", "CAT", "UNP", "NSC"],
        "downstream": ["CAT", "DE", "TSLA", "GM", "F", "DHI", "PG", "KO", "ETN"],
        "edge_valid_from": {
            "downstream": {"ETN": AI_REGIME_VALID_FROM},
        },
        "peers": [
            "LIN", "APD", "ECL", "SHW", "PPG", "DD", "DOW", "LYB", "CF", "MOS",
            "CTVA", "ALB", "FCX", "NEM", "NUE", "STLD", "IFF", "AVY", "BALL",
            "PKG", "IP", "AMCR", "SW", "WY",
            "CE", "EMN", "FMC", "SEE", "WRK", "DWDP", "MON", "PX",
        ],
    },
    "fintech_payments": {
        "label": "支付网络、金融科技与交易所数据",
        "demand_focus": "跨境与消费支付交易量(TPV)、资本市场成交活跃度、金融数据订阅增速",
        "upstream": ["MSFT", "AMZN", "IBM", "ACN", "PANW", "CRWD"],
        "downstream": ["WMT", "AMZN", "COST", "HD", "BKNG", "UBER", "JPM", "BLK"],
        "edge_valid_from": {
            "peers": {"MSTR": MSTR_BTC_TREASURY_VALID_FROM},
        },
        "peers": [
            "V", "MA", "AXP", "PYPL", "XYZ", "FI", "FISV", "FIS", "GPN", "CPAY",
            "JKHY", "COIN", "HOOD", "MSTR", "IBKR", "CME", "ICE", "NDAQ", "CBOE", "SPGI",
            "MCO", "MSCI", "SCHW",
            "SOFI", "AFRM", "MKTX", "WU", "DFS", "ADS", "TSS", "ETFC", "NAVI",
        ],
    },
    "banking_capital_markets": {
        "label": "商业银行、投行与另类资管",
        "demand_focus": "净息差(NIM)与利率曲线斜率、投行并购/IPO 管道、信贷拨备与资管 AUM 净流入",
        "upstream": ["SPGI", "MCO", "MSCI", "CME", "ICE", "MSFT", "FIS"],
        "downstream": ["DHI", "LEN", "PLD", "EQIX", "CAT", "WMT", "AMZN"],
        "peers": [
            "JPM", "BAC", "WFC", "C", "GS", "MS", "BLK", "BX", "KKR", "APO",
            "ARES", "USB", "PNC", "TFC", "COF", "SYF", "FITB", "HBAN", "RF",
            "CFG", "KEY", "MTB", "BNY", "BK", "STT", "NTRS", "AMP", "RJF",
            "TROW", "BEN", "IVZ",
            "JEF", "AMG", "ZION", "CMA", "BBT", "PBCT", "FRC", "SBNY", "SIVB",
        ],
    },
    "insurance": {
        "label": "财产险、寿险与保险经纪",
        "demand_focus": "承保综合成本率(Combined Ratio)、商业险续保提价周期与固收投资收益率",
        "upstream": ["VRSK", "SPGI", "MCO", "MSFT", "ACN"],
        "downstream": ["JPM", "CBRE", "DHI", "UNP", "GM", "F"],
        "peers": [
            "BRK.B", "PGR", "CB", "TRV", "ALL", "AIG", "ACGL", "WRB", "CINF",
            "EG", "HIG", "L", "MET", "PRU", "AFL", "PFG", "GL", "AIZ", "AJG",
            "AON", "BRO", "MRSH", "MMC", "WTW", "ERIE",
            "BHF", "LNC", "UNM", "TMK", "XL",
        ],
    },
    "biopharma": {
        "label": "创新药、生物科技与医药流通",
        "demand_focus": "重磅新药(GLP-1/肿瘤/自免)处方量增速、管线临床里程碑与毛利率扩张",
        "upstream": ["TMO", "DHR", "A", "WAT", "MTD", "CRL", "IQV", "WST", "RVTY"],
        "downstream": ["UNH", "CVS", "CI", "ELV", "HCA", "HUM", "CNC", "WMT"],
        "peers": [
            "LLY", "JNJ", "ABBV", "MRK", "AMGN", "GILD", "VRTX", "REGN", "BMY",
            "PFE", "BIIB", "ALNY", "INCY", "MRNA", "VTRS", "ZTS", "MCK", "CAH", "COR",
            "BMRN", "INSM", "NKTR", "PRGO", "OGN", "AGN", "ALXN", "CELG", "MYL",
            "SGEN", "SHPG",
        ],
    },
    "medtech_lifesci": {
        "label": "医疗器械、生命科学工具与医疗服务",
        "demand_focus": "择期手术量与医院设备资本开支、生物制药研发外包需求、医保赔付率(MLR)",
        "upstream": ["TXN", "ADI", "APH", "GLW", "LIN", "DD", "TMO"],
        "downstream": ["HCA", "UHS", "UNH", "ELV", "CI", "CVS", "LLY", "ABBV"],
        "peers": [
            "ISRG", "SYK", "BSX", "MDT", "ABT", "EW", "DXCM", "PODD", "RMD",
            "IDXX", "ALGN", "COO", "BAX", "BDX", "ZBH", "STE", "GEHC", "SOLV",
            "TMO", "DHR", "A", "WAT", "MTD", "CRL", "IQV", "WST", "RVTY", "HSIC",
            "UNH", "ELV", "CI", "CVS", "HCA", "HUM", "CNC", "DVA", "DGX", "LH", "UHS",
            "ILMN", "BIO", "HOLX", "TFX", "XRAY", "MOH", "PDCO", "TECH", "ABMD",
            "AET", "CTLT", "ESRX", "EVHC", "VAR", "WCG",
        ],
    },
    "auto_ev_mobility": {
        "label": "汽车、电动车、自动驾驶与汽配零售",
        "demand_focus": "电动车交付量与单车毛利率、汽车芯片与电池去库存节奏、智驾软件渗透",
        "upstream": ["NVDA", "NXPI", "ON", "TXN", "ADI", "ALB", "NUE", "STLD", "APH"],
        "downstream": ["UBER", "DASH", "CVNA", "CPRT", "AZO", "ORLY"],
        "peers": [
            "TSLA", "GM", "F", "APTV", "AZO", "ORLY", "GPC", "CVNA", "CPRT",
            "RIVN", "LCID", "NIO", "XPEV", "LI", "AAP", "BWA", "GT", "HOG", "KMX", "LKQ",
        ],
    },
    "consumer_retail": {
        "label": "零售商超、家居建材、服饰与餐饮旅游",
        "demand_focus": "同店销售增速(SSS)、零售渠道库存周转天数(DIO)健康度与客单价趋势",
        "upstream": ["PG", "KO", "PEP", "TSN", "UPS", "FDX", "V", "MA"],
        "downstream": ["V", "MA", "AXP", "META", "GOOGL", "AMZN"],
        "peers": [
            "WMT", "COST", "TGT", "KR", "DG", "DLTR", "CASY", "HD", "LOW", "TSCO",
            "TJX", "ROST", "BBY", "ULTA", "WSM", "NKE", "DECK", "LULU", "RL", "TPR",
            "MCD", "SBUX", "CMG", "DPZ", "DRI", "YUM", "MAR", "HLT", "RCL", "CCL",
            "NCLH", "LVS", "MGM", "WYNN", "HAS", "DHI", "LEN", "PHM", "NVR",
            "BBWI", "CPRI", "CZR", "FL", "GAP", "HBI", "JWN", "KORS", "KSS", "M",
            "MAT", "NWL", "PENN", "PTON", "PVH", "SIG", "TIF", "TNL", "UA", "UAA",
            "VFC", "WBA",
        ],
    },
    "consumer_staples": {
        "label": "必选消费、食品饮料、日化与烟草",
        "demand_focus": "消费品提价权与销量弹性、原材料成本传导毛利率、商超补库周期",
        "upstream": ["ADM", "BG", "CTVA", "MOS", "CF", "BALL", "AMCR", "PKG", "IFF"],
        "downstream": ["WMT", "COST", "TGT", "KR", "DG", "DLTR", "MCD", "SYY"],
        "peers": [
            "PG", "KO", "PEP", "PM", "MO", "CL", "KMB", "CHD", "CLX", "EL",
            "MDLZ", "MNST", "KDP", "STZ", "TAP", "BF.B", "CCEP", "GIS", "KHC",
            "HSY", "MKC", "SJM", "HRL", "TSN", "ADM", "BG", "SYY",
            "CAG", "COTY", "CPB", "K", "KVUE", "LW",
        ],
    },
    "real_estate_reits": {
        "label": "房地产信托(REITs)与商业地产服务",
        "demand_focus": "长端美债利率压制缓解、物流/养老/商业地产出租率与租金续约涨幅",
        "upstream": ["JPM", "BAC", "VMC", "MLM", "HD", "LOW", "CAT"],
        "downstream": ["AMZN", "WMT", "COST", "UPS", "HCA", "LLY", "MSFT"],
        "peers": [
            "PLD", "WELL", "SPG", "O", "VICI", "PSA", "EXR", "AVB", "EQR", "ESS",
            "MAA", "UDR", "CPT", "INVH", "VMRK", "ARE", "BXP", "DOC", "VTR", "KIM",
            "REG", "FRT", "HST", "CBRE",
            "AIV", "DRE", "GGP", "MAC", "SLG", "VNO",
        ],
    },
    "etf_broad_sector": {
        "label": "指数 / 行业 ETF 篮子",
        "demand_focus": "跨资产与行业资金流向、大盘广度与宏观利率/波动率共振",
        "upstream": ["MSFT", "NVDA", "AAPL", "AMZN", "GOOGL", "META"],
        "downstream": ["JPM", "V", "UNH", "XOM", "WMT", "LLY"],
        "peers": ["SPY", "QQQ", "IWM", "SMH", "SOXX", "XLK", "XLF", "XLE", "XLV", "XLI"],
    },
}

# Build canonical symbol -> ecosystem map from ECOSYSTEM_DEFS
_CURATED_SYMBOL_TO_ECO: dict[str, str] = {}
for _eco_key, _cfg in ECOSYSTEM_DEFS.items():
    for _sym in _cfg["peers"]:
        _CURATED_SYMBOL_TO_ECO.setdefault(_sym.upper(), _eco_key)

# Keyword fallback rules for 14,300+ out-of-pool symbols (checked in priority order)
_KEYWORD_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("memory_storage", ("memory", "nand", "dram", "flash", "storage", "disk", "micron", "sandisk", "seagate", "western digital", "netapp", "pure storage")),
    ("semi_equipment", ("semiconductor equipment", "lithography", "wafer", "photonics", "lam research", "applied materials", "kla ", "asml", "teradyne", "keysight")),
    ("ai_compute_logic", ("semiconductor", "micro devices", "microchip", "nvidia", "broadcom", "silicon", "chip", "foundry", "fabless", "eda ", "synopsys", "cadence", "arm holdings", "qualcomm", "analog", "quantum")),
    ("networking_optical", ("optical", "network", "switch", "router", "fiber", "ethernet", "server", "connector", "arista", "cisco", "coherent", "lumentum", "ciena", "super micro", "interconnect")),
    ("hyperscale_cloud", ("cloud", "data center", "datacenter", "hyperscale", "coreweave", "nebius", "equinix", "digital realty", "colocation")),
    ("cybersecurity", ("cyber", "security", "crowdstrike", "palo alto", "fortinet", "zscaler", "okta", "sentinel", "firewall", "identity")),
    ("enterprise_saas", ("software", "saas", "analytics", "platform", "systems", "consulting", "informatic", "data ", "cloud ", "palantir", "snowflake", "datadog", "servicenow", "salesforce", "workday")),
    ("power_grid_nuclear", ("electric", "power", "utility", "utilities", "energy", "nuclear", "solar", "grid", "cooling", "thermal", "vertiv", "vernova", "constellation", "vistra", "nextera", "battery", "water")),
    ("defense_aerospace", ("aerospace", "defense", "space", "rocket", "missile", "aviation", "lockheed", "northrop", "raytheon", "boeing", "satellite")),
    ("oil_gas", ("oil", "gas", "petroleum", "drilling", "refining", "pipeline", "midstream", "energy partners", "exploration", "lng", "hydrocarbon")),
    ("biopharma", ("pharma", "biotech", "therapeutics", "bioscience", "oncology", "genetics", "genomics", "biologics", "drug", "medicines", "vaccine")),
    ("medtech_lifesci", ("medical", "surgical", "health", "healthcare", "hospital", "diagnostic", "dental", "life science", "laborator", "clinic", "device", "medtech")),
    ("fintech_payments", ("payment", "fintech", "exchange", "brokerage", "clearing", "crypto", "bitcoin", "coinbase", "robinhood", "visa", "mastercard", "paypal", "sofi", "affirm", "block, inc")),
    ("insurance", ("insurance", "insurer", "reinsurance", "underwriting", "assurance", "casualty", "indemnity", "fidelity national")),
    ("banking_capital_markets", ("bank", "bancorp", "financial", "capital", "asset management", "wealth", "credit", "mortgage", "lending", "trust", "holdings", "partners", "securities")),
    ("auto_ev_mobility", ("motor", "automotive", "vehicle", "electric vehicle", "mobility", "auto ", "tire", "ev ", "tesla", "rivian", "lucid", "nio ", "xpeng")),
    ("consumer_internet_media", ("internet", "commerce", "e-commerce", "media", "entertainment", "streaming", "gaming", "advertis", "social", "music", "telecom", "wireless", "communications", "broadcast", "alibaba", "jd.com", "baidu", "pdd", "booking", "airbnb", "uber")),
    ("consumer_staples", ("food", "beverage", "brewery", "distill", "tobacco", "household", "personal care", "cosmetic", "snacks", "dairy", "grocery", "agri", "pack")),
    ("consumer_retail", ("retail", "store", "restaurant", "apparel", "footwear", "hotel", "resort", "cruise", "casino", "homebuilder", "home ", "supermarket", "department", "fashion", "luxury")),
    ("materials_chemicals", ("chemical", "mining", "metal", "steel", "copper", "gold", "silver", "lithium", "aluminum", "timber", "paper", "packaging", "cement", "mineral", "materials", "industrial gas")),
    ("real_estate_reits", ("reit", "real estate", "realty", "propert", "residential", "apartment", "mall", "shopping center", "tower", "storage trust")),
    ("industrial_automation", ("industrial", "machinery", "automation", "robotics", "logistics", "freight", "rail", "airline", "airways", "transport", "shipping", "construction", "engineering", "manufacturing", "equipment", "tools", "waste")),
)

_ETF_NAME_RE = re.compile(
    r"\b(etf|index fund|ishares|vanguard|spdr|invesco|proshares|direxion|wisdomtree|vaneck|ark |select sector|trust shares|ultrashort|ultrapro)\b",
    re.IGNORECASE,
)


def _norm_sym(sym: str) -> str:
    return str(sym or "").strip().upper()


def _sym_variants(sym: str) -> list[str]:
    s = _norm_sym(sym)
    out = [s]
    if "." in s:
        out.append(s.replace(".", "-"))
    if "-" in s:
        out.append(s.replace("-", "."))
    return list(dict.fromkeys(out))


def _norm_as_of_iso(as_of_date: Any) -> str | None:
    """Normalize optional `as_of_date` (`str` / `date` / `pd.Timestamp`) to `'YYYY-MM-DD'`."""
    if as_of_date is None:
        return None
    if isinstance(as_of_date, pd.Timestamp):
        return as_of_date.strftime("%Y-%m-%d")
    if isinstance(as_of_date, dt.date):
        return as_of_date.isoformat()
    s = str(as_of_date).strip()
    if not s:
        return None
    if len(s) == 8 and s.isdigit():
        return f"{s[:4]}-{s[4:6]}-{s[6:8]}"
    return s[:10]


def _compile_eco_edge_tables(cfg: dict[str, Any]) -> tuple[
    dict[str, list[str]],
    dict[str, dict[str, str]],
    dict[str, dict[str, str]],
]:
    """Compile full `(all_nodes, valid_from_by_bucket, valid_to_by_bucket)` for an ecosystem config."""
    all_nodes: dict[str, list[str]] = {}
    vf_out: dict[str, dict[str, str]] = {}
    vt_out: dict[str, dict[str, str]] = {}

    raw_vf = cfg.get("edge_valid_from") or {}
    raw_vt = cfg.get("edge_valid_to") or {}

    for bucket, pre_key, all_key in (
        ("upstream", "pre_ai_upstream", "all_upstream"),
        ("downstream", "pre_ai_downstream", "all_downstream"),
        ("peers", "pre_ai_peers", "all_peers"),
    ):
        base_list = [_norm_sym(s) for s in (cfg.get(all_key) or cfg.get(bucket) or []) if _norm_sym(s)]
        pre_list = [_norm_sym(s) for s in (cfg.get(pre_key) or []) if _norm_sym(s)]
        merged = list(dict.fromkeys(base_list + pre_list))
        b_vf: dict[str, str] = {
            _norm_sym(k): str(v)[:10]
            for k, v in (raw_vf.get(bucket) or {}).items()
            if _norm_sym(k) and v
        }
        b_vt: dict[str, str] = {
            _norm_sym(k): str(v)[:10]
            for k, v in (raw_vt.get(bucket) or {}).items()
            if _norm_sym(k) and v
        }
        # Any node present ONLY in `pre_ai_<bucket>` expires at PRE_AI_REGIME_VALID_TO
        base_curr_set = {_norm_sym(s) for s in (cfg.get(bucket) or []) if _norm_sym(s)}
        for ps in pre_list:
            if ps not in base_curr_set and ps not in b_vt:
                b_vt[ps] = PRE_AI_REGIME_VALID_TO
        # Enforce symbol listing floor dates automatically on all edges
        for s in merged:
            lf = SYMBOL_LISTED_FROM.get(s)
            if lf:
                prev_vf = b_vf.get(s)
                b_vf[s] = max(prev_vf, lf) if prev_vf else lf

        all_nodes[bucket] = merged
        vf_out[bucket] = b_vf
        vt_out[bucket] = b_vt

    return all_nodes, vf_out, vt_out


def is_edge_valid_on_date(
    symbol: str,
    as_of_iso: str | None,
    valid_from_map: dict[str, str] | None = None,
    valid_to_map: dict[str, str] | None = None,
) -> bool:
    """Check whether supply-chain node `symbol` is active on `as_of_iso` (`None` => current/latest regime)."""
    s = _norm_sym(symbol)
    vf = (valid_from_map or {}).get(s) or SYMBOL_LISTED_FROM.get(s)
    vt = (valid_to_map or {}).get(s)
    if as_of_iso is None:
        return vt is None
    if vf is not None and as_of_iso < vf:
        return False
    if vt is not None and as_of_iso > vt:
        return False
    return True


def resolve_ecosystem_edges_as_of(
    eco_key: str,
    as_of_date: Any = None,
    *,
    sc_map: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return ecosystem metadata & `(upstream, downstream, peers)` strictly gated at `as_of_date`."""
    as_of_iso = _norm_as_of_iso(as_of_date)
    ecosystems = (sc_map or {}).get("ecosystems") or ECOSYSTEM_DEFS
    base_cfg = ECOSYSTEM_DEFS.get(eco_key, {})
    cfg = ecosystems.get(eco_key) or base_cfg
    if not cfg:
        return {"label": eco_key, "demand_focus": "", "upstream": [], "downstream": [], "peers": []}

    # Merge curated date gates if caller supplied an older persisted v1 sc_map lacking edge_valid_from
    merged_cfg = dict(base_cfg)
    merged_cfg.update(cfg)
    if "edge_valid_from" not in cfg and "edge_valid_from" in base_cfg:
        merged_cfg["edge_valid_from"] = base_cfg["edge_valid_from"]
    if "edge_valid_to" not in cfg and "edge_valid_to" in base_cfg:
        merged_cfg["edge_valid_to"] = base_cfg["edge_valid_to"]
    for pre_k in ("pre_ai_upstream", "pre_ai_downstream", "pre_ai_peers", "pre_ai_label", "ai_regime_valid_from"):
        if pre_k not in cfg and pre_k in base_cfg:
            merged_cfg[pre_k] = base_cfg[pre_k]

    all_nodes, vf_map, vt_map = _compile_eco_edge_tables(merged_cfg)
    ai_cut = str(merged_cfg.get("ai_regime_valid_from") or AI_REGIME_VALID_FROM)[:10]
    label = str(merged_cfg.get("label", eco_key))
    if as_of_iso is not None and as_of_iso < ai_cut and merged_cfg.get("pre_ai_label"):
        label = str(merged_cfg["pre_ai_label"])

    out: dict[str, Any] = {
        "label": label,
        "demand_focus": str(merged_cfg.get("demand_focus", "")),
        "ai_regime_valid_from": ai_cut,
    }
    for bucket in ("upstream", "downstream", "peers"):
        out[bucket] = [
            s
            for s in all_nodes[bucket]
            if is_edge_valid_on_date(s, as_of_iso, vf_map[bucket], vt_map[bucket])
        ]
    # Also include pre-AI converged industrial members in industrial_automation peers when as_of_iso < AI_REGIME_VALID_FROM
    if eco_key == "industrial_automation" and as_of_iso is not None and as_of_iso < AI_REGIME_VALID_FROM:
        extra_ind = [
            s for s in _AI_POWER_INDUSTRIAL_CONVERGENCE_SYMS
            if s not in out["peers"] and is_edge_valid_on_date(s, as_of_iso)
        ]
        out["peers"] = out["peers"] + extra_ind
    elif eco_key == "enterprise_saas" and as_of_iso is not None and as_of_iso < MSTR_BTC_TREASURY_VALID_FROM:
        if "MSTR" not in out["peers"]:
            out["peers"] = out["peers"] + ["MSTR"]
    return out


def _resolve_symbol_history_eco(
    sym_variants: Sequence[str],
    as_of_iso: str | None,
    sc_map: dict[str, Any] | None = None,
) -> str | None:
    raw_hist = (sc_map or {}).get("symbol_ecosystem_history")
    for v in sym_variants:
        if isinstance(raw_hist, dict) and v in raw_hist:
            ivs = raw_hist[v]
            for item in ivs:
                vf = item.get("valid_from") if isinstance(item, dict) else item[0]
                vt = item.get("valid_to") if isinstance(item, dict) else item[1]
                ek = item.get("ecosystem") if isinstance(item, dict) else item[2]
                if as_of_iso is None:
                    if vt is None:
                        return str(ek)
                else:
                    if (vf is None or as_of_iso >= str(vf)[:10]) and (vt is None or as_of_iso <= str(vt)[:10]):
                        return str(ek)
        if v in SYMBOL_ECOSYSTEM_HISTORY:
            for vf, vt, ek in SYMBOL_ECOSYSTEM_HISTORY[v]:
                if as_of_iso is None:
                    if vt is None:
                        return ek
                else:
                    if (vf is None or as_of_iso >= vf) and (vt is None or as_of_iso <= vt):
                        return ek
    return None


def collect_supply_chain_regime_boundaries(sc_map: dict[str, Any] | None = None) -> list[str]:
    """Return sorted `'YYYY-MM-DD'` regime transition start dates across all edges and symbol histories."""
    bounds: set[str] = {AI_REGIME_VALID_FROM, MSTR_BTC_TREASURY_VALID_FROM, *SYMBOL_LISTED_FROM.values()}
    ecosystems = (sc_map or {}).get("ecosystems") or ECOSYSTEM_DEFS

    def _add_vt_next_day(vt_str: str | None) -> None:
        if not vt_str:
            return
        try:
            nxt = (pd.Timestamp(str(vt_str)[:10]) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            bounds.add(nxt)
        except Exception:
            pass

    for eco_key in set(ECOSYSTEM_DEFS.keys()) | set(ecosystems.keys()):
        merged_cfg = dict(ECOSYSTEM_DEFS.get(eco_key, {}))
        merged_cfg.update(ecosystems.get(eco_key) or {})
        if merged_cfg.get("ai_regime_valid_from"):
            bounds.add(str(merged_cfg["ai_regime_valid_from"])[:10])
        _, vf_m, vt_m = _compile_eco_edge_tables(merged_cfg)
        for b in ("upstream", "downstream", "peers"):
            for d_s in vf_m[b].values():
                if d_s:
                    bounds.add(str(d_s)[:10])
            for d_s in vt_m[b].values():
                _add_vt_next_day(d_s)

    for ivs in SYMBOL_ECOSYSTEM_HISTORY.values():
        for vf, vt, _ek in ivs:
            if vf:
                bounds.add(vf)
            _add_vt_next_day(vt)
    raw_hist = (sc_map or {}).get("symbol_ecosystem_history")
    if isinstance(raw_hist, dict):
        for ivs in raw_hist.values():
            for item in ivs or []:
                vf = item.get("valid_from") if isinstance(item, dict) else item[0]
                vt = item.get("valid_to") if isinstance(item, dict) else item[1]
                if vf:
                    bounds.add(str(vf)[:10])
                _add_vt_next_day(vt)
    return sorted(b for b in bounds if b)


def resolve_symbol_ecosystem(
    symbol: str,
    *,
    company_name: str = "",
    is_etf: bool = False,
    sc_map: dict[str, Any] | None = None,
    as_of_date: Any = None,
) -> tuple[str, dict[str, Any]]:
    """Resolve any US ticker (in-pool or 14,300+ out-of-pool) to PIT `(ecosystem_key, ecosystem_meta)`.

    When `as_of_date` is supplied (`<= 2023-05-31`, etc.), strictly enforces `SYMBOL_ECOSYSTEM_HISTORY`
    and `edge_valid_from` / `edge_valid_to` so post-2023 AI cross-sector bindings never leak backward.
    """
    as_of_iso = _norm_as_of_iso(as_of_date)
    ecosystems = (sc_map or {}).get("ecosystems") or ECOSYSTEM_DEFS
    sym_to_eco = (sc_map or {}).get("symbol_to_ecosystem") or _CURATED_SYMBOL_TO_ECO
    variants = _sym_variants(symbol)

    hist_eco = _resolve_symbol_history_eco(variants, as_of_iso, sc_map=sc_map)
    if hist_eco and (hist_eco in ecosystems or hist_eco in ECOSYSTEM_DEFS):
        return hist_eco, resolve_ecosystem_edges_as_of(hist_eco, as_of_date=as_of_iso, sc_map=sc_map)

    for v in variants:
        eco_key = sym_to_eco.get(v) or _CURATED_SYMBOL_TO_ECO.get(v)
        if eco_key and (eco_key in ecosystems or eco_key in ECOSYSTEM_DEFS):
            return eco_key, resolve_ecosystem_edges_as_of(eco_key, as_of_date=as_of_iso, sc_map=sc_map)

    cname = str(company_name or "").strip()
    cname_l = cname.lower()

    if is_etf or (cname and _ETF_NAME_RE.search(cname)):
        return "etf_broad_sector", resolve_ecosystem_edges_as_of("etf_broad_sector", as_of_date=as_of_iso, sc_map=sc_map)

    if cname_l:
        pre_ai_cooling = (
            as_of_iso is not None
            and as_of_iso < AI_REGIME_VALID_FROM
            and any(kw in cname_l for kw in ("cooling", "thermal", "vertiv", "hvac"))
            and not any(kw in cname_l for kw in ("utility", "utilities", "electric power"))
        )
        if pre_ai_cooling:
            return "industrial_automation", resolve_ecosystem_edges_as_of("industrial_automation", as_of_date=as_of_iso, sc_map=sc_map)
        for eco_key, kws in _KEYWORD_RULES:
            if any(kw in cname_l for kw in kws):
                if eco_key in ecosystems or eco_key in ECOSYSTEM_DEFS:
                    return eco_key, resolve_ecosystem_edges_as_of(eco_key, as_of_date=as_of_iso, sc_map=sc_map)

    fallback_key = "enterprise_saas"
    return fallback_key, resolve_ecosystem_edges_as_of(fallback_key, as_of_date=as_of_iso, sc_map=sc_map)


def build_supply_chain_map(
    *,
    pool_symbols: Sequence[str] | None = None,
    profile_path: Path | None = None,
    as_of_date: Any = None,
) -> dict[str, Any]:
    """Build canonical supply-chain graph JSON covering all pool symbols + PIT date-gated ecosystems."""
    as_of_iso = _norm_as_of_iso(as_of_date)
    profile_map: dict[str, tuple[str, bool]] = {}
    if profile_path is not None and profile_path.is_file():
        try:
            prof = pd.read_parquet(profile_path, columns=["symbol", "companyName", "isEtf"])
            for row in prof.itertuples(index=False):
                s = _norm_sym(row.symbol)
                if s:
                    profile_map[s] = (str(row.companyName or "").strip(), bool(row.isEtf) if pd.notna(row.isEtf) else False)
        except Exception:
            profile_map = {}

    ecosystems: dict[str, dict[str, Any]] = {}
    symbol_to_ecosystem: dict[str, str] = {}

    for eco_key, cfg in ECOSYSTEM_DEFS.items():
        all_nodes, vf_m, vt_m = _compile_eco_edge_tables(cfg)
        resolved_now = resolve_ecosystem_edges_as_of(eco_key, as_of_date=as_of_iso)
        eco_entry: dict[str, Any] = {
            "label": resolved_now["label"],
            "demand_focus": str(cfg["demand_focus"]),
            "ai_regime_valid_from": str(cfg.get("ai_regime_valid_from") or AI_REGIME_VALID_FROM),
            "upstream": resolved_now["upstream"],
            "downstream": resolved_now["downstream"],
            "peers": resolved_now["peers"],
            "all_upstream": all_nodes["upstream"],
            "all_downstream": all_nodes["downstream"],
            "all_peers": all_nodes["peers"],
            "edge_valid_from": {k: v for k, v in vf_m.items() if v},
            "edge_valid_to": {k: v for k, v in vt_m.items() if v},
        }
        if cfg.get("pre_ai_label"):
            eco_entry["pre_ai_label"] = str(cfg["pre_ai_label"])
        ecosystems[eco_key] = eco_entry

    # Populate symbol_to_ecosystem strictly honoring SYMBOL_ECOSYSTEM_HISTORY as of `as_of_iso`
    all_curated_syms: set[str] = set()
    for _eco_key, eco_entry in ecosystems.items():
        for s in eco_entry["peers"]:
            all_curated_syms.add(s)
    all_curated_syms.update(SYMBOL_ECOSYSTEM_HISTORY.keys())

    for s in sorted(all_curated_syms):
        if not is_edge_valid_on_date(s, as_of_iso):
            continue
        hist_ek = _resolve_symbol_history_eco([s], as_of_iso)
        if hist_ek and hist_ek in ecosystems:
            symbol_to_ecosystem[s] = hist_ek
            if s not in ecosystems[hist_ek]["peers"]:
                ecosystems[hist_ek]["peers"].append(s)
            continue
        for eco_key, eco_entry in ecosystems.items():
            if s in eco_entry["peers"]:
                symbol_to_ecosystem.setdefault(s, eco_key)
                break

    if pool_symbols is not None:
        for raw_sym in pool_symbols:
            s = _norm_sym(raw_sym)
            if not s or s in symbol_to_ecosystem:
                continue
            cname, is_etf = profile_map.get(s, ("", False))
            eco_key, _ = resolve_symbol_ecosystem(s, company_name=cname, is_etf=is_etf, as_of_date=as_of_iso)
            symbol_to_ecosystem[s] = eco_key
            if s not in ecosystems[eco_key]["peers"]:
                ecosystems[eco_key]["peers"].append(s)
            if s not in ecosystems[eco_key]["all_peers"]:
                ecosystems[eco_key]["all_peers"].append(s)

    hist_json = {
        sym: [
            {"valid_from": vf, "valid_to": vt, "ecosystem": ek}
            for vf, vt, ek in ivs
        ]
        for sym, ivs in sorted(SYMBOL_ECOSYSTEM_HISTORY.items())
    }

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ai_regime_valid_from": AI_REGIME_VALID_FROM,
        "as_of_date": as_of_iso,
        "ecosystems": ecosystems,
        "symbol_to_ecosystem": dict(sorted(symbol_to_ecosystem.items())),
        "symbol_ecosystem_history": hist_json,
    }


def _atomic_write_json(payload: dict[str, Any], path: Path) -> None:
    target = path.resolve() if path.is_symlink() else path
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    try:
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def export_supply_chain_map(
    *,
    cache_dir: Path = LEGACY_SUPERCORE_CACHE,
    hub_root: Path | None = DEFAULT_US_HUB_ROOT,
    pool_symbols: Sequence[str] | None = None,
    profile_path: Path | None = None,
) -> dict[str, Any]:
    """Build and atomically export `supercore_supply_chain_map.json` to cache, hub gold, and hub compat views."""
    cache_dir = Path(cache_dir).expanduser()
    if pool_symbols is None:
        ov_p = cache_dir / "supercore_overnight_signals.parquet"
        if ov_p.is_file():
            try:
                s_col = pd.read_parquet(ov_p, columns=["symbol"])["symbol"]
                pool_symbols = sorted({_norm_sym(s) for s in s_col.dropna().unique()})
            except Exception:
                pool_symbols = None
    if profile_path is None:
        cand_prof = cache_dir / "alphapilot_raw" / "profile_us.parquet"
        if cand_prof.is_file():
            profile_path = cand_prof

    payload = build_supply_chain_map(pool_symbols=pool_symbols, profile_path=profile_path)
    fname = "supercore_supply_chain_map.json"
    _atomic_write_json(payload, cache_dir / fname)

    if hub_root is not None:
        hub_p = Path(hub_root).expanduser()
        rel_gold = SUPERCORE_FILE_MAP.get(fname, f"gold/us_supercore/{fname}")
        gold_dst = hub_p / rel_gold
        _atomic_write_json(payload, gold_dst)
        vdir = hub_p / "views" / "us_supercore_cache"
        vdir.mkdir(parents=True, exist_ok=True)
        link = vdir / fname
        rel_link = os.path.relpath(gold_dst, vdir)
        if link.is_symlink():
            if os.readlink(link) != rel_link:
                link.unlink()
                os.symlink(rel_link, link)
        elif link.exists():
            link.unlink()
            os.symlink(rel_link, link)
        else:
            os.symlink(rel_link, link)

    return payload


def load_supply_chain_map(
    cache_dir: Path = LEGACY_SUPERCORE_CACHE,
    hub_root: Path | None = DEFAULT_US_HUB_ROOT,
) -> dict[str, Any]:
    """Load persisted `supercore_supply_chain_map.json`, falling back to in-memory curated map."""
    fname = "supercore_supply_chain_map.json"
    cands = [Path(cache_dir).expanduser() / fname]
    if hub_root is not None:
        cands.append(Path(hub_root).expanduser() / "gold" / "us_supercore" / fname)
    for p in cands:
        if p.is_file():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, dict) and "ecosystems" in data and "symbol_to_ecosystem" in data:
                    return data
            except Exception:
                continue
    return build_supply_chain_map()


if __name__ == "__main__":
    res = export_supply_chain_map()
    print(
        f"[supply_chain_graph] Exported {len(res['ecosystems'])} ecosystems, "
        f"{len(res['symbol_to_ecosystem'])} symbols."
    )
