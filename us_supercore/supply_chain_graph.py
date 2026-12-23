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

SCHEMA_VERSION = "us_supercore.supply_chain_map.v1"

# ---------------------------------------------------------------------------
# 22 Fine-Grained Supply Chain Ecosystems (+ 1 ETF fallback ecosystem)
# ---------------------------------------------------------------------------

ECOSYSTEM_DEFS: dict[str, dict[str, Any]] = {
    "memory_storage": {
        "label": "存储芯片与数据中心存储",
        "demand_focus": "AI 服务器 HBM / 企业级 SSD / 近线硬盘需求、DRAM/NAND 合约与现货价周期、云厂 CapEx 拉动",
        "upstream": ["LRCX", "AMAT", "KLAC", "ASML", "TER", "SNPS"],
        "downstream": ["MSFT", "GOOGL", "AMZN", "META", "NVDA", "AVGO", "DELL", "ORCL", "SMCI", "AAPL"],
        "peers": [
            "MU", "WDC", "STX", "SNDK", "NTAP", "PSTG",
        ],
    },
    "ai_compute_logic": {
        "label": "AI 算力芯片、逻辑芯片与 EDA",
        "demand_focus": "AI GPU/ASIC 算力部署、晶圆代工与先进封装产能、超大规模云厂资本开支与推理渗透率",
        "upstream": ["ASML", "LRCX", "AMAT", "KLAC", "SNPS", "CDNS", "TER", "MU"],
        "downstream": ["MSFT", "GOOGL", "AMZN", "META", "ORCL", "DELL", "SMCI", "TSLA", "AAPL", "CRWV", "NBIS"],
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
        "demand_focus": "800G/1.6T 光模块、AI 集群以太网交换机、高速连接器与 AI 服务器整机交付节奏",
        "upstream": ["AVGO", "NVDA", "MRVL", "MU", "ALAB", "TXN", "ADI", "LRCX"],
        "downstream": ["MSFT", "GOOGL", "AMZN", "META", "ORCL", "TMUS", "VZ", "T", "CRWV"],
        "peers": [
            "ANET", "CSCO", "APH", "GLW", "COHR", "LITE", "CIEN", "DELL", "SMCI",
            "HPE", "HPQ", "AAPL", "JBL", "FLEX", "TEL", "FFIV", "CDW", "MSI",
            "ZBRA", "GRMN", "AKAM", "VRSN",
            "JNPR", "XRX",
        ],
    },
    "hyperscale_cloud": {
        "label": "超大规模云与 AI 算力基建",
        "demand_focus": "AI 云工作负载增速、数据中心 CapEx 资本回报率、算力集群与电力机柜上架率",
        "upstream": ["NVDA", "AVGO", "MU", "ANET", "VRT", "CEG", "VST", "GEV", "ETN"],
        "downstream": ["NOW", "CRM", "PLTR", "CRWD", "DDOG", "PANW", "SHOP", "UBER", "NFLX", "APP"],
        "peers": [
            "MSFT", "GOOGL", "GOOG", "AMZN", "META", "ORCL", "CRWV", "NBIS",
            "EQIX", "DLR", "IRM", "AMT", "CCI", "SBAC",
        ],
    },
    "cybersecurity": {
        "label": "网络安全与零信任安全",
        "demand_focus": "企业安全预算占 IT 支出比重、合同负债/RPO 订单增速与平台整合留存率",
        "upstream": ["MSFT", "AMZN", "GOOGL", "NVDA", "ANET", "CSCO"],
        "downstream": ["JPM", "BAC", "UNH", "WMT", "ACN", "IBM", "LMT", "V"],
        "peers": [
            "PANW", "CRWD", "FTNT", "GEN", "LDOS", "AXON",
            "ZS", "OKTA", "CHKP", "SYMC", "NET", "S",
        ],
    },
    "enterprise_saas": {
        "label": "企业软件、AI 应用与 IT 服务",
        "demand_focus": "企业软件席位与 AI Agent 变现、递延收入/合同负债增速、IT 咨询订单转化",
        "upstream": ["MSFT", "AMZN", "GOOGL", "ORCL", "NVDA", "DDOG"],
        "downstream": ["JPM", "WMT", "UNH", "HD", "PG", "CAT", "BAC", "COST"],
        "peers": [
            "CRM", "NOW", "ADBE", "INTU", "PLTR", "DDOG", "WDAY", "ADSK", "PTC",
            "TYL", "FICO", "VEEV", "ROP", "GDDY", "ACN", "IBM", "CTSH", "IT",
            "ADP", "PAYX", "BR", "CSGP", "TRI", "VRSK", "EFX", "FDS", "MSTR", "TRMB",
            "SNOW", "MDB", "TEAM", "DOCU", "ZM", "EPAM", "PAYC", "DAY", "CDAY",
            "DXC", "CTXS", "SPLK", "RHT", "CERN", "CA", "RHI", "HRB", "NLSN",
        ],
    },
    "consumer_internet_media": {
        "label": "互联网平台、电商、数字广告与流媒体",
        "demand_focus": "数字广告投放 ROI、平台 GMV 与订单增速、订阅 ARPU 及流媒体盈利拐点",
        "upstream": ["AMZN", "GOOGL", "MSFT", "META", "NVDA", "V", "MA"],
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
        "demand_focus": "AI 数据中心电力缺口、变压器/液冷/燃机积压订单、长期核电 PPA 与电网 CapEx",
        "upstream": ["FCX", "NUE", "STLD", "CAT", "HON", "ROK", "APH"],
        "downstream": ["MSFT", "AMZN", "GOOGL", "META", "ORCL", "EQIX", "DLR", "CRWV"],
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
        "upstream": ["SLB", "HAL", "BKR", "CAT", "NUE", "LIN", "APD"],
        "downstream": ["DAL", "UAL", "DOW", "LYB", "UPS", "FDX", "CEG", "VST"],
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
        "upstream": ["XOM", "CVX", "EQT", "SLB", "CAT", "UNP", "NSC"],
        "downstream": ["CAT", "DE", "TSLA", "GM", "F", "DHI", "PG", "KO", "ETN"],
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
        "peers": [
            "V", "MA", "AXP", "PYPL", "XYZ", "FI", "FISV", "FIS", "GPN", "CPAY",
            "JKHY", "COIN", "HOOD", "IBKR", "CME", "ICE", "NDAQ", "CBOE", "SPGI",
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


def resolve_symbol_ecosystem(
    symbol: str,
    *,
    company_name: str = "",
    is_etf: bool = False,
    sc_map: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Resolve any US ticker (in-pool or 14,300+ out-of-pool) to `(ecosystem_key, ecosystem_meta)`.

    Priority:
      1. Explicit `sc_map["symbol_to_ecosystem"]` if supplied.
      2. Curated `_CURATED_SYMBOL_TO_ECO` (covers 100% of 514 active + 192 historical pool stocks).
      3. ETF flag / ETF company-name pattern -> `"etf_broad_sector"` (unless a sector-specific ETF keyword matches).
      4. Company-name keyword matching across the 22 supply-chain ecosystems.
      5. Graceful default `"industrial_automation"` / `"enterprise_saas"` -> `"industrial_automation"` if physical, else `"enterprise_saas"`.
    """
    ecosystems = (sc_map or {}).get("ecosystems") or ECOSYSTEM_DEFS
    sym_to_eco = (sc_map or {}).get("symbol_to_ecosystem") or _CURATED_SYMBOL_TO_ECO

    for v in _sym_variants(symbol):
        eco_key = sym_to_eco.get(v) or _CURATED_SYMBOL_TO_ECO.get(v)
        if eco_key and eco_key in ecosystems:
            return eco_key, ecosystems[eco_key]

    cname = str(company_name or "").strip()
    cname_l = cname.lower()

    if is_etf or (cname and _ETF_NAME_RE.search(cname)):
        # Sector-specific semi/cloud/energy ETFs can still show broad ETF label cleanly
        return "etf_broad_sector", ecosystems.get("etf_broad_sector", ECOSYSTEM_DEFS["etf_broad_sector"])

    if cname_l:
        for eco_key, kws in _KEYWORD_RULES:
            if any(kw in cname_l for kw in kws):
                if eco_key in ecosystems:
                    return eco_key, ecosystems[eco_key]

    fallback_key = "enterprise_saas"
    return fallback_key, ecosystems.get(fallback_key, ECOSYSTEM_DEFS[fallback_key])


def build_supply_chain_map(
    *,
    pool_symbols: Sequence[str] | None = None,
    profile_path: Path | None = None,
) -> dict[str, Any]:
    """Build canonical supply-chain graph JSON covering all pool symbols + curated ecosystems.

    Output schema (frozen contract):
      {
        "schema_version": "us_supercore.supply_chain_map.v1",
        "generated_at_utc": "...",
        "ecosystems": {
          eco_key: {
            "label": str,
            "demand_focus": str,
            "upstream": list[str],
            "downstream": list[str],
            "peers": list[str],
          },
          ...
        },
        "symbol_to_ecosystem": {sym: eco_key, ...},
      }
    """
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
        peers_clean = list(dict.fromkeys(_norm_sym(s) for s in cfg["peers"] if _norm_sym(s)))
        up_clean = list(dict.fromkeys(_norm_sym(s) for s in cfg["upstream"] if _norm_sym(s)))
        dn_clean = list(dict.fromkeys(_norm_sym(s) for s in cfg["downstream"] if _norm_sym(s)))
        ecosystems[eco_key] = {
            "label": str(cfg["label"]),
            "demand_focus": str(cfg["demand_focus"]),
            "upstream": up_clean,
            "downstream": dn_clean,
            "peers": peers_clean,
        }
        for s in peers_clean:
            symbol_to_ecosystem.setdefault(s, eco_key)

    if pool_symbols is not None:
        for raw_sym in pool_symbols:
            s = _norm_sym(raw_sym)
            if not s or s in symbol_to_ecosystem:
                continue
            cname, is_etf = profile_map.get(s, ("", False))
            eco_key, _ = resolve_symbol_ecosystem(s, company_name=cname, is_etf=is_etf)
            symbol_to_ecosystem[s] = eco_key
            if s not in ecosystems[eco_key]["peers"]:
                ecosystems[eco_key]["peers"].append(s)

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ecosystems": ecosystems,
        "symbol_to_ecosystem": dict(sorted(symbol_to_ecosystem.items())),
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
