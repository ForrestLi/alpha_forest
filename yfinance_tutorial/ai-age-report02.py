"""
AI时代宏观驱动型投资分析系统V2.0 - 完整版
=======================================
核心功能：
1. 宏观趋势映射（日本化、K型社会、AI贫富分化、自动化替代、能源约束）
2. 行业专用估值模型（含网络效应量化）
3. 能源效率与电力需求分析
4. 自动化替代风险评估
5. 地缘政治风险溢价
6. 多场景（悲观/中性/乐观）估值分析
7. 周期性+结构性趋势双重分析
=======================================
寻找"长长的坡，厚厚的雪"投资机会
"""

import os
import json
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional, Tuple
from scipy.stats import percentileofscore
import warnings
from dataclasses import dataclass
from enum import Enum

warnings.filterwarnings('ignore')


# ==============================
# 数据类定义
# ==============================

@dataclass
class EnergyMetrics:
    """能源效率指标"""
    power_intensity_kwh_per_million: float  # 每百万收入耗电量（kWh）
    data_center_pue: Optional[float]  # 数据中心能效比
    renewable_energy_ratio: float  # 可再生能源占比
    energy_cost_per_revenue: float  # 能源成本占收入比例


@dataclass
class AutomationRisk:
    """自动化替代风险"""
    automation_risk_score: float  # 0-1，越高越可能被替代
    job_categories_at_risk: List[str]  # 可能被替代的岗位类型
    timeline_years: float  # 替代时间线（年）
    adaptation_capability: float  # 适应能力评分


@dataclass
class NetworkEffects:
    """网络效应指标"""
    metcalfe_value: float  # 梅特卡夫定律估算价值
    engagement_rate: float  # 用户参与度
    cross_side_effects: float  # 跨边网络效应强度
    switching_costs: float  # 用户转换成本


# ==============================
# 配置 & 股票列表（完整版）
# ==============================

class Config:
    # AI时代关键赛道股票列表（分赛道）
    STOCK_LIST = {
        # 1. AI基础设施
        'AI_Infrastructure': [
            'NVDA', 'AMD', 'AVGO', 'TSM', 'ASML', 'MU', 'AMAT', 'LRCX', 'KLAC', 'INTC',
            '300750.SZ',  # 宁德时代（能源存储）
            '002475.SZ',  # 立讯精密
            '300136.SZ',  # 信维通信
            '300124.SZ',  # 汇川技术
            '300415.SZ',  # 中科创达
            '300760.SS',  # 迈瑞医疗（医疗AI设备）
            '300979.SZ',  # 亿纬锂能
            '002415.SS',  # 海康威视
            '002415.SZ',  # 海康威视
            '002027.SZ',  # 分众传媒
            '002605.SZ',  # 姚记科技
            'CDNS',  # Cadence Design Systems
            'APH',  # Amphenol
            'TER',  # Teradyne
            'AMAT',  # Applied Materials
            'HON',  # Honeywell
            'FDS',  # FactSet
            'EFX',  # Equifax
            'RSG',  # Republic Services
            '300638.SZ',  # 广和通
            '603119.SS',  # 容百科技
            '603283.SS',  # 赛腾股份
            '001311.SZ',  # 多氟多
            '002847.SZ',  # 盐津铺子（食品AI生产）
            '603173.SS',  # 圣湘生物
            '1161.HK',  # 奥星生命科技
            'AVY',  # Avery Dennison
            'FAST',  # Fastenal
            'HUBB',  # Hubbell
            'PKG',  # Packaging Corp
            'CPRT',  # Copart
            'MKTX',  # MarketAxess
            'VLTO',  # Veralto
            'CHTR',  # Charter Communications
        ],

        # 2. 能源与电力
        'Energy_Power': [
            'NEE', 'DUK', 'SO', 'D', 'AEP',  # 美国电力公司
            '601012.SS',  # 隆基绿能
            '300274.SZ',  # 阳光电源
            '002129.SZ',  # 中环股份
            '601877.SS',  # 正泰电器
            '300014.SZ',  # 亿纬锂能
            '600459.SS',  # 贵研铂业（氢能源催化剂）
            '600598.SS',  # 北大荒（农业+新能源）
            '601611.SS',  # 中国核建
            '000937.SZ',  # 冀中能源
            '1811.HK',  # 中广核电力
            '600188.SS',  # 兖矿能源
            '1171.HK',  # 兖矿能源(H)
            '1585.HK',  # 雅迪控股（电动车）
            '9992.HK',  # 泡泡玛特（消费+ESG）
            '600096.SS',  # 云天化
            '000933.SZ',  # 神火股份
            '600961.SS',  # 株冶集团
            '000707.SZ',  # 双环科技
            '2367.HK',  # 巨涛海洋石油服务
            '601058.SS',  # 赛轮轮胎（绿色轮胎）
            '1283.HK',  # 高鹏矿业
            '1044.HK',  # 恒安国际（绿色制造）
            '000807.SZ',  # 云铝股份
            '601089.SS',  # 特变电工
            '601899.SS',  # 紫金矿业
            '2899.HK',  # 紫金矿业(H)
            '1681.HK',  # 中滔环保
            '001337.SZ',  # 四川成渝
            '0836.HK',  # 华润电力
        ],

        # 3. 数据经济与互联网
        'Data_Economy': [
            'MSFT', 'GOOGL', 'AMZN', 'META', 'CRM', 'SNOW', 'DDOG', 'NET',
            '0700.HK',  # 腾讯
            'BABA', 'PDD', 'JD', 'BIDU',
            '3690.HK',  # 美团
            '9988.HK',  # 阿里巴巴
            '600887.SS',  # 伊利股份（数字化供应链）
            '1277.HK',  # 汇森家居
            '6668.HK',  # 星盛商业
            '9888.HK',  # 百度
            '1730.HK',  # 巨星医疗
            '0322.HK',  # 康师傅
            '1428.HK',  # 耀才证券金融
            '1692.HK',  # 翰森制药
            '1969.HK',  # 中国春来
            '2360.HK',  # 优品360
            '2442.HK',  # 恒新丰控股
            '2318.HK',  # 中国平安（金融科技）
            '3880.HK',  # 龙辉国际控股
            '3998.HK',  # 波司登（数字化零售）
            '6626.HK',  # 湾区发展
            '1209.HK',  # 华润万象生活
            '2602.HK',  # 万物云
            '9896.HK',  # 思派健康
            '9930.HK',  # 始祖鸟
            '0151.HK',  # 中国旺旺
            '1050.HK',  # 阿里健康
            '2165.HK',  # 润歌互动
            '0921.HK',  # 海信家电
            '0669.HK',  # 创科实业
            '9618.HK',  # 京东集团
            'VIPS',  # 唯品会
            'RLX',  # 雾芯科技
            'XPEV',  # 小鹏汽车（智能汽车数据）
            'MNSO',  # 名创优品
            '1810.HK',  # 小米集团
            'IPG',  # Interpublic Group
            'OMC',  # Omnicom Group
            'NFLX',  # Netflix
            'BR',  # Broadridge Financial
            'MMC',  # Marsh & McLennan
            'DG',  # Dollar General
            'DFS',  # Discover Financial
            'TGT',  # Target
            'CTAS',  # Cintas
            'BX',  # Blackstone
            'PSA',  # Public Storage
            'ZTS',  # Zoetis
            'GWW',  # W.W. Grainger
            'AMP',  # Ameriprise Financial
            'IDXX',  # IDEXX Laboratories
            'WAT',  # Waters Corporation
            'DVA',  # DaVita
            'VRSK',  # Verisk Analytics
            '603082.SS',  # 剑桥科技
            '600132.SS',  # 重庆啤酒（数字化营销）
            '600779.SS',  # 水井坊
            'ALLE',  # Allegion
            'HSY',  # Hershey
            'PEP',  # PepsiCo
            'UPS',  # UPS
            'SPG',  # Simon Property Group
            '000921.SZ',  # 海信家电
            '002266.SZ',  # 浙富控股
            '002959.SZ',  # 小熊电器
            '600729.SS',  # 重庆百货
            '603043.SS',  # 广州酒家
            '603193.SS',  # 润都股份
            '2669.HK',  # 中海物业
            '3306.HK',  # 江南布衣
        ],

        # 4. 生物科技与长寿经济
        'Biotech_Longevity': [
            'LLY', 'NVO', 'REGN', 'VRTX', 'MRNA', 'BNTX', 'CRSP', 'EDIT',
            '600276.SS',  # 恒瑞医药
            '603259.SS',  # 药明康德
            '300015.SZ',  # 爱尔眼科
            '000538.SZ',  # 云南白药
            '0168.HK',  # 青岛啤酒（健康饮品）
            '1579.HK',  # 颐海国际（健康食品）
            '6690.HK',  # 海尔智家（健康家电）
            'DIDIY',  # 滴滴（健康出行生态）
            '002043.SZ',  # 兔宝宝（健康家居）
            '000895.SZ',  # 双汇发展（健康食品）
            '600820.SS',  # 隧道股份（健康基建）
            'MGM',  # MGM Resorts
            'PHM',  # PulteGroup
            '0303.HK',  # 伟易达
            '600519.SS',  # 贵州茅台（高端健康消费）
            '000858.SZ',  # 五粮液
            '002032.SZ',  # 苏泊尔（健康厨电）
            'EMR',  # Emerson Electric
            'K',  # Kellogg
            '3658.HK',  # 新秀丽（健康旅行）
            'TPR',  # Tapestry
            'ROL',  # Rollins
            'CHRW',  # C.H. Robinson
            'AMT',  # American Tower
            'UNP',  # Union Pacific
            'SHW',  # Sherwin-Williams
            'CL',  # Colgate-Palmolive
            'AMGN',  # Amgen
            'AAPL',  # Apple（健康设备）
            '0331.HK',  # 丰盛生活服务
            '2373.HK',  # 美丽华酒店
            '1523.HK',  # 圆通速递国际
            '002372.SZ',  # 伟星新材（健康建材）
            '002555.SZ',  # 三七互娱（健康娱乐）
            '002648.SZ',  # 卫星化学
            '002833.SZ',  # 弘亚数控
            '002884.SS',  # 凌霄泵业
            '600803.SS',  # 新奥股份
            '601100.SS',  # 恒立液压
            '601882.SS',  # 海天精工
            '603195.SS',  # 公牛集团
            '603279.SS',  # 景津装备
            '603288.SS',  # 海天味业
            '603444.SS',  # 吉比特
            '603565.SS',  # 中谷物流
            '603568.SS',  # 伟明环保
        ],

        # 5. 高端消费（K型社会受益）
        'Premium_Consumption': [
            'LVMUY', 'KERING', 'EL', 'PG', 'UL', 'NKE', 'LULU',
            '600519.SS',  # 贵州茅台
            '000858.SZ',  # 五粮液
            '600809.SS',  # 山西汾酒
            '300144.SZ',  # 宋城演艺
            'MO',  # Altria（烟草高端化）
            'VIRT',  # Virtu Financial（高端金融服务）
            'HII',  # Huntington Ingalls Industries
            'GWW',  # W.W. Grainger（工业高端分销）
            'SPG',  # Simon Property Group（高端零售地产）
            'IDXX',  # IDEXX Laboratories（高端宠物医疗）
            'WAT',  # Waters Corporation（高端分析仪器）
            'AMGN',  # Amgen（高端生物药）
            'AAPL',  # Apple（高端电子产品）
            'CL',  # Colgate-Palmolive（高端日化）
            '603082.SS',  # 剑桥科技（高端通信设备）
            '600132.SS',  # 重庆啤酒（高端啤酒）
            '600779.SS',  # 水井坊（高端白酒）
            'ALLE',  # Allegion（高端安防）
            'HSY',  # Hershey（高端巧克力）
            'PEP',  # PepsiCo（高端饮品）
            'UPS',  # UPS（高端物流）
            '002266.SZ',  # 浙富控股（高端装备）
            '002959.SZ',  # 小熊电器（高端小家电）
            '600729.SS',  # 重庆百货（高端零售）
            '603043.SS',  # 广州酒家（高端餐饮）
            '603193.SS',  # 润都股份（高端医药）
            '2669.HK',  # 中海物业（高端物业服务）
            '3306.HK',  # 江南布衣（高端服装）
        ],

        # 6. 自动化与机器人
        'Automation_Robotics': [
            'ISRG', 'ZBRA', 'ROK', 'AME', 'ETN', 'EMR',
            '300024.SZ',  # 机器人
            '002008.SZ',  # 大族激光
            '300124.SZ',  # 汇川技术
            '603338.SS',  # 浙江鼎力
            '600459.SS',  # 贵研铂业（自动化材料）
            '601611.SS',  # 中国核建（自动化建造）
            '002043.SZ',  # 兔宝宝（自动化生产）
            '000661.SZ',  # 长春高新（自动化制药）
            '002475.SZ',  # 立讯精密（自动化制造）
            '002555.SZ',  # 三七互娱（自动化游戏开发）
            '002648.SZ',  # 卫星化学（自动化化工）
            '002833.SZ',  # 弘亚数控（自动化机床）
            '002884.SS',  # 凌霄泵业（自动化流体设备）
            '600803.SS',  # 新奥股份（自动化能源）
            '601100.SS',  # 恒立液压（自动化液压）
            '601882.SS',  # 海天精工（自动化机床）
            '603195.SS',  # 公牛集团（自动化电气）
            '603279.SS',  # 景津装备（自动化环保设备）
            '603444.SS',  # 吉比特（自动化游戏运营）
            '603565.SS',  # 中谷物流（自动化物流）
            '603568.SS',  # 伟明环保（自动化环保）
            'DOV',  # Dover（自动化设备）
            '002677.SZ',  # 浙江美大（自动化厨电）
            'URI',  # United Rentals（自动化租赁设备）
            'TT',  # Trane Technologies（自动化HVAC）
            '603325.SS',  # 福达股份（自动化汽车零部件）
            '000921.SZ',  # 海信家电（自动化家电）
            '603119.SS',  # 容百科技（自动化材料）
            '603283.SS',  # 赛腾股份（自动化设备）
            '001311.SZ',  # 多氟多（自动化化工）
            'PH',  # Parker Hannifin（自动化控制）
            'KR',  # Kroger（自动化零售）
            'MKTX',  # MarketAxess（自动化交易）
            'PKG',  # Packaging Corp（自动化包装）
            'CPRT',  # Copart（自动化二手车拍卖）
            '2276.HK',  # 药明生物（自动化生物药生产）
            'HUBB',  # Hubbell（自动化电气设备）
            '603173.SS',  # 圣湘生物（自动化检测）
            '001337.SZ',  # 四川成渝（自动化交通）
            '002847.SZ',  # 盐津铺子（自动化食品生产）
            'AVY',  # Avery Dennison（自动化标签）
            'FAST',  # Fastenal（自动化分销）
            '2669.HK',  # 中海物业（自动化物业管理）
        ],

        # 7. 金融与地产（K型社会分化）
        'Finance_RealEstate': [
            'JPM', 'BAC', 'WFC', 'GS', 'MS',
            '2318.HK',  # 中国平安
            '0322.HK',  # 康师傅控股
            '3880.HK',  # 龙辉国际控股
            '3998.HK',  # 波司登
            '1428.HK',  # 耀才证券金融
            '1692.HK',  # 翰森制药
            '1969.HK',  # 中国春来
            '2360.HK',  # 优品360
            '2442.HK',  # 恒新丰控股
            '6626.HK',  # 湾区发展
            '1209.HK',  # 华润万象生活
            '2602.HK',  # 万物云
            '9896.HK',  # 思派健康
            '9930.HK',  # 始祖鸟
            '0151.HK',  # 中国旺旺
            '1050.HK',  # 阿里健康
            '2165.HK',  # 润歌互动
            '0921.HK',  # 海信家电
            '0669.HK',  # 创科实业
            '000998.SZ',  # 隆平高科
            'VIPS',  # 唯品会
            'RLX',  # 雾芯科技
            'MNSO',  # 名创优品
            'IPG',  # Interpublic Group
            'OMC',  # Omnicom Group
            'BR',  # Broadridge Financial
            'MMC',  # Marsh & McLennan
            'DG',  # Dollar General
            'DFS',  # Discover Financial
            'TGT',  # Target
            'CTAS',  # Cintas
            'BX',  # Blackstone
            'PSA',  # Public Storage
            'GWW',  # W.W. Grainger
            'AMP',  # Ameriprise Financial
            'SPG',  # Simon Property Group
            '2373.HK',  # 美丽华酒店
            '1523.HK',  # 圆通速递国际
            '002372.SZ',  # 伟星新材
            '002555.SZ',  # 三七互娱
            '002648.SZ',  # 卫星化学
            '002833.SZ',  # 弘亚数控
            '002884.SS',  # 凌霄泵业
            '600803.SS',  # 新奥股份
            '601100.SS',  # 恒立液压
            '601882.SS',  # 海天精工
            '603195.SS',  # 公牛集团
            '603279.SS',  # 景津装备
            '603288.SS',  # 海天味业
            '603444.SS',  # 吉比特
            '603565.SS',  # 中谷物流
            '603568.SS',  # 伟明环保
        ]
    }

    # 完整的股票列表（合并所有赛道）
    ALL_STOCKS = []
    for category in STOCK_LIST.values():
        ALL_STOCKS.extend(category)

    # 去除重复的股票代码
    ALL_STOCKS = list(dict.fromkeys(ALL_STOCKS))

    # 添加额外的配置
    REPORT_DIR = './reports_ai_era'
    REPORT_NAME = 'ai_era_investment_analysis'
    os.makedirs(REPORT_DIR, exist_ok=True)

    # 新能源参数
    ENERGY_PARAMS = {
        'average_electricity_price_usd_per_kwh': 0.12,
        'data_center_pue_industry_avg': 1.5,
        'renewable_target_2030': 0.5,
        'carbon_price_2030_usd_per_ton': 100,
        'ai_compute_growth_rate': 0.35,  # AI算力年增长率
        'ev_adoption_rate_2030': 0.4,  # 2030年电动车渗透率
    }

    # 宏观场景参数
    MACRO_SCENARIOS = {
        'pessimistic': {
            'growth_multiplier': 0.7,
            'discount_rate_adjustment': 1.2,
            'risk_premium': 0.03,
            'energy_price_growth': 0.05,
        },
        'neutral': {
            'growth_multiplier': 1.0,
            'discount_rate_adjustment': 1.0,
            'risk_premium': 0.02,
            'energy_price_growth': 0.03,
        },
        'optimistic': {
            'growth_multiplier': 1.3,
            'discount_rate_adjustment': 0.9,
            'risk_premium': 0.01,
            'energy_price_growth': 0.02,
        }
    }


# ==============================
# 宏观趋势分类器
# ==============================

class MacroTrendClassifier:
    """宏观趋势分类器 - 识别长期结构性趋势"""

    @staticmethod
    def classify_trend_exposure(ticker_info: Dict) -> Dict[str, float]:
        """分类公司对各类宏观趋势的暴露度"""
        sector = ticker_info.get('sector', '').lower()
        industry = ticker_info.get('industry', '').lower()
        long_name = ticker_info.get('longName', '').lower()

        exposures = {
            'ai_acceleration': 0.0,  # AI加速趋势
            'energy_transition': 0.0,  # 能源转型
            'k_society': 0.0,  # K型社会
            'automation_substitution': 0.0,  # 自动化替代
            'aging_population': 0.0,  # 人口老龄化
            'geopolitical_risk': 0.0,  # 地缘政治风险
        }

        # 1. AI加速趋势
        ai_keywords = [
            'semiconductor', 'software', 'cloud', 'ai', 'artificial intelligence',
            'machine learning', 'data center', 'chip', 'processor',
            '半导体', '芯片', '软件', '云计算', '人工智能'
        ]

        for keyword in ai_keywords:
            if (keyword in sector or keyword in industry or keyword in long_name):
                exposures['ai_acceleration'] += 0.3

        # 2. 能源转型
        energy_keywords = [
            'renewable', 'solar', 'wind', 'battery', 'energy storage',
            'electric vehicle', 'ev', 'power', 'utility', 'grid',
            '新能源', '光伏', '风电', '储能', '电池', '电力'
        ]

        for keyword in energy_keywords:
            if (keyword in sector or keyword in industry or keyword in long_name):
                exposures['energy_transition'] += 0.25

        # 3. K型社会（高端消费 vs 平价消费）
        premium_keywords = [
            'luxury', 'premium', '高端', '茅台', '五粮液', '奢侈',
            'designer', 'haute couture', 'fine', 'artisanal'
        ]

        discount_keywords = [
            'discount', 'value', 'budget', 'mass market', '平价',
            '廉价', '经济型', '大众市场'
        ]

        for keyword in premium_keywords:
            if (keyword in sector or keyword in industry or keyword in long_name):
                exposures['k_society'] += 0.4  # 高端消费受益

        for keyword in discount_keywords:
            if (keyword in sector or keyword in industry or keyword in long_name):
                exposures['k_society'] -= 0.3  # 平价消费受压

        # 4. 自动化替代
        automation_risk_keywords = [
            'manufacturing', 'assembly', 'call center', 'customer service',
            'retail cashier', 'driver', 'trucking', 'logistics',
            '制造业', '装配', '客服', '零售收银', '司机', '物流'
        ]

        for keyword in automation_risk_keywords:
            if (keyword in sector or keyword in industry or keyword in long_name):
                exposures['automation_substitution'] += 0.35

        # 5. 人口老龄化
        aging_benefit_keywords = [
            'healthcare', 'medical', 'pharmaceutical', 'biotech',
            'retirement', 'senior living', 'nursing',
            '医疗', '医药', '生物', '养老', '护理'
        ]

        for keyword in aging_benefit_keywords:
            if (keyword in sector or keyword in industry or keyword in long_name):
                exposures['aging_population'] += 0.3

        # 6. 地缘政治风险
        geopolitical_risk_keywords = [
            'semiconductor', 'chip', 'critical mineral', 'rare earth',
            'defense', 'aerospace', 'telecom', '5g',
            '半导体', '芯片', '稀土', '国防', '航天', '通信'
        ]

        for keyword in geopolitical_risk_keywords:
            if (keyword in sector or keyword in industry or keyword in long_name):
                exposures['geopolitical_risk'] += 0.4

        # 归一化到0-1范围
        for key in exposures:
            exposures[key] = max(0.0, min(1.0, exposures[key]))

        return exposures

    @staticmethod
    def get_trend_investment_thesis(trend_exposures: Dict[str, float]) -> List[str]:
        """生成投资主题分析"""
        thesis = []

        if trend_exposures['ai_acceleration'] > 0.6:
            thesis.append("🚀 AI高暴露度：受益于算力需求增长和算法进步")

        if trend_exposures['energy_transition'] > 0.6:
            thesis.append("⚡ 能源转型核心：电力需求刚性增长，可再生能源占比提升")

        if trend_exposures['k_society'] > 0.3:
            thesis.append("💰 K型社会受益者：高端消费抗周期能力强")
        elif trend_exposures['k_society'] < -0.2:
            thesis.append("⚠️ K型社会受压：平价消费面临价格压力")

        if trend_exposures['automation_substitution'] > 0.5:
            thesis.append("🤖 自动化替代高风险：商业模式面临结构性挑战")

        if trend_exposures['aging_population'] > 0.4:
            thesis.append("👵 老龄化受益：医疗健康需求长期增长")

        if trend_exposures['geopolitical_risk'] > 0.5:
            thesis.append("🌍 地缘政治高敏感：供应链或受政策影响")

        if not thesis:
            thesis.append("📊 宏观趋势暴露度中性")

        return thesis


# ==============================
# 能源效率分析器
# ==============================

class EnergyEfficiencyAnalyzer:
    """能源效率与电力需求分析"""

    # 行业基准能源强度（kWh/百万美元收入）
    INDUSTRY_ENERGY_INTENSITY = {
        'Data Centers': 50000,  # 数据中心：高能耗
        'Semiconductor': 35000,  # 半导体制造
        'Manufacturing': 20000,  # 传统制造业
        'Cloud Computing': 8000,  # 云计算（软件）
        'Software': 2000,  # 纯软件
        'Internet Services': 5000,  # 互联网服务
        'Biotech': 8000,  # 生物科技
        'Healthcare': 3000,  # 医疗服务
        'Finance': 1000,  # 金融
        'Retail': 4000,  # 零售
        'default': 10000,
    }

    @staticmethod
    def estimate_energy_metrics(ticker_info: Dict) -> EnergyMetrics:
        """估算能源指标"""
        sector = ticker_info.get('sector', 'default')
        industry = ticker_info.get('industry', '')
        revenue = ticker_info.get('totalRevenue', 0)

        # 1. 确定能源强度
        base_intensity = EnergyEfficiencyAnalyzer.INDUSTRY_ENERGY_INTENSITY.get(
            sector, EnergyEfficiencyAnalyzer.INDUSTRY_ENERGY_INTENSITY['default']
        )

        # 根据具体业务调整
        business_adjustment = 1.0
        business_desc = f"{sector} {industry} {ticker_info.get('longName', '')}".lower()

        if any(kw in business_desc for kw in ['data center', '数据中心', 'server']):
            business_adjustment = 1.5
        elif any(kw in business_desc for kw in ['renewable', '新能源', 'solar', 'wind']):
            business_adjustment = 0.3  # 新能源公司自身能耗低
        elif any(kw in business_desc for kw in ['software', 'saas', 'cloud']):
            business_adjustment = 0.4

        power_intensity = base_intensity * business_adjustment

        # 2. 估算数据中心PUE（如果能耗高）
        data_center_pue = None
        if power_intensity > 20000:
            # 行业平均水平1.5，领先公司可达1.2
            data_center_pue = 1.5
            if any(kw in business_desc for kw in ['google', 'microsoft', 'amazon', '腾讯', '阿里']):
                data_center_pue = 1.2  # 科技巨头能效更高

        # 3. 可再生能源比例估算
        renewable_ratio = 0.2  # 行业平均20%
        if any(kw in business_desc for kw in ['renewable', '新能源', 'green']):
            renewable_ratio = 0.8
        elif any(kw in business_desc for kw in ['tech', 'software', '互联网']):
            renewable_ratio = 0.4  # 科技公司更注重绿色能源

        # 4. 能源成本占收入比例
        energy_cost_ratio = (power_intensity * Config.ENERGY_PARAMS['average_electricity_price_usd_per_kwh']) / 1e6

        return EnergyMetrics(
            power_intensity_kwh_per_million=power_intensity,
            data_center_pue=data_center_pue,
            renewable_energy_ratio=renewable_ratio,
            energy_cost_per_revenue=energy_cost_ratio
        )

    @staticmethod
    def calculate_future_energy_cost(metrics: EnergyMetrics, revenue_growth: float = 0.1) -> Dict[str, float]:
        """计算未来能源成本（考虑电价上涨和碳成本）"""
        # 基础假设
        current_revenue = 1e6  # 基准100万美元收入
        current_energy_cost = metrics.power_intensity_kwh_per_million * Config.ENERGY_PARAMS[
            'average_electricity_price_usd_per_kwh']

        # 未来假设（2030年）
        electricity_price_2030 = Config.ENERGY_PARAMS['average_electricity_price_usd_per_kwh'] * 1.3  # 电价上涨30%
        carbon_cost_2030 = Config.ENERGY_PARAMS['carbon_price_2030_usd_per_ton']

        # 碳排放强度估算（假设每kWh电力产生0.5kg CO2）
        carbon_intensity_kg_per_kwh = 0.5
        non_renewable_ratio = 1 - metrics.renewable_energy_ratio

        # 2030年能源成本
        future_energy_cost = (
                metrics.power_intensity_kwh_per_million * electricity_price_2030 +
                metrics.power_intensity_kwh_per_million * non_renewable_ratio * carbon_intensity_kg_per_kwh * carbon_cost_2030 / 1000
        )

        # 能源成本增长率
        energy_cost_growth = (future_energy_cost / current_energy_cost) ** (1 / 7) - 1  # 7年到2030

        return {
            'current_energy_cost_per_million': current_energy_cost,
            'future_energy_cost_per_million_2030': future_energy_cost,
            'energy_cost_growth_rate': energy_cost_growth,
            'energy_cost_gap_vs_revenue': energy_cost_growth - revenue_growth,
            'renewable_advantage_pct': metrics.renewable_energy_ratio * 0.3  # 可再生能源带来的成本优势
        }


# ==============================
# 自动化替代风险评估
# ==============================

class AutomationRiskAssessor:
    """自动化替代风险评估"""

    # 岗位自动化风险评估（0-1，越高越可能被替代）
    JOB_AUTOMATION_RISK = {
        '客服/呼叫中心': 0.85,
        '数据录入': 0.90,
        '制造业装配': 0.75,
        '零售收银': 0.80,
        '卡车司机': 0.70,
        '会计记账': 0.65,
        '基础分析': 0.60,
        '医疗影像诊断': 0.55,
        '律师助理': 0.50,
        '创意写作': 0.30,
        '战略管理': 0.20,
        '研发科学家': 0.15,
    }

    @staticmethod
    def assess_automation_risk(ticker_info: Dict) -> AutomationRisk:
        """评估公司面临的自动化替代风险"""
        sector = ticker_info.get('sector', '').lower()
        industry = ticker_info.get('industry', '').lower()
        employee_count = ticker_info.get('fullTimeEmployees', 1000)

        # 基础风险评估
        base_risk_score = 0.3  # 默认风险

        # 行业风险加成
        sector_risks = {
            'manufacturing': 0.4,
            'retail': 0.35,
            'transportation': 0.3,
            'financial services': 0.25,
            'technology': 0.15,
            'healthcare': 0.2,
            'utilities': 0.25,
        }

        for sector_key, risk_addition in sector_risks.items():
            if sector_key in sector:
                base_risk_score += risk_addition
                break

        # 具体业务风险
        business_desc = f"{sector} {industry}".lower()
        job_categories = []

        # 识别主要岗位类型
        if any(kw in business_desc for kw in ['call center', 'customer service', '客服']):
            job_categories.append('客服/呼叫中心')
            base_risk_score += 0.2

        if any(kw in business_desc for kw in ['manufacturing', 'assembly', '制造']):
            job_categories.append('制造业装配')
            base_risk_score += 0.15

        if any(kw in business_desc for kw in ['retail', 'store', '零售']):
            job_categories.append('零售收银')
            base_risk_score += 0.15

        if any(kw in business_desc for kw in ['truck', 'delivery', 'logistics', '物流']):
            job_categories.append('卡车司机')
            base_risk_score += 0.1

        # 如果没有具体识别，使用行业平均
        if not job_categories:
            job_categories = ['基础分析', '数据录入']

        # 计算加权风险
        weighted_risk = 0
        for job in job_categories:
            job_risk = AutomationRiskAssessor.JOB_AUTOMATION_RISK.get(job, 0.5)
            weighted_risk += job_risk

        if job_categories:
            weighted_risk /= len(job_categories)

        final_risk_score = (base_risk_score + weighted_risk) / 2

        # 适应能力评估（基于财务指标）
        rnd_expense = ticker_info.get('researchAndDevelopment', 0)
        revenue = ticker_info.get('totalRevenue', 1)
        rnd_intensity = rnd_expense / revenue if revenue > 0 else 0

        adaptation_capability = 0.5  # 基准
        if rnd_intensity > 0.05:
            adaptation_capability += 0.3  # 高研发投入有助于转型
        if final_risk_score < 0.3:
            adaptation_capability += 0.2  # 低风险行业更容易适应

        # 替代时间线估算
        if final_risk_score > 0.7:
            timeline = 5  # 高风险岗位5年内可能被大量替代
        elif final_risk_score > 0.5:
            timeline = 8
        elif final_risk_score > 0.3:
            timeline = 12
        else:
            timeline = 15

        return AutomationRisk(
            automation_risk_score=min(1.0, max(0.0, final_risk_score)),
            job_categories_at_risk=job_categories[:3],
            timeline_years=timeline,
            adaptation_capability=min(1.0, max(0.0, adaptation_capability))
        )

    @staticmethod
    def calculate_automation_impact(risk: AutomationRisk, employee_count: int, profit_margin: float) -> Dict[str, Any]:
        """计算自动化替代的财务影响"""

        # 假设自动化替代比例与风险分数相关
        substitution_rate = risk.automation_risk_score * 0.6  # 风险分数×60%为替代比例

        # 平均年薪假设（美元）
        avg_salary_usd = {
            '客服/呼叫中心': 35000,
            '制造业装配': 40000,
            '零售收银': 28000,
            '卡车司机': 45000,
            '基础分析': 60000,
            '数据录入': 32000,
            'default': 50000
        }

        # 计算影响的员工数和成本
        affected_employees = int(employee_count * substitution_rate)

        # 估算平均工资
        if risk.job_categories_at_risk:
            job_avg_salary = 0
            for job in risk.job_categories_at_risk:
                job_avg_salary += avg_salary_usd.get(job, avg_salary_usd['default'])
            job_avg_salary /= len(risk.job_categories_at_risk)
        else:
            job_avg_salary = avg_salary_usd['default']

        # 人力成本节约（考虑工资+福利，约1.3倍工资）
        annual_labor_cost_saving = affected_employees * job_avg_salary * 1.3

        # 自动化投资成本（假设人均5万美元自动化设备）
        automation_investment = affected_employees * 50000

        # 投资回报期
        if annual_labor_cost_saving > 0:
            payback_years = automation_investment / annual_labor_cost_saving
        else:
            payback_years = float('inf')

        # 对利润率的影响
        revenue = 1e6  # 基准100万美元收入
        current_profit = revenue * profit_margin
        new_profit = current_profit + annual_labor_cost_saving
        new_margin = new_profit / revenue if revenue > 0 else 0

        return {
            'affected_employees': affected_employees,
            'substitution_rate_pct': substitution_rate * 100,
            'annual_labor_cost_saving_usd': annual_labor_cost_saving,
            'automation_investment_usd': automation_investment,
            'payback_years': payback_years,
            'profit_margin_improvement_pct': (new_margin - profit_margin) * 100,
            'automation_readiness_score': risk.adaptation_capability * 100,
            'timeline_years': risk.timeline_years
        }


# ==============================
# 网络效应量化分析
# ==============================

class NetworkEffectsAnalyzer:
    """网络效应与平台价值分析"""

    @staticmethod
    def analyze_network_effects(ticker_info: Dict, user_metrics: Optional[Dict] = None) -> NetworkEffects:
        """分析网络效应强度"""
        sector = ticker_info.get('sector', '').lower()

        # 默认值
        metcalfe_value = 1.0
        engagement_rate = 0.3
        cross_side_effects = 0.5
        switching_costs = 0.5

        # 基于行业调整
        if 'internet' in sector or 'software' in sector or 'technology' in sector:
            # 获取用户指标（如果可用）
            if user_metrics:
                active_users = user_metrics.get('active_users', 1000)
                total_users = user_metrics.get('total_users', 2000)

                # 梅特卡夫定律：价值 ∝ n²（对于通信网络）
                # 修正版：价值 ∝ n log(n)（对于大多数平台）
                if total_users > 0:
                    metcalfe_value = total_users * np.log1p(total_users) / 1000
                    engagement_rate = active_users / total_users if total_users > 0 else 0.3
            else:
                # 基于财务指标估算
                revenue = ticker_info.get('totalRevenue', 0)
                market_cap = ticker_info.get('marketCap', 0)

                if revenue > 0:
                    # PS比率可以反映网络效应溢价
                    ps_ratio = market_cap / revenue
                    if ps_ratio > 10:
                        metcalfe_value = 2.0  # 强网络效应
                    elif ps_ratio > 5:
                        metcalfe_value = 1.5
                    else:
                        metcalfe_value = 1.0

            # 特定平台类型识别
            business_desc = f"{ticker_info.get('longName', '')} {ticker_info.get('industry', '')}".lower()

            # 双边/多边平台（强跨边网络效应）
            if any(kw in business_desc for kw in ['marketplace', 'platform', 'e-commerce', '电商', '共享']):
                cross_side_effects = 0.8
                switching_costs = 0.7

            # 社交网络（强同边网络效应）
            elif any(kw in business_desc for kw in ['social', 'network', 'media', '社交', '媒体']):
                cross_side_effects = 0.6
                switching_costs = 0.8  # 社交关系迁移成本高

            # 软件/SaaS（中等网络效应）
            elif any(kw in business_desc for kw in ['software', 'saas', 'cloud', '云']):
                cross_side_effects = 0.4
                switching_costs = 0.6  # 数据迁移和培训成本

        # 传统行业网络效应弱
        elif 'manufacturing' in sector or 'utilities' in sector:
            metcalfe_value = 0.3
            engagement_rate = 0.1
            cross_side_effects = 0.2
            switching_costs = 0.4

        return NetworkEffects(
            metcalfe_value=max(0.1, min(3.0, metcalfe_value)),
            engagement_rate=max(0.1, min(1.0, engagement_rate)),
            cross_side_effects=max(0.1, min(1.0, cross_side_effects)),
            switching_costs=max(0.1, min(1.0, switching_costs))
        )

    @staticmethod
    def calculate_network_value_premium(network_effects: NetworkEffects, base_value: float) -> float:
        """计算网络效应带来的价值溢价"""
        # 网络效应综合评分
        network_score = (
                network_effects.metcalfe_value * 0.4 +
                network_effects.engagement_rate * 0.2 +
                network_effects.cross_side_effects * 0.2 +
                network_effects.switching_costs * 0.2
        )

        # 网络效应溢价乘数
        # 线性映射：网络评分1.0对应0%溢价，2.0对应50%溢价，3.0对应100%溢价
        premium_multiplier = 1.0 + (network_score - 1.0) * 0.5

        return base_value * premium_multiplier


# ==============================
# 地缘政治风险评估
# ==============================

class GeopoliticalRiskAssessor:
    """地缘政治风险评估"""

    # 关键供应链依赖度
    CRITICAL_SUPPLY_CHAIN_RISKS = {
        'semiconductor_equipment': 0.8,
        'rare_earth_materials': 0.7,
        'lithium_batteries': 0.6,
        'pharmaceuticals': 0.5,
        'renewable_energy_components': 0.5,
        'data_center_chips': 0.7,
    }

    @staticmethod
    def assess_geopolitical_risk(ticker_info: Dict) -> Dict[str, Any]:
        """评估地缘政治风险"""
        sector = ticker_info.get('sector', '').lower()
        industry = ticker_info.get('industry', '').lower()
        country = ticker_info.get('country', 'US')

        risk_score = 0.0
        risk_factors = []

        # 1. 行业敏感性
        high_risk_industries = [
            'semiconductor', 'semiconductor equipment',
            'defense', 'aerospace',
            'telecommunications', '5g',
            'critical materials', 'rare earth',
            '半导体', '芯片', '国防', '航天', '通信', '稀土'
        ]

        for risky_industry in high_risk_industries:
            if risky_industry in industry.lower() or risky_industry in sector.lower():
                risk_score += 0.3
                risk_factors.append(f"高敏感行业: {risky_industry}")
                break

        # 2. 供应链依赖
        business_desc = f"{sector} {industry} {ticker_info.get('longName', '')}".lower()

        supply_chain_risks = {
            '对台湾半导体依赖': 0.8 if any(kw in business_desc for kw in ['chip', 'semiconductor', '芯片']) else 0,
            '对中国稀土依赖': 0.7 if any(
                kw in business_desc for kw in ['battery', 'ev', 'magnet', '电池', '电机']) else 0,
            '对特定国家技术依赖': 0.6 if any(kw in business_desc for kw in ['software', 'ai', 'algorithm']) else 0,
        }

        for risk_name, risk_value in supply_chain_risks.items():
            if risk_value > 0:
                risk_score += risk_value * 0.2
                risk_factors.append(risk_name)

        # 3. 公司注册地风险
        country_risks = {
            'CN': 0.4,  # 中国公司面临脱钩风险
            'TW': 0.6,  # 台湾地缘风险高
            'HK': 0.5,  # 香港特殊地位
            'RU': 0.8,  # 俄罗斯制裁风险
            'default': 0.2,
        }

        country_risk = country_risks.get(country, country_risks['default'])
        risk_score += country_risk
        risk_factors.append(f"注册地风险: {country}")

        # 4. 收入地域集中度
        # 假设如果有国际业务分散风险低
        if 'international' in business_desc or 'global' in business_desc:
            risk_score -= 0.1
            risk_factors.append("收入地域分散")
        elif 'china' in business_desc or '中国' in business_desc:
            risk_score += 0.2
            risk_factors.append("中国市场集中")

        # 归一化
        risk_score = max(0.0, min(1.0, risk_score))

        # 风险等级
        if risk_score > 0.7:
            risk_level = "极高"
        elif risk_score > 0.5:
            risk_level = "高"
        elif risk_score > 0.3:
            risk_level = "中"
        else:
            risk_level = "低"

        return {
            'risk_score': risk_score,
            'risk_level': risk_level,
            'risk_factors': risk_factors[:3],
            'recommendations': GeopoliticalRiskAssessor._generate_mitigation_recommendations(risk_score, risk_factors)
        }

    @staticmethod
    def _generate_mitigation_recommendations(risk_score: float, risk_factors: List[str]) -> List[str]:
        """生成风险缓解建议"""
        recommendations = []

        if risk_score > 0.6:
            recommendations.append("🌍 考虑供应链多元化策略")
            recommendations.append("💰 增加地缘政治风险准备金")

        if '对台湾半导体依赖' in risk_factors:
            recommendations.append("🔧 探索替代供应商或技术路线")

        if '对中国稀土依赖' in risk_factors:
            recommendations.append("⛏️ 投资回收技术或替代材料")

        if not recommendations:
            recommendations.append("✅ 当前风险水平可控")

        return recommendations


# ==============================
# 宏观背景调整因子（增强版）
# ==============================

class EnhancedMacroAdjustments:
    """增强版宏观经济调整因子"""

    @staticmethod
    def get_ai_era_adjustment(trend_exposures: Dict[str, float], scenario: str = 'neutral') -> float:
        """AI时代综合调整因子"""
        base_factor = 1.0

        # AI加速趋势调整
        ai_exposure = trend_exposures.get('ai_acceleration', 0)
        if ai_exposure > 0.5:
            if scenario == 'optimistic':
                base_factor *= 1.2 + (ai_exposure - 0.5) * 0.6  # 1.2-1.5倍
            elif scenario == 'pessimistic':
                base_factor *= 1.0 + (ai_exposure - 0.5) * 0.2  # 1.0-1.1倍
            else:  # neutral
                base_factor *= 1.1 + (ai_exposure - 0.5) * 0.3  # 1.1-1.3倍

        # 能源转型调整
        energy_exposure = trend_exposures.get('energy_transition', 0)
        if energy_exposure > 0.5:
            # 能源公司长期受益
            adjustment = 1.0 + energy_exposure * 0.3
            base_factor *= adjustment

        # K型社会调整
        k_society_exposure = trend_exposures.get('k_society', 0)
        if k_society_exposure > 0.3:  # 高端消费受益
            base_factor *= 1.0 + k_society_exposure * 0.2
        elif k_society_exposure < -0.2:  # 平价消费受压
            base_factor *= 0.9 + (k_society_exposure + 0.2) * 0.5

        # 自动化替代风险调整
        automation_exposure = trend_exposures.get('automation_substitution', 0)
        if automation_exposure > 0.5:
            if scenario == 'pessimistic':
                base_factor *= 0.7  # 悲观场景大幅折价
            elif scenario == 'neutral':
                base_factor *= 0.85
            # 乐观场景假设公司能成功转型

        # 地缘政治风险调整
        geopolitics_exposure = trend_exposures.get('geopolitical_risk', 0)
        if geopolitics_exposure > 0.5:
            risk_discount = 1.0 - geopolitics_exposure * 0.2
            base_factor *= risk_discount

        return max(0.5, min(2.0, base_factor))  # 限制在0.5-2.0倍之间

    @staticmethod
    def get_energy_cost_adjustment(energy_metrics: EnergyMetrics,
                                   future_energy_cost: Dict[str, float],
                                   scenario: str = 'neutral') -> float:
        """能源成本调整因子"""
        # 能源成本增长与收入增长的差距
        cost_gap = future_energy_cost.get('energy_cost_gap_vs_revenue', 0)

        # 可再生能源优势
        renewable_advantage = future_energy_cost.get('renewable_advantage_pct', 0)

        # 根据场景调整
        if scenario == 'pessimistic':
            # 悲观场景：能源价格大幅上涨
            adjustment = 1.0 - cost_gap * 2  # 放大负面影响
            adjustment += renewable_advantage * 0.5  # 可再生能源优势
        elif scenario == 'optimistic':
            # 乐观场景：技术进步降低能耗
            adjustment = 1.0 - cost_gap * 0.5  # 缩小负面影响
            adjustment += renewable_advantage  # 完全体现可再生能源优势
        else:  # neutral
            adjustment = 1.0 - cost_gap
            adjustment += renewable_advantage * 0.75

        return max(0.7, min(1.3, adjustment))


# ==============================
# 行业专用估值模型（增强版）
# ==============================

class EnhancedIndustryValuation:
    """增强版行业专用估值模型"""

    def __init__(self):
        self.macro_adjuster = EnhancedMacroAdjustments()
        self.network_analyzer = NetworkEffectsAnalyzer()

    def calculate_ai_infrastructure_valuation(self, ticker, info: Dict,
                                              energy_metrics: EnergyMetrics,
                                              scenario: str = 'neutral') -> Tuple[float, Dict[str, Any]]:
        """AI基础设施估值（半导体、数据中心等）"""
        try:
            revenue = info.get('totalRevenue', 0)
            shares = info.get('sharesOutstanding', 1)

            if revenue <= 0 or shares <= 0:
                return 0, {}

            # 1. 基于算力需求的增长预测
            # AI算力需求每年增长30-50%
            base_growth = 0.35
            if scenario == 'pessimistic':
                growth_rate = base_growth * 0.7
                terminal_growth = 0.02
                discount_rate = 0.15
            elif scenario == 'optimistic':
                growth_rate = min(base_growth * 1.3, 0.6)
                terminal_growth = 0.04
                discount_rate = 0.10
            else:  # neutral
                growth_rate = base_growth
                terminal_growth = 0.03
                discount_rate = 0.12

            # 2. 能源效率调整
            energy_adjustment = self.macro_adjuster.get_energy_cost_adjustment(
                energy_metrics, {}, scenario
            )

            # 3. 竞争壁垒分析
            # 半导体行业的研发强度和专利壁垒
            rnd_intensity = info.get('researchAndDevelopment', 0) / revenue if revenue > 0 else 0
            tech_barrier = min(1.5, 1.0 + rnd_intensity * 10)  # 研发强度越高壁垒越高

            # 4. 计算DCF
            fcf = info.get('freeCashflow', revenue * 0.1)
            years = 7 if scenario == 'optimistic' else 5

            # 增长逐年衰减
            pv = 0.0
            current_fcf = fcf

            for i in range(1, years + 1):
                decay_factor = max(0.5, 1 - (i - 1) / 10)
                year_growth = growth_rate * decay_factor
                current_fcf *= (1 + year_growth)
                pv += current_fcf / ((1 + discount_rate) ** i)

            # 终值
            terminal_value = current_fcf * (1 + terminal_growth) / (discount_rate - terminal_growth)
            pv += terminal_value / ((1 + discount_rate) ** years)

            # 5. 应用调整
            pv *= energy_adjustment * tech_barrier

            # 转换为每股价值
            net_debt = info.get('totalDebt', 0) - info.get('totalCash', 0)
            equity_value = pv - net_debt
            iv_per_share = equity_value / shares

            # 网络效应溢价（如果适用）
            network_effects = self.network_analyzer.analyze_network_effects(info)
            iv_per_share = self.network_analyzer.calculate_network_value_premium(network_effects, iv_per_share)

            return max(0, iv_per_share), {
                'method': 'AI_INFRASTRUCTURE_DCF',
                'scenario': scenario,
                'growth_rate': growth_rate,
                'energy_adjustment': energy_adjustment,
                'tech_barrier_multiplier': tech_barrier,
                'network_effects_premium': network_effects.metcalfe_value
            }

        except Exception as e:
            print(f"AI基础设施估值失败: {e}")
            return 0, {}

    def calculate_energy_transition_valuation(self, ticker, info: Dict,
                                              energy_metrics: EnergyMetrics,
                                              scenario: str = 'neutral') -> Tuple[float, Dict[str, Any]]:
        """能源转型估值模型"""
        try:
            revenue = info.get('totalRevenue', 0)
            shares = info.get('sharesOutstanding', 1)

            if revenue <= 0 or shares <= 0:
                return 0, {}

            # 1. 基于能源转型速度的增长预测
            # 全球可再生能源年增长15-25%
            base_growth = 0.20
            if scenario == 'pessimistic':
                growth_rate = base_growth * 0.6
                discount_rate = 0.13
            elif scenario == 'optimistic':
                growth_rate = min(base_growth * 1.4, 0.35)
                discount_rate = 0.09
            else:  # neutral
                growth_rate = base_growth
                discount_rate = 0.11

            # 2. 政策支持乘数
            policy_support = {
                'pessimistic': 1.0,
                'neutral': 1.2,
                'optimistic': 1.5
            }[scenario]

            # 3. 碳价格收益估算
            # 假设碳价100美元/吨时的收益
            carbon_price_benefit = 0
            if energy_metrics.renewable_energy_ratio > 0.5:
                # 高可再生能源比例带来碳信用收益
                carbon_price_benefit = revenue * energy_metrics.renewable_energy_ratio * 0.05

            # 4. 产能价值法
            # 对于能源公司，产能是核心资产
            capacity_multiple = {
                'pessimistic': 800,  # 每MW产能价值（千美元）
                'neutral': 1200,
                'optimistic': 1800
            }[scenario]

            # 估算产能（基于收入）
            # 假设每MW年收入50万美元
            estimated_capacity_mw = revenue / 500000
            capacity_value = estimated_capacity_mw * capacity_multiple * 1000

            # 5. DCF作为验证
            fcf = info.get('freeCashflow', revenue * 0.08)
            years = 5

            pv_fcf = 0
            current_fcf = fcf
            for i in range(1, years + 1):
                current_fcf *= (1 + growth_rate)
                pv_fcf += current_fcf / ((1 + discount_rate) ** i)

            # 使用产能价值或DCF的较高者
            enterprise_value = max(capacity_value, pv_fcf) * policy_support + carbon_price_benefit

            # 转换为每股价值
            net_debt = info.get('totalDebt', 0) - info.get('totalCash', 0)
            equity_value = enterprise_value - net_debt
            iv_per_share = equity_value / shares

            return max(0, iv_per_share), {
                'method': 'ENERGY_TRANSITION_HYBRID',
                'scenario': scenario,
                'growth_rate': growth_rate,
                'capacity_value': capacity_value,
                'policy_support': policy_support,
                'carbon_benefit': carbon_price_benefit,
                'renewable_ratio': energy_metrics.renewable_energy_ratio
            }

        except Exception as e:
            print(f"能源转型估值失败: {e}")
            return 0, {}

    def calculate_platform_network_valuation(self, ticker, info: Dict,
                                             user_metrics: Optional[Dict] = None,
                                             scenario: str = 'neutral') -> Tuple[float, Dict[str, Any]]:
        """平台网络效应估值模型"""
        try:
            revenue = info.get('totalRevenue', 0)
            shares = info.get('sharesOutstanding', 1)

            if revenue <= 0 or shares <= 0:
                return 0, {}

            # 1. 分析网络效应
            network_effects = self.network_analyzer.analyze_network_effects(info, user_metrics)

            # 2. 基于网络效应的增长预测
            # 强网络效应带来非线性增长
            base_growth = 0.25
            network_growth_boost = network_effects.metcalfe_value * 0.1

            if scenario == 'pessimistic':
                growth_rate = base_growth * 0.7 + network_growth_boost * 0.5
                discount_rate = 0.14
                terminal_growth = 0.02
            elif scenario == 'optimistic':
                growth_rate = min(base_growth * 1.4 + network_growth_boost, 0.5)
                discount_rate = 0.10
                terminal_growth = 0.05
            else:  # neutral
                growth_rate = base_growth + network_growth_boost * 0.8
                discount_rate = 0.12
                terminal_growth = 0.03

            # 3. 用户价值模型
            if user_metrics:
                active_users = user_metrics.get('active_users', 0)
                arpu = user_metrics.get('arpu', revenue / active_users if active_users > 0 else 0)

                # 每用户价值（根据场景）
                value_per_user = {
                    'pessimistic': 500,
                    'neutral': 800,
                    'optimistic': 1200
                }[scenario]

                # 基于用户的价值
                user_based_value = active_users * value_per_user
            else:
                user_based_value = 0

            # 4. GMV/平台交易额模型
            # 对于电商/交易平台
            take_rate = 0.20  # 平均平台佣金率
            estimated_gmv = revenue / take_rate if take_rate > 0 else 0

            gmv_multiple = {
                'pessimistic': 0.5,
                'neutral': 1.0,
                'optimistic': 1.8
            }[scenario]

            gmv_based_value = estimated_gmv * gmv_multiple

            # 5. DCF模型
            fcf = info.get('freeCashflow', revenue * 0.15)
            years = 5

            pv_fcf = 0
            current_fcf = fcf
            for i in range(1, years + 1):
                current_fcf *= (1 + growth_rate)
                pv_fcf += current_fcf / ((1 + discount_rate) ** i)

            terminal_value = current_fcf * (1 + terminal_growth) / (discount_rate - terminal_growth)
            pv_fcf += terminal_value / ((1 + discount_rate) ** years)

            # 6. 加权平均三种方法
            weights = {'dcf': 0.4, 'user': 0.3, 'gmv': 0.3}

            enterprise_value = (
                    pv_fcf * weights['dcf'] +
                    user_based_value * weights['user'] +
                    gmv_based_value * weights['gmv']
            )

            # 网络效应溢价
            network_premium = self.network_analyzer.calculate_network_value_premium(
                network_effects, enterprise_value
            )

            # 转换为每股价值
            net_debt = info.get('totalDebt', 0) - info.get('totalCash', 0)
            equity_value = network_premium - net_debt
            iv_per_share = equity_value / shares

            return max(0, iv_per_share), {
                'method': 'PLATFORM_NETWORK_HYBRID',
                'scenario': scenario,
                'network_score': network_effects.metcalfe_value,
                'growth_rate': growth_rate,
                'user_based_value': user_based_value,
                'gmv_based_value': gmv_based_value,
                'dcf_value': pv_fcf,
                'network_premium': network_premium - enterprise_value
            }

        except Exception as e:
            print(f"平台网络估值失败: {e}")
            return 0, {}


# ==============================
# 主分析引擎
# ==============================

class AIEraInvestmentAnalyzer:
    """AI时代投资分析引擎"""

    def __init__(self):
        self.trend_classifier = MacroTrendClassifier()
        self.energy_analyzer = EnergyEfficiencyAnalyzer()
        self.automation_assessor = AutomationRiskAssessor()
        self.network_analyzer = NetworkEffectsAnalyzer()
        self.geopolitical_assessor = GeopoliticalRiskAssessor()
        self.valuation_models = EnhancedIndustryValuation()
        self.macro_adjuster = EnhancedMacroAdjustments()

    def _determine_stock_track(self, symbol: str, info: Dict) -> str:
        """确定股票所属赛道"""
        # 优先从配置中查找
        for track_name, stocks in Config.STOCK_LIST.items():
            if symbol in stocks:
                return track_name

        # 根据行业信息判断
        sector = info.get('sector', '').lower()
        industry = info.get('industry', '').lower()

        if any(kw in sector or kw in industry for kw in ['semiconductor', 'chip', 'ai', 'technology', '科技', '芯片']):
            return 'AI_Infrastructure'
        elif any(kw in sector or kw in industry for kw in ['energy', 'utilities', 'power', '新能源', '电力', '能源']):
            return 'Energy_Power'
        elif any(kw in sector or kw in industry for kw in
                 ['internet', 'software', 'e-commerce', '互联网', '软件', '电商']):
            return 'Data_Economy'
        elif any(kw in sector or kw in industry for kw in ['healthcare', 'medical', 'pharma', '生物', '医疗', '医药']):
            return 'Biotech_Longevity'
        elif any(kw in sector or kw in industry for kw in ['consumer', 'retail', 'luxury', '消费', '零售', '高端']):
            return 'Premium_Consumption'
        elif any(kw in sector or kw in industry for kw in
                 ['industrial', 'manufacturing', 'automation', '工业', '制造', '自动化']):
            return 'Automation_Robotics'
        elif any(kw in sector or kw in industry for kw in
                 ['financial', 'real estate', 'banking', '金融', '地产', '银行']):
            return 'Finance_RealEstate'
        else:
            return 'default'

    def _calculate_biotech_valuation(self, ticker, info: Dict, scenario: str) -> Tuple[float, Dict[str, Any]]:
        """生物科技估值模型"""
        try:
            revenue = info.get('totalRevenue', 0)
            rnd = info.get('researchAndDevelopment', revenue * 0.15)
            shares = info.get('sharesOutstanding', 1)

            if revenue <= 0 or shares <= 0:
                return 0, {}

            # 场景参数
            if scenario == 'pessimistic':
                pipeline_multiple = 1.5
                discount_rate = 0.14
                success_rate = 0.05
            elif scenario == 'optimistic':
                pipeline_multiple = 4.0
                discount_rate = 0.09
                success_rate = 0.12
            else:  # neutral
                pipeline_multiple = 2.5
                discount_rate = 0.11
                success_rate = 0.08

            # 管线价值估算
            pipeline_value = rnd * pipeline_multiple * success_rate

            # 现有业务DCF
            fcf = info.get('freeCashflow', revenue * 0.1)
            growth_rate = 0.08 if scenario == 'optimistic' else 0.05

            years = 5
            pv_fcf = 0
            current_fcf = fcf
            for i in range(1, years + 1):
                current_fcf *= (1 + growth_rate)
                pv_fcf += current_fcf / ((1 + discount_rate) ** i)

            # 合计价值
            total_value = pipeline_value + pv_fcf

            # 转换为每股价值
            net_debt = info.get('totalDebt', 0) - info.get('totalCash', 0)
            equity_value = total_value - net_debt
            iv_per_share = equity_value / shares

            return max(0, iv_per_share), {
                'method': 'BIOTECH_HYBRID',
                'scenario': scenario,
                'pipeline_value': pipeline_value,
                'existing_business_value': pv_fcf,
                'success_rate': success_rate,
                'pipeline_multiple': pipeline_multiple
            }

        except Exception as e:
            print(f"生物科技估值失败: {e}")
            return 0, {}

    def _calculate_premium_consumption_valuation(self, ticker, info: Dict, scenario: str) -> Tuple[
        float, Dict[str, Any]]:
        """高端消费估值模型"""
        try:
            revenue = info.get('totalRevenue', 0)
            shares = info.get('sharesOutstanding', 1)

            if revenue <= 0 or shares <= 0:
                return 0, {}

            # 品牌溢价分析
            profit_margin = info.get('profitMargins', 0)
            roe = info.get('returnOnEquity', 0)

            # 场景调整
            if scenario == 'pessimistic':
                brand_premium = 1.1
                growth_rate = 0.03
                discount_rate = 0.11
            elif scenario == 'optimistic':
                brand_premium = 1.4
                growth_rate = 0.10
                discount_rate = 0.08
            else:  # neutral
                brand_premium = 1.25
                growth_rate = 0.06
                discount_rate = 0.09

            # 基于利润率的品牌调整
            if profit_margin > 0.2:
                brand_premium *= 1.2
            if roe > 0.15:
                brand_premium *= 1.1

            # DCF估值
            fcf = info.get('freeCashflow', revenue * 0.15)

            years = 5
            pv = 0
            current_fcf = fcf
            for i in range(1, years + 1):
                decay_factor = max(0.7, 1 - (i - 1) / 8)
                year_growth = growth_rate * decay_factor
                current_fcf *= (1 + year_growth)
                pv += current_fcf / ((1 + discount_rate) ** i)

            # 品牌溢价
            terminal_value = current_fcf * (1 + 0.02) / (discount_rate - 0.02)
            pv += terminal_value / ((1 + discount_rate) ** years)

            pv *= brand_premium

            # 转换为每股价值
            net_debt = info.get('totalDebt', 0) - info.get('totalCash', 0)
            equity_value = pv - net_debt
            iv_per_share = equity_value / shares

            return max(0, iv_per_share), {
                'method': 'PREMIUM_CONSUMPTION_DCF',
                'scenario': scenario,
                'brand_premium': brand_premium,
                'growth_rate': growth_rate,
                'profit_margin': profit_margin,
                'roe': roe
            }

        except Exception as e:
            print(f"高端消费估值失败: {e}")
            return 0, {}

    def _calculate_automation_valuation(self, ticker, info: Dict, scenario: str) -> Tuple[float, Dict[str, Any]]:
        """自动化估值模型"""
        try:
            revenue = info.get('totalRevenue', 0)
            shares = info.get('sharesOutstanding', 1)

            if revenue <= 0 or shares <= 0:
                return 0, {}

            # 自动化需求增长
            if scenario == 'pessimistic':
                growth_rate = 0.08
                discount_rate = 0.12
                automation_premium = 1.1
            elif scenario == 'optimistic':
                growth_rate = 0.20
                discount_rate = 0.09
                automation_premium = 1.4
            else:  # neutral
                growth_rate = 0.12
                discount_rate = 0.10
                automation_premium = 1.25

            # 研发强度调整
            rnd_intensity = info.get('researchAndDevelopment', 0) / revenue if revenue > 0 else 0
            if rnd_intensity > 0.08:
                automation_premium *= 1.2

            # DCF估值
            fcf = info.get('freeCashflow', revenue * 0.12)

            years = 5
            pv = 0
            current_fcf = fcf
            for i in range(1, years + 1):
                decay_factor = max(0.6, 1 - (i - 1) / 7)
                year_growth = growth_rate * decay_factor
                current_fcf *= (1 + year_growth)
                pv += current_fcf / ((1 + discount_rate) ** i)

            # 自动化溢价
            terminal_value = current_fcf * (1 + 0.03) / (discount_rate - 0.03)
            pv += terminal_value / ((1 + discount_rate) ** years)

            pv *= automation_premium

            # 转换为每股价值
            net_debt = info.get('totalDebt', 0) - info.get('totalCash', 0)
            equity_value = pv - net_debt
            iv_per_share = equity_value / shares

            return max(0, iv_per_share), {
                'method': 'AUTOMATION_HYBRID',
                'scenario': scenario,
                'automation_premium': automation_premium,
                'growth_rate': growth_rate,
                'rnd_intensity': rnd_intensity
            }

        except Exception as e:
            print(f"自动化估值失败: {e}")
            return 0, {}

    def _calculate_default_valuation(self, ticker, info: Dict, scenario: str) -> Tuple[float, Dict[str, Any]]:
        """默认DCF估值模型"""
        try:
            revenue = info.get('totalRevenue', 0)
            fcf = info.get('freeCashflow', revenue * 0.08)
            shares = info.get('sharesOutstanding', 1)

            # 场景参数
            if scenario == 'pessimistic':
                growth_rate = 0.02
                discount_rate = 0.12
                terminal_growth = 0.01
                years = 5
            elif scenario == 'optimistic':
                growth_rate = 0.08
                discount_rate = 0.08
                terminal_growth = 0.03
                years = 7
            else:  # neutral
                growth_rate = 0.05
                discount_rate = 0.10
                terminal_growth = 0.02
                years = 5

            # DCF计算
            pv = 0.0
            current_fcf = fcf

            for i in range(1, years + 1):
                current_fcf *= (1 + growth_rate)
                pv += current_fcf / ((1 + discount_rate) ** i)

            terminal_value = current_fcf * (1 + terminal_growth) / (discount_rate - terminal_growth)
            pv += terminal_value / ((1 + discount_rate) ** years)

            # 转换为每股价值
            net_debt = info.get('totalDebt', 0) - info.get('totalCash', 0)
            equity_value = pv - net_debt
            iv_per_share = equity_value / shares if shares > 0 else 0

            return max(0, iv_per_share), {
                'method': 'DEFAULT_DCF',
                'scenario': scenario,
                'growth_rate': growth_rate,
                'discount_rate': discount_rate
            }

        except Exception as e:
            print(f"默认估值失败: {e}")
            return 0, {}

    def analyze_stock(self, symbol: str) -> Optional[Dict[str, Any]]:
        """分析单只股票"""
        try:
            print(f"\n🔍 分析 {symbol}...")

            # 1. 获取基础数据
            ticker = yf.Ticker(symbol)
            info = ticker.info

            if not info or 'regularMarketPrice' not in info:
                print(f"  {symbol}: 数据获取失败")
                return None

            current_price = info.get('regularMarketPrice', 0)
            if current_price <= 0:
                print(f"  {symbol}: 价格无效")
                return None

            # 2. 确定股票赛道
            sector = self._determine_stock_track(symbol, info)
            print(f"  赛道分类: {sector}")

            # 3. 宏观趋势分析
            print("  宏观趋势分析...")
            trend_exposures = self.trend_classifier.classify_trend_exposure(info)
            investment_thesis = self.trend_classifier.get_trend_investment_thesis(trend_exposures)

            # 4. 能源效率分析
            print("  能源效率分析...")
            energy_metrics = self.energy_analyzer.estimate_energy_metrics(info)
            future_energy_cost = self.energy_analyzer.calculate_future_energy_cost(energy_metrics)

            # 5. 自动化风险评估
            print("  自动化风险评估...")
            automation_risk = self.automation_assessor.assess_automation_risk(info)
            employee_count = info.get('fullTimeEmployees', 1000)
            profit_margin = info.get('profitMargins', 0.1)
            automation_impact = self.automation_assessor.calculate_automation_impact(
                automation_risk, employee_count, profit_margin
            )

            # 6. 网络效应分析
            print("  网络效应分析...")
            network_effects = self.network_analyzer.analyze_network_effects(info)

            # 7. 地缘政治风险评估
            print("  地缘政治风险评估...")
            geopolitical_risk = self.geopolitical_assessor.assess_geopolitical_risk(info)

            # 8. 选择并应用估值模型
            print("  估值分析...")

            # 根据行业选择估值模型
            valuations = {}
            valuation_details = {}

            for scenario in ['pessimistic', 'neutral', 'optimistic']:
                if sector == 'AI_Infrastructure':
                    iv, details = self.valuation_models.calculate_ai_infrastructure_valuation(
                        ticker, info, energy_metrics, scenario
                    )
                elif sector == 'Energy_Power':
                    iv, details = self.valuation_models.calculate_energy_transition_valuation(
                        ticker, info, energy_metrics, scenario
                    )
                elif sector in ['Data_Economy', 'Finance_RealEstate']:
                    iv, details = self.valuation_models.calculate_platform_network_valuation(
                        ticker, info, None, scenario
                    )
                elif sector == 'Biotech_Longevity':
                    iv, details = self._calculate_biotech_valuation(ticker, info, scenario)
                elif sector == 'Premium_Consumption':
                    iv, details = self._calculate_premium_consumption_valuation(ticker, info, scenario)
                elif sector == 'Automation_Robotics':
                    iv, details = self._calculate_automation_valuation(ticker, info, scenario)
                else:
                    # 默认DCF模型
                    iv, details = self._calculate_default_valuation(ticker, info, scenario)

                valuations[scenario] = iv
                valuation_details[scenario] = details

            # 9. 应用宏观调整
            print("  宏观调整...")
            adjusted_valuations = {}
            for scenario in valuations:
                macro_adjustment = self.macro_adjuster.get_ai_era_adjustment(trend_exposures, scenario)
                energy_adjustment = self.macro_adjuster.get_energy_cost_adjustment(
                    energy_metrics, future_energy_cost, scenario
                )

                adjusted_value = valuations[scenario] * macro_adjustment * energy_adjustment
                adjusted_valuations[scenario] = adjusted_value

            # 10. 计算投资吸引力
            print("  投资吸引力评估...")
            attractiveness = self._calculate_investment_attractiveness(
                current_price, adjusted_valuations,
                trend_exposures, automation_risk,
                geopolitical_risk
            )

            # 11. 构建结果
            result = {
                'symbol': symbol,
                'name': info.get('shortName', info.get('longName', symbol)),
                'track': sector,
                'current_price': current_price,
                'market_cap': info.get('marketCap', 0),
                'sector': info.get('sector', ''),
                'industry': info.get('industry', ''),

                # 宏观趋势分析
                'trend_exposures': trend_exposures,
                'investment_thesis': investment_thesis,

                # 能源分析
                'energy_metrics': {
                    'power_intensity': energy_metrics.power_intensity_kwh_per_million,
                    'renewable_ratio': energy_metrics.renewable_energy_ratio,
                    'energy_cost_ratio': energy_metrics.energy_cost_per_revenue,
                    'future_energy_cost': future_energy_cost,
                },

                # 自动化风险
                'automation_risk': {
                    'risk_score': automation_risk.automation_risk_score,
                    'job_categories': automation_risk.job_categories_at_risk,
                    'adaptation_capability': automation_risk.adaptation_capability,
                    'impact_analysis': automation_impact,
                },

                # 网络效应
                'network_effects': {
                    'metcalfe_value': network_effects.metcalfe_value,
                    'engagement_rate': network_effects.engagement_rate,
                    'cross_side_effects': network_effects.cross_side_effects,
                    'switching_costs': network_effects.switching_costs,
                },

                # 地缘政治风险
                'geopolitical_risk': geopolitical_risk,

                # 估值
                'valuations': adjusted_valuations,
                'valuation_details': valuation_details,

                # 投资吸引力
                'investment_attractiveness': attractiveness,

                # 基础财务数据
                'financials': {
                    'revenue': info.get('totalRevenue', 0),
                    'net_income': info.get('netIncome', 0),
                    'profit_margin': info.get('profitMargins', 0),
                    'roe': info.get('returnOnEquity', 0),
                    'debt_to_equity': info.get('debtToEquity', 0),
                    'free_cash_flow': info.get('freeCashflow', 0),
                }
            }

            # 输出结果摘要
            iv_neutral = adjusted_valuations.get('neutral', 0)
            if iv_neutral > 0:
                discount = ((iv_neutral - current_price) / iv_neutral * 100) if iv_neutral > 0 else 0
                print(f"  ✓ {symbol}: ${current_price:.2f} → 中性估值${iv_neutral:.2f} (折价{discount:+.1f}%)")
                print(f"     赛道: {sector}")
                print(f"     宏观主题: {', '.join(investment_thesis[:2])}")
                print(f"     投资吸引力: {attractiveness['score']}/10 ({attractiveness['grade']})")

            return result

        except Exception as e:
            print(f"❌ {symbol} 分析失败: {str(e)}")
            import traceback
            traceback.print_exc()
            return None

    def _calculate_investment_attractiveness(self, current_price: float,
                                             valuations: Dict[str, float],
                                             trend_exposures: Dict[str, float],
                                             automation_risk: AutomationRisk,
                                             geopolitical_risk: Dict[str, Any]) -> Dict[str, Any]:
        """计算投资吸引力评分"""
        score = 0.0
        factors = []

        # 1. 估值吸引力（40%权重）
        iv_neutral = valuations.get('neutral', 0)
        if iv_neutral > 0:
            discount = (iv_neutral - current_price) / iv_neutral
            if discount > 0.3:
                score += 4.0
                factors.append("深度价值（折价>30%）")
            elif discount > 0.15:
                score += 3.0
                factors.append("显著低估（折价>15%）")
            elif discount > 0:
                score += 2.0
                factors.append("适度低估")
            elif discount > -0.1:
                score += 1.0
                factors.append("合理估值")
            else:
                score += 0.0
                factors.append("估值偏高")
        else:
            factors.append("估值无效")

        # 2. 宏观趋势契合度（30%权重）
        # AI加速和能源转型是主要正面趋势
        positive_exposures = trend_exposures.get('ai_acceleration', 0) + \
                             trend_exposures.get('energy_transition', 0)

        if positive_exposures > 1.0:
            score += 3.0
            factors.append("高度契合长期趋势")
        elif positive_exposures > 0.6:
            score += 2.0
            factors.append("较好契合长期趋势")
        elif positive_exposures > 0.3:
            score += 1.0
            factors.append("中等趋势契合度")

        # 自动化风险扣除
        if automation_risk.automation_risk_score > 0.6:
            score -= 2.0
            factors.append("高自动化替代风险")
        elif automation_risk.automation_risk_score > 0.4:
            score -= 1.0
            factors.append("中等自动化风险")

        # 3. 护城河强度（20%权重）
        # 网络效应和适应能力
        if automation_risk.adaptation_capability > 0.7:
            score += 1.5
            factors.append("强适应能力")

        # 4. 风险控制（10%权重）
        if geopolitical_risk['risk_level'] == "低":
            score += 1.0
            factors.append("低地缘政治风险")
        elif geopolitical_risk['risk_level'] == "高":
            score -= 1.0
            factors.append("高地缘政治风险")

        # 归一化到0-10分
        final_score = max(0, min(10, score))

        # 评级
        if final_score >= 8:
            grade = "A+ (强烈推荐)"
        elif final_score >= 7:
            grade = "A (推荐)"
        elif final_score >= 6:
            grade = "B+ (看好)"
        elif final_score >= 5:
            grade = "B (中性偏正面)"
        elif final_score >= 4:
            grade = "C (谨慎)"
        elif final_score >= 3:
            grade = "C- (高风险)"
        else:
            grade = "D (规避)"

        return {
            'score': round(final_score, 1),
            'grade': grade,
            'factors': factors[:3]
        }

    def run_comprehensive_analysis(self):
        """运行全面分析"""
        print("=" * 80)
        print("🤖 AI时代投资分析系统 V2.0")
        print("=" * 80)
        print("核心分析维度:")
        print("1. 宏观趋势映射（AI加速、能源转型、K型社会等）")
        print("2. 能源效率与电力需求分析")
        print("3. 自动化替代风险评估")
        print("4. 网络效应量化分析")
        print("5. 地缘政治风险评估")
        print("6. 行业专用多场景估值")
        print("=" * 80)

        all_results = []
        valid_results = []

        # 按赛道分析
        for category_name, symbols in Config.STOCK_LIST.items():
            print(f"\n📊 分析赛道: {category_name}")
            print(f"股票数量: {len(symbols)}")

            category_results = []

            for i, symbol in enumerate(symbols, 1):
                print(f"  [{i}/{len(symbols)}] ", end="")
                result = self.analyze_stock(symbol)

                if result:
                    category_results.append(result)
                    if result['valuations'].get('neutral', 0) > 0:
                        valid_results.append(result)

            # 赛道内排序
            if category_results:
                category_results.sort(
                    key=lambda x: x['investment_attractiveness']['score'],
                    reverse=True
                )
                all_results.extend(category_results)

                # 输出赛道前三名
                print(f"\n🏆 {category_name} 赛道前三:")
                for j, stock in enumerate(category_results[:3], 1):
                    iv = stock['valuations'].get('neutral', 0)
                    current = stock['current_price']
                    discount = ((iv - current) / iv * 100) if iv > 0 else 0
                    grade = stock['investment_attractiveness']['grade']
                    print(f"  {j}. {stock['symbol']}: 折价{discount:+.1f}% | 评级: {grade}")

        # 生成报告
        if all_results:
            self.generate_ai_era_reports(all_results)

        print(f"\n✅ 分析完成！有效分析: {len(valid_results)}/{len(Config.ALL_STOCKS)} 只股票")
        return all_results

    def generate_ai_era_reports(self, results: List[Dict[str, Any]]):
        """生成AI时代投资分析报告"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

        # 1. 综合报告
        self._generate_comprehensive_report(results, timestamp)

        # 2. 赛道排名报告
        self._generate_track_ranking_report(results, timestamp)

        # 3. 能源效率报告
        self._generate_energy_efficiency_report(results, timestamp)

        # 4. 自动化风险报告
        self._generate_automation_risk_report(results, timestamp)

        # 5. 网络效应报告
        self._generate_network_effects_report(results, timestamp)

        print(f"\n📋 所有报告已生成在 {Config.REPORT_DIR} 目录")

    def _generate_comprehensive_report(self, results: List[Dict], timestamp: str):
        """生成综合报告"""
        report_data = []

        for stock in results:
            current = stock['current_price']
            valuations = stock['valuations']
            attractiveness = stock['investment_attractiveness']
            trends = stock['trend_exposures']

            # 主要趋势暴露
            main_trends = []
            for trend_name, exposure in trends.items():
                if exposure > 0.5:
                    main_trends.append(trend_name)

            report_data.append({
                'Symbol': stock['symbol'],
                'Name': stock['name'][:20],
                'Track': stock['track'],
                'Current Price': round(current, 2),
                'IV Pessimistic': round(valuations.get('pessimistic', 0), 2),
                'IV Neutral': round(valuations.get('neutral', 0), 2),
                'IV Optimistic': round(valuations.get('optimistic', 0), 2),
                'Discount to IV (%)': round(
                    ((valuations.get('neutral', 0) - current) / valuations.get('neutral', 0) * 100)
                    if valuations.get('neutral', 0) > 0 else 0, 1),
                'Attractiveness Score': attractiveness['score'],
                'Investment Grade': attractiveness['grade'],
                'Main Trends': ', '.join(main_trends[:2]),
                'Automation Risk': round(stock['automation_risk']['risk_score'], 2),
                'Network Effects': round(stock['network_effects']['metcalfe_value'], 2),
                'Energy Intensity': int(stock['energy_metrics']['power_intensity']),
                'Renewable Ratio (%)': round(stock['energy_metrics']['renewable_ratio'] * 100, 1),
                'Geopolitical Risk': stock['geopolitical_risk']['risk_level'],
                'Investment Thesis': ' | '.join(stock['investment_thesis'][:2]),
            })

        df = pd.DataFrame(report_data)

        # 按投资吸引力排序
        df = df.sort_values('Attractiveness Score', ascending=False)

        # 保存
        excel_path = os.path.join(Config.REPORT_DIR, f'comprehensive_analysis_{timestamp}.xlsx')
        df.to_excel(excel_path, index=False)

        print(f"📊 综合报告: {excel_path}")

    def _generate_track_ranking_report(self, results: List[Dict], timestamp: str):
        """生成赛道排名报告"""
        track_data = {}

        for stock in results:
            track = stock['track']
            if track not in track_data:
                track_data[track] = []

            track_data[track].append(stock)

        # 创建赛道排名数据
        ranking_data = []

        for track, stocks in track_data.items():
            # 赛道内排序
            stocks.sort(key=lambda x: x['investment_attractiveness']['score'], reverse=True)

            # 赛道平均指标
            avg_attractiveness = np.mean([s['investment_attractiveness']['score'] for s in stocks])
            avg_automation_risk = np.mean([s['automation_risk']['risk_score'] for s in stocks])
            avg_network_effects = np.mean([s['network_effects']['metcalfe_value'] for s in stocks])

            ranking_data.append({
                'Track': track,
                'Stock Count': len(stocks),
                'Avg Attractiveness': round(avg_attractiveness, 2),
                'Avg Automation Risk': round(avg_automation_risk, 2),
                'Avg Network Effects': round(avg_network_effects, 2),
                'Top 3 Stocks': ', '.join([s['symbol'] for s in stocks[:3]]),
                'Top Stock Grade': stocks[0]['investment_attractiveness']['grade'] if stocks else 'N/A',
            })

        if ranking_data:
            df = pd.DataFrame(ranking_data)
            df = df.sort_values('Avg Attractiveness', ascending=False)

            excel_path = os.path.join(Config.REPORT_DIR, f'track_ranking_{timestamp}.xlsx')
            df.to_excel(excel_path, index=False)

            print(f"🏆 赛道排名报告: {excel_path}")

    def _generate_energy_efficiency_report(self, results: List[Dict], timestamp: str):
        """生成能源效率报告"""
        energy_data = []

        for stock in results:
            energy = stock['energy_metrics']
            future_cost = energy['future_energy_cost']

            energy_data.append({
                'Symbol': stock['symbol'],
                'Name': stock['name'][:15],
                'Track': stock['track'],
                'Power Intensity (kWh/$M)': int(energy['power_intensity']),
                'Renewable Ratio (%)': round(energy['renewable_ratio'] * 100, 1),
                'Energy Cost/Revenue (%)': round(energy['energy_cost_ratio'] * 100, 2),
                'Future Energy Cost Growth (%)': round(future_cost.get('energy_cost_growth_rate', 0) * 100, 1),
                'Renewable Advantage (%)': round(future_cost.get('renewable_advantage_pct', 0) * 100, 1),
                'Energy Efficiency Score': self._calculate_energy_efficiency_score(energy),
                'Recommendation': self._get_energy_recommendation(energy),
            })

        if energy_data:
            df = pd.DataFrame(energy_data)
            df = df.sort_values('Energy Efficiency Score', ascending=False)

            excel_path = os.path.join(Config.REPORT_DIR, f'energy_efficiency_{timestamp}.xlsx')
            df.to_excel(excel_path, index=False)

            print(f"⚡ 能源效率报告: {excel_path}")

    def _calculate_energy_efficiency_score(self, energy_metrics: Dict) -> float:
        """计算能源效率评分"""
        score = 0.0

        # 能源强度（越低越好）
        intensity = energy_metrics['power_intensity']
        if intensity < 5000:
            score += 3.0
        elif intensity < 15000:
            score += 2.0
        elif intensity < 30000:
            score += 1.0

        # 可再生能源比例（越高越好）
        renewable_ratio = energy_metrics['renewable_ratio']
        if renewable_ratio > 0.7:
            score += 3.0
        elif renewable_ratio > 0.4:
            score += 2.0
        elif renewable_ratio > 0.2:
            score += 1.0

        return min(10.0, score)

    def _get_energy_recommendation(self, energy_metrics: Dict) -> str:
        """获取能源建议"""
        intensity = energy_metrics['power_intensity']
        renewable_ratio = energy_metrics['renewable_ratio']

        if intensity > 30000 and renewable_ratio < 0.3:
            return "⚠️ 高能耗+低可再生能源 - 风险高"
        elif intensity > 20000 and renewable_ratio < 0.5:
            return "⚠️ 注意能源成本上升风险"
        elif renewable_ratio > 0.7:
            return "✅ 绿色能源领先者"
        elif intensity < 10000:
            return "✅ 能源效率良好"
        else:
            return "⏳ 能源表现一般"

    def _generate_automation_risk_report(self, results: List[Dict], timestamp: str):
        """生成自动化风险报告"""
        automation_data = []

        for stock in results:
            automation_risk_info = stock['automation_risk']
            risk_obj = AutomationRisk(
                automation_risk_score=automation_risk_info['risk_score'],
                job_categories_at_risk=automation_risk_info['job_categories'],
                timeline_years=automation_risk_info.get('timeline_years', 10),  # 默认值
                adaptation_capability=automation_risk_info['adaptation_capability']
            )
            impact = automation_risk_info['impact_analysis']

            automation_data.append({
                'Symbol': stock['symbol'],
                'Name': stock['name'][:15],
                'Track': stock['track'],
                'Automation Risk Score': round(automation_risk_info['risk_score'], 2),
                'Risk Level': self._get_risk_level(automation_risk_info['risk_score']),
                'Job Categories at Risk': ', '.join(automation_risk_info['job_categories'][:2]),
                'Adaptation Capability': round(automation_risk_info['adaptation_capability'], 2),
                'Substitution Rate (%)': round(impact.get('substitution_rate_pct', 0), 1),
                'Labor Cost Saving Potential ($M)': round(impact.get('annual_labor_cost_saving_usd', 0) / 1e6, 2),
                'Payback Years': round(impact.get('payback_years', 0), 1),
                'Timeline (Years)': round(risk_obj.timeline_years, 1),  # 使用对象的属性
                'Recommendation': self._get_automation_recommendation(automation_risk_info)
            })

        if automation_data:
            df = pd.DataFrame(automation_data)
            df = df.sort_values('Automation Risk Score', ascending=False)

            excel_path = os.path.join(Config.REPORT_DIR, f'automation_risk_{timestamp}.xlsx')
            df.to_excel(excel_path, index=False)

            print(f"🤖 自动化风险报告: {excel_path}")
    def _get_risk_level(self, risk_score: float) -> str:
        """获取风险等级"""
        if risk_score > 0.7:
            return "极高风险"
        elif risk_score > 0.5:
            return "高风险"
        elif risk_score > 0.3:
            return "中等风险"
        else:
            return "低风险"

    def _get_automation_recommendation(self, automation: Dict) -> str:
        """获取自动化建议"""
        risk_score = automation['risk_score']
        adaptation = automation['adaptation_capability']

        if risk_score > 0.7 and adaptation < 0.4:
            return "⚠️ 高风险+低适应力 - 强烈规避"
        elif risk_score > 0.5 and adaptation < 0.6:
            return "⚠️ 注意自动化转型挑战"
        elif risk_score < 0.3 and adaptation > 0.7:
            return "✅ 低风险+高适应力"
        elif risk_score > 0.5 and adaptation > 0.7:
            return "🔄 高风险但能适应 - 关注转型进展"
        else:
            return "⏳ 风险与适应力平衡"

    def _generate_network_effects_report(self, results: List[Dict], timestamp: str):
        """生成网络效应报告"""
        network_data = []

        for stock in results:
            network = stock['network_effects']

            network_data.append({
                'Symbol': stock['symbol'],
                'Name': stock['name'][:15],
                'Track': stock['track'],
                'Network Effects Score': round(network['metcalfe_value'], 2),
                'Engagement Rate': round(network['engagement_rate'], 2),
                'Cross-Side Effects': round(network['cross_side_effects'], 2),
                'Switching Costs': round(network['switching_costs'], 2),
                'Overall Network Strength': self._calculate_network_strength(network),
                'Platform Type': self._identify_platform_type(network),
                'Competitive Moat': self._assess_competitive_moat(network),
            })

        if network_data:
            df = pd.DataFrame(network_data)
            df = df.sort_values('Network Effects Score', ascending=False)

            excel_path = os.path.join(Config.REPORT_DIR, f'network_effects_{timestamp}.xlsx')
            df.to_excel(excel_path, index=False)

            print(f"🌐 网络效应报告: {excel_path}")

    def _calculate_network_strength(self, network: Dict) -> str:
        """计算网络效应强度"""
        score = (
                network['metcalfe_value'] * 0.4 +
                network['engagement_rate'] * 0.2 +
                network['cross_side_effects'] * 0.2 +
                network['switching_costs'] * 0.2
        )

        if score > 2.0:
            return "极强"
        elif score > 1.5:
            return "强"
        elif score > 1.0:
            return "中等"
        else:
            return "弱"

    def _identify_platform_type(self, network: Dict) -> str:
        """识别平台类型"""
        if network['cross_side_effects'] > 0.7:
            return "双边/多边平台"
        elif network['engagement_rate'] > 0.6:
            return "社交/内容平台"
        elif network['switching_costs'] > 0.7:
            return "企业软件/SaaS"
        else:
            return "传统业务"

    def _assess_competitive_moat(self, network: Dict) -> str:
        """评估竞争护城河"""
        strength = self._calculate_network_strength(network)

        if strength == "极强":
            return "深厚护城河"
        elif strength == "强":
            return "显著护城河"
        elif strength == "中等":
            return "中等护城河"
        else:
            return "薄弱护城河"


# ==============================
# 运行入口
# ==============================

if __name__ == "__main__":
    print("🚀 启动AI时代投资分析系统V2.0")
    print("=" * 80)
    print("寻找'长长的坡，厚厚的雪'投资机会")
    print("=" * 80)

    analyzer = AIEraInvestmentAnalyzer()
    results = analyzer.run_comprehensive_analysis()

    # 输出顶级投资机会
    if results:
        print("\n" + "=" * 80)
        print("🎯 顶级投资机会推荐:")
        print("=" * 80)

        # 按投资吸引力排序
        results.sort(key=lambda x: x['investment_attractiveness']['score'], reverse=True)

        for i, stock in enumerate(results[:10], 1):
            symbol = stock['symbol']
            name = stock['name'][:20]
            grade = stock['investment_attractiveness']['grade']
            score = stock['investment_attractiveness']['score']
            current = stock['current_price']
            iv_neutral = stock['valuations'].get('neutral', 0)
            discount = ((iv_neutral - current) / iv_neutral * 100) if iv_neutral > 0 else 0

            # 主要趋势
            main_trends = []
            for trend, exposure in stock['trend_exposures'].items():
                if exposure > 0.5:
                    main_trends.append(trend)

            print(f"{i:2d}. {symbol:10} {name:20} | 评级: {grade:15} | 得分: {score:.1f}/10")
            print(f"    当前价: ${current:.2f} | 中性估值: ${iv_neutral:.2f} | 折价: {discount:+.1f}%")
            print(f"    主要趋势: {', '.join(main_trends[:2])}")
            print(f"    投资主题: {' | '.join(stock['investment_thesis'][:2])}")
            print()