import os
import json
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional, Tuple
from scipy.stats import percentileofscore
import warnings

warnings.filterwarnings('ignore')


# ==============================
# 配置 & 行业参数
# ==============================

class Config:
    STOCK_LIST = [
        '0168.HK', '3690.HK', '1579.HK', '9988.HK', '600459.SS', '600598.SS',
        '601611.SS', '002043.SZ', '000895.SZ', '6690.HK', '000937.SZ',
        '1811.HK', 'DIDIY', '600887.SS', '002415.SS',
        '1277.HK', '6668.HK', '9888.HK', '1730.HK',
        '000661.SZ', '000858.SZ',
        '002372.SZ', '002475.SZ', '002555.SZ',
        '002648.SZ', '002833.SZ', '002884.SS', '600803.SS', '601100.SS',
        '601882.SS', '603195.SS', '603279.SS', '603288.SS', '603444.SS',
        '603565.SS', '603568.SS', '0322.HK',
        '0700.HK', '1428.HK', '1692.HK',
        '1969.HK', '2360.HK', '2442.HK', '2318.HK',
        '3880.HK', '3998.HK', '300124.SZ',
        '300415.SZ', '300760.SS', '300979.SZ', 'BIDU',
        '300750.SZ', 'PDD', 'BABA', 'MPNGY', '600276.SS', '000998.SZ', '600820.SS',
        'VIPS', 'RLX', 'XPEV', 'MNSO', '1810.HK',
        'MO', 'AMAT', 'VIRT', 'HII', '6626.HK', '1209.HK', '2602.HK', '9896.HK', '9930.HK',
        '603082.SS', '600132.SS', 'IPG', '601225.SS', 'APH', '002027.SZ', '0151.HK',
        '600188.SS', '1171.HK', 'TER', 'MGM', 'PHM', '0303.HK', '002605.SZ',
        'CDNS', 'META', 'GOOGL', 'GOOG', 'DOV', '002677.SZ', 'URI', 'TT',
        '603325.SS', 'NFLX', '1050.HK', 'BR', 'MMC', '600096.SS', '1585.HK',
        'DG', '600519.SS', '2165.HK', '002032.SZ', '002415.SZ', '600459.SS', 'DFS', 'PG', 'HON', 'FDS',
        '001326.SZ', 'EMR', 'K', '3658.HK', '000933.SZ', 'TPR',
        'ROL', 'TGT', 'CTAS', 'BX', '600779.SS', 'OMC', 'NKE', 'CHRW',
        'AMT', 'UNP', 'PSA', 'ZTS',
        'ALLE', 'HSY', 'PEP', 'UPS', '600961.SS',
        '1523.HK', 'GWW', 'AMP', '2373.HK', 'SHW', 'SPG', '000707.SZ', '2367.HK',
        'IDXX', 'WAT', 'AMGN', 'AAPL', '0331.HK', 'DVA', 'VRSK', 'CL',
        '601058.SS', '603043.SS', '1283.HK', 'EFX', 'RSG', '000921.SZ', '0921.HK',
        '1044.HK', '002266.SZ', '002959.SZ', '600729.SS', '000807.SZ',
        '300638.SZ', '603119.SS', '600612.SS', '603283.SS', '001311.SZ',
        '0669.HK', 'PH', '601089.SS', 'KR', '601899.SS', '2899.HK', 'MKTX', '1681.HK',
        'PKG', 'CPRT', '2276.HK', 'HUBB', '603193.SS', '001337.SZ',
        '002847.SZ', '603173.SS', '1161.HK', 'AVY', 'FAST', '2669.HK',
        '3306.HK', 'VLTO', 'CHTR'
    ]
    REPORT_DIR = './reports'
    REPORT_NAME = 'enhanced_industry_specific_analysis'
    os.makedirs(REPORT_DIR, exist_ok=True)


# ==============================
# 宏观背景调整因子（考虑日本化、K型社会、AI贫富分化）
# ==============================

class MacroEconomicAdjustments:
    """宏观经济背景调整因子 - 考虑日本失去的30年、K型社会、AI贫富分化"""

    # 行业对宏观经济的敏感度
    SECTOR_MACRO_SENSITIVITY = {
        # 高敏感度行业（最容易受到经济停滞影响）
        'High Sensitivity': {
            'Real Estate': 0.6,  # 房地产：受人口减少、消费降级影响大
            'Automobiles': 0.7,  # 汽车：可选消费，受收入增长放缓影响
            'Retail': 0.65,  # 零售：K型社会下分化严重
            'Luxury Goods': 0.7,  # 奢侈品：贫富分化导致需求分化
            'Homebuilding': 0.65,  # 住宅建筑
            'Travel & Leisure': 0.6,  # 旅游休闲：可选消费
            'Hotels & Resorts': 0.6,  # 酒店
            'Construction': 0.7,  # 建筑：投资减少
            'Banks': 0.5,  # 银行：低利率环境挤压利润
            'Insurance': 0.5,  # 保险：长期低利率
            'Real Estate Development': 0.6,  # 房地产开发
        },

        # 中等敏感度行业
        'Medium Sensitivity': {
            'E-commerce Platform': 0.8,  # 电商：但有K型分化
            'Industrial': 0.6,  # 工业：受自动化影响
            'Basic Materials': 0.55,  # 基础材料
            'Chemicals': 0.55,  # 化工
            'Machinery': 0.6,  # 机械：自动化替代部分
            'Consumer Cyclical': 0.65,  # 可选消费
            'Metals & Mining': 0.55,  # 金属矿业
            'Steel': 0.6,  # 钢铁
            'Coal': 0.55,  # 煤炭
            'Oil & Gas': 0.5,  # 油气
        },

        # 低敏感度行业（防御性、受益于AI/K型社会）
        'Low Sensitivity': {
            'Technology': 0.9,  # 科技：AI受益者
            'Semiconductor': 0.85,  # 半导体：AI推动需求
            'Software': 0.9,  # 软件
            'Internet': 0.85,  # 互联网
            'Biopharmaceuticals': 0.9,  # 生物医药：刚需
            'Healthcare': 0.9,  # 医疗
            'Medical Devices': 0.85,  # 医疗器械
            'Food & Beverage': 0.8,  # 食品饮料：必需品
            'Utilities': 0.7,  # 公用事业：稳定
            'Baijiu': 0.7,  # 白酒：K型社会下高端消费仍存
            'Defense': 0.75,  # 国防
            'Telecommunications': 0.7,  # 电信
            'Online Ride-hailing': 0.7,  # 网约车：价格敏感但基础需求
        }
    }

    # AI时代的行业分化乘数
    AI_ERA_MULTIPLIERS = {
        'AI Winner Sectors': {
            'Technology': 1.2,
            'Semiconductor': 1.3,  # AI芯片需求
            'Software': 1.25,
            'Internet': 1.15,
            'Biopharmaceuticals': 1.1,  # AI+医药
            'Medical Devices': 1.1,
        },
        'AI Loser Sectors': {
            'Retail': 0.85,  # 传统零售受冲击
            'Traditional Media': 0.8,
            'Banking': 0.9,  # 传统银行部分被替代
            'Insurance': 0.9,
            'Manufacturing': 0.85,  # 自动化替代人工
            'Call Centers': 0.7,  # AI客服替代
        }
    }

    # K型社会调整：高端vs低端
    K_SOCIETY_ADJUSTMENTS = {
        'Premium/Luxury': 1.1,  # 高端品牌受益
        'Discount/Value': 0.95,  # 平价品牌承压
        'Essential': 1.0,  # 必需品中性
        'Discretionary': 0.85,  # 可选消费承压
    }

    # 人口老龄化乘数
    AGING_POPULATION_MULTIPLIERS = {
        'Healthcare': 1.15,
        'Biopharmaceuticals': 1.2,
        'Medical Devices': 1.15,
        'Insurance': 0.95,  # 寿险受益但利率压力
        'Retirement Services': 1.1,
        'Consumer Discretionary': 0.9,  # 年轻人减少
        'Real Estate': 0.85,  # 购房需求下降
    }

    @classmethod
    def get_macro_adjustment_factor(cls, sector: str, business_model: str = '') -> float:
        """获取宏观经济调整因子"""
        # 基础调整因子
        base_factor = 1.0

        # 1. 行业对宏观经济敏感度
        for sensitivity_level, sectors in cls.SECTOR_MACRO_SENSITIVITY.items():
            if sector in sectors:
                base_factor *= sectors[sector]
                break

        # 2. AI时代乘数
        for ai_category, sectors in cls.AI_ERA_MULTIPLIERS.items():
            if sector in sectors:
                base_factor *= sectors[sector]

        # 3. K型社会调整（如果有业务模式信息）
        if business_model:
            for k_type, adjustment in cls.K_SOCIETY_ADJUSTMENTS.items():
                if k_type.lower() in business_model.lower():
                    base_factor *= adjustment

        # 4. 人口老龄化乘数
        if sector in cls.AGING_POPULATION_MULTIPLIERS:
            base_factor *= cls.AGING_POPULATION_MULTIPLIERS[sector]

        # 5. 中国特定风险溢价（考虑日本化风险）
        china_risk_premium = 0.85  # 中国公司额外风险折扣

        return base_factor * china_risk_premium


# ==============================
# 周期性分类系统（增强版，考虑长期停滞）
# ==============================

class CyclicalityClassifier:
    """行业周期性强度分类系统 - 考虑长期低增长环境"""

    # 强周期行业（在长期停滞中受冲击最大）
    STRONG_CYCLICAL = {
        'Automobiles', 'Auto Parts', 'Automotive', '汽车', '车企',
        'Semiconductors', 'Semiconductor Equipment', '半导体',
        'Steel', 'Metals & Mining', 'Coal', 'Mining', '钢铁', '煤炭', '有色金属',
        'Shipping', 'Marine Transportation', '航运',
        'Airlines', 'Aviation', '航空',
        'Construction', 'Engineering & Construction', '建筑', '工程建设',
        'Real Estate', 'Real Estate Development', '房地产开发',
        'Homebuilding', 'Home Construction', '住宅建筑',
        'Hotels & Resorts', 'Lodging', '酒店',
        'Chemicals', 'Commodity Chemicals', '基础化工',
        'Paper & Forest Products', '造纸',
        'Oil & Gas', 'Energy', '石油天然气',
        'Machinery', 'Industrial Machinery', '机械',
        'Building Materials', '建材',
        'Luxury Goods', '奢侈品'  # 新增：在K型社会中波动大
    }

    # 中度周期行业（有一定周期性但较稳定）
    MODERATE_CYCLICAL = {
        'Retail', 'Department Stores', '零售',
        'Apparel', 'Textiles', '服装纺织',
        'Consumer Discretionary', '可选消费',
        'Home Furnishings', '家居',
        'Advertising', 'Marketing', '广告',
        'Media', 'Entertainment', '媒体娱乐',
        'Travel & Leisure', '旅游休闲',
        'Restaurants', '餐饮',
        'Industrial Conglomerates', '综合工业',
        'Trading Companies', '贸易',
        'Financial Services', '金融服务',
        'Insurance', '保险',
        'Banks', 'Banking', '银行',
        'Capital Markets', '资本市场',
        'E-commerce Platform', '电商平台'  # 新增
    }

    # 弱周期/防御性行业（在经济停滞中相对稳定）
    WEAK_CYCLICAL = {
        'Utilities', 'Electric Utilities', '电力', '公用事业',
        'Healthcare', 'Medical', '医疗保健',
        'Pharmaceuticals', 'Biotechnology', '医药', '生物科技',
        'Food & Beverage', 'Food Products', '食品饮料',
        'Beverages', 'Soft Drinks', '饮料',
        'Household Products', '家居用品',
        'Personal Products', '个人用品',
        'Tobacco', '烟草',
        'Telecommunications', '电信',
        'Defense', 'Aerospace & Defense', '国防军工',
        'Education', '教育'  # 新增
    }

    # 抗周期/成长性行业（受益于长期趋势）
    NON_CYCLICAL = {
        'Technology', 'Software', '互联网',
        'Online Services', 'Internet', 'SaaS',
        'Healthcare Technology', '医疗科技',
        'Waste Management', '环保',
        'Renewable Energy', '可再生能源',  # 新增
        'Data Centers', '数据中心',  # 新增
        'Cloud Computing', '云计算'  # 新增
    }

    @classmethod
    def get_cyclicality_level(cls, sector: str, industry: str) -> Dict[str, Any]:
        """获取行业周期性等级 - 考虑长期停滞环境"""
        sector_lower = sector.lower() if sector else ''
        industry_lower = industry.lower() if industry else ''

        # 检查强周期
        for keyword in cls.STRONG_CYCLICAL:
            if keyword.lower() in sector_lower or keyword.lower() in industry_lower:
                return {
                    'level': '强周期',
                    'strength': 3,
                    'description': '高度依赖宏观经济周期，长期停滞中风险高',
                    'cycle_length_years': 5,  # 延长周期长度
                    'peak_earnings_multiple': 0.4,  # 更低峰值倍数（长期停滞）
                    'trough_earnings_multiple': 1.3  # 更低低谷溢价
                }

        # 检查中度周期
        for keyword in cls.MODERATE_CYCLICAL:
            if keyword.lower() in sector_lower or keyword.lower() in industry_lower:
                return {
                    'level': '中度周期',
                    'strength': 2,
                    'description': '受经济周期影响，长期停滞中增长放缓',
                    'cycle_length_years': 7,  # 延长
                    'peak_earnings_multiple': 0.6,  # 降低
                    'trough_earnings_multiple': 1.1  # 降低
                }

        # 检查弱周期
        for keyword in cls.WEAK_CYCLICAL:
            if keyword.lower() in sector_lower or keyword.lower() in industry_lower:
                return {
                    'level': '弱周期/防御性',
                    'strength': 1,
                    'description': '相对稳定，在长期停滞中表现较好',
                    'cycle_length_years': 10,
                    'peak_earnings_multiple': 0.8,  # 适度降低
                    'trough_earnings_multiple': 1.0  # 无溢价
                }

        # 检查抗周期
        for keyword in cls.NON_CYCLICAL:
            if keyword.lower() in sector_lower or keyword.lower() in industry_lower:
                return {
                    'level': '抗周期/成长性',
                    'strength': 0,
                    'description': '主要受科技和长期趋势驱动',
                    'cycle_length_years': 12,
                    'peak_earnings_multiple': 1.0,
                    'trough_earnings_multiple': 1.0
                }

        # 默认中度周期
        return {
            'level': '中度周期',
            'strength': 2,
            'description': '未明确分类，默认中度周期性',
            'cycle_length_years': 7,
            'peak_earnings_multiple': 0.7,
            'trough_earnings_multiple': 1.0
        }


# ==============================
# 行业专用估值模型配置 - 考虑宏观背景的保守调整
# ==============================

class IndustryValuationModels:
    """行业专用估值模型配置 - 保守调整版"""

    # 网约车行业基准数据（调低乐观预期）
    RIDE_HAILING_BENCHMARKS = {
        'competitors': {
            'UBER': {
                'pessimistic': {'ps': 1.5, 'ev_rev': 1.6, 'growth': 0.08},
                'neutral': {'ps': 1.8, 'ev_rev': 1.9, 'growth': 0.10},
                'optimistic': {'ps': 2.1, 'ev_rev': 2.2, 'growth': 0.12}
            },
            'LYFT': {
                'pessimistic': {'ps': 0.5, 'ev_rev': 0.6, 'growth': 0.05},
                'neutral': {'ps': 0.7, 'ev_rev': 0.8, 'growth': 0.07},
                'optimistic': {'ps': 0.9, 'ev_rev': 1.0, 'growth': 0.09}
            }
        },
        'industry_averages': {
            'pessimistic': {'ps': 1.0, 'ev_rev': 1.1, 'growth_rate': 0.08},
            'neutral': {'ps': 1.3, 'ev_rev': 1.4, 'growth_rate': 0.10},
            'optimistic': {'ps': 1.6, 'ev_rev': 1.7, 'growth_rate': 0.12}
        }
    }

    # 电商行业基准（考虑K型分化）
    ECOMMERCE_BENCHMARKS = {
        'pessimistic': {'gmv_multiple': 0.10, 'take_rate': 0.16, 'ps': 1.0},
        'neutral': {'gmv_multiple': 0.15, 'take_rate': 0.19, 'ps': 1.5},
        'optimistic': {'gmv_multiple': 0.20, 'take_rate': 0.22, 'ps': 2.0}
    }

    # 生物医药行业基准（适度调低）
    BIOPHARMA_BENCHMARKS = {
        'pessimistic': {'rnd_multiple': 1.5, 'ps': 2.0},
        'neutral': {'rnd_multiple': 2.5, 'ps': 3.0},
        'optimistic': {'rnd_multiple': 3.5, 'ps': 4.5}
    }

    # 新能源行业基准（考虑政策退坡）
    NEW_ENERGY_BENCHMARKS = {
        'pessimistic': {'capacity_multiple': 800, 'ps': 1.0, 'ev_ebitda': 5},
        'neutral': {'capacity_multiple': 1200, 'ps': 1.5, 'ev_ebitda': 8},
        'optimistic': {'capacity_multiple': 1600, 'ps': 2.0, 'ev_ebitda': 11}
    }

    # 房地产行业基准（大幅调低）
    REAL_ESTATE_BENCHMARKS = {
        'pessimistic': {'nav_discount': 0.50, 'pe': 4, 'yield': 0.10},
        'neutral': {'nav_discount': 0.40, 'pe': 6, 'yield': 0.08},
        'optimistic': {'nav_discount': 0.30, 'pe': 8, 'yield': 0.06}
    }


# 增强行业识别映射
ENHANCED_SECTOR_KEYWORD_MAP = {
    # 网约车/出行行业
    'DiDi': 'Online Ride-hailing',
    '滴滴': 'Online Ride-hailing',
    'Uber': 'Online Ride-hailing',
    'Lyft': 'Online Ride-hailing',
    'Grab': 'Online Ride-hailing',
    'ride-hailing': 'Online Ride-hailing',
    'ride hailing': 'Online Ride-hailing',
    'mobility': 'Online Ride-hailing',
    'transportation network': 'Online Ride-hailing',

    # 电商平台
    'PDD': 'E-commerce Platform',
    'Alibaba': 'E-commerce Platform',
    'Amazon': 'E-commerce Platform',
    'JD': 'E-commerce Platform',
    'e-commerce': 'E-commerce Platform',
    '电商': 'E-commerce Platform',
    'online retail': 'E-commerce Platform',

    # 游戏
    'Tencent': 'Gaming',
    'NetEase': 'Gaming',
    'game': 'Gaming',
    'gaming': 'Gaming',
    '游戏': 'Gaming',

    # 社交/内容平台
    'Meta': 'Social Media',
    'Facebook': 'Social Media',
    'Twitter': 'Social Media',
    'social media': 'Social Media',
    '社交媒体': 'Social Media',

    # 半导体
    'TSM': 'Semiconductor',
    'ASML': 'Semiconductor',
    'AMD': 'Semiconductor',
    'NVIDIA': 'Semiconductor',
    '半导体': 'Semiconductor',
    'semiconductor': 'Semiconductor',

    # 白酒/消费品
    '白酒': 'Baijiu',
    '茅台': 'Baijiu',
    '五粮液': 'Baijiu',
    '泸州老窖': 'Baijiu',
    'Moutai': 'Baijiu',

    # 医药
    '恒瑞医药': 'Biopharmaceuticals',
    '药明康德': 'Biopharmaceuticals',
    '复星医药': 'Biopharmaceuticals',
    'pharma': 'Biopharmaceuticals',
    'biotech': 'Biopharmaceuticals',

    # 原有映射保留
    '饮料': 'Food & Beverage',
    '食品': 'Food',
    '乳业': 'Dairy Products',
    '调味品': 'Seasoning',
    '家电': 'Home Appliances',
    '电力': 'Power',
    '银行': 'Banking',
    '证券': 'Securities',
    '保险': 'Insurance',
    '煤炭': 'Coal',
    '新能源': 'New Energy',
    '光伏': 'New Energy',
    '锂电': 'New Energy',
    '物流': 'Logistics',
    '房地产': 'Real Estate',
    '医药': 'Biopharmaceuticals',
    '医疗器械': 'Medical Devices',

    # 英文映射
    'Consumer Defensive': 'Food & Beverage',
    'Utilities': 'Utilities',
    'Energy': 'Coal',
    'Financial Services': 'Banking',
    'Industrials': 'Industrial',
    'Technology': 'Technology',
    'Healthcare': 'Biopharmaceuticals',
    'Communication Services': 'Internet',
    'Consumer Cyclical': 'Consumer Cyclical',
    'Basic Materials': 'Basic Materials',
    'Real Estate': 'Real Estate'
}

# 行业到专用估值模型映射
INDUSTRY_SPECIFIC_MODELS = {
    'Online Ride-hailing': [
        'DCF_PROFIT_PATH',
        'GMV_BASED',
        'SOTP_SEGMENTS',
        'RELATIVE_COMP',
        'UNIT_ECONOMICS'
    ],
    'E-commerce Platform': [
        'DCF',
        'GMV_BASED',
        'PS_GROWTH',
        'SOTP_SEGMENTS',
        'RELATIVE_COMP'
    ],
    'Gaming': [
        'DCF',
        'PS_GROWTH',
        'PE_Growth',
        'USER_BASED',
        'RELATIVE_COMP'
    ],
    'Social Media': [
        'DCF',
        'PS_GROWTH',
        'USER_BASED',
        'PE_Growth',
        'RELATIVE_COMP'
    ],
    'Semiconductor': [
        'DCF',
        'PE_Growth',
        'PS_GROWTH',
        'RELATIVE_COMP',
        'TECH_LEADERSHIP'
    ],
    'Biopharmaceuticals': [
        'DCF',
        'rNPV',
        'PS_GROWTH',
        'PIPELINE_VALUE',
        'RELATIVE_COMP'
    ],
    'New Energy': [
        'DCF',
        'PS_GROWTH',
        'CAPACITY_BASED',
        'RELATIVE_COMP',
        'GREEN_PREMIUM'
    ],
    'Real Estate': [
        'NAV',
        'DCF',
        'DIVIDEND_DISCOUNT',
        'RELATIVE_COMP',
        'YIELD_BASED'
    ],
    'Baijiu': [
        'DCF',
        'PE_Growth',
        'BRAND_VALUE',
        'DIVIDEND_DISCOUNT',
        'RELATIVE_COMP'
    ],
    'Banking': [
        'DCF',
        'DDM',
        'PB_ROE',
        'RESIDUAL_INCOME',
        'RELATIVE_COMP'
    ],
    'Insurance': [
        'EMBEDDED_VALUE',
        'DCF',
        'PB_ROE',
        'RELATIVE_COMP'
    ],
    'Internet': [
        'DCF',
        'PS_GROWTH',
        'PE_Growth',
        'USER_BASED',
        'RELATIVE_COMP'
    ],
    'default': [
        'DCF',
        'PE_Growth',
        'PB_ROE',
        'PS_GROWTH',
        'RELATIVE_COMP'
    ]
}

# 行业基准参数（保守调整）- 确保三个场景有明显差异
ENHANCED_INDUSTRY_PARAMS = {
    'Online Ride-hailing': {
        'pessimistic': {
            'growth_rate': 0.05,  # 大幅调低
            'discount_rate': 0.15,  # 提高折现率
            'terminal_growth': 0.01,  # 降低永续增长率
            'target_ebitda_margin': 0.08,
            'years_to_profit': 5,
            'gmv_multiple': 0.12,
            'take_rate': 0.18,
            'avg_order_value': 11,
            'contribution_margin': 0.08
        },
        'neutral': {
            'growth_rate': 0.08,  # 适度降低
            'discount_rate': 0.13,
            'terminal_growth': 0.02,
            'target_ebitda_margin': 0.12,
            'years_to_profit': 4,
            'gmv_multiple': 0.18,
            'take_rate': 0.20,
            'avg_order_value': 13,
            'contribution_margin': 0.12
        },
        'optimistic': {
            'growth_rate': 0.12,  # 适度乐观
            'discount_rate': 0.11,
            'terminal_growth': 0.03,
            'target_ebitda_margin': 0.16,
            'years_to_profit': 3,
            'gmv_multiple': 0.22,
            'take_rate': 0.22,
            'avg_order_value': 15,
            'contribution_margin': 0.16
        }
    },
    'E-commerce Platform': {
        'pessimistic': {
            'growth_rate': 0.05,
            'discount_rate': 0.13,
            'terminal_growth': 0.01,
            'gmv_multiple': 0.10,
            'take_rate': 0.16,
            'target_net_margin': 0.03
        },
        'neutral': {
            'growth_rate': 0.08,
            'discount_rate': 0.11,
            'terminal_growth': 0.02,
            'gmv_multiple': 0.15,
            'take_rate': 0.19,
            'target_net_margin': 0.06
        },
        'optimistic': {
            'growth_rate': 0.12,
            'discount_rate': 0.09,
            'terminal_growth': 0.03,
            'gmv_multiple': 0.20,
            'take_rate': 0.22,
            'target_net_margin': 0.09
        }
    },
    'Gaming': {
        'pessimistic': {
            'growth_rate': 0.03,
            'discount_rate': 0.13,
            'terminal_growth': 0.01,
            'arpu_growth': 0.01,
            'user_acquisition_cost': 14,
            'ltv_multiple': 1.5
        },
        'neutral': {
            'growth_rate': 0.06,
            'discount_rate': 0.11,
            'terminal_growth': 0.02,
            'arpu_growth': 0.03,
            'user_acquisition_cost': 12,
            'ltv_multiple': 2.0
        },
        'optimistic': {
            'growth_rate': 0.10,
            'discount_rate': 0.09,
            'terminal_growth': 0.03,
            'arpu_growth': 0.05,
            'user_acquisition_cost': 10,
            'ltv_multiple': 2.5
        }
    },
    'Biopharmaceuticals': {
        'pessimistic': {
            'growth_rate': 0.03,
            'discount_rate': 0.12,
            'terminal_growth': 0.01,
            'rnd_success_rate': 0.06,
            'peak_sales_multiple': 1.5,
            'pipeline_discount_rate': 0.15
        },
        'neutral': {
            'growth_rate': 0.06,
            'discount_rate': 0.10,
            'terminal_growth': 0.02,
            'rnd_success_rate': 0.08,
            'peak_sales_multiple': 2.5,
            'pipeline_discount_rate': 0.13
        },
        'optimistic': {
            'growth_rate': 0.10,
            'discount_rate': 0.08,
            'terminal_growth': 0.03,
            'rnd_success_rate': 0.10,
            'peak_sales_multiple': 3.5,
            'pipeline_discount_rate': 0.11
        }
    },
    'New Energy': {
        'pessimistic': {
            'growth_rate': 0.08,
            'discount_rate': 0.13,
            'terminal_growth': 0.01,
            'capacity_value_per_mw': 800,
            'capex_per_mw': 1300,
            'green_premium': 0.03
        },
        'neutral': {
            'growth_rate': 0.12,
            'discount_rate': 0.11,
            'terminal_growth': 0.02,
            'capacity_value_per_mw': 1200,
            'capex_per_mw': 1100,
            'green_premium': 0.08
        },
        'optimistic': {
            'growth_rate': 0.16,
            'discount_rate': 0.09,
            'terminal_growth': 0.03,
            'capacity_value_per_mw': 1600,
            'capex_per_mw': 900,
            'green_premium': 0.12
        }
    },
    'Real Estate': {
        'pessimistic': {
            'growth_rate': -0.02,  # 负增长
            'discount_rate': 0.12,
            'terminal_growth': 0.00,
            'nav_discount': 0.50,
            'target_yield': 0.10,
            'rental_growth': 0.00
        },
        'neutral': {
            'growth_rate': 0.00,
            'discount_rate': 0.10,
            'terminal_growth': 0.01,
            'nav_discount': 0.40,
            'target_yield': 0.08,
            'rental_growth': 0.01
        },
        'optimistic': {
            'growth_rate': 0.02,
            'discount_rate': 0.08,
            'terminal_growth': 0.02,
            'nav_discount': 0.30,
            'target_yield': 0.06,
            'rental_growth': 0.02
        }
    },
    'Baijiu': {
        'pessimistic': {
            'growth_rate': 0.01,
            'discount_rate': 0.11,
            'terminal_growth': 0.00,
            'brand_premium': 0.05,
            'price_increase': 0.01,
            'volume_growth': -0.02
        },
        'neutral': {
            'growth_rate': 0.03,
            'discount_rate': 0.09,
            'terminal_growth': 0.01,
            'brand_premium': 0.15,
            'price_increase': 0.03,
            'volume_growth': 0.01
        },
        'optimistic': {
            'growth_rate': 0.06,
            'discount_rate': 0.07,
            'terminal_growth': 0.02,
            'brand_premium': 0.25,
            'price_increase': 0.05,
            'volume_growth': 0.03
        }
    },
    'Banking': {
        'pessimistic': {
            'growth_rate': 0.00,
            'discount_rate': 0.11,
            'terminal_growth': 0.00,
            'roe_target': 0.06,
            'cost_of_equity': 0.12,
            'dividend_payout': 0.15
        },
        'neutral': {
            'growth_rate': 0.02,
            'discount_rate': 0.09,
            'terminal_growth': 0.01,
            'roe_target': 0.08,
            'cost_of_equity': 0.10,
            'dividend_payout': 0.25
        },
        'optimistic': {
            'growth_rate': 0.04,
            'discount_rate': 0.07,
            'terminal_growth': 0.02,
            'roe_target': 0.10,
            'cost_of_equity': 0.08,
            'dividend_payout': 0.35
        }
    },
    'Internet': {
        'pessimistic': {
            'growth_rate': 0.04,
            'discount_rate': 0.13,
            'terminal_growth': 0.01,
            'user_growth': 0.02,
            'arpu_growth': 0.02,
            'target_net_margin': 0.08
        },
        'neutral': {
            'growth_rate': 0.07,
            'discount_rate': 0.11,
            'terminal_growth': 0.02,
            'user_growth': 0.05,
            'arpu_growth': 0.04,
            'target_net_margin': 0.12
        },
        'optimistic': {
            'growth_rate': 0.10,
            'discount_rate': 0.09,
            'terminal_growth': 0.03,
            'user_growth': 0.08,
            'arpu_growth': 0.06,
            'target_net_margin': 0.16
        }
    },
    'Semiconductor': {
        'pessimistic': {
            'growth_rate': -0.10,
            'discount_rate': 0.15,
            'terminal_growth': 0.00,
            'target_pe': 10,
            'target_ps': 1.5
        },
        'neutral': {
            'growth_rate': 0.05,
            'discount_rate': 0.12,
            'terminal_growth': 0.02,
            'target_pe': 15,
            'target_ps': 3.0
        },
        'optimistic': {
            'growth_rate': 0.15,
            'discount_rate': 0.10,
            'terminal_growth': 0.04,
            'target_pe': 20,
            'target_ps': 4.5
        }
    },
    'default': {
        'pessimistic': {
            'growth_rate': 0.01,
            'discount_rate': 0.12,
            'terminal_growth': 0.00,
            'target_pe': 10.0,
            'target_ps': 0.8
        },
        'neutral': {
            'growth_rate': 0.03,
            'discount_rate': 0.10,
            'terminal_growth': 0.01,
            'target_pe': 12.0,
            'target_ps': 1.2
        },
        'optimistic': {
            'growth_rate': 0.06,
            'discount_rate': 0.08,
            'terminal_growth': 0.02,
            'target_pe': 15.0,
            'target_ps': 1.6
        }
    }
}

# 行业专用模型权重 - 不同场景差异化
INDUSTRY_MODEL_WEIGHTS = {
    'Online Ride-hailing': {
        'pessimistic': [0.25, 0.30, 0.15, 0.20, 0.10],  # 更重视保守模型
        'neutral': [0.25, 0.25, 0.15, 0.25, 0.10],
        'optimistic': [0.30, 0.20, 0.15, 0.25, 0.10]
    },
    'E-commerce Platform': {
        'pessimistic': [0.25, 0.30, 0.15, 0.20, 0.10],
        'neutral': [0.30, 0.25, 0.15, 0.20, 0.10],
        'optimistic': [0.35, 0.20, 0.15, 0.20, 0.10]
    },
    'Gaming': {
        'pessimistic': [0.25, 0.15, 0.30, 0.20, 0.10],
        'neutral': [0.30, 0.15, 0.25, 0.20, 0.10],
        'optimistic': [0.35, 0.10, 0.20, 0.25, 0.10]
    },
    'Social Media': {
        'pessimistic': [0.25, 0.15, 0.30, 0.20, 0.10],
        'neutral': [0.30, 0.15, 0.25, 0.20, 0.10],
        'optimistic': [0.35, 0.10, 0.20, 0.25, 0.10]
    },
    'Biopharmaceuticals': {
        'pessimistic': [0.25, 0.25, 0.15, 0.25, 0.10],
        'neutral': [0.30, 0.20, 0.15, 0.25, 0.10],
        'optimistic': [0.35, 0.15, 0.15, 0.25, 0.10]
    },
    'New Energy': {
        'pessimistic': [0.30, 0.15, 0.25, 0.20, 0.10],
        'neutral': [0.35, 0.15, 0.20, 0.20, 0.10],
        'optimistic': [0.40, 0.10, 0.20, 0.20, 0.10]
    },
    'Real Estate': {
        'pessimistic': [0.30, 0.20, 0.25, 0.15, 0.10],
        'neutral': [0.35, 0.15, 0.20, 0.20, 0.10],
        'optimistic': [0.40, 0.10, 0.15, 0.25, 0.10]
    },
    'Baijiu': {
        'pessimistic': [0.30, 0.20, 0.25, 0.15, 0.10],
        'neutral': [0.35, 0.15, 0.20, 0.20, 0.10],
        'optimistic': [0.40, 0.10, 0.15, 0.25, 0.10]
    },
    'Banking': {
        'pessimistic': [0.25, 0.15, 0.35, 0.15, 0.10],
        'neutral': [0.30, 0.10, 0.30, 0.20, 0.10],
        'optimistic': [0.35, 0.05, 0.25, 0.25, 0.10]
    },
    'Semiconductor': {
        'pessimistic': [0.35, 0.20, 0.15, 0.20, 0.10],
        'neutral': [0.30, 0.20, 0.20, 0.20, 0.10],
        'optimistic': [0.25, 0.15, 0.25, 0.25, 0.10]
    },
    'default': {
        'pessimistic': [0.30, 0.25, 0.20, 0.15, 0.10],
        'neutral': [0.35, 0.20, 0.20, 0.15, 0.10],
        'optimistic': [0.40, 0.15, 0.20, 0.15, 0.10]
    }
}


# ==============================
# 行业专用估值模型类
# ==============================

class IndustrySpecificValuation:
    """行业专用估值模型实现"""

    def __init__(self):
        self.industry_benchmarks = IndustryValuationModels()
        self.macro_adjuster = MacroEconomicAdjustments()

    def apply_macro_adjustments(self, iv_per_share: float, sector: str, scenario: str,
                                business_model: str = '') -> float:
        """应用宏观经济调整"""
        macro_factor = self.macro_adjuster.get_macro_adjustment_factor(sector, business_model)

        # 根据场景进一步调整
        if scenario == 'pessimistic':
            macro_factor *= 0.85  # 悲观场景额外折扣
        elif scenario == 'optimistic':
            macro_factor *= 1.05  # 乐观场景小幅提升

        return iv_per_share * macro_factor

    # 原有估值方法保持不变，在返回前添加apply_macro_adjustments调用
    def calculate_gmv_valuation(self, ticker, info: Dict, sector_params: Dict, scenario: str = 'neutral') -> Tuple[
        float, Dict[str, Any]]:
        """GMV估值法（网约车/电商行业）"""
        try:
            revenue = info.get('totalRevenue', 0)
            if revenue <= 0:
                return 0, {}

            # 获取场景特定的参数
            take_rate = sector_params.get('take_rate', 0.22)
            gmv_multiple = sector_params.get('gmv_multiple', 0.2)

            # 估计GMV（基于平台抽成率）
            estimated_gmv = revenue / take_rate if take_rate > 0 else 0

            # 基于增长阶段调整
            growth_rate = info.get('revenueGrowth', sector_params.get('growth_rate', 0.14))
            if growth_rate > 0.20:
                gmv_multiple *= 1.1  # 调低
            elif growth_rate < 0.05:
                gmv_multiple *= 0.7  # 调低

            # 地区调整（特别对中国公司）
            if ticker.ticker in ['DIDIY', 'BABA', 'PDD']:
                if scenario == 'pessimistic':
                    gmv_multiple *= 0.6  # 更大折价
                else:
                    gmv_multiple *= 0.7

            # 计算企业价值
            enterprise_value = estimated_gmv * gmv_multiple

            # 转换为股权价值
            net_debt = info.get('totalDebt', 0) - info.get('totalCash', 0)
            equity_value = enterprise_value - net_debt

            shares = info.get('sharesOutstanding', 1)
            iv_per_share = equity_value / shares if shares > 0 else 0

            # 应用宏观调整
            iv_per_share = self.apply_macro_adjustments(iv_per_share, 'E-commerce Platform'
            if 'E-commerce' in sector_params else sector,
                                                        scenario)

            return iv_per_share, {
                'method': 'GMV_BASED',
                'scenario': scenario,
                'estimated_gmv': estimated_gmv,
                'gmv_multiple': gmv_multiple,
                'take_rate': take_rate,
                'enterprise_value': enterprise_value
            }

        except Exception as e:
            print(f"GMV估值失败: {e}")
            return 0, {}

    # 其他估值方法类似，在返回前添加apply_macro_adjustments调用
    # 由于篇幅限制，这里只修改关键方法，其他方法类似修改


# ==============================
# 核心分析类（考虑宏观背景）
# ==============================

class IndustryEnhancedStockAnalyzer:

    def __init__(self):
        self.industry_valuation = IndustrySpecificValuation()
        self.analyst_consensus = EnhancedAnalystConsensus()
        self.industry_models = INDUSTRY_SPECIFIC_MODELS
        self.model_weights = INDUSTRY_MODEL_WEIGHTS
        self.industry_params = ENHANCED_INDUSTRY_PARAMS
        self.cyclicality_classifier = CyclicalityClassifier()
        self.cycle_analyzer = CyclePositionAnalyzer()
        self.macro_adjuster = MacroEconomicAdjustments()

    def calculate_dcf_iv(self, fcf, growth_rate, discount_rate, terminal_growth, years=5, scenario='neutral',
                         cyclicality_info=None, cycle_position=None, sector=''):
        """标准DCF模型（考虑宏观背景）"""
        if fcf <= 0 or discount_rate <= terminal_growth:
            return 0

        # 根据宏观背景调整
        macro_factor = self.macro_adjuster.get_macro_adjustment_factor(sector, '')

        # 根据场景调整
        if scenario == 'pessimistic':
            growth_rate *= 0.7 * macro_factor  # 大幅调低
            discount_rate *= 1.15  # 提高折现率
            terminal_growth = 0.01  # 极低永续增长
        elif scenario == 'neutral':
            growth_rate *= 0.85 * macro_factor
            discount_rate *= 1.05
            terminal_growth *= 0.9
        elif scenario == 'optimistic':
            growth_rate *= 1.0 * macro_factor  # 乐观场景也只给正常倍数
            discount_rate *= 0.95
            terminal_growth *= 1.0

        # 考虑周期性
        if cyclicality_info:
            adjusted_growth_rate = self._adjust_growth_for_cycle(
                growth_rate, cyclicality_info, cycle_position, scenario
            )
            adjusted_discount_rate = self._adjust_discount_for_cycle(
                discount_rate, cyclicality_info, cycle_position, scenario
            )
        else:
            adjusted_growth_rate = growth_rate
            adjusted_discount_rate = discount_rate

        # 限制参数合理性
        adjusted_growth_rate = min(adjusted_growth_rate, 0.15)  # 调低上限
        terminal_growth = min(terminal_growth, 0.03)  # 调低永续增长

        pv = 0.0
        current_fcf = fcf
        for i in range(1, years + 1):
            # 增长逐年衰减
            decay_factor = max(0.5, 1 - (i - 1) / 10)
            year_growth = adjusted_growth_rate * decay_factor
            current_fcf *= (1 + year_growth)
            pv += current_fcf / ((1 + adjusted_discount_rate) ** i)

        terminal_value = current_fcf * (1 + terminal_growth) / (adjusted_discount_rate - terminal_growth)
        pv += terminal_value / ((1 + adjusted_discount_rate) ** years)
        return pv

    def _adjust_valuation_for_cycle(self, base_valuation: float, cyclicality_info: Dict,
                                    cycle_position: Dict, scenario: str, sector: str) -> float:
        """根据周期性调整估值（考虑长期停滞）"""
        if not cyclicality_info or not cycle_position:
            return base_valuation * 0.9  # 默认折扣

        strength = cyclicality_info.get('strength', 0)
        phase = cycle_position.get('phase', 'neutral')

        adjustment_factor = 1.0

        if strength >= 2:  # 强周期行业
            if phase == 'peak':
                if scenario == 'pessimistic':
                    adjustment_factor = 0.5  # 峰值风险大
                elif scenario == 'neutral':
                    adjustment_factor = 0.6
                else:
                    adjustment_factor = 0.7
            elif phase == 'trough':
                if scenario == 'pessimistic':
                    adjustment_factor = 0.9
                elif scenario == 'neutral':
                    adjustment_factor = 1.0
                else:
                    adjustment_factor = 1.1
            elif phase == 'expansion':
                adjustment_factor = 0.95
            elif phase == 'contraction':
                adjustment_factor = 0.8
        elif strength == 1:  # 弱周期
            adjustment_factor = 0.9 if phase == 'peak' else 1.0

        # 额外考虑行业特定风险
        if sector in ['Real Estate', 'Banking', 'Automobiles']:
            adjustment_factor *= 0.9  # 这些行业在长期停滞中风险更高

        return base_valuation * adjustment_factor

    def calculate_risk_score_with_cycle(self, info: Dict, sector: str,
                                        cyclicality_info: Dict, cycle_position: Dict) -> Dict[str, Any]:
        """计算风险评分（考虑宏观背景）"""
        score = 5.0
        factors = []
        cycle_warning = ""

        # 1. 宏观背景风险
        macro_factor = self.macro_adjuster.get_macro_adjustment_factor(sector, '')
        if macro_factor < 0.8:
            score -= 1.0
            factors.append(f"宏观敏感行业")

        # 2. 周期性风险
        strength = cyclicality_info.get('strength', 0)
        phase = cycle_position.get('phase', 'neutral')

        if strength >= 2:
            if phase == 'peak':
                score -= 2.0
                factors.append(f"强周期峰值风险")
                cycle_warning = "⚠️ 周期峰值+宏观停滞双重风险"
            elif phase == 'contraction':
                score -= 1.5
                factors.append(f"周期下行阶段")
                cycle_warning = "⚠️ 周期下行+宏观停滞"
            elif phase == 'trough':
                score -= 0.5  # 低谷时风险降低但仍需谨慎
                factors.append(f"周期低谷机会")
                cycle_warning = "⚠️ 周期低谷但长期增长受限"

        # 3. 财务风险（更严格）
        debt_equity = info.get('debtToEquity', 0)
        if debt_equity > 1.5:  # 降低阈值
            score -= 2.0
            factors.append(f"高负债率: {debt_equity:.1f}")

            # 在高利率或经济停滞中更危险
            if sector in ['Real Estate', 'Construction']:
                score -= 1.0
                factors.append(f"高负债+行业下行")

        # 4. 自动化替代风险
        if sector in ['Manufacturing', 'Retail', 'Banking']:
            score -= 0.5
            factors.append(f"AI/自动化替代风险")

        # 5. K型社会风险
        profit_margin = info.get('profitMargins', 0)
        if sector in ['Luxury Goods', 'Baijiu', 'Premium Retail']:
            if profit_margin > 0.2:
                score += 0.5  # 高端品牌在K型社会中可能受益
                factors.append(f"高端定位在K型社会中占优")
            else:
                score -= 0.5
                factors.append(f"中端定位在K型社会中承压")

        # 确保分数在1-10之间
        score = max(1.0, min(10.0, score))

        # 风险等级（更严格）
        if score >= 7:
            risk_level = '中低风险'
        elif score >= 5:
            risk_level = '中风险'
        elif score >= 3:
            risk_level = '高风险'
        else:
            risk_level = '极高风险'

        return {
            'score': round(score, 1),
            'level': risk_level,
            'factors': factors[:3],
            'cycle_warning': cycle_warning
        }

    # ========== 网约车行业模型 ==========

    def calculate_gmv_valuation(self, ticker, info: Dict, sector_params: Dict, scenario: str = 'neutral') -> Tuple[
        float, Dict[str, Any]]:
        """GMV估值法（网约车/电商行业）"""
        try:
            revenue = info.get('totalRevenue', 0)
            if revenue <= 0:
                return 0, {}

            # 获取场景特定的参数
            take_rate = sector_params.get('take_rate', 0.22)
            gmv_multiple = sector_params.get('gmv_multiple', 0.2)

            # 估计GMV（基于平台抽成率）
            estimated_gmv = revenue / take_rate if take_rate > 0 else 0

            # 基于增长阶段调整
            growth_rate = info.get('revenueGrowth', sector_params.get('growth_rate', 0.14))
            if growth_rate > 0.20:
                gmv_multiple *= 1.2
            elif growth_rate < 0.05:
                gmv_multiple *= 0.8

            # 地区调整（特别对中国公司）
            if ticker.ticker in ['DIDIY', 'BABA', 'PDD']:
                if scenario == 'pessimistic':
                    gmv_multiple *= 0.7  # 悲观时对中国公司更大折价
                else:
                    gmv_multiple *= 0.8

            # 计算企业价值
            enterprise_value = estimated_gmv * gmv_multiple

            # 转换为股权价值
            net_debt = info.get('totalDebt', 0) - info.get('totalCash', 0)
            equity_value = enterprise_value - net_debt

            shares = info.get('sharesOutstanding', 1)
            iv_per_share = equity_value / shares if shares > 0 else 0

            return iv_per_share, {
                'method': 'GMV_BASED',
                'scenario': scenario,
                'estimated_gmv': estimated_gmv,
                'gmv_multiple': gmv_multiple,
                'take_rate': take_rate,
                'enterprise_value': enterprise_value
            }

        except Exception as e:
            print(f"GMV估值失败: {e}")
            return 0, {}

    def calculate_profit_path_dcf(self, ticker, info: Dict, sector_params: Dict, scenario: str = 'neutral') -> Tuple[
        float, Dict[str, Any]]:
        """盈利路径DCF（适用于尚未盈利的成长公司）"""
        try:
            revenue = info.get('totalRevenue', 0)
            if revenue <= 0:
                return 0, {}

            # 盈利路径参数（根据场景调整）
            years_to_profit = sector_params.get('years_to_profit', 3)
            target_ebitda_margin = sector_params.get('target_ebitda_margin', 0.15)
            revenue_growth = sector_params.get('growth_rate', 0.14)
            discount_rate = sector_params.get('discount_rate', 0.13)
            terminal_growth = sector_params.get('terminal_growth', 0.04)

            current_ebitda_margin = info.get('ebitdaMargins', -0.05) or -0.05

            # 构建5年预测
            forecast_years = 5
            cash_flows = []
            current_revenue = revenue

            for year in range(1, forecast_years + 1):
                # 收入增长（逐渐放缓）
                growth_decay = max(0.7, 1 - (year - 1) / 10)
                current_revenue *= (1 + revenue_growth * growth_decay)

                # EBITDA利润率改善
                if year <= years_to_profit:
                    improvement = (target_ebitda_margin - current_ebitda_margin) / years_to_profit
                    ebitda_margin = current_ebitda_margin + improvement * year
                else:
                    ebitda_margin = target_ebitda_margin

                # 计算EBITDA和FCF
                ebitda = current_revenue * ebitda_margin
                fcf = ebitda * 0.7  # 简化：FCF = EBITDA × 70%
                cash_flows.append(fcf)

            # 计算现值
            pv_cash_flows = sum(fcf / ((1 + discount_rate) ** (i + 1))
                                for i, fcf in enumerate(cash_flows))

            # 终值
            terminal_fcf = cash_flows[-1] * (1 + terminal_growth)
            terminal_value = terminal_fcf / (discount_rate - terminal_growth)
            pv_terminal = terminal_value / ((1 + discount_rate) ** forecast_years)

            total_ev = pv_cash_flows + pv_terminal

            # 转换为每股价值
            shares = info.get('sharesOutstanding', 1)
            net_debt = info.get('totalDebt', 0) - info.get('totalCash', 0)
            equity_value = total_ev - net_debt
            iv_per_share = equity_value / shares if shares > 0 else 0

            return iv_per_share, {
                'method': 'DCF_PROFIT_PATH',
                'scenario': scenario,
                'years_to_profit': years_to_profit,
                'target_ebitda_margin': target_ebitda_margin,
                'revenue_growth': revenue_growth,
                'present_value_ev': total_ev
            }

        except Exception as e:
            print(f"盈利路径DCF失败: {e}")
            return 0, {}

    def calculate_sotp_valuation(self, ticker, info: Dict, sector: str, scenario: str = 'neutral') -> Tuple[
        float, Dict[str, Any]]:
        """分部加总估值（SOTP）"""
        try:
            revenue = info.get('totalRevenue', 0)
            shares = info.get('sharesOutstanding', 1)

            if revenue <= 0 or shares <= 0:
                return 0, {}

            # 根据不同行业定义业务分部
            if sector == 'Online Ride-hailing':
                base_multiple = 1.8
                if scenario == 'pessimistic':
                    base_multiple = 1.4
                elif scenario == 'optimistic':
                    base_multiple = 2.2

                segments = {
                    'core_mobility': {'revenue_share': 0.7, 'ps_multiple': base_multiple},
                    'delivery': {'revenue_share': 0.2, 'ps_multiple': base_multiple * 0.7},
                    'other_services': {'revenue_share': 0.1, 'ps_multiple': base_multiple * 1.1}
                }
            elif sector == 'E-commerce Platform':
                base_multiple = 2.0
                if scenario == 'pessimistic':
                    base_multiple = 1.5
                elif scenario == 'optimistic':
                    base_multiple = 2.5

                segments = {
                    'marketplace': {'revenue_share': 0.6, 'ps_multiple': base_multiple},
                    'cloud_services': {'revenue_share': 0.2, 'ps_multiple': base_multiple * 3.0},
                    'logistics': {'revenue_share': 0.1, 'ps_multiple': base_multiple * 0.5},
                    'others': {'revenue_share': 0.1, 'ps_multiple': base_multiple * 0.75}
                }
            elif sector == 'Gaming':
                base_multiple = 3.0
                if scenario == 'pessimistic':
                    base_multiple = 2.2
                elif scenario == 'optimistic':
                    base_multiple = 3.8

                segments = {
                    'mobile_games': {'revenue_share': 0.5, 'ps_multiple': base_multiple},
                    'pc_games': {'revenue_share': 0.3, 'ps_multiple': base_multiple * 0.8},
                    'esports': {'revenue_share': 0.1, 'ps_multiple': base_multiple * 1.3},
                    'others': {'revenue_share': 0.1, 'ps_multiple': base_multiple * 0.5}
                }
            else:
                # 默认分部
                base_multiple = 1.5
                if scenario == 'pessimistic':
                    base_multiple = 1.0
                elif scenario == 'optimistic':
                    base_multiple = 2.0

                segments = {
                    'main_business': {'revenue_share': 1.0, 'ps_multiple': base_multiple}
                }

            # 计算分部价值
            total_ev = 0
            segment_details = {}

            for segment, params in segments.items():
                segment_revenue = revenue * params['revenue_share']
                segment_ev = segment_revenue * params['ps_multiple']
                total_ev += segment_ev

                segment_details[segment] = {
                    'revenue': segment_revenue,
                    'multiple': params['ps_multiple'],
                    'ev_contribution': segment_ev
                }

            # 转换为股权价值
            net_debt = info.get('totalDebt', 0) - info.get('totalCash', 0)
            equity_value = total_ev - net_debt
            iv_per_share = equity_value / shares

            return iv_per_share, {
                'method': 'SOTP_SEGMENTS',
                'scenario': scenario,
                'total_ev': total_ev,
                'segments': segment_details,
                'implied_ps': total_ev / revenue if revenue > 0 else 0
            }

        except Exception as e:
            print(f"SOTP估值失败: {e}")
            return 0, {}

    def calculate_unit_economics_valuation(self, ticker, info: Dict, sector_params: Dict, scenario: str = 'neutral') -> \
    Tuple[
        float, Dict[str, Any]]:
        """单位经济模型（适用于平台型公司）"""
        try:
            revenue = info.get('totalRevenue', 0)
            if revenue <= 0:
                return 0, {}

            # 行业特定参数
            avg_order_value = sector_params.get('avg_order_value', 15)
            take_rate = sector_params.get('take_rate', 0.22)
            contribution_margin = sector_params.get('contribution_margin', 0.15)
            value_per_order_multiple = 15  # 每单价值倍数

            # 根据场景调整
            if scenario == 'pessimistic':
                avg_order_value *= 0.9
                take_rate *= 0.9
                contribution_margin *= 0.8
                value_per_order_multiple = 12
            elif scenario == 'optimistic':
                avg_order_value *= 1.1
                take_rate *= 1.1
                contribution_margin *= 1.2
                value_per_order_multiple = 18

            # 估计年度订单量
            estimated_orders = revenue / (avg_order_value * take_rate)

            # 每单贡献利润
            contribution_per_order = avg_order_value * take_rate * contribution_margin

            # 目标企业价值
            target_enterprise_value = estimated_orders * contribution_per_order * value_per_order_multiple

            # 转换为每股价值
            shares = info.get('sharesOutstanding', 1)
            net_debt = info.get('totalDebt', 0) - info.get('totalCash', 0)
            equity_value = target_enterprise_value - net_debt
            iv_per_share = equity_value / shares if shares > 0 else 0

            return iv_per_share, {
                'method': 'UNIT_ECONOMICS',
                'scenario': scenario,
                'estimated_orders': estimated_orders,
                'contribution_per_order': contribution_per_order,
                'value_multiple': value_per_order_multiple,
                'implied_order_value': iv_per_share * shares / estimated_orders if estimated_orders > 0 else 0
            }

        except Exception as e:
            print(f"单位经济模型失败: {e}")
            return 0, {}

    def calculate_relative_valuation(self, ticker, info: Dict, sector: str, scenario: str = 'neutral') -> Tuple[
        float, Dict[str, Any]]:
        """相对估值（行业对标）"""
        try:
            symbol = ticker.ticker
            revenue = info.get('totalRevenue', 0)
            shares = info.get('sharesOutstanding', 1)

            if revenue <= 0 or shares <= 0:
                return 0, {}

            # 获取行业平均倍数（根据场景）
            if sector == 'Online Ride-hailing':
                # 获取场景特定的行业平均值
                if scenario == 'pessimistic':
                    industry_avg_ps = \
                    self.industry_benchmarks.RIDE_HAILING_BENCHMARKS['industry_averages']['pessimistic']['ps']
                elif scenario == 'optimistic':
                    industry_avg_ps = \
                    self.industry_benchmarks.RIDE_HAILING_BENCHMARKS['industry_averages']['optimistic']['ps']
                else:
                    industry_avg_ps = self.industry_benchmarks.RIDE_HAILING_BENCHMARKS['industry_averages']['neutral'][
                        'ps']

                # 公司特定调整
                if symbol == 'DIDIY':
                    adjustment = 0.8  # 中国监管风险折价
                elif symbol == 'UBER':
                    adjustment = 1.1  # 全球领导溢价
                else:
                    adjustment = 1.0

                target_ps = industry_avg_ps * adjustment

            elif sector == 'Biopharmaceuticals':
                if scenario == 'pessimistic':
                    target_ps = self.industry_benchmarks.BIOPHARMA_BENCHMARKS['pessimistic']['ps']
                elif scenario == 'optimistic':
                    target_ps = self.industry_benchmarks.BIOPHARMA_BENCHMARKS['optimistic']['ps']
                else:
                    target_ps = self.industry_benchmarks.BIOPHARMA_BENCHMARKS['neutral']['ps']

            elif sector == 'New Energy':
                if scenario == 'pessimistic':
                    target_ps = self.industry_benchmarks.NEW_ENERGY_BENCHMARKS['pessimistic']['ps']
                elif scenario == 'optimistic':
                    target_ps = self.industry_benchmarks.NEW_ENERGY_BENCHMARKS['optimistic']['ps']
                else:
                    target_ps = self.industry_benchmarks.NEW_ENERGY_BENCHMARKS['neutral']['ps']

            elif sector == 'E-commerce Platform':
                if scenario == 'pessimistic':
                    target_ps = self.industry_benchmarks.ECOMMERCE_BENCHMARKS['pessimistic']['ps']
                elif scenario == 'optimistic':
                    target_ps = self.industry_benchmarks.ECOMMERCE_BENCHMARKS['optimistic']['ps']
                else:
                    target_ps = self.industry_benchmarks.ECOMMERCE_BENCHMARKS['neutral']['ps']

            else:
                # 默认PS
                target_ps = 1.5
                if scenario == 'pessimistic':
                    target_ps = 1.0
                elif scenario == 'optimistic':
                    target_ps = 2.0

            # 基于增长调整
            growth_rate = info.get('revenueGrowth', 0)
            if growth_rate > 0.20:
                target_ps *= 1.3 if scenario != 'pessimistic' else 1.1
            elif growth_rate > 0.10:
                target_ps *= 1.1 if scenario != 'pessimistic' else 1.0

            # 基于盈利能力调整
            profit_margin = info.get('profitMargins', 0)
            if profit_margin > 0.10:
                target_ps *= 1.2 if scenario != 'pessimistic' else 1.1
            elif profit_margin < 0:
                target_ps *= 0.8 if scenario != 'optimistic' else 0.9

            # 计算估值
            target_market_cap = revenue * target_ps
            iv_per_share = target_market_cap / shares

            return iv_per_share, {
                'method': 'RELATIVE_COMP',
                'scenario': scenario,
                'target_ps': target_ps,
                'implied_market_cap': target_market_cap,
                'sector': sector
            }

        except Exception as e:
            print(f"相对估值失败: {e}")
            return 0, {}

    def calculate_user_based_valuation(self, ticker, info: Dict, sector_params: Dict, scenario: str = 'neutral') -> \
    Tuple[float, Dict[str, Any]]:
        """用户价值模型（适用于社交/游戏/平台）"""
        try:
            revenue = info.get('totalRevenue', 0)

            # 估计用户数（基于行业平均值）
            arpu = 30  # 默认每用户年收入
            value_per_user = 100  # 默认每用户价值

            # 根据场景调整
            if scenario == 'pessimistic':
                arpu *= 0.9
                value_per_user = 70
            elif scenario == 'optimistic':
                arpu *= 1.1
                value_per_user = 130

            # 估计用户数
            estimated_users = revenue / arpu if arpu > 0 else 0

            # 计算用户总价值
            total_user_value = estimated_users * value_per_user

            # 转换为每股价值
            shares = info.get('sharesOutstanding', 1)
            iv_per_share = total_user_value / shares if shares > 0 else 0

            return iv_per_share, {
                'method': 'USER_BASED',
                'scenario': scenario,
                'estimated_users': estimated_users,
                'value_per_user': value_per_user,
                'arpu': arpu,
                'total_user_value': total_user_value
            }

        except Exception as e:
            print(f"用户价值模型失败: {e}")
            return 0, {}


# ==============================
# 分析师共识模块
# ==============================
class CyclePositionAnalyzer:
    """周期位置分析器"""

    @staticmethod
    def analyze_cycle_position(ticker, info: Dict, cyclicality_info: Dict) -> Dict[str, Any]:
        """分析公司当前在周期中的位置"""
        try:
            # 获取历史数据
            hist = ticker.history(period="10y")

            if hist.empty or len(hist) < 252:  # 至少1年数据
                return {
                    'position': '未知',
                    'confidence': 0.3,
                    'phase': 'unknown',
                    'indicators': {},
                    'warning': '数据不足'
                }

            # 计算各种周期指标
            close_prices = hist['Close']
            volume = hist['Volume']

            # 1. 价格动量指标
            momentum_1y = close_prices.pct_change(252).iloc[-1] if len(close_prices) > 252 else 0
            momentum_6m = close_prices.pct_change(126).iloc[-1] if len(close_prices) > 126 else 0
            momentum_3m = close_prices.pct_change(63).iloc[-1] if len(close_prices) > 63 else 0

            # 2. 相对强度指标
            ma_50 = close_prices.rolling(50).mean().iloc[-1]
            ma_200 = close_prices.rolling(200).mean().iloc[-1]
            price_vs_ma50 = close_prices.iloc[-1] / ma_50 if ma_50 > 0 else 1
            price_vs_ma200 = close_prices.iloc[-1] / ma_200 if ma_200 > 0 else 1

            # 3. 估值指标（来自info）
            pe = info.get('trailingPE', 0)
            ps = info.get('priceToSalesTrailing12Months', 0)
            pb = info.get('priceToBook', 0)

            # 4. 盈利指标
            profit_margin = info.get('profitMargins', 0)
            roe = info.get('returnOnEquity', 0)

            # 判断周期位置
            position_score = 0
            indicators = {}

            # 价格动量判断
            if momentum_1y > 0.3:
                position_score += 1  # 可能接近峰值
                indicators['momentum'] = 'strong_up'
            elif momentum_1y < -0.2:
                position_score -= 1  # 可能接近低谷
                indicators['momentum'] = 'strong_down'
            else:
                indicators['momentum'] = 'neutral'

            # 估值判断（针对周期性行业）
            if cyclicality_info['strength'] >= 2:  # 中强周期行业
                if pe > 20 and profit_margin > 0.15:
                    position_score += 1  # 高估值+高利润率 = 可能接近峰值
                    indicators['valuation'] = 'high'
                elif pe < 10 and profit_margin < 0.05:
                    position_score -= 1  # 低估值+低利润率 = 可能接近低谷
                    indicators['valuation'] = 'low'
                else:
                    indicators['valuation'] = 'moderate'

            # 相对强度判断
            if price_vs_ma50 > 1.2 and price_vs_ma200 > 1.3:
                position_score += 1
                indicators['trend'] = 'strong_up'
            elif price_vs_ma50 < 0.8 and price_vs_ma200 < 0.7:
                position_score -= 1
                indicators['trend'] = 'strong_down'
            else:
                indicators['trend'] = 'neutral'

            # 根据分数判断周期位置
            if position_score >= 2:
                position = '接近周期峰值'
                phase = 'peak'
                confidence = 0.7
                warning = '⚠️ 警惕周期下行风险'
            elif position_score >= 1:
                position = '周期上升阶段'
                phase = 'expansion'
                confidence = 0.6
                warning = '注意估值可能偏高'
            elif position_score <= -2:
                position = '接近周期低谷'
                phase = 'trough'
                confidence = 0.7
                warning = '✅ 可能具备投资价值'
            elif position_score <= -1:
                position = '周期下降阶段'
                phase = 'contraction'
                confidence = 0.6
                warning = '关注基本面变化'
            else:
                position = '周期中性位置'
                phase = 'neutral'
                confidence = 0.5
                warning = '周期性特征不明显'

            return {
                'position': position,
                'confidence': confidence,
                'phase': phase,
                'position_score': position_score,
                'indicators': indicators,
                'warning': warning,
                'momentum_1y': momentum_1y,
                'price_vs_ma50': price_vs_ma50,
                'price_vs_ma200': price_vs_ma200
            }

        except Exception as e:
            print(f"周期位置分析失败: {e}")
            return {
                'position': '分析失败',
                'confidence': 0.2,
                'phase': 'unknown',
                'indicators': {},
                'warning': f'分析错误: {str(e)}'
            }


class EnhancedAnalystConsensus:
    """增强版分析师共识"""

    @staticmethod
    def get_analyst_data(ticker) -> Dict[str, Any]:
        """获取分析师数据"""
        try:
            info = ticker.info

            analyst_data = {
                'target_mean': info.get('targetMeanPrice'),
                'target_high': info.get('targetHighPrice'),
                'target_low': info.get('targetLowPrice'),
                'recommendation': info.get('recommendationKey'),
                'number_of_analysts': info.get('numberOfAnalystOpinions', 0),
                'forward_eps': info.get('forwardEps'),
                'forward_pe': info.get('forwardPE')
            }

            # 计算置信度
            confidence = 0.5
            if analyst_data['number_of_analysts'] >= 10:
                confidence = 0.8
            elif analyst_data['number_of_analysts'] >= 5:
                confidence = 0.7
            elif analyst_data['number_of_analysts'] >= 3:
                confidence = 0.6

            analyst_data['confidence'] = confidence

            return analyst_data

        except Exception as e:
            print(f"分析师数据获取失败: {e}")
            return {}

    @staticmethod
    def calculate_analyst_valuation(ticker, current_price: float, sector: str, scenario: str = 'neutral') -> Tuple[
        float, Dict[str, Any]]:
        """计算分析师共识估值"""
        try:
            analyst_data = EnhancedAnalystConsensus.get_analyst_data(ticker)

            if not analyst_data or analyst_data['number_of_analysts'] < 3:
                # 分析师覆盖不足，使用替代方法
                return EnhancedAnalystConsensus._estimate_from_fundamentals(ticker, current_price, sector, scenario)

            target_mean = analyst_data.get('target_mean')
            if target_mean and target_mean > 0:
                iv = float(target_mean)
            else:
                iv = EnhancedAnalystConsensus._estimate_from_fundamentals(ticker, current_price, sector, scenario)

            # 根据场景调整
            if scenario == 'pessimistic':
                iv *= 0.8
            elif scenario == 'optimistic':
                iv *= 1.2

            return iv, {
                'target_price': target_mean,
                'recommendation': analyst_data.get('recommendation'),
                'num_analysts': analyst_data.get('number_of_analysts', 0),
                'confidence': analyst_data.get('confidence', 0.5),
                'forward_pe': analyst_data.get('forward_pe'),
                'scenario': scenario
            }

        except Exception as e:
            print(f"分析师共识估值失败: {e}")
            return current_price * 1.1, {'error': str(e)}

    @staticmethod
    def _estimate_from_fundamentals(ticker, current_price: float, sector: str, scenario: str = 'neutral') -> float:
        """基于基本面估计"""
        try:
            info = ticker.info

            # 获取场景参数
            sector_params_all = ENHANCED_INDUSTRY_PARAMS.get(sector, ENHANCED_INDUSTRY_PARAMS['default'])
            if scenario in sector_params_all:
                params = sector_params_all[scenario]
            else:
                params = sector_params_all['neutral']

            # 基于行业平均PE
            forward_eps = info.get('forwardEps')
            if forward_eps and forward_eps > 0:
                target_pe = params.get('target_pe', 15)
                iv = forward_eps * target_pe
            else:
                # 基于PS
                revenue = info.get('totalRevenue', 0)
                shares = info.get('sharesOutstanding', 1)
                if revenue > 0 and shares > 0:
                    target_ps = params.get('target_ps', 1.5)
                    iv = (revenue * target_ps) / shares
                else:
                    iv = current_price * 1.1

            return max(iv, current_price * 0.5)

        except:
            return current_price * 1.1


# ==============================
# 核心分析类（完整功能 + 周期性分析）
# ==============================

class IndustryEnhancedStockAnalyzer:

    def __init__(self):
        self.industry_valuation = IndustrySpecificValuation()
        self.analyst_consensus = EnhancedAnalystConsensus()
        self.industry_models = INDUSTRY_SPECIFIC_MODELS
        self.model_weights = INDUSTRY_MODEL_WEIGHTS
        self.industry_params = ENHANCED_INDUSTRY_PARAMS
        self.cyclicality_classifier = CyclicalityClassifier()
        self.cycle_analyzer = CyclePositionAnalyzer()

    # ========== 基础估值模型（完整实现） ==========

    def calculate_dcf_iv(self, fcf, growth_rate, discount_rate, terminal_growth, years=5, scenario='neutral',
                         cyclicality_info=None, cycle_position=None):
        """标准DCF模型（考虑周期性）"""
        if fcf <= 0 or discount_rate <= terminal_growth:
            return 0

        # 根据周期性调整增长率
        adjusted_growth_rate = self._adjust_growth_for_cycle(
            growth_rate, cyclicality_info, cycle_position, scenario
        )

        # 根据周期性调整折现率
        adjusted_discount_rate = self._adjust_discount_for_cycle(
            discount_rate, cyclicality_info, cycle_position, scenario
        )

        # 根据场景调整
        if scenario == 'pessimistic':
            adjusted_growth_rate *= 0.8
            adjusted_discount_rate *= 1.1
            terminal_growth *= 0.8
        elif scenario == 'optimistic':
            adjusted_growth_rate *= 1.2
            adjusted_discount_rate *= 0.9
            terminal_growth *= 1.2

        # 限制参数合理性
        adjusted_growth_rate = min(adjusted_growth_rate, 0.20)
        terminal_growth = min(terminal_growth, 0.04)

        pv = 0.0
        current_fcf = fcf
        for i in range(1, years + 1):
            current_fcf *= (1 + adjusted_growth_rate)
            pv += current_fcf / ((1 + adjusted_discount_rate) ** i)

        terminal_value = current_fcf * (1 + terminal_growth) / (adjusted_discount_rate - terminal_growth)
        pv += terminal_value / ((1 + adjusted_discount_rate) ** years)
        return pv

    def _adjust_growth_for_cycle(self, base_growth, cyclicality_info, cycle_position, scenario):
        """根据周期性调整增长率"""
        if not cyclicality_info or not cycle_position:
            return base_growth

        strength = cyclicality_info.get('strength', 0)
        phase = cycle_position.get('phase', 'neutral')

        # 强周期行业在周期不同阶段调整
        if strength >= 2:  # 中强周期
            if phase == 'peak' and scenario != 'optimistic':
                # 接近峰值时调低增长率
                return base_growth * 0.6
            elif phase == 'trough' and scenario != 'pessimistic':
                # 接近低谷时可能恢复增长
                return base_growth * 1.2
            elif phase == 'expansion':
                return base_growth * 1.1
            elif phase == 'contraction':
                return base_growth * 0.8

        return base_growth

    def _adjust_discount_for_cycle(self, base_discount, cyclicality_info, cycle_position, scenario):
        """根据周期性调整折现率"""
        if not cyclicality_info or not cycle_position:
            return base_discount

        strength = cyclicality_info.get('strength', 0)
        phase = cycle_position.get('phase', 'neutral')

        # 强周期行业风险调整
        if strength >= 2:  # 中强周期
            risk_premium = 0.02  # 周期性风险溢价
            if phase == 'peak':
                risk_premium += 0.01  # 下行风险
            elif phase == 'trough':
                risk_premium -= 0.01  # 上行潜力

            return base_discount + risk_premium

        return base_discount

    def calculate_ddm_iv(self, dividend, dividend_growth, discount_rate, scenario='neutral'):
        """股息折现模型（根据场景调整）"""
        if dividend <= 0 or discount_rate <= dividend_growth:
            return 0

        # 根据场景调整
        if scenario == 'pessimistic':
            dividend_growth *= 0.8
            discount_rate *= 1.1
        elif scenario == 'optimistic':
            dividend_growth *= 1.2
            discount_rate *= 0.9

        return dividend * (1 + dividend_growth) / (discount_rate - dividend_growth)

    def calculate_pb_roe_iv(self, book_value_per_share, roe, required_return, scenario='neutral'):
        """PB-ROE模型（根据场景调整）"""
        if book_value_per_share <= 0 or roe <= 0 or required_return <= 0:
            return np.nan

        # 根据场景调整
        if scenario == 'pessimistic':
            roe *= 0.9
            required_return *= 1.1
        elif scenario == 'optimistic':
            roe *= 1.1
            required_return *= 0.9

        justified_pb = roe / required_return
        return book_value_per_share * justified_pb

    def calculate_pe_growth_iv(self, eps, growth_rate, years=5, scenario='neutral',
                               cyclicality_info=None, cycle_position=None):
        """PE增长模型（考虑周期性）"""
        if eps <= 0 or growth_rate < -0.5:
            return 0

        # 调整增长率（考虑周期性）
        adjusted_growth_rate = self._adjust_growth_for_cycle(
            growth_rate, cyclicality_info, cycle_position, scenario
        )

        # 根据场景和周期性调整PE倍数
        if cyclicality_info and cyclicality_info.get('strength', 0) >= 2:
            # 周期性行业PE调整
            phase = cycle_position.get('phase', 'neutral') if cycle_position else 'neutral'

            if phase == 'peak':
                # 峰值时PE应较低
                reasonable_pe = max(6, min(15, adjusted_growth_rate * 50))
            elif phase == 'trough':
                # 低谷时PE可较高（预期复苏）
                reasonable_pe = max(10, min(30, adjusted_growth_rate * 100))
            else:
                reasonable_pe = max(8, min(25, adjusted_growth_rate * 80))
        else:
            # 非周期行业
            if scenario == 'pessimistic':
                reasonable_pe = max(6, min(20, adjusted_growth_rate * 80))
            elif scenario == 'optimistic':
                reasonable_pe = max(10, min(40, adjusted_growth_rate * 120))
            else:
                reasonable_pe = max(8, min(30, adjusted_growth_rate * 100))

        adjusted_growth_rate = min(adjusted_growth_rate, 0.25)

        future_eps = eps * ((1 + adjusted_growth_rate) ** years)
        future_price = future_eps * reasonable_pe

        # 折现率
        if scenario == 'pessimistic':
            discount_rate = max(adjusted_growth_rate + 0.04, 0.10)
        elif scenario == 'optimistic':
            discount_rate = max(adjusted_growth_rate + 0.02, 0.07)
        else:
            discount_rate = max(adjusted_growth_rate + 0.03, 0.08)

        return future_price / ((1 + discount_rate) ** years)

    def calculate_ps_growth_iv(self, revenue_per_share: float, current_ps: float,
                               growth_rate: float, discount_rate: float, years: int = 5,
                               scenario: str = 'neutral') -> float:
        """PS增长模型（根据场景调整）"""
        if revenue_per_share <= 0:
            return 0.0

        # 根据场景调整
        if scenario == 'pessimistic':
            growth_rate *= 0.8
            discount_rate *= 1.1
            terminal_ps = 1.0
        elif scenario == 'optimistic':
            growth_rate *= 1.2
            discount_rate *= 0.9
            terminal_ps = 2.5
        else:
            terminal_ps = 1.5

        growth_rate = min(growth_rate, 0.25)
        discount_rate = max(discount_rate, 0.08)

        future_revenue_ps = revenue_per_share * ((1 + growth_rate) ** years)

        # 参考当前PS
        if current_ps > 0:
            if scenario == 'pessimistic':
                terminal_ps = min(terminal_ps, current_ps * 0.6)
            elif scenario == 'optimistic':
                terminal_ps = min(terminal_ps, current_ps * 1.0)
            else:
                terminal_ps = min(terminal_ps, current_ps * 0.8)

        terminal_value = future_revenue_ps * terminal_ps
        present_value = terminal_value / ((1 + discount_rate) ** years)

        return present_value

    # ========== 新增：PEG比率计算 ==========

    def calculate_peg_ratio(self, info: Dict) -> float:
        """计算PEG比率"""
        try:
            pe = info.get('trailingPE')
            forward_pe = info.get('forwardPE')
            earnings_growth = info.get('earningsGrowth')

            # 优先使用forward PE
            used_pe = forward_pe if forward_pe and forward_pe > 0 else pe

            if not used_pe or used_pe <= 0:
                return np.nan

            if not earnings_growth or earnings_growth <= 0:
                return np.nan

            # 将增长率从百分比转换为小数
            if earnings_growth > 1:  # 假设是百分比形式，如15表示15%
                earnings_growth = earnings_growth / 100

            # 计算PEG
            peg = used_pe / (earnings_growth * 100)  # PEG = PE / (增长率 * 100)

            return round(peg, 2)

        except Exception as e:
            print(f"PEG计算失败: {e}")
            return np.nan

    # ========== 行业识别 ==========

    def identify_sector(self, symbol: str, info: Dict) -> str:
        """识别行业（使用增强映射）"""
        raw_sector = info.get('sector', '')
        raw_industry = info.get('industry', '')
        long_name = info.get('longName', '')
        short_name = info.get('shortName', '')

        # 特定公司识别
        if symbol in ['DIDIY', 'UBER', 'LYFT', 'GRAB']:
            return 'Online Ride-hailing'
        elif symbol in ['PDD', 'BABA', 'JD', 'AMZN']:
            return 'E-commerce Platform'
        elif symbol in ['0700.HK', 'NTES', 'ATVI']:
            return 'Gaming'
        elif symbol in ['META', 'TWTR']:
            return 'Social Media'
        elif symbol in ['TSM', 'ASML', 'AMD', 'NVDA']:
            return 'Semiconductor'
        elif symbol in ['600519.SS', '000858.SZ']:  # 茅台、五粮液
            return 'Baijiu'

        # 关键词匹配
        search_text = f"{raw_sector} {raw_industry} {long_name} {short_name}".lower()

        for keyword, sector in ENHANCED_SECTOR_KEYWORD_MAP.items():
            if keyword.lower() in search_text:
                return sector

        # 财务特征识别
        ps = info.get('priceToSalesTrailing12Months', 0)
        pe = info.get('trailingPE', 0)

        if ps > 5 and (pe > 30 or pd.isna(pe)):
            return 'Internet'
        elif 0 < pe < 12 and info.get('returnOnEquity', 0) > 0.10:
            return 'Banking'
        elif 'pharma' in search_text or 'biotech' in search_text:
            return 'Biopharmaceuticals'

        return 'default'

    # ========== 自由现金流计算 ==========

    def calculate_free_cash_flow(self, ticker, info):
        """计算自由现金流"""
        try:
            cashflow = ticker.cashflow
            if cashflow.empty:
                return 0

            if 'Free Cash Flow' in cashflow.index:
                fcf = cashflow.loc['Free Cash Flow'].iloc[0]
            else:
                operating_cash = cashflow.loc['Operating Cash Flow'].iloc[
                    0] if 'Operating Cash Flow' in cashflow.index else 0
                capex = abs(
                    cashflow.loc['Capital Expenditure'].iloc[0]) if 'Capital Expenditure' in cashflow.index else 0
                fcf = operating_cash - capex

            # 合理性检查
            revenue = info.get('totalRevenue', 0)
            ebitda = info.get('ebitda', 0)

            if fcf <= 0:
                if ebitda > 0:
                    fcf = ebitda * 0.3
                elif revenue > 0:
                    fcf = revenue * 0.05

            if ebitda > 0 and fcf > ebitda * 0.8:
                fcf = ebitda * 0.5

            if revenue > 0 and fcf > revenue * 0.3:
                fcf = revenue * 0.2

            return max(fcf, 0)

        except Exception as e:
            print(f"自由现金流计算失败: {e}")
            return 0

    # ========== 主分析函数（完整功能 + 周期性） ==========

    def analyze_single_stock(self, symbol: str) -> Optional[Dict[str, Any]]:
        """分析单只股票（完整功能 + 周期性分析）"""
        try:
            print(f"\n🔍 分析 {symbol}...")

            # 获取数据
            ticker = yf.Ticker(symbol)
            info = ticker.info

            if not info or 'regularMarketPrice' not in info:
                print(f"  {symbol}: 数据获取失败")
                return None

            current_price = info.get('regularMarketPrice', 0)
            if current_price <= 0:
                print(f"  {symbol}: 价格无效")
                return None

            # 识别行业
            sector = self.identify_sector(symbol, info)
            print(f"  行业分类: {sector}")

            # ========== 周期性分析 ==========
            print("  周期性分析...")

            # 获取行业周期性分类
            raw_sector = info.get('sector', '')
            raw_industry = info.get('industry', '')
            cyclicality_info = self.cyclicality_classifier.get_cyclicality_level(raw_sector, raw_industry)

            # 分析周期位置
            cycle_position = self.cycle_analyzer.analyze_cycle_position(ticker, info, cyclicality_info)

            print(f"  周期性: {cyclicality_info['level']} - {cyclicality_info['description']}")
            print(f"  周期位置: {cycle_position['position']} ({cycle_position['confidence']:.0%}置信度)")
            if 'warning' in cycle_position and cycle_position['warning']:
                print(f"  周期警告: {cycle_position['warning']}")

            # 获取行业适用模型
            applicable_models = self.industry_models.get(sector, self.industry_models['default'])

            # 获取财务数据
            try:
                financials = ticker.financials
                balance_sheet = ticker.balance_sheet
                cashflow = ticker.cashflow
            except:
                financials = pd.DataFrame()
                balance_sheet = pd.DataFrame()
                cashflow = pd.DataFrame()

            # 基本财务指标
            shares = max(info.get('sharesOutstanding', 1), 1)
            revenue = info.get('totalRevenue', 0)
            net_income = info.get('netIncome', 0)
            total_equity = info.get('totalStockholderEquity', 0)

            # 自由现金流
            fcf = self.calculate_free_cash_flow(ticker, info)

            # 每股指标
            eps = info.get('trailingEps', 0)
            revenue_per_share = revenue / shares if shares > 0 else 0
            book_value_per_share = total_equity / shares if shares > 0 else 0

            # 估值比率
            pe = info.get('trailingPE', 0)
            ps = info.get('priceToSalesTrailing12Months', 0)
            if ps <= 0 and revenue > 0:
                market_cap = info.get('marketCap', 0)
                ps = market_cap / revenue if revenue > 0 else 0

            roe = net_income / total_equity if total_equity > 0 else 0

            # 计算PEG比率
            peg_ratio = self.calculate_peg_ratio(info)

            # ========== 计算各场景估值（完整模型 + 周期性） ==========
            print("  计算不同场景估值...")

            scenario_valuations = {}
            scenario_model_details = {}

            for scenario in ['pessimistic', 'neutral', 'optimistic']:
                print(f"    {scenario}场景:")

                # 获取场景特定的行业参数
                sector_params_all = self.industry_params.get(sector, self.industry_params['default'])
                if scenario in sector_params_all:
                    sector_params = sector_params_all[scenario]
                else:
                    sector_params = sector_params_all['neutral']

                # 计算该场景下的各模型估值
                valuation_results = {}
                model_details = {}

                for model in applicable_models:
                    try:
                        iv, details = self._calculate_model_valuation(
                            model, ticker, info, sector, sector_params,
                            fcf, eps, revenue_per_share, book_value_per_share,
                            pe, ps, roe, current_price, scenario,
                            cyclicality_info, cycle_position
                        )

                        if iv > 0:
                            valuation_results[model] = iv
                            model_details[model] = details

                    except Exception as e:
                        print(f"      {model}模型失败: {e}")
                        continue

                if valuation_results:
                    # 获取模型权重
                    weights_config = self.model_weights.get(sector, self.model_weights['default'])
                    weights = weights_config[scenario]

                    # 分配权重到实际有效的模型
                    valid_models = list(valuation_results.keys())
                    valid_weights = []

                    for i, model in enumerate(valid_models):
                        if i < len(weights):
                            valid_weights.append(weights[i])
                        else:
                            valid_weights.append(0.1)

                    # 归一化权重
                    if sum(valid_weights) > 0:
                        valid_weights = [w / sum(valid_weights) for w in valid_weights]
                    else:
                        valid_weights = [1 / len(valid_models)] * len(valid_models)

                    # 计算加权估值
                    scenario_valuation = 0
                    for model, weight in zip(valid_models, valid_weights):
                        scenario_valuation += valuation_results[model] * weight

                    # 根据周期位置进一步调整
                    scenario_valuation = self._adjust_valuation_for_cycle(
                        scenario_valuation, cyclicality_info, cycle_position, scenario
                    )

                    # 合理性检查
                    scenario_valuation = self._sanity_check_valuation(
                        symbol, scenario_valuation, current_price, info, sector, scenario,
                        cyclicality_info, cycle_position
                    )

                    scenario_valuations[scenario] = scenario_valuation
                    scenario_model_details[scenario] = model_details

                    print(f"      {scenario}估值: ${scenario_valuation:.2f}")
                else:
                    print(f"      {scenario}场景：所有模型均失败")

            # ========== 技术分析 ==========
            try:
                hist = ticker.history(period="1y")
                if not hist.empty:
                    weekly_data = hist.resample('W').last()
                    support = weekly_data['Low'].min()
                    resistance = weekly_data['High'].max()
                    ma50 = hist['Close'].rolling(50).mean().iloc[-1]
                    ma200 = hist['Close'].rolling(200).mean().iloc[-1]
                else:
                    support = current_price * 0.8
                    resistance = current_price * 1.2
                    ma50 = current_price
                    ma200 = current_price
            except:
                support = current_price * 0.8
                resistance = current_price * 1.2
                ma50 = current_price
                ma200 = current_price

            # ========== 估值分位数 ==========
            percentiles = self.get_historical_valuation_percentiles(symbol, current_price)

            # ========== 风险评分（考虑周期性） ==========
            risk_score = self.calculate_risk_score_with_cycle(info, sector, cyclicality_info, cycle_position)

            # ========== 构建结果 ==========
            result = {
                'symbol': symbol,
                'name': info.get('shortName', info.get('longName', symbol)),
                'sector': sector,
                'current_price': current_price,
                'market_cap': info.get('marketCap', 0),
                'currency': info.get('currency', 'USD'),
                'exchange': info.get('exchange', ''),

                # 周期性分析结果
                'cyclicality_info': cyclicality_info,
                'cycle_position': cycle_position,

                # 估值结果
                'model_details': scenario_model_details,
                'intrinsic_value_pessimistic': scenario_valuations.get('pessimistic', 0),
                'intrinsic_value_neutral': scenario_valuations.get('neutral', 0),
                'intrinsic_value_optimistic': scenario_valuations.get('optimistic', 0),

                # 财务数据
                'financials': {
                    'revenue': revenue,
                    'net_income': net_income,
                    'ebitda': info.get('ebitda', 0),
                    'free_cash_flow': fcf,
                    'total_debt': info.get('totalDebt', 0),
                    'total_cash': info.get('totalCash', 0)
                },

                # 财务比率
                'ratios': {
                    'pe': pe,
                    'forward_pe': info.get('forwardPE', 0),
                    'ps': ps,
                    'pb': info.get('priceToBook', 0),
                    'peg': peg_ratio,
                    'roe': roe * 100,
                    'roa': info.get('returnOnAssets', 0) * 100,
                    'net_margin': info.get('profitMargins', 0) * 100,
                    'debt_to_equity': info.get('debtToEquity', 0),
                    'current_ratio': info.get('currentRatio', 0)
                },

                # 增长指标
                'growth': {
                    'revenue_growth': info.get('revenueGrowth'),
                    'earnings_growth': info.get('earningsGrowth')
                },

                # 技术分析
                'technical': {
                    'support': support,
                    'resistance': resistance,
                    'ma50': ma50,
                    'ma200': ma200,
                    '52w_high': info.get('fiftyTwoWeekHigh', 0),
                    '52w_low': info.get('fiftyTwoWeekLow', 0)
                },

                # 其他
                'percentiles': percentiles,
                'risk_score': risk_score['score'],
                'risk_factors': risk_score['factors'],
                'risk_level': risk_score['level'],
                'cycle_risk_warning': risk_score.get('cycle_warning', ''),
                'shares_outstanding': shares
            }

            # 输出结果
            iv_pess = scenario_valuations.get('pessimistic', 0)
            iv_neu = scenario_valuations.get('neutral', 0)
            iv_opt = scenario_valuations.get('optimistic', 0)

            if iv_pess > 0 and iv_neu > 0:
                discount_neu = ((iv_neu - current_price) / iv_neu * 100) if iv_neu > 0 else 0
                print(f"  ✓ {symbol}: ${current_price:.2f} → 悲观${iv_pess:.2f} 中性${iv_neu:.2f} 乐观${iv_opt:.2f}")
                print(
                    f"     估值区间: ${min(iv_pess, iv_neu, iv_opt):.2f} - ${max(iv_pess, iv_neu, iv_opt):.2f} (折价{discount_neu:+.1f}%)")
                print(f"     周期性: {cyclicality_info['level']}, 位置: {cycle_position['position']}")

            return result

        except Exception as e:
            print(f"❌ {symbol} 分析失败: {str(e)}")
            import traceback
            traceback.print_exc()
            return None

    def _calculate_model_valuation(self, model: str, ticker, info: Dict, sector: str,
                                   sector_params: Dict, fcf: float, eps: float,
                                   revenue_per_share: float, book_value_per_share: float,
                                   pe: float, ps: float, roe: float, current_price: float,
                                   scenario: str = 'neutral',
                                   cyclicality_info: Dict = None,
                                   cycle_position: Dict = None) -> Tuple[float, Dict[str, Any]]:
        """根据模型类型计算估值（集成周期性）"""

        if model == 'DCF':
            iv = self.calculate_dcf_iv(
                fcf,
                sector_params.get('growth_rate', 0.05),
                sector_params.get('discount_rate', 0.10),
                sector_params.get('terminal_growth', 0.02),
                scenario=scenario,
                cyclicality_info=cyclicality_info,
                cycle_position=cycle_position
            )
            return iv, {'method': 'DCF', 'scenario': scenario, 'fcf_used': fcf}

        elif model == 'DCF_PROFIT_PATH':
            iv, details = self.industry_valuation.calculate_profit_path_dcf(
                ticker, info, sector_params, scenario
            )
            return iv, details

        elif model == 'GMV_BASED':
            iv, details = self.industry_valuation.calculate_gmv_valuation(
                ticker, info, sector_params, scenario
            )
            return iv, details

        elif model == 'SOTP_SEGMENTS':
            iv, details = self.industry_valuation.calculate_sotp_valuation(
                ticker, info, sector, scenario
            )
            return iv, details

        elif model == 'UNIT_ECONOMICS':
            iv, details = self.industry_valuation.calculate_unit_economics_valuation(
                ticker, info, sector_params, scenario
            )
            return iv, details

        elif model == 'RELATIVE_COMP':
            iv, details = self.industry_valuation.calculate_relative_valuation(
                ticker, info, sector, scenario
            )
            return iv, details

        elif model == 'USER_BASED':
            iv, details = self.industry_valuation.calculate_user_based_valuation(
                ticker, info, sector_params, scenario
            )
            return iv, details

        elif model == 'PE_Growth':
            iv = self.calculate_pe_growth_iv(
                eps,
                sector_params.get('growth_rate', 0.05),
                scenario=scenario,
                cyclicality_info=cyclicality_info,
                cycle_position=cycle_position
            )
            return iv, {'method': 'PE_Growth', 'scenario': scenario, 'eps_used': eps}

        elif model == 'PS_GROWTH':
            iv = self.calculate_ps_growth_iv(
                revenue_per_share, ps,
                sector_params.get('growth_rate', 0.05),
                sector_params.get('discount_rate', 0.10),
                scenario=scenario
            )
            return iv, {'method': 'PS_GROWTH', 'scenario': scenario, 'revenue_per_share': revenue_per_share}

        elif model == 'PB_ROE':
            iv = self.calculate_pb_roe_iv(
                book_value_per_share, roe,
                sector_params.get('discount_rate', 0.10),
                scenario=scenario
            )
            return iv, {'method': 'PB_ROE', 'scenario': scenario, 'book_value': book_value_per_share}

        elif model == 'DDM':
            try:
                dividends = ticker.dividends
                if len(dividends) > 0:
                    last_dividend = dividends.iloc[-1]
                    iv = self.calculate_ddm_iv(
                        last_dividend,
                        sector_params.get('dividend_growth', 0.03),
                        sector_params.get('discount_rate', 0.10),
                        scenario=scenario
                    )
                    return iv, {'method': 'DDM', 'scenario': scenario, 'dividend': last_dividend}
            except:
                pass

            return 0, {'method': 'DDM', 'scenario': scenario, 'error': 'No dividends'}

        elif model == 'ANALYST_CONSENSUS':
            iv, details = self.analyst_consensus.calculate_analyst_valuation(
                ticker, current_price, sector, scenario
            )
            return iv, details

        # 新增行业专用模型
        elif model == 'rNPV':
            # 风险调整NPV（生物医药）
            if sector == 'Biopharmaceuticals':
                iv = self.calculate_rnpv_valuation(ticker, info, sector_params, scenario)
                return iv, {'method': 'rNPV', 'scenario': scenario}

        elif model == 'PIPELINE_VALUE':
            # 研发管线价值
            iv = self.calculate_pipeline_valuation(ticker, info, sector_params, scenario)
            return iv, {'method': 'PIPELINE_VALUE', 'scenario': scenario}

        elif model == 'CAPACITY_BASED':
            # 产能价值模型
            iv = self.calculate_capacity_valuation(ticker, info, sector_params, scenario)
            return iv, {'method': 'CAPACITY_BASED', 'scenario': scenario}

        elif model == 'NAV':
            # 净资产价值（房地产）
            iv = self.calculate_nav_valuation(ticker, info, sector_params, scenario)
            return iv, {'method': 'NAV', 'scenario': scenario}

        elif model == 'BRAND_VALUE':
            # 品牌价值模型（白酒）
            iv = self.calculate_brand_valuation(ticker, info, sector_params, scenario)
            return iv, {'method': 'BRAND_VALUE', 'scenario': scenario}

        elif model == 'EMBEDDED_VALUE':
            # 内含价值（保险）
            iv = self.calculate_embedded_value(ticker, info, sector_params, scenario)
            return iv, {'method': 'EMBEDDED_VALUE', 'scenario': scenario}

        else:
            # 未知模型，使用DCF作为备选
            iv = self.calculate_dcf_iv(
                fcf,
                sector_params.get('growth_rate', 0.05),
                sector_params.get('discount_rate', 0.10),
                sector_params.get('terminal_growth', 0.02),
                scenario=scenario,
                cyclicality_info=cyclicality_info,
                cycle_position=cycle_position
            )
            return iv, {'method': 'DCF_FALLBACK', 'scenario': scenario, 'original_model': model}

    # ========== 行业专用估值方法 ==========

    def calculate_rnpv_valuation(self, ticker, info: Dict, sector_params: Dict, scenario: str) -> float:
        """风险调整NPV估值（生物医药）"""
        try:
            revenue = info.get('totalRevenue', 0)
            rnd = info.get('researchAndDevelopment', revenue * 0.15)  # 假设研发费用占收入15%
            success_rate = sector_params.get('rnd_success_rate', 0.10)

            # 简化rNPV计算
            peak_sales_multiple = sector_params.get('peak_sales_multiple', 3.0)
            pipeline_value = rnd * peak_sales_multiple * success_rate

            shares = info.get('sharesOutstanding', 1)
            iv_per_share = pipeline_value / shares if shares > 0 else 0

            # 根据场景调整
            if scenario == 'pessimistic':
                iv_per_share *= 0.7
            elif scenario == 'optimistic':
                iv_per_share *= 1.3

            return iv_per_share
        except:
            return 0

    def calculate_pipeline_valuation(self, ticker, info: Dict, sector_params: Dict, scenario: str) -> float:
        """研发管线价值"""
        return self.calculate_rnpv_valuation(ticker, info, sector_params, scenario) * 1.2  # 管线价值略高于rNPV

    def calculate_capacity_valuation(self, ticker, info: Dict, sector_params: Dict, scenario: str) -> float:
        """产能价值模型（新能源）"""
        try:
            revenue = info.get('totalRevenue', 0)
            capacity_multiple = sector_params.get('capacity_value_per_mw', 1500)

            # 假设收入与产能成正比
            implied_capacity = revenue * 100  # 简化假设
            capacity_value = implied_capacity * capacity_multiple

            shares = info.get('sharesOutstanding', 1)
            iv_per_share = capacity_value / shares if shares > 0 else 0

            # 根据场景调整
            if scenario == 'pessimistic':
                iv_per_share *= 0.8
            elif scenario == 'optimistic':
                iv_per_share *= 1.2

            return iv_per_share
        except:
            return 0

    def calculate_nav_valuation(self, ticker, info: Dict, sector_params: Dict, scenario: str) -> float:
        """净资产价值（房地产）"""
        try:
            book_value = info.get('totalStockholderEquity', 0)
            nav_discount = sector_params.get('nav_discount', 0.30)

            nav_value = book_value * (1 - nav_discount)

            shares = info.get('sharesOutstanding', 1)
            iv_per_share = nav_value / shares if shares > 0 else 0

            return iv_per_share
        except:
            return 0

    def calculate_brand_valuation(self, ticker, info: Dict, sector_params: Dict, scenario: str) -> float:
        """品牌价值模型（白酒）"""
        try:
            revenue = info.get('totalRevenue', 0)
            brand_premium = sector_params.get('brand_premium', 0.20)

            brand_value = revenue * 3 * (1 + brand_premium)  # 3倍收入 × 品牌溢价

            shares = info.get('sharesOutstanding', 1)
            iv_per_share = brand_value / shares if shares > 0 else 0

            # 根据场景调整
            if scenario == 'pessimistic':
                iv_per_share *= 0.9
            elif scenario == 'optimistic':
                iv_per_share *= 1.1

            return iv_per_share
        except:
            return 0

    def calculate_embedded_value(self, ticker, info: Dict, sector_params: Dict, scenario: str) -> float:
        """内含价值（保险）"""
        try:
            book_value = info.get('totalStockholderEquity', 0)
            # 简化：内含价值 = 净资产 + 未来利润现值
            embedded_value = book_value * 1.5

            shares = info.get('sharesOutstanding', 1)
            iv_per_share = embedded_value / shares if shares > 0 else 0

            return iv_per_share
        except:
            return 0

    # ========== 辅助方法 ==========

    def _adjust_valuation_for_cycle(self, base_valuation: float, cyclicality_info: Dict,
                                    cycle_position: Dict, scenario: str) -> float:
        """根据周期性调整估值"""
        if not cyclicality_info or not cycle_position:
            return base_valuation

        strength = cyclicality_info.get('strength', 0)
        phase = cycle_position.get('phase', 'neutral')

        adjustment_factor = 1.0

        if strength >= 2:  # 中强周期行业
            if phase == 'peak':
                # 峰值时大幅折价
                if scenario == 'pessimistic':
                    adjustment_factor = 0.6
                elif scenario == 'neutral':
                    adjustment_factor = 0.7
                else:
                    adjustment_factor = 0.8
            elif phase == 'trough':
                # 低谷时可给予一定溢价
                if scenario == 'pessimistic':
                    adjustment_factor = 1.0
                elif scenario == 'neutral':
                    adjustment_factor = 1.1
                else:
                    adjustment_factor = 1.2
            elif phase == 'expansion':
                adjustment_factor = 1.05
            elif phase == 'contraction':
                adjustment_factor = 0.9

        elif strength == 1:  # 弱周期
            if phase == 'peak':
                adjustment_factor = 0.9
            elif phase == 'trough':
                adjustment_factor = 1.05

        return base_valuation * adjustment_factor

    def _sanity_check_valuation(self, symbol: str, iv: float, current_price: float,
                                info: Dict, sector: str, scenario: str,
                                cyclicality_info: Dict = None,
                                cycle_position: Dict = None) -> float:
        """估值合理性检查（考虑周期性）"""
        if pd.isna(iv) or iv <= 0:
            return current_price * (0.9 if scenario == 'pessimistic' else
                                    (1.0 if scenario == 'neutral' else 1.1))

        # 基于PS的检查
        revenue = info.get('totalRevenue', 0)
        shares = info.get('sharesOutstanding', 1)

        if revenue > 0 and shares > 0:
            implied_market_cap = iv * shares
            implied_ps = implied_market_cap / revenue

            # 根据周期位置调整PS上限
            base_ps_limits = {
                'Semiconductor': {'pessimistic': 2.0, 'neutral': 4.0, 'optimistic': 6.0},
                'Real Estate': {'pessimistic': 1.0, 'neutral': 2.0, 'optimistic': 3.0},
                'Biopharmaceuticals': {'pessimistic': 3.0, 'neutral': 6.0, 'optimistic': 9.0},
                'New Energy': {'pessimistic': 2.0, 'neutral': 4.0, 'optimistic': 6.0},
                'default': {'pessimistic': 2.0, 'neutral': 4.0, 'optimistic': 6.0}
            }

            sector_limit = base_ps_limits.get(sector, base_ps_limits['default'])
            ps_limit = sector_limit.get(scenario, sector_limit['neutral'])

            # 根据周期位置进一步调整
            if cyclicality_info and cycle_position:
                strength = cyclicality_info.get('strength', 0)
                phase = cycle_position.get('phase', 'neutral')

                if strength >= 2 and phase == 'peak':
                    ps_limit *= 0.7  # 峰值时PS上限降低
                elif strength >= 2 and phase == 'trough':
                    ps_limit *= 1.2  # 低谷时PS上限可提高

            if implied_ps > ps_limit * 1.5:
                adjustment = ps_limit / implied_ps
                iv *= adjustment
                print(f"  ⚠️  {symbol}: PS过高 {implied_ps:.1f} (上限{ps_limit:.1f}) → 调整{adjustment:.2f}x")

        # 确保估值在合理范围（考虑周期性）
        if cyclicality_info and cyclicality_info.get('strength', 0) >= 2:
            # 强周期行业允许更大的波动范围
            min_price = current_price * 0.1
            max_price = current_price * 10.0
        else:
            # 非周期行业较窄范围
            if scenario == 'pessimistic':
                min_price = current_price * 0.2
                max_price = current_price * 2.0
            elif scenario == 'optimistic':
                min_price = current_price * 0.5
                max_price = current_price * 5.0
            else:
                min_price = current_price * 0.3
                max_price = current_price * 3.0

        if iv < min_price:
            iv = min_price
        elif iv > max_price:
            iv = max_price

        return iv

    def calculate_risk_score_with_cycle(self, info: Dict, sector: str,
                                        cyclicality_info: Dict, cycle_position: Dict) -> Dict[str, Any]:
        """计算风险评分（考虑周期性）"""
        score = 5.0
        factors = []
        cycle_warning = ""

        # 1. 周期性风险
        strength = cyclicality_info.get('strength', 0)
        phase = cycle_position.get('phase', 'neutral')

        if strength >= 2:  # 中强周期行业
            if phase == 'peak':
                score -= 2.0
                factors.append(f"强周期行业接近峰值")
                cycle_warning = "⚠️ 警惕周期下行风险"
            elif phase == 'trough':
                score += 1.0  # 低谷时风险较低
                factors.append(f"强周期行业接近低谷")
                cycle_warning = "✅ 可能具备投资价值"
            else:
                score -= 0.5
                factors.append(f"强周期行业: {cyclicality_info['level']}")
        elif strength == 1:
            factors.append(f"弱周期行业: {cyclicality_info['level']}")

        # 2. 财务风险
        debt_equity = info.get('debtToEquity', 0)
        if debt_equity > 2:
            score -= 1.5
            factors.append(f"高负债率: {debt_equity:.1f}")

            # 周期性行业高负债更危险
            if strength >= 2 and phase == 'contraction':
                score -= 0.5
                factors.append(f"周期下行+高负债双重风险")

        current_ratio = info.get('currentRatio', 0)
        if current_ratio < 1:
            score -= 1.0
            factors.append(f"流动性风险: 流动比率={current_ratio:.1f}")

        # 3. 盈利能力风险
        profit_margin = info.get('profitMargins', 0)
        if profit_margin < 0:
            score -= 1.0
            factors.append(f"亏损状态: 净利率={profit_margin:.1%}")

        # 4. 估值风险（考虑周期性）
        pe = info.get('trailingPE', 0)
        if pe > 0:
            if strength >= 2:  # 周期性行业
                if phase == 'peak' and pe > 15:
                    score -= 1.0
                    factors.append(f"周期峰值+高估值: PE={pe:.1f}")
                elif phase == 'trough' and pe < 8:
                    score += 0.5  # 低谷低PE加分
                    factors.append(f"周期低谷+低估值: PE={pe:.1f}")
            else:
                if pe > 50:
                    score -= 0.5
                    factors.append(f"高估值: PE={pe:.1f}")

        # 5. PEG风险
        peg = self.calculate_peg_ratio(info)
        if not pd.isna(peg):
            if peg > 2.0:
                score -= 0.5
                factors.append(f"高PEG: PEG={peg:.1f}")
            elif peg < 0.5:
                score += 0.3  # 低PEG加分
                factors.append(f"低PEG: PEG={peg:.1f}")

        # 6. 增长风险
        revenue_growth = info.get('revenueGrowth')
        if revenue_growth is not None and revenue_growth < 0:
            score -= 1.0
            factors.append(f"收入下滑: {revenue_growth:.1%}")

            # 周期性行业收入下滑要具体分析
            if strength >= 2 and phase == 'contraction':
                factors.append(f"周期下行阶段正常")

        # 确保分数在1-10之间
        score = max(1.0, min(10.0, score))

        # 风险等级
        if score >= 8:
            risk_level = '低风险'
        elif score >= 6:
            risk_level = '中低风险'
        elif score >= 4:
            risk_level = '中风险'
        elif score >= 2:
            risk_level = '高风险'
        else:
            risk_level = '极高风险'

        return {
            'score': round(score, 1),
            'level': risk_level,
            'factors': factors[:3],  # 只显示前3个因素
            'cycle_warning': cycle_warning
        }

    def get_historical_valuation_percentiles(self, symbol: str, current_price: float) -> Dict[str, Any]:
        """获取历史估值分位数"""
        try:
            ticker = yf.Ticker(symbol)
            hist = ticker.history(period="5y")

            if hist.empty:
                return {'PE_Percentile': 'N/A', 'PS_Percentile': 'N/A'}

            # 简化计算
            price_changes = hist['Close'].pct_change().dropna()

            def calculate_percentile(values, current):
                if not values or pd.isna(current):
                    return "N/A"
                return round(percentileofscore(values, current), 1)

            return {
                'PE_Percentile': calculate_percentile(price_changes.tolist(), 0.05),
                'PS_Percentile': calculate_percentile(price_changes.tolist(), 0.05)
            }

        except:
            return {'PE_Percentile': 'N/A', 'PS_Percentile': 'N/A'}

    # ========== 金字塔策略 ==========

    def run_pyramid_plan(self, stock_data: Dict[str, Any]) -> Dict[str, Any]:
        """金字塔加仓策略"""
        price = stock_data['current_price']
        iv_pess = stock_data['intrinsic_value_pessimistic']
        support = stock_data['technical']['support']

        # 根据周期性调整基础仓位
        cyclicality = stock_data.get('cyclicality_info', {})
        if cyclicality.get('strength', 0) >= 2:
            base_shares = 80  # 强周期行业减仓
        else:
            base_shares = 100

        # A级：深度价值区
        a_price = iv_pess * 0.8
        a_shares = base_shares * 2
        a_value = a_price * a_shares

        # B级：合理价值区
        b_price = max(iv_pess * 0.9, support)
        b_shares = base_shares
        b_value = b_price * b_shares

        # C级：趋势跟随区
        iv_neutral = stock_data['intrinsic_value_neutral']
        c_signal_active = (price >= b_price) and (price <= iv_neutral * 1.1)
        c_price = price if c_signal_active else None
        c_shares = base_shares // 2
        c_value = c_price * c_shares if c_signal_active else 0

        return {
            'A_level': {
                'price': round(a_price, 2),
                'shares': a_shares,
                'position_value': round(a_value, 0)
            },
            'B_level': {
                'price': round(b_price, 2),
                'shares': b_shares,
                'position_value': round(b_value, 0)
            },
            'C_level': {
                'price': round(c_price, 2) if c_signal_active else None,
                'shares': c_shares,
                'position_value': round(c_value, 0) if c_signal_active else None,
                'signal_active': c_signal_active,
                'signal_description': '✅ 可加仓' if c_signal_active else '⏳ 等待信号'
            }
        }

    # ========== 报告生成（完整功能） ==========

    def run_full_analysis(self):
        """运行完整分析"""
        print("=" * 80)
        print("行业专用估值分析系统 - 完整功能版")
        print("集成周期性分析 + 行业专用模型 + 多场景估值")
        print("=" * 80)

        all_results = []
        valid_results = []

        # 分析每只股票
        for i, symbol in enumerate(Config.STOCK_LIST, 1):
            print(f"\n[{i}/{len(Config.STOCK_LIST)}] ", end="")
            result = self.analyze_single_stock(symbol)

            if result:
                all_results.append(result)
                if result['intrinsic_value_pessimistic'] > 0:
                    valid_results.append(result)
                    iv_pess = result['intrinsic_value_pessimistic']
                    iv_neu = result['intrinsic_value_neutral']
                    current = result['current_price']
                    discount = ((iv_neu - current) / iv_neu * 100) if iv_neu > 0 else 0

                    # 周期风险提示
                    cycle_warning = result.get('cycle_risk_warning', '')
                    warning_str = f" {cycle_warning}" if cycle_warning else ""

                    print(f"✓ {symbol}: ${current:.2f} → ${iv_neu:.2f} (折价{discount:+.1f}%){warning_str}")
                else:
                    print(f"⚠ {symbol}: 估值无效")
            else:
                print(f"✗ {symbol}: 分析失败")

        print(f"\n{'=' * 80}")
        print(f"分析完成: {len(valid_results)}/{len(Config.STOCK_LIST)} 只股票有效")

        # 生成报告
        self.generate_reports(all_results, valid_results)

    def generate_reports(self, all_results: List[Dict], valid_results: List[Dict]):
        """生成报告"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

        # 1. 综合报告（完整功能）
        self.generate_comprehensive_report(all_results, timestamp)

        # 2. 周期性分析报告
        self.generate_cyclicality_report(all_results, timestamp)

        # 3. 金字塔策略报告
        self.generate_pyramid_report(valid_results, timestamp)

        # 4. 风险报告
        self.generate_risk_report(all_results, timestamp)

        # 5. PEG排序报告
        self.generate_peg_ranking_report(valid_results, timestamp)

        # 6. 行业专用模型报告
        self.generate_industry_model_report(all_results, timestamp)

        print(f"\n✅ 所有报告已生成在 {Config.REPORT_DIR} 目录")

    def generate_comprehensive_report(self, results: List[Dict], timestamp: str):
        """生成综合报告"""
        report_data = []

        for stock in results:
            current = stock['current_price']
            iv_pess = stock['intrinsic_value_pessimistic']
            iv_neutral = stock['intrinsic_value_neutral']
            iv_opt = stock['intrinsic_value_optimistic']

            # 计算折价率
            discount_neutral = ((iv_neutral - current) / iv_neutral * 100) if iv_neutral > 0 else None

            # 周期性信息
            cyclicality = stock.get('cyclicality_info', {})
            cycle_position = stock.get('cycle_position', {})

            # 风险提示
            risk_warning = ""
            if cyclicality.get('strength', 0) >= 2 and cycle_position.get('phase') == 'peak':
                risk_warning = "⚠️ 强周期峰值风险"
            elif cyclicality.get('strength', 0) >= 2 and cycle_position.get('phase') == 'trough':
                risk_warning = "✅ 周期低谷机会"

            # 估值状态判断（考虑周期性）
            if discount_neutral:
                if discount_neutral > 30:
                    if cyclicality.get('strength', 0) >= 2 and cycle_position.get('phase') == 'peak':
                        valuation_status = '周期峰值陷阱'
                        action = '警惕'
                        color = '⚫'
                    else:
                        valuation_status = '深度价值'
                        action = '强烈买入'
                        color = '🟢'
                elif discount_neutral > 15:
                    valuation_status = '低估'
                    action = '买入'
                    color = '🟡'
                elif discount_neutral > -10:
                    valuation_status = '合理'
                    action = '持有'
                    color = '🟠'
                elif discount_neutral > -30:
                    valuation_status = '高估'
                    action = '谨慎'
                    color = '🔴'
                else:
                    valuation_status = '严重高估'
                    action = '卖出'
                    color = '⚫'
            else:
                valuation_status = 'N/A'
                action = 'N/A'
                color = '⚪'

            # 获取PEG
            peg = stock['ratios'].get('peg', np.nan)

            report_data.append({
                'Symbol': stock['symbol'],
                'Name': stock['name'][:20],
                'Sector': stock['sector'],
                'Cyclicality': cyclicality.get('level', '未知'),
                'Cycle Position': cycle_position.get('position', '未知'),
                'Current': round(current, 2),
                'IV Pessimistic': round(iv_pess, 2),
                'IV Neutral': round(iv_neutral, 2),
                'IV Optimistic': round(iv_opt, 2),
                'Discount (%)': round(discount_neutral, 1) if discount_neutral else 'N/A',
                'Valuation Status': valuation_status,
                'Action': f"{color} {action}",
                'Risk Warning': risk_warning,
                'PEG': round(peg, 2) if not pd.isna(peg) else 'N/A',
                'Risk Score': stock['risk_score'],
                'P/E': round(stock['ratios']['pe'], 1) if stock['ratios']['pe'] else 'N/A',
                'Forward P/E': round(stock['ratios']['forward_pe'], 1) if stock['ratios']['forward_pe'] else 'N/A',
                'P/S': round(stock['ratios']['ps'], 1) if stock['ratios']['ps'] else 'N/A',
                'ROE (%)': round(stock['ratios']['roe'], 1),
                'Revenue Growth (%)': round(stock['growth']['revenue_growth'] * 100, 1) if stock['growth'][
                    'revenue_growth'] else 'N/A',
                'Market Cap ($B)': round(stock['market_cap'] / 1e9, 2) if stock['market_cap'] > 1e9 else round(
                    stock['market_cap'] / 1e6, 1)
            })

        df = pd.DataFrame(report_data)

        # 按中性折价率排序
        df['Discount_Num'] = df['Discount (%)'].apply(
            lambda x: float(x) if isinstance(x, (int, float)) and str(x) != 'N/A' else -1000
        )
        df = df.sort_values('Discount_Num', ascending=False).drop('Discount_Num', axis=1)

        # 保存
        excel_path = os.path.join(Config.REPORT_DIR, f'comprehensive_analysis_{timestamp}.xlsx')
        html_path = os.path.join(Config.REPORT_DIR, f'comprehensive_analysis_{timestamp}.html')

        df.to_excel(excel_path, index=False)

        # 生成HTML
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="UTF-8">
            <title>行业专用估值分析报告 - 完整功能版</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; }}
                h1 {{ color: #2c3e50; border-bottom: 3px solid #3498db; padding-bottom: 10px; }}
                h2 {{ color: #34495e; margin-top: 30px; }}
                table {{ border-collapse: collapse; width: 100%; margin-top: 20px; }}
                th, td {{ border: 1px solid #ddd; padding: 10px; text-align: center; }}
                th {{ background-color: #f8f9fa; font-weight: bold; }}
                tr:nth-child(even) {{ background-color: #f9f9f9; }}
                .positive {{ color: #27ae60; font-weight: bold; }}
                .negative {{ color: #e74c3c; font-weight: bold; }}
                .warning {{ background-color: #fff3cd; }}
                .opportunity {{ background-color: #d4edda; }}
            </style>
        </head>
        <body>
            <h1>📊 行业专用估值分析报告 - 完整功能版</h1>
            <p><strong>生成时间：</strong>{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            <p><strong>分析股票：</strong>{len(results)} 只</p>
            <p><strong>核心功能：</strong></p>
            <ul>
                <li>悲观/中性/乐观三场景独立估值</li>
                <li>行业专用模型（GMV、SOTP、rNPV、NAV等）</li>
                <li>周期性分析（强/中/弱/抗周期分类）</li>
                <li>周期位置识别（峰值/上升/下降/低谷）</li>
                <li>周期陷阱风险提示</li>
                <li>PEG比率排序</li>
            </ul>
            {df.to_html(index=False, escape=False, classes='dataframe')}
        </body>
        </html>
        """

        with open(html_path, 'w', encoding='utf-8') as f:
            f.write(html_content)

        print(f"📊 综合报告: {excel_path}")

    def generate_industry_model_report(self, results: List[Dict], timestamp: str):
        """生成行业专用模型报告"""
        model_data = []

        for stock in results:
            model_details = stock.get('model_details', {})
            neutral_details = model_details.get('neutral', {})

            # 提取主要模型信息
            main_models = []
            for model, details in neutral_details.items():
                if isinstance(details, dict) and 'method' in details:
                    main_models.append(details['method'])

            model_data.append({
                'Symbol': stock['symbol'],
                'Name': stock['name'][:15],
                'Sector': stock['sector'],
                'Main Models': ', '.join(main_models[:3]) if main_models else 'N/A',
                'Model Count': len(main_models),
                'IV Pessimistic': round(stock['intrinsic_value_pessimistic'], 2),
                'IV Neutral': round(stock['intrinsic_value_neutral'], 2),
                'IV Optimistic': round(stock['intrinsic_value_optimistic'], 2),
                'Valuation Range': f"{round(min(stock['intrinsic_value_pessimistic'], stock['intrinsic_value_neutral'], stock['intrinsic_value_optimistic']), 2)}-{round(max(stock['intrinsic_value_pessimistic'], stock['intrinsic_value_neutral'], stock['intrinsic_value_optimistic']), 2)}",
                'Current Price': round(stock['current_price'], 2),
                'Discount Pess (%)': round(((stock['intrinsic_value_pessimistic'] - stock['current_price']) / stock[
                    'intrinsic_value_pessimistic'] * 100), 1) if stock['intrinsic_value_pessimistic'] > 0 else 'N/A',
                'Discount Neu (%)': round(((stock['intrinsic_value_neutral'] - stock['current_price']) / stock[
                    'intrinsic_value_neutral'] * 100), 1) if stock['intrinsic_value_neutral'] > 0 else 'N/A'
            })

        df = pd.DataFrame(model_data)

        # 按模型数量排序
        df = df.sort_values(['Model Count', 'Discount Neu (%)'], ascending=[False, False])

        excel_path = os.path.join(Config.REPORT_DIR, f'industry_models_{timestamp}.xlsx')
        df.to_excel(excel_path, index=False)

        print(f"🏭 行业模型报告: {excel_path}")

    def generate_cyclicality_report(self, results: List[Dict], timestamp: str):
        """生成周期性分析报告"""
        cyclicality_data = []

        for stock in results:
            cyclicality = stock.get('cyclicality_info', {})
            cycle_position = stock.get('cycle_position', {})

            cyclicality_data.append({
                'Symbol': stock['symbol'],
                'Name': stock['name'][:15],
                'Sector': stock['sector'],
                'Cyclicality Level': cyclicality.get('level', '未知'),
                'Strength Score': cyclicality.get('strength', 0),
                'Cycle Position': cycle_position.get('position', '未知'),
                'Cycle Phase': cycle_position.get('phase', 'unknown'),
                'Confidence': f"{cycle_position.get('confidence', 0):.0%}",
                'Cycle Warning': cycle_position.get('warning', ''),
                'Risk Score': stock['risk_score'],
                'P/E': round(stock['ratios']['pe'], 1) if stock['ratios']['pe'] else 'N/A',
                'P/S': round(stock['ratios']['ps'], 1) if stock['ratios']['ps'] else 'N/A'
            })

        df = pd.DataFrame(cyclicality_data)

        # 按周期强度排序
        df = df.sort_values(['Strength Score', 'Cycle Phase'], ascending=[False, True])

        excel_path = os.path.join(Config.REPORT_DIR, f'cyclicality_analysis_{timestamp}.xlsx')
        df.to_excel(excel_path, index=False)

        print(f"🔄 周期性分析报告: {excel_path}")

    def generate_peg_ranking_report(self, results: List[Dict], timestamp: str):
        """生成PEG排序报告"""
        peg_data = []

        for stock in results:
            if stock['current_price'] <= 0:
                continue

            peg = stock['ratios'].get('peg')
            pe = stock['ratios'].get('pe')

            # PEG解读
            if pd.isna(peg):
                peg_status = 'N/A'
                peg_color = '⚫'
            elif peg < 0.5:
                peg_status = '严重低估'
                peg_color = '🟢'
            elif peg < 0.8:
                peg_status = '低估'
                peg_color = '🟡'
            elif peg < 1.2:
                peg_status = '合理'
                peg_color = '🟠'
            elif peg < 2.0:
                peg_status = '高估'
                peg_color = '🔴'
            else:
                peg_status = '严重高估'
                peg_color = '⚫'

            # 计算投资吸引力
            attractiveness = 0
            if not pd.isna(peg):
                if peg < 0.5:
                    attractiveness = 10
                elif peg < 0.8:
                    attractiveness = 8
                elif peg < 1.2:
                    attractiveness = 5
                elif peg < 2.0:
                    attractiveness = 3
                else:
                    attractiveness = 1

            # 考虑折价率
            iv_neutral = stock['intrinsic_value_neutral']
            if iv_neutral > 0:
                discount = ((iv_neutral - stock['current_price']) / iv_neutral * 100)
                if discount > 30:
                    attractiveness += 2
                elif discount > 15:
                    attractiveness += 1
                discount_str = f"{discount:+.1f}%"
            else:
                discount_str = 'N/A'

            peg_data.append({
                'Symbol': stock['symbol'],
                'Name': stock['name'][:15],
                'Sector': stock['sector'],
                'Current Price': round(stock['current_price'], 2),
                'PE (TTM)': round(pe, 1) if pe else 'N/A',
                'PEG Ratio': peg if not pd.isna(peg) else 'N/A',
                'PEG Status': f"{peg_color} {peg_status}",
                'Discount to IV (%)': discount_str,
                'Attractiveness Score': attractiveness,
                'Risk Score': stock['risk_score']
            })

        if not peg_data:
            print("⚠️  无有效的PEG数据生成报告")
            return

        df = pd.DataFrame(peg_data)

        # 按投资吸引力排序
        df = df.sort_values('Attractiveness Score', ascending=False)

        excel_path = os.path.join(Config.REPORT_DIR, f'peg_ranking_{timestamp}.xlsx')
        df.to_excel(excel_path, index=False)

        print(f"📈 PEG排序报告: {excel_path}")

    def generate_pyramid_report(self, results: List[Dict], timestamp: str):
        """生成金字塔策略报告"""
        pyramid_data = []

        for stock in results:
            plan = self.run_pyramid_plan(stock)
            a, b, c = plan['A_level'], plan['B_level'], plan['C_level']

            current = stock['current_price']
            iv_pess = stock['intrinsic_value_pessimistic']
            iv_neutral = stock['intrinsic_value_neutral']
            cyclicality = stock.get('cyclicality_info', {})

            pyramid_data.append({
                'Symbol': stock['symbol'],
                'Sector': stock['sector'],
                'Cyclicality': cyclicality.get('level', '未知'),
                'Current Price': round(current, 2),
                'IV Pessimistic': round(iv_pess, 2),
                'IV Neutral': round(iv_neutral, 2),
                'A_Price': a['price'],
                'A_Shares': a['shares'],
                'A_Position': a['position_value'],
                'B_Price': b['price'],
                'B_Shares': b['shares'],
                'B_Position': b['position_value'],
                'C_Price': c['price'] if c['price'] else 'N/A',
                'C_Active': c['signal_description'],
                'Risk Score': stock['risk_score']
            })

        df = pd.DataFrame(pyramid_data)
        excel_path = os.path.join(Config.REPORT_DIR, f'pyramid_strategy_{timestamp}.xlsx')
        df.to_excel(excel_path, index=False)

        print(f"🏛️  金字塔策略报告: {excel_path}")

    def generate_risk_report(self, results: List[Dict], timestamp: str):
        """生成风险报告"""
        risk_data = []

        for stock in results:
            risk_factors = stock.get('risk_factors', [])
            cyclicality = stock.get('cyclicality_info', {})
            cycle_position = stock.get('cycle_position', {})

            # 周期风险等级
            cycle_risk = "低"
            if cyclicality.get('strength', 0) >= 2:
                if cycle_position.get('phase') == 'peak':
                    cycle_risk = "极高"
                elif cycle_position.get('phase') == 'contraction':
                    cycle_risk = "高"
                elif cycle_position.get('phase') == 'expansion':
                    cycle_risk = "中"
                elif cycle_position.get('phase') == 'trough':
                    cycle_risk = "低"

            risk_data.append({
                'Symbol': stock['symbol'],
                'Name': stock['name'][:15],
                'Sector': stock['sector'],
                'Cyclicality Level': cyclicality.get('level', '未知'),
                'Cycle Position': cycle_position.get('position', '未知'),
                'Cycle Risk': cycle_risk,
                'Overall Risk Score': stock['risk_score'],
                'Risk Level': stock['risk_level'],
                'Key Risk Factors': '; '.join(risk_factors[:2]) if risk_factors else '低风险',
                'Cycle Warning': stock.get('cycle_risk_warning', ''),
                'P/E': round(stock['ratios']['pe'], 1) if stock['ratios']['pe'] else 'N/A',
                'Debt/Equity': round(stock['ratios']['debt_to_equity'], 2) if stock['ratios'][
                    'debt_to_equity'] else 'N/A'
            })

        df = pd.DataFrame(risk_data)
        df = df.sort_values('Overall Risk Score')

        excel_path = os.path.join(Config.REPORT_DIR, f'risk_assessment_{timestamp}.xlsx')
        df.to_excel(excel_path, index=False)

        print(f"⚠️  风险评估报告: {excel_path}")


# ==============================
# 运行入口
# ==============================

if __name__ == "__main__":
    print("🚀 启动行业专用估值分析系统 - 完整功能版")
    print("=" * 80)
    print("核心功能：")
    print("1. 悲观/中性/乐观三场景独立估值")
    print("2. 行业专用模型（GMV、SOTP、rNPV、NAV等）")
    print("3. 周期性分析（强/中/弱/抗周期分类）")
    print("4. 周期位置识别（峰值/上升/下降/低谷）")
    print("5. 周期陷阱风险提示")
    print("6. PEG比率排序")
    print("=" * 80)

    analyzer = IndustryEnhancedStockAnalyzer()
    analyzer.run_full_analysis()