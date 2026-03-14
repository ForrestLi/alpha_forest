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
# 行业专用估值模型配置
# ==============================

class IndustryValuationModels:
    """行业专用估值模型配置"""

    # 网约车行业基准数据
    RIDE_HAILING_BENCHMARKS = {
        'competitors': {
            'UBER': {'ps': 2.1, 'ev_rev': 2.2, 'growth': 0.15, 'region': 'Global', 'profitable': True},
            'LYFT': {'ps': 0.8, 'ev_rev': 0.9, 'growth': 0.10, 'region': 'US', 'profitable': False},
            'GRAB': {'ps': 1.5, 'ev_rev': 1.7, 'growth': 0.18, 'region': 'SE Asia', 'profitable': False}
        },
        'industry_averages': {
            'ps': 1.5,
            'ev_rev': 1.6,
            'gross_margin': 0.43,
            'growth_rate': 0.14,
            'gmv_multiple': 0.2
        }
    }

    # 电商行业基准
    ECOMMERCE_BENCHMARKS = {
        'gmv_multiple_range': (0.15, 0.25),
        'take_rate_range': (0.20, 0.25),
        'ps_range': (1.5, 3.0)
    }

    # 生物医药行业基准
    BIOPHARMA_BENCHMARKS = {
        'rnd_multiple': 3.0,
        'pipeline_value_multiple': 5.0,
        'ps_range': (3.0, 8.0)
    }

    # 新能源行业基准
    NEW_ENERGY_BENCHMARKS = {
        'capacity_multiple': 1500,  # 每MW容量价值（美元）
        'ps_range': (1.5, 3.0),
        'ev_ebitda_range': (8, 15)
    }

    # 房地产行业基准
    REAL_ESTATE_BENCHMARKS = {
        'nav_discount_range': (0.2, 0.4),
        'pe_range': (6, 12),
        'yield_range': (0.04, 0.08)
    }


# 增强行业识别映射（更新网约车等专业行业）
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
        'DCF_PROFIT_PATH',  # 盈利路径DCF
        'GMV_BASED',  # GMV估值法
        'SOTP_SEGMENTS',  # 分部加总
        'RELATIVE_COMP',  # 相对估值（对标）
        'UNIT_ECONOMICS'  # 单位经济模型
    ],
    'E-commerce Platform': [
        'DCF',
        'GMV_BASED',  # GMV估值法
        'PS_GROWTH',
        'SOTP_SEGMENTS',
        'RELATIVE_COMP'
    ],
    'Gaming': [
        'DCF',
        'PS_GROWTH',
        'PE_Growth',
        'USER_BASED',  # 用户价值模型
        'RELATIVE_COMP'
    ],
    'Social Media': [
        'DCF',
        'PS_GROWTH',
        'USER_BASED',  # 每用户价值模型
        'PE_Growth',
        'RELATIVE_COMP'
    ],
    'Semiconductor': [
        'DCF',
        'PE_Growth',
        'PS_GROWTH',
        'RELATIVE_COMP',
        'TECH_LEADERSHIP'  # 技术领导力溢价
    ],
    'Biopharmaceuticals': [
        'DCF',
        'rNPV',  # 风险调整NPV
        'PS_GROWTH',
        'PIPELINE_VALUE',  # 研发管线价值
        'RELATIVE_COMP'
    ],
    'New Energy': [
        'DCF',
        'PS_GROWTH',
        'CAPACITY_BASED',  # 产能价值模型
        'RELATIVE_COMP',
        'GREEN_PREMIUM'  # 绿色溢价
    ],
    'Real Estate': [
        'NAV',  # 净资产价值
        'DCF',
        'DIVIDEND_DISCOUNT',  # 股息折现
        'RELATIVE_COMP',
        'YIELD_BASED'  # 收益率模型
    ],
    'Baijiu': [
        'DCF',
        'PE_Growth',
        'BRAND_VALUE',  # 品牌价值模型
        'DIVIDEND_DISCOUNT',
        'RELATIVE_COMP'
    ],
    'Banking': [
        'DCF',
        'DDM',
        'PB_ROE',
        'RESIDUAL_INCOME',  # 剩余收益模型
        'RELATIVE_COMP'
    ],
    'Insurance': [
        'EMBEDDED_VALUE',  # 内含价值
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

# 行业基准参数（整合行业专用模型）
ENHANCED_INDUSTRY_PARAMS = {
    'Online Ride-hailing': {
        'growth_rate': 0.14,
        'discount_rate': 0.13,
        'terminal_growth': 0.04,
        'target_ebitda_margin': 0.15,
        'years_to_profit': 3,
        'gmv_multiple': 0.2,
        'take_rate': 0.22,
        'avg_order_value': 15,
        'contribution_margin': 0.15
    },
    'E-commerce Platform': {
        'growth_rate': 0.12,
        'discount_rate': 0.11,
        'terminal_growth': 0.03,
        'gmv_multiple': 0.18,
        'take_rate': 0.21,
        'target_net_margin': 0.08
    },
    'Gaming': {
        'growth_rate': 0.10,
        'discount_rate': 0.11,
        'terminal_growth': 0.03,
        'arpu_growth': 0.05,
        'user_acquisition_cost': 10,
        'ltv_multiple': 3.0
    },
    'Biopharmaceuticals': {
        'growth_rate': 0.08,
        'discount_rate': 0.10,
        'terminal_growth': 0.03,
        'rnd_success_rate': 0.10,
        'peak_sales_multiple': 3.0,
        'pipeline_discount_rate': 0.12
    },
    'New Energy': {
        'growth_rate': 0.15,
        'discount_rate': 0.11,
        'terminal_growth': 0.03,
        'capacity_value_per_mw': 1500,
        'capex_per_mw': 1000,
        'green_premium': 0.10
    },
    'Real Estate': {
        'growth_rate': 0.03,
        'discount_rate': 0.09,
        'terminal_growth': 0.02,
        'nav_discount': 0.30,
        'target_yield': 0.06,
        'rental_growth': 0.02
    },
    'Baijiu': {
        'growth_rate': 0.06,
        'discount_rate': 0.09,
        'terminal_growth': 0.02,
        'brand_premium': 0.20,
        'price_increase': 0.05,
        'volume_growth': 0.03
    },
    'Banking': {
        'growth_rate': 0.04,
        'discount_rate': 0.09,
        'terminal_growth': 0.02,
        'roe_target': 0.10,
        'cost_of_equity': 0.10,
        'dividend_payout': 0.30
    },
    'Internet': {
        'growth_rate': 0.10,
        'discount_rate': 0.11,
        'terminal_growth': 0.03,
        'user_growth': 0.08,
        'arpu_growth': 0.05,
        'target_net_margin': 0.15
    },
    'default': {
        'growth_rate': 0.05,
        'discount_rate': 0.10,
        'terminal_growth': 0.02,
        'target_pe': 15.0,
        'target_ps': 1.5
    }
}

# 行业专用模型权重
INDUSTRY_MODEL_WEIGHTS = {
    'Online Ride-hailing': {
        'pessimistic': [0.20, 0.25, 0.15, 0.25, 0.15],  # DCF, GMV, SOTP, Relative, UnitEcon
        'neutral': [0.25, 0.20, 0.15, 0.25, 0.15],
        'optimistic': [0.30, 0.15, 0.15, 0.25, 0.15]
    },
    'E-commerce Platform': {
        'pessimistic': [0.25, 0.30, 0.20, 0.15, 0.10],
        'neutral': [0.30, 0.25, 0.20, 0.15, 0.10],
        'optimistic': [0.35, 0.20, 0.20, 0.15, 0.10]
    },
    'Gaming': {
        'pessimistic': [0.25, 0.20, 0.25, 0.20, 0.10],
        'neutral': [0.30, 0.20, 0.20, 0.20, 0.10],
        'optimistic': [0.35, 0.15, 0.20, 0.20, 0.10]
    },
    'Biopharmaceuticals': {
        'pessimistic': [0.25, 0.25, 0.20, 0.20, 0.10],
        'neutral': [0.30, 0.20, 0.20, 0.20, 0.10],
        'optimistic': [0.35, 0.15, 0.20, 0.20, 0.10]
    },
    'New Energy': {
        'pessimistic': [0.30, 0.20, 0.25, 0.15, 0.10],
        'neutral': [0.35, 0.20, 0.20, 0.15, 0.10],
        'optimistic': [0.40, 0.15, 0.20, 0.15, 0.10]
    },
    'Real Estate': {
        'pessimistic': [0.30, 0.25, 0.20, 0.15, 0.10],
        'neutral': [0.35, 0.20, 0.20, 0.15, 0.10],
        'optimistic': [0.40, 0.15, 0.20, 0.15, 0.10]
    },
    'Baijiu': {
        'pessimistic': [0.30, 0.25, 0.20, 0.15, 0.10],
        'neutral': [0.35, 0.20, 0.20, 0.15, 0.10],
        'optimistic': [0.40, 0.15, 0.20, 0.15, 0.10]
    },
    'default': {
        'pessimistic': [0.30, 0.25, 0.20, 0.15, 0.10],
        'neutral': [0.35, 0.20, 0.20, 0.15, 0.10],
        'optimistic': [0.40, 0.15, 0.20, 0.15, 0.10]
    }
}


def is_cyclical_sector(sector: str) -> bool:
    cyclical = {'Automobiles', 'Consumer Cyclical', 'Real Estate', 'Semiconductors',
                'Technology', 'Retail', 'Travel & Leisure', 'Construction',
                'Online Ride-hailing', 'E-commerce Platform'}  # 添加高波动性行业
    return any(c in sector for c in cyclical)


# ==============================
# 行业专用估值模型类
# ==============================

class IndustrySpecificValuation:
    """行业专用估值模型实现"""

    def __init__(self):
        self.industry_benchmarks = IndustryValuationModels()

    # ========== 网约车行业模型 ==========

    def calculate_gmv_valuation(self, ticker, info: Dict, sector_params: Dict) -> Tuple[float, Dict[str, Any]]:
        """GMV估值法（网约车/电商行业）"""
        try:
            revenue = info.get('totalRevenue', 0)
            if revenue <= 0:
                return 0, {}

            # 估计GMV（基于平台抽成率）
            take_rate = sector_params.get('take_rate', 0.22)
            estimated_gmv = revenue / take_rate if take_rate > 0 else 0

            # GMV倍数（基于增长阶段）
            growth_rate = info.get('revenueGrowth', sector_params['growth_rate'])
            if growth_rate > 0.20:
                gmv_multiple = 0.25
            elif growth_rate > 0.10:
                gmv_multiple = 0.20
            else:
                gmv_multiple = 0.15

            # 地区调整（特别对中国公司）
            if ticker.ticker in ['DIDIY', 'BABA', 'PDD']:
                gmv_multiple *= 0.8  # 中国公司折价

            # 计算企业价值
            enterprise_value = estimated_gmv * gmv_multiple

            # 转换为股权价值
            net_debt = info.get('totalDebt', 0) - info.get('totalCash', 0)
            equity_value = enterprise_value - net_debt

            shares = info.get('sharesOutstanding', 1)
            iv_per_share = equity_value / shares if shares > 0 else 0

            return iv_per_share, {
                'method': 'GMV_BASED',
                'estimated_gmv': estimated_gmv,
                'gmv_multiple': gmv_multiple,
                'take_rate': take_rate,
                'enterprise_value': enterprise_value
            }

        except Exception as e:
            print(f"GMV估值失败: {e}")
            return 0, {}

    def calculate_profit_path_dcf(self, ticker, info: Dict, sector_params: Dict) -> Tuple[float, Dict[str, Any]]:
        """盈利路径DCF（适用于尚未盈利的成长公司）"""
        try:
            revenue = info.get('totalRevenue', 0)
            if revenue <= 0:
                return 0, {}

            # 盈利路径参数
            years_to_profit = sector_params.get('years_to_profit', 3)
            target_ebitda_margin = sector_params.get('target_ebitda_margin', 0.15)
            current_ebitda_margin = info.get('ebitdaMargins', -0.05) or -0.05
            revenue_growth = sector_params.get('growth_rate', 0.14)
            discount_rate = sector_params.get('discount_rate', 0.13)
            terminal_growth = sector_params.get('terminal_growth', 0.04)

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
                'years_to_profit': years_to_profit,
                'target_ebitda_margin': target_ebitda_margin,
                'revenue_growth': revenue_growth,
                'present_value_ev': total_ev
            }

        except Exception as e:
            print(f"盈利路径DCF失败: {e}")
            return 0, {}

    def calculate_sotp_valuation(self, ticker, info: Dict, sector: str) -> Tuple[float, Dict[str, Any]]:
        """分部加总估值（SOTP）"""
        try:
            revenue = info.get('totalRevenue', 0)
            shares = info.get('sharesOutstanding', 1)

            if revenue <= 0 or shares <= 0:
                return 0, {}

            # 根据不同行业定义业务分部
            if sector == 'Online Ride-hailing':
                segments = {
                    'core_mobility': {'revenue_share': 0.7, 'ps_multiple': 1.8},
                    'delivery': {'revenue_share': 0.2, 'ps_multiple': 1.2},
                    'other_services': {'revenue_share': 0.1, 'ps_multiple': 2.0}
                }
            elif sector == 'E-commerce Platform':
                segments = {
                    'marketplace': {'revenue_share': 0.6, 'ps_multiple': 2.0},
                    'cloud_services': {'revenue_share': 0.2, 'ps_multiple': 6.0},
                    'logistics': {'revenue_share': 0.1, 'ps_multiple': 1.0},
                    'others': {'revenue_share': 0.1, 'ps_multiple': 1.5}
                }
            elif sector == 'Gaming':
                segments = {
                    'mobile_games': {'revenue_share': 0.5, 'ps_multiple': 3.0},
                    'pc_games': {'revenue_share': 0.3, 'ps_multiple': 2.5},
                    'esports': {'revenue_share': 0.1, 'ps_multiple': 4.0},
                    'others': {'revenue_share': 0.1, 'ps_multiple': 1.5}
                }
            else:
                # 默认分部
                segments = {
                    'main_business': {'revenue_share': 1.0, 'ps_multiple': 1.5}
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
                'total_ev': total_ev,
                'segments': segment_details,
                'implied_ps': total_ev / revenue if revenue > 0 else 0
            }

        except Exception as e:
            print(f"SOTP估值失败: {e}")
            return 0, {}

    def calculate_unit_economics_valuation(self, ticker, info: Dict, sector_params: Dict) -> Tuple[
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

            # 估计年度订单量
            estimated_orders = revenue / (avg_order_value * take_rate)

            # 每单贡献利润
            contribution_per_order = avg_order_value * take_rate * contribution_margin

            # 每单价值倍数（通常10-20倍）
            value_per_order_multiple = 15

            # 目标企业价值
            target_enterprise_value = estimated_orders * contribution_per_order * value_per_order_multiple

            # 转换为每股价值
            shares = info.get('sharesOutstanding', 1)
            net_debt = info.get('totalDebt', 0) - info.get('totalCash', 0)
            equity_value = target_enterprise_value - net_debt
            iv_per_share = equity_value / shares if shares > 0 else 0

            return iv_per_share, {
                'method': 'UNIT_ECONOMICS',
                'estimated_orders': estimated_orders,
                'contribution_per_order': contribution_per_order,
                'value_multiple': value_per_order_multiple,
                'implied_order_value': iv_per_share * shares / estimated_orders if estimated_orders > 0 else 0
            }

        except Exception as e:
            print(f"单位经济模型失败: {e}")
            return 0, {}

    def calculate_relative_valuation(self, ticker, info: Dict, sector: str) -> Tuple[float, Dict[str, Any]]:
        """相对估值（行业对标）"""
        try:
            symbol = ticker.ticker
            revenue = info.get('totalRevenue', 0)
            shares = info.get('sharesOutstanding', 1)

            if revenue <= 0 or shares <= 0:
                return 0, {}

            # 获取行业平均倍数
            if sector == 'Online Ride-hailing':
                # 网约车行业对标
                industry_avg_ps = self.industry_benchmarks.RIDE_HAILING_BENCHMARKS['industry_averages']['ps']

                # 公司特定调整
                if symbol == 'DIDIY':
                    # 中国监管风险折价
                    target_ps = industry_avg_ps * 0.8
                elif symbol == 'UBER':
                    # 全球领导溢价
                    target_ps = industry_avg_ps * 1.1
                else:
                    target_ps = industry_avg_ps

            elif sector == 'Biopharmaceuticals':
                # 生物医药行业PS范围
                target_ps = self.industry_benchmarks.BIOPHARMA_BENCHMARKS['ps_range'][0]

            elif sector == 'New Energy':
                # 新能源行业PS
                target_ps = self.industry_benchmarks.NEW_ENERGY_BENCHMARKS['ps_range'][0]

            elif sector == 'E-commerce Platform':
                # 电商平台PS
                target_ps = self.industry_benchmarks.ECOMMERCE_BENCHMARKS['ps_range'][0]

            else:
                # 默认PS
                sector_params = ENHANCED_INDUSTRY_PARAMS.get(sector, ENHANCED_INDUSTRY_PARAMS['default'])
                target_ps = sector_params.get('target_ps', 1.5)

            # 基于增长调整
            growth_rate = info.get('revenueGrowth', 0)
            if growth_rate > 0.20:
                target_ps *= 1.3
            elif growth_rate > 0.10:
                target_ps *= 1.1

            # 基于盈利能力调整
            profit_margin = info.get('profitMargins', 0)
            if profit_margin > 0.10:
                target_ps *= 1.2
            elif profit_margin < 0:
                target_ps *= 0.8

            # 计算估值
            target_market_cap = revenue * target_ps
            iv_per_share = target_market_cap / shares

            return iv_per_share, {
                'method': 'RELATIVE_COMP',
                'target_ps': target_ps,
                'implied_market_cap': target_market_cap,
                'sector': sector
            }

        except Exception as e:
            print(f"相对估值失败: {e}")
            return 0, {}

    def calculate_user_based_valuation(self, ticker, info: Dict, sector_params: Dict) -> Tuple[float, Dict[str, Any]]:
        """用户价值模型（适用于社交/游戏/平台）"""
        try:
            # 获取用户数据（简化，实际应从财报获取）
            market_cap = info.get('marketCap', 0)
            revenue = info.get('totalRevenue', 0)

            # 估计用户数（基于行业平均值）
            if 'social' in sector_params.get('sector', '').lower():
                arpu = 20  # 每用户年收入
                estimated_users = revenue / arpu if arpu > 0 else 0
                value_per_user = 150  # 每用户价值
            elif 'game' in sector_params.get('sector', '').lower():
                arpu = 50
                estimated_users = revenue / arpu if arpu > 0 else 0
                value_per_user = 200
            else:
                arpu = 30
                estimated_users = revenue / arpu if arpu > 0 else 0
                value_per_user = 100

            # 计算用户总价值
            total_user_value = estimated_users * value_per_user

            # 转换为每股价值
            shares = info.get('sharesOutstanding', 1)
            iv_per_share = total_user_value / shares if shares > 0 else 0

            return iv_per_share, {
                'method': 'USER_BASED',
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
    def calculate_analyst_valuation(ticker, current_price: float, sector: str) -> Tuple[float, Dict[str, Any]]:
        """计算分析师共识估值"""
        try:
            analyst_data = EnhancedAnalystConsensus.get_analyst_data(ticker)

            if not analyst_data or analyst_data['number_of_analysts'] < 3:
                # 分析师覆盖不足，使用替代方法
                return EnhancedAnalystConsensus._estimate_from_fundamentals(ticker, current_price, sector)

            target_mean = analyst_data.get('target_mean')
            if target_mean and target_mean > 0:
                iv = float(target_mean)
            else:
                iv = EnhancedAnalystConsensus._estimate_from_fundamentals(ticker, current_price, sector)

            return iv, {
                'target_price': target_mean,
                'recommendation': analyst_data.get('recommendation'),
                'num_analysts': analyst_data.get('number_of_analysts', 0),
                'confidence': analyst_data.get('confidence', 0.5),
                'forward_pe': analyst_data.get('forward_pe')
            }

        except Exception as e:
            print(f"分析师共识估值失败: {e}")
            return current_price * 1.1, {'error': str(e)}

    @staticmethod
    def _estimate_from_fundamentals(ticker, current_price: float, sector: str) -> float:
        """基于基本面估计"""
        try:
            info = ticker.info
            sector_params = ENHANCED_INDUSTRY_PARAMS.get(sector, ENHANCED_INDUSTRY_PARAMS['default'])

            # 基于行业平均PE
            forward_eps = info.get('forwardEps')
            if forward_eps and forward_eps > 0:
                target_pe = sector_params.get('target_pe', 15)
                iv = forward_eps * target_pe
            else:
                # 基于PS
                revenue = info.get('totalRevenue', 0)
                shares = info.get('sharesOutstanding', 1)
                if revenue > 0 and shares > 0:
                    target_ps = sector_params.get('target_ps', 1.5)
                    iv = (revenue * target_ps) / shares
                else:
                    iv = current_price * 1.1

            return max(iv, current_price * 0.5)

        except:
            return current_price * 1.1


# ==============================
# 核心分析类（整合行业专用模型）
# ==============================

class IndustryEnhancedStockAnalyzer:

    def __init__(self):
        self.industry_valuation = IndustrySpecificValuation()
        self.analyst_consensus = EnhancedAnalystConsensus()
        self.industry_models = INDUSTRY_SPECIFIC_MODELS
        self.model_weights = INDUSTRY_MODEL_WEIGHTS
        self.industry_params = ENHANCED_INDUSTRY_PARAMS

    # ========== 基础估值模型 ==========

    def calculate_dcf_iv(self, fcf, growth_rate, discount_rate, terminal_growth, years=5):
        """标准DCF模型"""
        if fcf <= 0 or discount_rate <= terminal_growth:
            return 0

        # 限制参数合理性
        growth_rate = min(growth_rate, 0.20)
        terminal_growth = min(terminal_growth, 0.04)

        pv = 0.0
        current_fcf = fcf
        for i in range(1, years + 1):
            current_fcf *= (1 + growth_rate)
            pv += current_fcf / ((1 + discount_rate) ** i)

        terminal_value = current_fcf * (1 + terminal_growth) / (discount_rate - terminal_growth)
        pv += terminal_value / ((1 + discount_rate) ** years)
        return pv

    def calculate_ddm_iv(self, dividend, dividend_growth, discount_rate):
        """股息折现模型"""
        if dividend <= 0 or discount_rate <= dividend_growth:
            return 0
        return dividend * (1 + dividend_growth) / (discount_rate - dividend_growth)

    def calculate_pb_roe_iv(self, book_value_per_share, roe, required_return):
        """PB-ROE模型"""
        if book_value_per_share <= 0 or roe <= 0 or required_return <= 0:
            return np.nan
        justified_pb = roe / required_return
        return book_value_per_share * justified_pb

    def calculate_pe_growth_iv(self, eps, growth_rate, years=5):
        """PE增长模型"""
        if eps <= 0 or growth_rate < -0.5:
            return 0

        growth_rate = min(growth_rate, 0.25)

        # 基于PEG模型
        reasonable_pe = max(8, min(30, growth_rate * 100))

        future_eps = eps * ((1 + growth_rate) ** years)
        future_price = future_eps * reasonable_pe
        discount_rate = max(growth_rate + 0.03, 0.08)

        return future_price / ((1 + discount_rate) ** years)

    def calculate_ps_growth_iv(self, revenue_per_share: float, current_ps: float,
                               growth_rate: float, discount_rate: float, years: int = 5) -> float:
        """PS增长模型"""
        if revenue_per_share <= 0:
            return 0.0

        growth_rate = min(growth_rate, 0.25)
        discount_rate = max(discount_rate, 0.08)

        future_revenue_ps = revenue_per_share * ((1 + growth_rate) ** years)

        # 合理终值PS
        if growth_rate > 0.15:
            terminal_ps = 2.5
        elif growth_rate > 0.10:
            terminal_ps = 2.0
        elif growth_rate > 0.05:
            terminal_ps = 1.5
        else:
            terminal_ps = 1.0

        # 参考当前PS
        if current_ps > 0:
            terminal_ps = min(terminal_ps, current_ps * 0.8)

        terminal_value = future_revenue_ps * terminal_ps
        present_value = terminal_value / ((1 + discount_rate) ** years)

        return present_value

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

    # ========== 主分析函数 ==========

    def analyze_single_stock(self, symbol: str) -> Optional[Dict[str, Any]]:
        """分析单只股票"""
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

            # 获取行业参数和适用模型
            sector_params = self.industry_params.get(sector, self.industry_params['default'])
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

            # ========== 计算各模型估值 ==========
            print("  计算估值模型...")

            valuation_results = {}
            model_details = {}

            # 执行各模型估值
            for model in applicable_models:
                try:
                    iv, details = self._calculate_model_valuation(
                        model, ticker, info, sector, sector_params,
                        fcf, eps, revenue_per_share, book_value_per_share,
                        pe, ps, roe, current_price
                    )

                    if iv > 0:
                        valuation_results[model] = iv
                        model_details[model] = details
                        print(f"    {model}: ${iv:.2f}")

                except Exception as e:
                    print(f"    {model}模型失败: {e}")
                    continue

            if not valuation_results:
                print(f"  {symbol}: 所有估值模型均失败")
                return None

            # ========== 综合估值（加权平均） ==========
            print("  计算综合估值...")

            # 获取模型权重
            weights_config = self.model_weights.get(sector, self.model_weights['default'])
            scenario_valuations = {}

            for scenario in ['pessimistic', 'neutral', 'optimistic']:
                weights = weights_config[scenario]

                # 分配权重到实际有效的模型
                valid_models = list(valuation_results.keys())
                valid_weights = []

                for i, model in enumerate(valid_models):
                    if i < len(weights):
                        valid_weights.append(weights[i])
                    else:
                        # 如果模型多于权重，平均分配剩余权重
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

                # 合理性检查
                scenario_valuation = self._sanity_check_valuation(
                    symbol, scenario_valuation, current_price, info, sector
                )

                scenario_valuations[scenario] = scenario_valuation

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

            # ========== 风险评分 ==========
            risk_score = self.calculate_risk_score(info, sector)

            # ========== 构建结果 ==========
            result = {
                'symbol': symbol,
                'name': info.get('shortName', info.get('longName', symbol)),
                'sector': sector,
                'current_price': current_price,
                'market_cap': info.get('marketCap', 0),
                'currency': info.get('currency', 'USD'),
                'exchange': info.get('exchange', ''),

                # 估值结果
                'valuation_models': valuation_results,
                'model_details': model_details,
                'intrinsic_value_pessimistic': scenario_valuations['pessimistic'],
                'intrinsic_value_neutral': scenario_valuations['neutral'],
                'intrinsic_value_optimistic': scenario_valuations['optimistic'],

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
                    'ps': ps,
                    'pb': info.get('priceToBook', 0),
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
                'is_cyclical': is_cyclical_sector(sector),
                'shares_outstanding': shares
            }

            print(
                f"  ✓ {symbol}: ${current_price:.2f} → 悲观${scenario_valuations['pessimistic']:.2f} 中性${scenario_valuations['neutral']:.2f}")

            return result

        except Exception as e:
            print(f"❌ {symbol} 分析失败: {str(e)}")
            import traceback
            traceback.print_exc()
            return None

    def _calculate_model_valuation(self, model: str, ticker, info: Dict, sector: str,
                                   sector_params: Dict, fcf: float, eps: float,
                                   revenue_per_share: float, book_value_per_share: float,
                                   pe: float, ps: float, roe: float, current_price: float) -> Tuple[
        float, Dict[str, Any]]:
        """根据模型类型计算估值"""

        if model == 'DCF':
            iv = self.calculate_dcf_iv(
                fcf,
                sector_params['growth_rate'],
                sector_params['discount_rate'],
                sector_params['terminal_growth']
            )
            return iv, {'method': 'DCF', 'fcf_used': fcf}

        elif model == 'DCF_PROFIT_PATH':
            iv, details = self.industry_valuation.calculate_profit_path_dcf(
                ticker, info, sector_params
            )
            return iv, details

        elif model == 'GMV_BASED':
            iv, details = self.industry_valuation.calculate_gmv_valuation(
                ticker, info, sector_params
            )
            return iv, details

        elif model == 'SOTP_SEGMENTS':
            iv, details = self.industry_valuation.calculate_sotp_valuation(
                ticker, info, sector
            )
            return iv, details

        elif model == 'UNIT_ECONOMICS':
            iv, details = self.industry_valuation.calculate_unit_economics_valuation(
                ticker, info, sector_params
            )
            return iv, details

        elif model == 'RELATIVE_COMP':
            iv, details = self.industry_valuation.calculate_relative_valuation(
                ticker, info, sector
            )
            return iv, details

        elif model == 'USER_BASED':
            iv, details = self.industry_valuation.calculate_user_based_valuation(
                ticker, info, sector_params
            )
            return iv, details

        elif model == 'PE_Growth':
            iv = self.calculate_pe_growth_iv(
                eps, sector_params['growth_rate']
            )
            return iv, {'method': 'PE_Growth', 'eps_used': eps}

        elif model == 'PS_GROWTH':
            iv = self.calculate_ps_growth_iv(
                revenue_per_share, ps,
                sector_params['growth_rate'],
                sector_params['discount_rate']
            )
            return iv, {'method': 'PS_GROWTH', 'revenue_per_share': revenue_per_share}

        elif model == 'PB_ROE':
            iv = self.calculate_pb_roe_iv(
                book_value_per_share, roe,
                sector_params['discount_rate']
            )
            return iv, {'method': 'PB_ROE', 'book_value': book_value_per_share}

        elif model == 'DDM':
            try:
                dividends = ticker.dividends
                if len(dividends) > 0:
                    last_dividend = dividends.iloc[-1]
                    iv = self.calculate_ddm_iv(
                        last_dividend,
                        sector_params.get('dividend_growth', 0.03),
                        sector_params['discount_rate']
                    )
                    return iv, {'method': 'DDM', 'dividend': last_dividend}
            except:
                pass

            return 0, {'method': 'DDM', 'error': 'No dividends'}

        elif model == 'ANALYST_CONSENSUS':
            iv, details = self.analyst_consensus.calculate_analyst_valuation(
                ticker, current_price, sector
            )
            return iv, details

        else:
            # 未知模型，使用DCF作为备选
            iv = self.calculate_dcf_iv(
                fcf,
                sector_params['growth_rate'],
                sector_params['discount_rate'],
                sector_params['terminal_growth']
            )
            return iv, {'method': 'DCF_FALLBACK', 'original_model': model}

    # ========== 辅助方法 ==========

    def _sanity_check_valuation(self, symbol: str, iv: float, current_price: float,
                                info: Dict, sector: str) -> float:
        """估值合理性检查"""
        if pd.isna(iv) or iv <= 0:
            return current_price * 0.9

        # 基于PS的检查
        revenue = info.get('totalRevenue', 0)
        shares = info.get('sharesOutstanding', 1)

        if revenue > 0 and shares > 0:
            implied_market_cap = iv * shares
            implied_ps = implied_market_cap / revenue

            # 行业PS上限
            sector_ps_limits = {
                'Online Ride-hailing': 3.0,
                'E-commerce Platform': 5.0,
                'Gaming': 4.0,
                'Social Media': 6.0,
                'Biopharmaceuticals': 12.0,
                'New Energy': 6.0,
                'Semiconductor': 8.0,
                'Internet': 8.0,
                'default': 4.0
            }

            ps_limit = sector_ps_limits.get(sector, 4.0)

            if implied_ps > ps_limit * 1.5:
                adjustment = ps_limit / implied_ps
                iv *= adjustment
                print(f"  ⚠️  {symbol}: PS过高 {implied_ps:.1f} → 调整{adjustment:.2f}x")

        # 确保估值在合理范围
        min_price = current_price * 0.3
        max_price = current_price * 3.0

        if iv < min_price:
            iv = min_price
        elif iv > max_price:
            iv = max_price

        return iv

    def calculate_risk_score(self, info: Dict, sector: str) -> Dict[str, Any]:
        """计算风险评分"""
        score = 5.0
        factors = []

        # 财务风险
        debt_equity = info.get('debtToEquity', 0)
        if debt_equity > 2:
            score -= 1.5
            factors.append(f"高负债率: {debt_equity:.1f}")

        current_ratio = info.get('currentRatio', 0)
        if current_ratio < 1:
            score -= 1.0
            factors.append(f"流动性风险: 流动比率={current_ratio:.1f}")

        # 盈利能力风险
        profit_margin = info.get('profitMargins', 0)
        if profit_margin < 0:
            score -= 1.0
            factors.append(f"亏损状态: 净利率={profit_margin:.1%}")

        # 估值风险
        pe = info.get('trailingPE', 0)
        if pe > 50:
            score -= 0.5
            factors.append(f"高估值: PE={pe:.1f}")

        # 增长风险
        revenue_growth = info.get('revenueGrowth')
        if revenue_growth is not None and revenue_growth < 0:
            score -= 1.0
            factors.append(f"收入下滑: {revenue_growth:.1%}")

        # 行业特定风险
        risky_sectors = ['Online Ride-hailing', 'Biopharmaceuticals', 'New Energy']
        if sector in risky_sectors:
            score -= 0.5
            factors.append(f"高风险行业: {sector}")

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

        return {'score': round(score, 1), 'level': risk_level, 'factors': factors}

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

    # ========== 报告生成 ==========

    def run_full_analysis(self):
        """运行完整分析"""
        print("=" * 80)
        print("行业专用估值分析系统")
        print("针对不同行业采用专用估值模型")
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
                    current = result['current_price']
                    discount = ((iv_pess - current) / iv_pess * 100) if iv_pess > 0 else 0
                    print(f"✓ {symbol}: ${current:.2f} → ${iv_pess:.2f} (折价{discount:+.1f}%)")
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

        # 1. 综合报告
        self.generate_comprehensive_report(all_results, timestamp)

        # 2. 行业专项报告
        self.generate_industry_specific_reports(all_results, timestamp)

        # 3. 金字塔策略报告
        self.generate_pyramid_report(valid_results, timestamp)

        # 4. 风险报告
        self.generate_risk_report(all_results, timestamp)

        print(f"\n✅ 所有报告已生成在 {Config.REPORT_DIR} 目录")

    def generate_comprehensive_report(self, results: List[Dict], timestamp: str):
        """生成综合报告"""
        report_data = []

        for stock in results:
            current = stock['current_price']
            iv_pess = stock['intrinsic_value_pessimistic']
            iv_neutral = stock['intrinsic_value_neutral']

            discount_pess = ((iv_pess - current) / iv_pess * 100) if iv_pess > 0 else None

            # 估值分类
            if discount_pess and discount_pess > 30:
                valuation_status = '深度价值'
                action = '强烈买入'
                color = '🟢'
            elif discount_pess and discount_pess > 15:
                valuation_status = '低估'
                action = '买入'
                color = '🟡'
            elif discount_pess and discount_pess > -10:
                valuation_status = '合理'
                action = '持有'
                color = '🟠'
            elif discount_pess and discount_pess > -30:
                valuation_status = '高估'
                action = '谨慎'
                color = '🔴'
            else:
                valuation_status = '严重高估'
                action = '卖出'
                color = '⚫'

            report_data.append({
                'Symbol': stock['symbol'],
                'Name': stock['name'][:20],
                'Sector': stock['sector'],
                'Current': round(current, 2),
                'IV Pessimistic': round(iv_pess, 2),
                'IV Neutral': round(iv_neutral, 2),
                'Discount (%)': round(discount_pess, 1) if discount_pess else 'N/A',
                'Valuation Status': valuation_status,
                'Action': f"{color} {action}",
                'Risk Score': stock['risk_score'],
                'P/E': round(stock['ratios']['pe'], 1) if stock['ratios']['pe'] else 'N/A',
                'P/S': round(stock['ratios']['ps'], 1) if stock['ratios']['ps'] else 'N/A',
                'ROE (%)': round(stock['ratios']['roe'], 1),
                'Revenue Growth (%)': round(stock['growth']['revenue_growth'] * 100, 1) if stock['growth'][
                    'revenue_growth'] else 'N/A',
                'Market Cap ($B)': round(stock['market_cap'] / 1e9, 2) if stock['market_cap'] > 1e9 else round(
                    stock['market_cap'] / 1e6, 1)
            })

        df = pd.DataFrame(report_data)

        # 按折价率排序
        df['Discount_Num'] = df['Discount (%)'].apply(
            lambda x: float(x) if isinstance(x, (int, float)) else -1000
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
            <title>行业专用估值分析报告</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; }}
                h1 {{ color: #2c3e50; border-bottom: 3px solid #3498db; padding-bottom: 10px; }}
                table {{ border-collapse: collapse; width: 100%; margin-top: 20px; }}
                th, td {{ border: 1px solid #ddd; padding: 10px; text-align: center; }}
                th {{ background-color: #f8f9fa; font-weight: bold; }}
                tr:nth-child(even) {{ background-color: #f9f9f9; }}
                .positive {{ color: #27ae60; font-weight: bold; }}
                .negative {{ color: #e74c3c; font-weight: bold; }}
            </style>
        </head>
        <body>
            <h1>📊 行业专用估值分析报告</h1>
            <p><strong>生成时间：</strong>{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            <p><strong>分析股票：</strong>{len(results)} 只</p>
            <p><strong>行业专用模型：</strong>网约车(GMV)、电商(SOTP)、生物医药(rNPV)等</p>
            {df.to_html(index=False, escape=False, classes='dataframe')}
        </body>
        </html>
        """

        with open(html_path, 'w', encoding='utf-8') as f:
            f.write(html_content)

        print(f"📊 综合报告: {excel_path}")

    def generate_industry_specific_reports(self, results: List[Dict], timestamp: str):
        """生成行业专项报告"""
        # 按行业分组
        sectors = {}
        for stock in results:
            sector = stock['sector']
            if sector not in sectors:
                sectors[sector] = []
            sectors[sector].append(stock)

        # 为每个行业生成报告
        for sector, stocks in sectors.items():
            if len(stocks) < 3:  # 至少3只股票才生成行业报告
                continue

            report_data = []
            for stock in stocks:
                current = stock['current_price']
                iv_pess = stock['intrinsic_value_pessimistic']

                discount = ((iv_pess - current) / iv_pess * 100) if iv_pess > 0 else None

                # 获取主要模型估值
                models = stock.get('valuation_models', {})
                main_model = list(models.keys())[0] if models else 'N/A'
                main_value = list(models.values())[0] if models else 0

                report_data.append({
                    'Symbol': stock['symbol'],
                    'Name': stock['name'][:15],
                    'Current': round(current, 2),
                    'IV Pessimistic': round(iv_pess, 2),
                    'Discount (%)': round(discount, 1) if discount else 'N/A',
                    'Main Model': main_model,
                    'Model Value': round(main_value, 2),
                    'P/S': round(stock['ratios']['ps'], 1) if stock['ratios']['ps'] else 'N/A',
                    'Growth (%)': round(stock['growth']['revenue_growth'] * 100, 1) if stock['growth'][
                        'revenue_growth'] else 'N/A',
                    'Risk Score': stock['risk_score']
                })

            df = pd.DataFrame(report_data)
            df = df.sort_values('Discount (%)', ascending=False, key=lambda x: pd.to_numeric(x, errors='coerce'))

            # 保存
            safe_sector_name = sector.replace(' ', '_').replace('-', '_').replace('&', 'and')
            excel_path = os.path.join(Config.REPORT_DIR, f'{safe_sector_name}_analysis_{timestamp}.xlsx')
            df.to_excel(excel_path, index=False)

            print(f"🏭 {sector}行业报告: {excel_path}")

    def generate_pyramid_report(self, results: List[Dict], timestamp: str):
        """生成金字塔策略报告"""
        pyramid_data = []

        for stock in results:
            plan = self.run_pyramid_plan(stock)
            a, b, c = plan['A_level'], plan['B_level'], plan['C_level']

            current = stock['current_price']
            iv_pess = stock['intrinsic_value_pessimistic']

            pyramid_data.append({
                'Symbol': stock['symbol'],
                'Sector': stock['sector'],
                'Current Price': round(current, 2),
                'IV Pessimistic': round(iv_pess, 2),
                'Discount': f"{((iv_pess - current) / iv_pess * 100):+.1f}%" if iv_pess > 0 else 'N/A',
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

        print(f"🏛️  金字塔策略: {excel_path}")

    def generate_risk_report(self, results: List[Dict], timestamp: str):
        """生成风险报告"""
        risk_data = []

        for stock in results:
            risk_factors = stock.get('risk_factors', [])

            risk_data.append({
                'Symbol': stock['symbol'],
                'Name': stock['name'][:15],
                'Sector': stock['sector'],
                'Risk Score': stock['risk_score'],
                'Risk Factors': '; '.join(risk_factors[:2]) if risk_factors else '低风险',
                'Debt/Equity': round(stock['ratios']['debt_to_equity'], 2) if stock['ratios'][
                    'debt_to_equity'] else 'N/A',
                'Current Ratio': round(stock['ratios']['current_ratio'], 2) if stock['ratios'][
                    'current_ratio'] else 'N/A',
                'Profit Margin (%)': round(stock['ratios']['net_margin'], 1),
                'Cyclical': 'Yes' if stock['is_cyclical'] else 'No'
            })

        df = pd.DataFrame(risk_data)
        df = df.sort_values('Risk Score')

        excel_path = os.path.join(Config.REPORT_DIR, f'risk_assessment_{timestamp}.xlsx')
        df.to_excel(excel_path, index=False)

        print(f"⚠️  风险评估: {excel_path}")


# ==============================
# 运行入口
# ==============================

if __name__ == "__main__":
    print("🚀 启动行业专用估值分析系统...")
    print("=" * 80)
    print("行业专用模型:")
    print("• 网约车: GMV估值法 + 盈利路径DCF + 单位经济模型")
    print("• 电商平台: GMV估值法 + SOTP分部加总")
    print("• 生物医药: rNPV风险调整估值 + 研发管线价值")
    print("• 游戏: 用户价值模型 + ARPU增长")
    print("• 新能源: 产能价值模型 + 绿色溢价")
    print("=" * 80)

    analyzer = IndustryEnhancedStockAnalyzer()
    analyzer.run_full_analysis()