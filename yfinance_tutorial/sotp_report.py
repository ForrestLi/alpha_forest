import os
import json
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional, Tuple
from scipy.stats import percentileofscore
import warnings
import copy

warnings.filterwarnings('ignore')


class EnhancedSOTPValuation:
    """增强版分布估值法（SOTP）模型 - 专为多元化业务公司设计"""

    def __init__(self):
        self.companies = self._init_company_mappings()
        self.market_multiples = self._init_market_multiples()
        self.discount_rates = self._init_discount_rates()

    def _init_company_mappings(self) -> Dict[str, Dict]:
        """初始化公司业务分部映射"""
        return {
            'BABA': {  # 阿里巴巴
                'name': '阿里巴巴集团',
                'currency': 'HKD',
                'exchange': 'HK',
                'segments': {
                    'taobao_tmall': {
                        'name': '淘宝天猫',
                        'revenue_share': 0.42,  # 42%收入占比
                        'growth_rate': {'pessimistic': 0.03, 'neutral': 0.06, 'optimistic': 0.10},
                        'margin': {'pessimistic': 0.15, 'neutral': 0.20, 'optimistic': 0.25},
                        'multiple_type': 'revenue',
                        'base_multiples': {'pessimistic': 1.5, 'neutral': 2.5, 'optimistic': 4.0},
                        'competitive_advantage': 'market_leader',
                        'risks': ['regulation', 'competition', 'macro_slowdown']
                    },
                    'alibaba_cloud': {
                        'name': '阿里云',
                        'revenue_share': 0.08,  # 8%收入占比
                        'growth_rate': {'pessimistic': 0.15, 'neutral': 0.25, 'optimistic': 0.35},
                        'margin': {'pessimistic': 0.05, 'neutral': 0.10, 'optimistic': 0.15},
                        'multiple_type': 'revenue',
                        'base_multiples': {'pessimistic': 3.0, 'neutral': 5.0, 'optimistic': 8.0},
                        'competitive_advantage': 'market_leader',
                        'risks': ['competition', 'investment_intensity']
                    },
                    'international_commerce': {
                        'name': '国际电商',
                        'revenue_share': 0.12,  # 12%收入占比
                        'growth_rate': {'pessimistic': 0.10, 'neutral': 0.20, 'optimistic': 0.30},
                        'margin': {'pessimistic': -0.05, 'neutral': 0.02, 'optimistic': 0.08},
                        'multiple_type': 'revenue',
                        'base_multiples': {'pessimistic': 0.8, 'neutral': 1.5, 'optimistic': 2.5},
                        'competitive_advantage': 'emerging_player',
                        'risks': ['competition', 'regulation', 'currency']
                    },
                    'cainiao_logistics': {
                        'name': '菜鸟物流',
                        'revenue_share': 0.06,  # 6%收入占比
                        'growth_rate': {'pessimistic': 0.08, 'neutral': 0.15, 'optimistic': 0.25},
                        'margin': {'pessimistic': 0.02, 'neutral': 0.05, 'optimistic': 0.10},
                        'multiple_type': 'revenue',
                        'base_multiples': {'pessimistic': 1.0, 'neutral': 2.0, 'optimistic': 3.5},
                        'competitive_advantage': 'infrastructure',
                        'risks': ['capital_intensity', 'competition']
                    },
                    'local_services': {
                        'name': '本地生活服务',
                        'revenue_share': 0.05,  # 5%收入占比
                        'growth_rate': {'pessimistic': 0.05, 'neutral': 0.12, 'optimistic': 0.20},
                        'margin': {'pessimistic': -0.10, 'neutral': -0.05, 'optimistic': 0.00},
                        'multiple_type': 'revenue',
                        'base_multiples': {'pessimistic': 0.5, 'neutral': 1.2, 'optimistic': 2.0},
                        'competitive_advantage': 'strong_position',
                        'risks': ['competition', 'profitability']
                    },
                    'digital_media': {
                        'name': '数字媒体娱乐',
                        'revenue_share': 0.04,  # 4%收入占比
                        'growth_rate': {'pessimistic': -0.05, 'neutral': 0.02, 'optimistic': 0.08},
                        'margin': {'pessimistic': 0.10, 'neutral': 0.15, 'optimistic': 0.20},
                        'multiple_type': 'revenue',
                        'base_multiples': {'pessimistic': 1.0, 'neutral': 2.0, 'optimistic': 3.5},
                        'competitive_advantage': 'content_library',
                        'risks': ['regulation', 'competition']
                    },
                    'innovation_initiatives': {
                        'name': '创新业务及其他',
                        'revenue_share': 0.23,  # 23%收入占比
                        'growth_rate': {'pessimistic': 0.05, 'neutral': 0.10, 'optimistic': 0.20},
                        'margin': {'pessimistic': 0.00, 'neutral': 0.05, 'optimistic': 0.10},
                        'multiple_type': 'revenue',
                        'base_multiples': {'pessimistic': 0.5, 'neutral': 1.0, 'optimistic': 2.0},
                        'competitive_advantage': 'diversified',
                        'risks': ['uncertainty', 'investment']
                    }
                },
                'corporate_overhead': {
                    'name': '公司管理费用',
                    'cost_share': 0.15,  # 15%成本占比
                    'efficiency_factor': {'pessimistic': 0.8, 'neutral': 1.0, 'optimistic': 1.2}
                }
            },

            'BIDU': {  # 百度
                'name': '百度',
                'currency': 'USD',
                'exchange': 'NASDAQ',
                'segments': {
                    'baidu_search': {
                        'name': '百度搜索',
                        'revenue_share': 0.60,  # 60%收入占比
                        'growth_rate': {'pessimistic': -0.02, 'neutral': 0.02, 'optimistic': 0.05},
                        'margin': {'pessimistic': 0.25, 'neutral': 0.30, 'optimistic': 0.35},
                        'multiple_type': 'earnings',
                        'base_multiples': {'pessimistic': 12, 'neutral': 18, 'optimistic': 25},
                        'competitive_advantage': 'market_leader',
                        'risks': ['competition', 'advertising_slowdown', 'ai_transition']
                    },
                    'ai_cloud': {
                        'name': '百度智能云',
                        'revenue_share': 0.12,  # 12%收入占比
                        'growth_rate': {'pessimistic': 0.15, 'neutral': 0.25, 'optimistic': 0.40},
                        'margin': {'pessimistic': 0.02, 'neutral': 0.08, 'optimistic': 0.15},
                        'multiple_type': 'revenue',
                        'base_multiples': {'pessimistic': 2.0, 'neutral': 4.0, 'optimistic': 7.0},
                        'competitive_advantage': 'ai_capability',
                        'risks': ['competition', 'investment']
                    },
                    'apollo_autonomous': {
                        'name': 'Apollo自动驾驶',
                        'revenue_share': 0.02,  # 2%收入占比
                        'growth_rate': {'pessimistic': 0.20, 'neutral': 0.40, 'optimistic': 0.60},
                        'margin': {'pessimistic': -0.50, 'neutral': -0.20, 'optimistic': 0.10},
                        'multiple_type': 'option_value',
                        'base_multiples': {'pessimistic': 5, 'neutral': 10, 'optimistic': 20},
                        'competitive_advantage': 'technology_leader',
                        'risks': ['regulation', 'competition', 'timeline']
                    },
                    'iqiyi_streaming': {
                        'name': '爱奇艺',
                        'revenue_share': 0.08,  # 8%收入占比
                        'growth_rate': {'pessimistic': -0.05, 'neutral': 0.02, 'optimistic': 0.08},
                        'margin': {'pessimistic': -0.10, 'neutral': -0.05, 'optimistic': 0.00},
                        'multiple_type': 'revenue',
                        'base_multiples': {'pessimistic': 0.8, 'neutral': 1.5, 'optimistic': 2.5},
                        'competitive_advantage': 'content_library',
                        'risks': ['competition', 'profitability', 'content_cost']
                    },
                    'xiaodu_ai': {
                        'name': '小度AI硬件',
                        'revenue_share': 0.05,  # 5%收入占比
                        'growth_rate': {'pessimistic': 0.10, 'neutral': 0.20, 'optimistic': 0.35},
                        'margin': {'pessimistic': 0.05, 'neutral': 0.10, 'optimistic': 0.15},
                        'multiple_type': 'revenue',
                        'base_multiples': {'pessimistic': 1.0, 'neutral': 2.0, 'optimistic': 3.5},
                        'competitive_advantage': 'ai_ecosystem',
                        'risks': ['competition', 'hardware_cycles']
                    },
                    'other_businesses': {
                        'name': '其他业务',
                        'revenue_share': 0.13,  # 13%收入占比
                        'growth_rate': {'pessimistic': 0.00, 'neutral': 0.05, 'optimistic': 0.10},
                        'margin': {'pessimistic': 0.05, 'neutral': 0.10, 'optimistic': 0.15},
                        'multiple_type': 'revenue',
                        'base_multiples': {'pessimistic': 0.8, 'neutral': 1.5, 'optimistic': 2.5},
                        'competitive_advantage': 'diversified',
                        'risks': ['uncertainty']
                    }
                },
                'corporate_overhead': {
                    'name': '公司管理费用',
                    'cost_share': 0.10,  # 10%成本占比
                    'efficiency_factor': {'pessimistic': 0.8, 'neutral': 1.0, 'optimistic': 1.2}
                }
            },

            'DIDIY': {  # 滴滴
                'name': '滴滴出行',
                'currency': 'USD',
                'exchange': 'NYSE',
                'segments': {
                    'china_mobility': {
                        'name': '中国出行',
                        'revenue_share': 0.75,  # 75%收入占比
                        'growth_rate': {'pessimistic': 0.05, 'neutral': 0.10, 'optimistic': 0.15},
                        'margin': {'pessimistic': 0.05, 'neutral': 0.10, 'optimistic': 0.15},
                        'multiple_type': 'revenue',
                        'base_multiples': {'pessimistic': 1.0, 'neutral': 2.0, 'optimistic': 3.5},
                        'competitive_advantage': 'market_leader',
                        'risks': ['regulation', 'competition', 'covid_recovery']
                    },
                    'international_mobility': {
                        'name': '国际出行',
                        'revenue_share': 0.15,  # 15%收入占比
                        'growth_rate': {'pessimistic': 0.10, 'neutral': 0.20, 'optimistic': 0.35},
                        'margin': {'pessimistic': -0.05, 'neutral': 0.05, 'optimistic': 0.12},
                        'multiple_type': 'revenue',
                        'base_multiples': {'pessimistic': 0.8, 'neutral': 1.8, 'optimistic': 3.0},
                        'competitive_advantage': 'global_expansion',
                        'risks': ['competition', 'regulation', 'profitability']
                    },
                    'freight_logistics': {
                        'name': '货运物流',
                        'revenue_share': 0.08,  # 8%收入占比
                        'growth_rate': {'pessimistic': 0.08, 'neutral': 0.15, 'optimistic': 0.25},
                        'margin': {'pessimistic': 0.02, 'neutral': 0.08, 'optimistic': 0.15},
                        'multiple_type': 'revenue',
                        'base_multiples': {'pessimistic': 1.0, 'neutral': 2.0, 'optimistic': 3.5},
                        'competitive_advantage': 'network_effect',
                        'risks': ['competition', 'capital_intensity']
                    },
                    'autonomous_driving': {
                        'name': '自动驾驶',
                        'revenue_share': 0.02,  # 2%收入占比
                        'growth_rate': {'pessimistic': 0.15, 'neutral': 0.30, 'optimistic': 0.50},
                        'margin': {'pessimistic': -0.30, 'neutral': -0.10, 'optimistic': 0.20},
                        'multiple_type': 'option_value',
                        'base_multiples': {'pessimistic': 3, 'neutral': 8, 'optimistic': 15},
                        'competitive_advantage': 'data_advantage',
                        'risks': ['regulation', 'technology', 'timeline']
                    },
                    'other_services': {
                        'name': '其他服务',
                        'revenue_share': 0.00,  # 0%收入占比（新兴业务）
                        'growth_rate': {'pessimistic': 0.10, 'neutral': 0.20, 'optimistic': 0.40},
                        'margin': {'pessimistic': -0.20, 'neutral': -0.10, 'optimistic': 0.05},
                        'multiple_type': 'revenue',
                        'base_multiples': {'pessimistic': 0.5, 'neutral': 1.5, 'optimistic': 3.0},
                        'competitive_advantage': 'ecosystem',
                        'risks': ['uncertainty', 'investment']
                    }
                },
                'corporate_overhead': {
                    'name': '公司管理费用',
                    'cost_share': 0.12,  # 12%成本占比
                    'efficiency_factor': {'pessimistic': 0.8, 'neutral': 1.0, 'optimistic': 1.2}
                }
            },

            '0700.HK': {  # 腾讯
                'name': '腾讯控股',
                'currency': 'HKD',
                'exchange': 'HK',
                'segments': {
                    'gaming': {
                        'name': '游戏',
                        'revenue_share': 0.32,  # 32%收入占比
                        'growth_rate': {'pessimistic': 0.02, 'neutral': 0.05, 'optimistic': 0.08},
                        'margin': {'pessimistic': 0.35, 'neutral': 0.40, 'optimistic': 0.45},
                        'multiple_type': 'earnings',
                        'base_multiples': {'pessimistic': 15, 'neutral': 20, 'optimistic': 28},
                        'competitive_advantage': 'market_leader',
                        'risks': ['regulation', 'competition', 'gaming_cycle']
                    },
                    'social_networks': {
                        'name': '社交网络',
                        'revenue_share': 0.25,  # 25%收入占比
                        'growth_rate': {'pessimistic': 0.03, 'neutral': 0.06, 'optimistic': 0.10},
                        'margin': {'pessimistic': 0.30, 'neutral': 0.35, 'optimistic': 0.40},
                        'multiple_type': 'earnings',
                        'base_multiples': {'pessimistic': 18, 'neutral': 25, 'optimistic': 35},
                        'competitive_advantage': 'network_effect',
                        'risks': ['regulation', 'user_growth_slowdown']
                    },
                    'advertising': {
                        'name': '广告',
                        'revenue_share': 0.15,  # 15%收入占比
                        'growth_rate': {'pessimistic': -0.05, 'neutral': 0.03, 'optimistic': 0.08},
                        'margin': {'pessimistic': 0.20, 'neutral': 0.25, 'optimistic': 0.30},
                        'multiple_type': 'earnings',
                        'base_multiples': {'pessimistic': 12, 'neutral': 18, 'optimistic': 25},
                        'competitive_advantage': 'ecosystem',
                        'risks': ['economic_cycle', 'competition']
                    },
                    'fintech_business': {
                        'name': '金融科技',
                        'revenue_share': 0.20,  # 20%收入占比
                        'growth_rate': {'pessimistic': 0.05, 'neutral': 0.10, 'optimistic': 0.15},
                        'margin': {'pessimistic': 0.25, 'neutral': 0.30, 'optimistic': 0.35},
                        'multiple_type': 'earnings',
                        'base_multiples': {'pessimistic': 15, 'neutral': 22, 'optimistic': 30},
                        'competitive_advantage': 'ecosystem',
                        'risks': ['regulation', 'competition']
                    },
                    'cloud_computing': {
                        'name': '云计算',
                        'revenue_share': 0.05,  # 5%收入占比
                        'growth_rate': {'pessimistic': 0.20, 'neutral': 0.30, 'optimistic': 0.45},
                        'margin': {'pessimistic': 0.00, 'neutral': 0.05, 'optimistic': 0.10},
                        'multiple_type': 'revenue',
                        'base_multiples': {'pessimistic': 3.0, 'neutral': 5.0, 'optimistic': 8.0},
                        'competitive_advantage': 'infrastructure',
                        'risks': ['competition', 'investment']
                    },
                    'other_businesses': {
                        'name': '其他业务',
                        'revenue_share': 0.03,  # 3%收入占比
                        'growth_rate': {'pessimistic': 0.05, 'neutral': 0.10, 'optimistic': 0.20},
                        'margin': {'pessimistic': 0.10, 'neutral': 0.15, 'optimistic': 0.20},
                        'multiple_type': 'earnings',
                        'base_multiples': {'pessimistic': 10, 'neutral': 15, 'optimistic': 20},
                        'competitive_advantage': 'diversified',
                        'risks': ['uncertainty']
                    }
                },
                'corporate_overhead': {
                    'name': '公司管理费用',
                    'cost_share': 0.10,  # 10%成本占比
                    'efficiency_factor': {'pessimistic': 0.8, 'neutral': 1.0, 'optimistic': 1.2}
                }
            }
        }

    def _init_market_multiples(self) -> Dict[str, Dict]:
        """初始化市场倍数基准"""
        return {
            'china_ecommerce': {
                'revenue_multiples': {'pessimistic': 1.0, 'neutral': 2.0, 'optimistic': 3.5},
                'earnings_multiples': {'pessimistic': 12, 'neutral': 18, 'optimistic': 25},
                'adjustment_factors': {
                    'market_leader': 1.2,
                    'emerging_player': 0.8,
                    'declining': 0.6
                }
            },
            'china_cloud': {
                'revenue_multiples': {'pessimistic': 2.0, 'neutral': 4.0, 'optimistic': 7.0},
                'earnings_multiples': {'pessimistic': 15, 'neutral': 25, 'optimistic': 40},
                'adjustment_factors': {
                    'market_leader': 1.3,
                    'emerging_player': 0.7,
                    'declining': 0.5
                }
            },
            'china_search': {
                'earnings_multiples': {'pessimistic': 10, 'neutral': 15, 'optimistic': 22},
                'adjustment_factors': {
                    'market_leader': 1.2,
                    'emerging_player': 0.8,
                    'declining': 0.6
                }
            },
            'china_ride_hailing': {
                'revenue_multiples': {'pessimistic': 0.8, 'neutral': 1.8, 'optimistic': 3.0},
                'adjustment_factors': {
                    'market_leader': 1.1,
                    'emerging_player': 0.9,
                    'declining': 0.7
                }
            },
            'global_cloud': {
                'revenue_multiples': {'pessimistic': 4.0, 'neutral': 6.0, 'optimistic': 10.0},
                'adjustment_factors': {
                    'market_leader': 1.2,
                    'emerging_player': 0.8,
                    'declining': 0.6
                }
            },
            'global_gaming': {
                'earnings_multiples': {'pessimistic': 12, 'neutral': 18, 'optimistic': 25},
                'adjustment_factors': {
                    'market_leader': 1.1,
                    'emerging_player': 0.9,
                    'declining': 0.7
                }
            }
        }

    def _init_discount_rates(self) -> Dict[str, Dict]:
        """初始化折现率"""
        return {
            'high_growth': {'pessimistic': 0.12, 'neutral': 0.10, 'optimistic': 0.08},
            'mature_growth': {'pessimistic': 0.10, 'neutral': 0.08, 'optimistic': 0.06},
            'declining': {'pessimistic': 0.15, 'neutral': 0.12, 'optimistic': 0.10},
            'option_value': {'pessimistic': 0.20, 'neutral': 0.15, 'optimistic': 0.12}
        }

    def calculate_sotp_valuation(self, symbol: str, scenario: str = 'neutral') -> Dict[str, Any]:
        """计算SOTP估值"""
        try:
            if symbol not in self.companies:
                return {'error': f'公司 {symbol} 不在SOTP模型支持列表中'}

            company_info = self.companies[symbol]

            # 获取公司财务数据
            ticker = yf.Ticker(symbol)
            info = ticker.info

            current_price = info.get('regularMarketPrice', 0)
            total_revenue = info.get('totalRevenue', 0)
            net_income = info.get('netIncome', 0)
            total_debt = info.get('totalDebt', 0)
            total_cash = info.get('totalCash', 0)
            shares_outstanding = info.get('sharesOutstanding', 1)

            if total_revenue <= 0 or shares_outstanding <= 0:
                return {'error': '财务数据不足'}

            # 计算各业务分部价值
            segment_values = {}
            total_enterprise_value = 0

            for segment_id, segment_data in company_info['segments'].items():
                segment_value = self._calculate_segment_value(
                    segment_data, total_revenue, net_income, scenario, symbol
                )
                segment_values[segment_id] = segment_value
                total_enterprise_value += segment_value['enterprise_value']

            # 计算公司管理费用影响
            overhead_factor = company_info['corporate_overhead']['efficiency_factor'][scenario]
            total_enterprise_value *= overhead_factor

            # 计算股权价值
            equity_value = total_enterprise_value - total_debt + total_cash

            # 计算每股价值
            iv_per_share = equity_value / shares_outstanding

            # 计算估值偏离度
            discount_to_current = ((iv_per_share - current_price) / current_price * 100) if current_price > 0 else 0

            # 生成投资建议
            recommendation = self._generate_investment_recommendation(
                discount_to_current, scenario, segment_values
            )

            # 计算不同价格下的仓位建议
            position_suggestions = self._calculate_position_suggestions(
                current_price, iv_per_share, scenario, symbol
            )

            return {
                'symbol': symbol,
                'company_name': company_info['name'],
                'current_price': current_price,
                'intrinsic_value_per_share': iv_per_share,
                'discount_to_current': discount_to_current,
                'total_enterprise_value': total_enterprise_value,
                'equity_value': equity_value,
                'segment_values': segment_values,
                'recommendation': recommendation,
                'position_suggestions': position_suggestions,
                'scenario': scenario,
                'valuation_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            }

        except Exception as e:
            return {'error': f'SOTP估值计算失败: {str(e)}'}

    def _calculate_segment_value(self, segment_data: Dict, total_revenue: float,
                                 total_net_income: float, scenario: str, symbol: str) -> Dict[str, Any]:
        """计算单个业务分部价值"""
        segment_name = segment_data['name']
        revenue_share = segment_data['revenue_share']
        growth_rate = segment_data['growth_rate'][scenario]
        margin = segment_data['margin'][scenario]
        multiple_type = segment_data['multiple_type']
        base_multiple = segment_data['base_multiples'][scenario]
        competitive_advantage = segment_data['competitive_advantage']
        risks = segment_data['risks']

        # 计算分部收入和利润
        segment_revenue = total_revenue * revenue_share
        segment_net_income = segment_revenue * margin

        # 根据倍数类型计算价值
        if multiple_type == 'revenue':
            segment_enterprise_value = segment_revenue * base_multiple
        elif multiple_type == 'earnings':
            if segment_net_income > 0:
                pe_multiple = base_multiple
                segment_enterprise_value = segment_net_income * pe_multiple
            else:
                # 如果亏损，使用收入倍数
                segment_enterprise_value = segment_revenue * (base_multiple * 0.5)
        elif multiple_type == 'option_value':
            # 期权价值法（用于尚未盈利的新兴业务）
            segment_enterprise_value = self._calculate_option_value(
                segment_revenue, growth_rate, base_multiple, scenario
            )
        else:
            segment_enterprise_value = segment_revenue * base_multiple

        # 应用竞争优势调整因子
        market_category = self._get_market_category(segment_name, symbol)
        if market_category in self.market_multiples:
            adjustment_factor = self.market_multiples[market_category]['adjustment_factors'].get(
                competitive_advantage, 1.0
            )
            segment_enterprise_value *= adjustment_factor

        # 应用风险调整
        risk_adjustment = self._calculate_risk_adjustment(risks, scenario)
        segment_enterprise_value *= risk_adjustment

        return {
            'name': segment_name,
            'revenue': segment_revenue,
            'net_income': segment_net_income,
            'margin': margin,
            'growth_rate': growth_rate,
            'multiple_type': multiple_type,
            'base_multiple': base_multiple,
            'enterprise_value': segment_enterprise_value,
            'competitive_advantage': competitive_advantage,
            'risks': risks,
            'risk_adjustment': risk_adjustment
        }

    def _calculate_option_value(self, revenue: float, growth_rate: float,
                                base_multiple: int, scenario: str) -> float:
        """计算期权价值（用于新兴业务）"""
        # 简化的期权价值计算
        # 基础价值 + 增长期权价值

        # 基础价值（当前业务价值）
        base_value = revenue * 1.0  # 保守使用1倍收入

        # 增长期权价值
        if growth_rate > 0.15:  # 高增长
            option_value = revenue * (base_multiple - 1.0) * 0.3  # 30%概率实现
        elif growth_rate > 0.05:  # 中等增长
            option_value = revenue * (base_multiple - 1.0) * 0.2  # 20%概率实现
        else:  # 低增长
            option_value = revenue * (base_multiple - 1.0) * 0.1  # 10%概率实现

        return base_value + option_value

    def _get_market_category(self, segment_name: str, symbol: str) -> str:
        """获取市场分类"""
        if '电商' in segment_name or '淘宝' in segment_name or '天猫' in segment_name:
            return 'china_ecommerce'
        elif '云' in segment_name or 'Cloud' in segment_name:
            if symbol in ['BABA', '0700.HK']:
                return 'china_cloud'
            else:
                return 'global_cloud'
        elif '搜索' in segment_name or 'Search' in segment_name:
            return 'china_search'
        elif '出行' in segment_name or '滴滴' in segment_name:
            return 'china_ride_hailing'
        elif '游戏' in segment_name or 'Gaming' in segment_name:
            return 'global_gaming'
        else:
            return 'china_ecommerce'  # 默认分类

    def _calculate_risk_adjustment(self, risks: List[str], scenario: str) -> float:
        """计算风险调整因子"""
        risk_factors = {
            'regulation': {'pessimistic': 0.7, 'neutral': 0.85, 'optimistic': 0.95},
            'competition': {'pessimistic': 0.8, 'neutral': 0.9, 'optimistic': 0.95},
            'macro_slowdown': {'pessimistic': 0.8, 'neutral': 0.9, 'optimistic': 0.95},
            'investment_intensity': {'pessimistic': 0.85, 'neutral': 0.95, 'optimistic': 1.0},
            'profitability': {'pessimistic': 0.8, 'neutral': 0.9, 'optimistic': 0.95},
            'timeline': {'pessimistic': 0.7, 'neutral': 0.85, 'optimistic': 0.95},
            'technology': {'pessimistic': 0.85, 'neutral': 0.95, 'optimistic': 1.0},
            'uncertainty': {'pessimistic': 0.7, 'neutral': 0.85, 'optimistic': 0.95},
            'covid_recovery': {'pessimistic': 0.8, 'neutral': 0.9, 'optimistic': 1.0},
            'user_growth_slowdown': {'pessimistic': 0.85, 'neutral': 0.95, 'optimistic': 1.0},
            'ai_transition': {'pessimistic': 0.9, 'neutral': 0.95, 'optimistic': 1.0},
            'advertising_slowdown': {'pessimistic': 0.85, 'neutral': 0.95, 'optimistic': 1.0},
            'gaming_cycle': {'pessimistic': 0.85, 'neutral': 0.95, 'optimistic': 1.0},
            'network_effect': {'pessimistic': 0.9, 'neutral': 0.95, 'optimistic': 1.0},
            'ecosystem': {'pessimistic': 0.9, 'neutral': 0.95, 'optimistic': 1.0},
            'content_cost': {'pessimistic': 0.85, 'neutral': 0.95, 'optimistic': 1.0},
            'hardware_cycles': {'pessimistic': 0.85, 'neutral': 0.95, 'optimistic': 1.0},
            'capital_intensity': {'pessimistic': 0.85, 'neutral': 0.95, 'optimistic': 1.0},
            'currency': {'pessimistic': 0.9, 'neutral': 0.95, 'optimistic': 1.0},
            'content_library': {'pessimistic': 0.9, 'neutral': 0.95, 'optimistic': 1.0},
            'data_advantage': {'pessimistic': 0.9, 'neutral': 0.95, 'optimistic': 1.0},
            'infrastructure': {'pessimistic': 0.9, 'neutral': 0.95, 'optimistic': 1.0},
            'diversified': {'pessimistic': 0.95, 'neutral': 1.0, 'optimistic': 1.05},
            'market_leader': {'pessimistic': 0.95, 'neutral': 1.0, 'optimistic': 1.05},
            'emerging_player': {'pessimistic': 0.85, 'neutral': 0.95, 'optimistic': 1.0},
            'declining': {'pessimistic': 0.7, 'neutral': 0.85, 'optimistic': 0.95},
            'ai_capability': {'pessimistic': 0.9, 'neutral': 1.0, 'optimistic': 1.1},
            'ai_ecosystem': {'pessimistic': 0.9, 'neutral': 1.0, 'optimistic': 1.1},
            'global_expansion': {'pessimistic': 0.9, 'neutral': 1.0, 'optimistic': 1.1}
        }

        adjustment = 1.0
        for risk in risks:
            if risk in risk_factors:
                adjustment *= risk_factors[risk][scenario]

        return max(adjustment, 0.5)  # 最低调整到0.5

    def _generate_investment_recommendation(self, discount: float, scenario: str,
                                            segment_values: Dict) -> Dict[str, Any]:
        """生成投资建议"""
        if discount > 30:
            action = '强烈买入'
            confidence = '高'
            color = '🟢'
        elif discount > 15:
            action = '买入'
            confidence = '中高'
            color = '🟡'
        elif discount > -10:
            action = '持有'
            confidence = '中'
            color = '🟠'
        elif discount > -25:
            action = '谨慎'
            confidence = '中低'
            color = '🔴'
        else:
            action = '卖出'
            confidence = '低'
            color = '⚫'

        # 分析主要价值驱动因素
        value_drivers = []
        for segment_id, segment_data in segment_values.items():
            if segment_data['enterprise_value'] > 0:
                value_drivers.append({
                    'segment': segment_data['name'],
                    'contribution': segment_data['enterprise_value'],
                    'growth_rate': segment_data['growth_rate'],
                    'margin': segment_data['margin']
                })

        # 按贡献度排序
        value_drivers.sort(key=lambda x: x['contribution'], reverse=True)

        # 风险提示
        key_risks = []
        for segment_id, segment_data in segment_values.items():
            key_risks.extend(segment_data['risks'])

        # 去重并限制数量
        key_risks = list(set(key_risks))[:5]

        return {
            'action': action,
            'confidence': confidence,
            'color': color,
            'discount_percentage': discount,
            'value_drivers': value_drivers[:3],  # 前3个价值驱动因素
            'key_risks': key_risks,
            'scenario': scenario
        }

    def _calculate_position_suggestions(self, current_price: float, iv_per_share: float,
                                        scenario: str, symbol: str) -> Dict[str, Any]:
        """计算不同价格下的仓位建议"""
        discount = ((iv_per_share - current_price) / current_price * 100) if current_price > 0 else 0

        # 基础仓位配置
        base_positions = {
            'full_position': {'price_range': (0, 0.8), 'size_percentage': 100, 'reason': '深度价值区域'},
            'large_position': {'price_range': (0.8, 0.9), 'size_percentage': 80, 'reason': '价值区域'},
            'medium_position': {'price_range': (0.9, 1.0), 'size_percentage': 60, 'reason': '合理价值区域'},
            'small_position': {'price_range': (1.0, 1.1), 'size_percentage': 40, 'reason': '略微高估'},
            'minimal_position': {'price_range': (1.1, 1.2), 'size_percentage': 20, 'reason': '高估区域'},
            'no_position': {'price_range': (1.2, float('inf')), 'size_percentage': 0, 'reason': '严重高估'}
        }

        # 根据公司类型调整仓位
        company_adjustments = {
            'BABA': {'conservative': 0.8, 'aggressive': 1.2},  # 阿里巴巴：相对成熟
            'BIDU': {'conservative': 0.7, 'aggressive': 1.3},  # 百度：转型期
            'DIDIY': {'conservative': 0.6, 'aggressive': 1.4},  # 滴滴：高波动
            '0700.HK': {'conservative': 0.9, 'aggressive': 1.1}  # 腾讯：相对稳定
        }

        adjustment = company_adjustments.get(symbol, {'conservative': 1.0, 'aggressive': 1.0})

        # 根据场景调整
        scenario_adjustments = {
            'pessimistic': adjustment['conservative'],
            'neutral': 1.0,
            'optimistic': adjustment['aggressive']
        }

        final_adjustment = scenario_adjustments.get(scenario, 1.0)

        # 生成仓位建议
        position_suggestions = {}
        price_ratio = current_price / iv_per_share if iv_per_share > 0 else 1.0

        for position_type, position_data in base_positions.items():
            min_ratio, max_ratio = position_data['price_range']

            if min_ratio <= price_ratio <= max_ratio:
                adjusted_size = position_data['size_percentage'] * final_adjustment
                position_suggestions[position_type] = {
                    'size_percentage': min(adjusted_size, 100),
                    'reason': position_data['reason'],
                    'current_status': 'active'
                }
            else:
                position_suggestions[position_type] = {
                    'size_percentage': position_data['size_percentage'] * final_adjustment,
                    'reason': position_data['reason'],
                    'current_status': 'inactive',
                    'trigger_price': {
                        'min': iv_per_share * min_ratio,
                        'max': iv_per_share * max_ratio
                    }
                }

        # 添加分批建仓建议
        if discount > 20:  # 深度价值
            position_suggestions['dollar_cost_averaging'] = {
                'recommended': True,
                'periods': 3,
                'interval': 'monthly',
                'reason': '深度价值，建议分批建仓降低风险'
            }
        elif discount > 10:  # 适度价值
            position_suggestions['dollar_cost_averaging'] = {
                'recommended': True,
                'periods': 2,
                'interval': 'bi-weekly',
                'reason': '适度价值，可考虑分批建仓'
            }
        else:
            position_suggestions['dollar_cost_averaging'] = {
                'recommended': False,
                'reason': '当前价格不具备足够安全边际'
            }

        return position_suggestions

    def generate_weekly_report(self, symbols: List[str] = None) -> Dict[str, Any]:
        """生成周度报告"""
        if symbols is None:
            symbols = ['BABA', 'BIDU', 'DIDIY', '0700.HK']  # 默认分析这些公司

        report_data = []
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

        print(f"🔄 开始生成SOTP周度报告...")
        print(f"📊 分析股票: {', '.join(symbols)}")

        for symbol in symbols:
            print(f"\n🔍 分析 {symbol}...")

            # 分析三种场景
            scenarios = ['pessimistic', 'neutral', 'optimistic']
            scenario_results = {}

            for scenario in scenarios:
                result = self.calculate_sotp_valuation(symbol, scenario)
                if 'error' not in result:
                    scenario_results[scenario] = result
                else:
                    print(f"  ❌ {scenario}场景分析失败: {result['error']}")

            if scenario_results:
                # 使用中性场景作为主要结果
                main_result = scenario_results['neutral']

                # 添加其他场景的估值
                main_result['iv_pessimistic'] = scenario_results.get('pessimistic', {}).get('intrinsic_value_per_share',
                                                                                            0)
                main_result['iv_optimistic'] = scenario_results.get('optimistic', {}).get('intrinsic_value_per_share',
                                                                                          0)

                # 计算估值区间
                valid_values = [v for v in [main_result['iv_pessimistic'], main_result['intrinsic_value_per_share'],
                                            main_result['iv_optimistic']] if v > 0]
                if valid_values:
                    main_result['valuation_range'] = {
                        'min': min(valid_values),
                        'max': max(valid_values),
                        'mid': (min(valid_values) + max(valid_values)) / 2
                    }

                # 添加分部价值详情
                segment_summary = []
                for segment_id, segment_data in main_result['segment_values'].items():
                    segment_summary.append({
                        'name': segment_data['name'],
                        'enterprise_value': segment_data['enterprise_value'],
                        'value_percentage': (
                                    segment_data['enterprise_value'] / main_result['total_enterprise_value'] * 100) if
                        main_result['total_enterprise_value'] > 0 else 0,
                        'growth_rate': segment_data['growth_rate'],
                        'margin': segment_data['margin']
                    })

                # 按价值排序
                segment_summary.sort(key=lambda x: x['enterprise_value'], reverse=True)
                main_result['segment_summary'] = segment_summary

                report_data.append(main_result)

                # 打印结果
                current = main_result['current_price']
                iv_neutral = main_result['intrinsic_value_per_share']
                discount = main_result['discount_to_current']

                print(f"  ✓ {symbol}: ${current:.2f} → ${iv_neutral:.2f} ({discount:+.1f}%)")
                print(
                    f"     估值区间: ${main_result['valuation_range']['min']:.2f} - ${main_result['valuation_range']['max']:.2f}")
                print(
                    f"     投资建议: {main_result['recommendation']['color']} {main_result['recommendation']['action']}")

            else:
                print(f"  ❌ {symbol}: 所有场景分析均失败")

        # 生成报告文件
        if report_data:
            self._save_report(report_data, timestamp)
            return {'success': True, 'data': report_data, 'timestamp': timestamp}
        else:
            return {'success': False, 'error': '没有成功分析的数据'}

    def _save_report(self, report_data: List[Dict], timestamp: str):
        """保存报告到文件"""
        # 创建报告目录
        report_dir = './sotp_reports'
        os.makedirs(report_dir, exist_ok=True)

        # 生成Excel报告
        excel_data = []
        for data in report_data:
            excel_data.append({
                'Symbol': data['symbol'],
                'Company Name': data['company_name'],
                'Current Price': round(data['current_price'], 2),
                'IV Pessimistic': round(data.get('iv_pessimistic', 0), 2),
                'IV Neutral': round(data['intrinsic_value_per_share'], 2),
                'IV Optimistic': round(data.get('iv_optimistic', 0), 2),
                'Valuation Min': round(data['valuation_range']['min'], 2),
                'Valuation Max': round(data['valuation_range']['max'], 2),
                'Discount (%)': round(data['discount_to_current'], 1),
                'Action': f"{data['recommendation']['color']} {data['recommendation']['action']}",
                'Confidence': data['recommendation']['confidence'],
                'Total EV ($B)': round(data['total_enterprise_value'] / 1e9, 2),
                'Top Segment': data['segment_summary'][0]['name'] if data['segment_summary'] else 'N/A',
                'Top Segment %': round(data['segment_summary'][0]['value_percentage'], 1) if data[
                    'segment_summary'] else 0,
                'Key Risks': '; '.join(data['recommendation']['key_risks'][:2])
            })

        df = pd.DataFrame(excel_data)

        # 按折扣率排序
        df = df.sort_values('Discount (%)', ascending=False)

        # 保存Excel文件
        excel_path = os.path.join(report_dir, f'sotp_weekly_report_{timestamp}.xlsx')
        df.to_excel(excel_path, index=False)

        # 生成HTML报告
        html_path = os.path.join(report_dir, f'sotp_weekly_report_{timestamp}.html')

        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="UTF-8">
            <title>SOTP分布估值法周度报告</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; background-color: #f8f9fa; }}
                .header {{ 
                    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                    color: white; 
                    padding: 30px; 
                    border-radius: 10px; 
                    margin-bottom: 30px;
                    box-shadow: 0 4px 6px rgba(0,0,0,0.1);
                }}
                h1 {{ margin: 0; font-size: 28px; }}
                .subtitle {{ margin-top: 10px; opacity: 0.9; }}
                .methodology {{ 
                    background-color: #e8f5e9; 
                    border-left: 4px solid #4caf50; 
                    padding: 15px; 
                    margin: 20px 0; 
                    border-radius: 5px;
                }}
                table {{ 
                    border-collapse: collapse; 
                    width: 100%; 
                    margin-top: 20px;
                    box-shadow: 0 2px 4px rgba(0,0,0,0.05);
                }}
                th, td {{ 
                    border: 1px solid #dee2e6; 
                    padding: 12px; 
                    text-align: center; 
                }}
                th {{ 
                    background-color: #343a40; 
                    color: white; 
                    font-weight: bold;
                    position: sticky;
                    top: 0;
                }}
                tr:nth-child(even) {{ background-color: #f8f9fa; }}
                tr:hover {{ background-color: #e9ecef; }}
                .positive {{ color: #28ae60; font-weight: bold; }}
                .negative {{ color: #e74c3c; font-weight: bold; }}
                .highlight {{ 
                    background-color: #d4edda !important; 
                    font-weight: bold;
                    border-left: 4px solid #28a745;
                }}
                .segment-details {{
                    background-color: #f8f9fa;
                    padding: 10px;
                    margin: 10px 0;
                    border-radius: 5px;
                    font-size: 0.9em;
                }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>📊 SOTP分布估值法周度报告</h1>
                <div class="subtitle">生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</div>
                <div class="subtitle">专为多元化业务公司设计的详细估值分析</div>
            </div>

            <div class="methodology">
                <h3>🎯 估值方法论</h3>
                <p><strong>分布估值法（SOTP - Sum of the Parts）</strong>：将公司按业务分部拆分，分别估值后加总</p>
                <p><strong>支持公司</strong>：阿里巴巴(BABA)、百度(BIDU)、滴滴(DIDIY)、腾讯(0700.HK)</p>
                <p><strong>分析场景</strong>：悲观、中性、乐观三种情景分析</p>
                <p><strong>估值方法</strong>：收入倍数法、盈利倍数法、期权价值法</p>
            </div>

            <h3>📈 估值结果总览</h3>
            {df.to_html(index=False, escape=False, classes='dataframe')}

            <script>
                // 高亮深度价值股票
                document.addEventListener('DOMContentLoaded', function() {{
                    const rows = document.querySelectorAll('tr');
                    rows.forEach((row, index) => {{
                        if (index > 0) {{  // 跳过表头
                            const discountCell = row.cells[8];  // Discount (%) 列
                            if (discountCell) {{
                                const discount = parseFloat(discountCell.textContent);
                                if (!isNaN(discount) && discount > 20) {{
                                    row.classList.add('highlight');
                                }}
                            }}
                        }}
                    }});
                }});
            </script>
        </body>
        </html>
        """

        with open(html_path, 'w', encoding='utf-8') as f:
            f.write(html_content)

        print(f"\n✅ 报告已生成:")
        print(f"📊 Excel报告: {excel_path}")
        print(f"🌐 HTML报告: {html_path}")
        print(f"📈 分析股票数: {len(report_data)}")

        # 打印深度价值机会
        deep_value_stocks = [data for data in report_data if data['discount_to_current'] > 20]
        if deep_value_stocks:
            print(f"\n💎 深度价值机会 (折价>20%):")
            for stock in deep_value_stocks:
                print(
                    f"  {stock['symbol']}: {stock['current_price']:.2f} → {stock['intrinsic_value_per_share']:.2f} ({stock['discount_to_current']:+.1f}%)")


# 使用示例
if __name__ == "__main__":
    print("🚀 启动增强版SOTP分布估值法分析")
    print("=" * 80)

    sotp_analyzer = EnhancedSOTPValuation()

    # 生成周度报告
    report_result = sotp_analyzer.generate_weekly_report()

    if report_result['success']:
        print(f"\n✅ SOTP分析完成！")
        print(f"📊 报告时间: {report_result['timestamp']}")
        print(f"📈 成功分析: {len(report_result['data'])} 只股票")
    else:
        print(f"\n❌ SOTP分析失败: {report_result['error']}")
