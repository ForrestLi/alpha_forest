#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Alpha Forest - 增强版SOTP分布估值法 + 德鲁肯米勒策略系统
Enhanced SOTP Valuation with Druckenmiller Strategy Integration

功能：
1. SOTP分布估值法 - 专为多元化业务公司设计
2. 德鲁肯米勒策略 - 基本面+技术面+消息面三重确认
3. 击球区识别 - 自动识别最佳买入时机
4. 胜率估算 - 基于多维度评分
5. 凯利仓位控制 - 科学化资金管理
"""

import os
import sys
import json
import time
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional, Tuple
import warnings

warnings.filterwarnings('ignore')

# 尝试导入可选依赖
try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except ImportError:
    YFINANCE_AVAILABLE = False
    print("⚠️ yfinance 未安装，部分功能可能受限")

try:
    import pandas as pd
    import numpy as np
    from scipy.stats import percentileofscore
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False
    print("⚠️ pandas/numpy 未安装，部分功能受限")


# ===================== 德鲁肯米勒策略配置 =====================
class DruckenmillerConfig:
    """德鲁肯米勒策略配置"""
    
    # 核心赛道（AI基建、能源、国防、健康）
    CORE_SECTORS = [
        'AI_infrastructure',    # AI基建
        'Energy',              # 能源
        'Defense',             # 国防  
        'Healthcare',         # 健康
        'Cloud Computing',    # 云计算
        'Semiconductor',       # 半导体
    ]
    
    # 技术指标参数
    TECH_PARAMS = {
        'atr_period': 14,
        'macd_fast': 12,
        'macd_slow': 26,
        'macd_signal': 9,
        'rsi_period': 14,
        'ma200_period': 200,
        'ma20_period': 20,
        'volume_multiple': 1.5,
    }
    
    # 仓位配置
    POSITION_CONFIG = {
        'initial_risk': 0.01,      # 单笔初始风险1%
        'max_daily_drawdown': 0.03,  # 单日最大回撤3%
        'max_single_stock': 0.30,   # 单标的最大仓位30%
        'max_industry': 0.50,       # 单赛道最大仓位50%
        'annual_max_drawdown': 0.05,  # 年度最大回撤5%
    }
    
    # 金字塔仓位级别
    PYRAMID_LEVELS = {
        'test_position': {'score_range': (6, 7), 'risk_ratio': 0.01, 'position_pct': 0.02},
        'confirm_position': {'score_range': (7, 9), 'risk_ratio': 0.03, 'position_pct': 0.08},
        'heavy_position': {'score_range': (9, 10), 'risk_ratio': 0.05, 'position_pct': 0.25},
    }
    
    # 置信度评分权重
    CONFIDENCE_WEIGHTS = {
        'fundamental': 0.30,   # 基本面
        'macro': 0.20,         # 宏观
        'technical': 0.20,     # 技术面
        'news': 0.20,          # 消息面
        'liquidity': 0.10,     # 流动性
    }


# ===================== SOTP估值模型 =====================
class EnhancedSOTPValuation:
    """增强版SOTP分布估值法"""
    
    def __init__(self):
        self.companies = self._init_company_mappings()
        self.market_multiples = self._init_market_multiples()
        self.discount_rates = self._init_discount_rates()
        
    def _init_company_mappings(self) -> Dict[str, Dict]:
        return {
            'BABA': {
                'name': '阿里巴巴集团',
                'segments': {
                    'taobao_tmall': {'name': '淘宝天猫', 'revenue_share': 0.42, 'growth': 0.06, 'margin': 0.20, 'multiple': 2.5},
                    'alibaba_cloud': {'name': '阿里云', 'revenue_share': 0.08, 'growth': 0.25, 'margin': 0.10, 'multiple': 5.0},
                    'international': {'name': '国际电商', 'revenue_share': 0.12, 'growth': 0.20, 'margin': 0.02, 'multiple': 1.5},
                    'logistics': {'name': '菜鸟物流', 'revenue_share': 0.06, 'growth': 0.15, 'margin': 0.05, 'multiple': 2.0},
                    'local_services': {'name': '本地生活', 'revenue_share': 0.05, 'growth': 0.12, 'margin': -0.05, 'multiple': 1.2},
                    'others': {'name': '其他业务', 'revenue_share': 0.27, 'growth': 0.08, 'margin': 0.05, 'multiple': 1.0},
                }
            },
            'BIDU': {
                'name': '百度',
                'segments': {
                    'search': {'name': '百度搜索', 'revenue_share': 0.60, 'growth': 0.02, 'margin': 0.30, 'multiple': 18},
                    'cloud': {'name': '百度智能云', 'revenue_share': 0.12, 'growth': 0.25, 'margin': 0.08, 'multiple': 4.0},
                    'apollo': {'name': 'Apollo', 'revenue_share': 0.02, 'growth': 0.40, 'margin': -0.20, 'multiple': 10},
                    'iqiyi': {'name': '爱奇艺', 'revenue_share': 0.08, 'growth': 0.02, 'margin': -0.05, 'multiple': 1.5},
                    'xiaodu': {'name': '小度硬件', 'revenue_share': 0.05, 'growth': 0.20, 'margin': 0.10, 'multiple': 2.0},
                    'others': {'name': '其他业务', 'revenue_share': 0.13, 'growth': 0.05, 'margin': 0.10, 'multiple': 1.5},
                }
            },
            'DIDIY': {
                'name': '滴滴出行',
                'segments': {
                    'china_mobility': {'name': '中国出行', 'revenue_share': 0.75, 'growth': 0.10, 'margin': 0.10, 'multiple': 2.0},
                    'international': {'name': '国际出行', 'revenue_share': 0.15, 'growth': 0.20, 'margin': 0.05, 'multiple': 1.8},
                    'freight': {'name': '货运物流', 'revenue_share': 0.08, 'growth': 0.15, 'margin': 0.08, 'multiple': 2.0},
                    'autonomous': {'name': '自动驾驶', 'revenue_share': 0.02, 'growth': 0.30, 'margin': -0.10, 'multiple': 8},
                }
            },
            '0700.HK': {
                'name': '腾讯控股',
                'segments': {
                    'gaming': {'name': '游戏', 'revenue_share': 0.32, 'growth': 0.05, 'margin': 0.40, 'multiple': 20},
                    'social': {'name': '社交网络', 'revenue_share': 0.25, 'growth': 0.06, 'margin': 0.35, 'multiple': 25},
                    'advertising': {'name': '广告', 'revenue_share': 0.15, 'growth': 0.03, 'margin': 0.25, 'multiple': 18},
                    'fintech': {'name': '金融科技', 'revenue_share': 0.20, 'growth': 0.10, 'margin': 0.30, 'multiple': 22},
                    'cloud': {'name': '云计算', 'revenue_share': 0.05, 'growth': 0.30, 'margin': 0.05, 'multiple': 5.0},
                    'others': {'name': '其他', 'revenue_share': 0.03, 'growth': 0.10, 'margin': 0.15, 'multiple': 15},
                }
            },
            'PDD': {
                'name': '拼多多',
                'segments': {
                    'pinduoduo': {'name': '拼多多主站', 'revenue_share': 0.80, 'growth': 0.15, 'margin': 0.25, 'multiple': 3.0},
                    'temu': {'name': 'Temu国际', 'revenue_share': 0.20, 'growth': 0.30, 'margin': -0.10, 'multiple': 4.0},
                }
            },
        }
    
    def _init_market_multiples(self) -> Dict:
        return {
            'china_ecommerce': {'pessimistic': 1.0, 'neutral': 2.0, 'optimistic': 3.5},
            'china_cloud': {'pessimistic': 2.0, 'neutral': 4.0, 'optimistic': 7.0},
            'china_search': {'pessimistic': 10, 'neutral': 15, 'optimistic': 22},
            'china_ride_hailing': {'pessimistic': 0.8, 'neutral': 1.8, 'optimistic': 3.0},
            'global_cloud': {'pessimistic': 4.0, 'neutral': 6.0, 'optimistic': 10.0},
            'gaming': {'pessimistic': 12, 'neutral': 18, 'optimistic': 25},
        }
    
    def _init_discount_rates(self) -> Dict:
        return {
            'high_growth': {'pessimistic': 0.12, 'neutral': 0.10, 'optimistic': 0.08},
            'mature': {'pessimistic': 0.10, 'neutral': 0.08, 'optimistic': 0.06},
            'declining': {'pessimistic': 0.15, 'neutral': 0.12, 'optimistic': 0.10},
        }
    
    def calculate_sotp(self, symbol: str, scenario: str = 'neutral') -> Dict[str, Any]:
        """计算SOTP估值"""
        if not YFINANCE_AVAILABLE:
            return {'error': 'yfinance未安装，无法获取实时数据'}
        
        if symbol not in self.companies:
            return {'error': f'不支持的公司: {symbol}'}
        
        try:
            ticker = yf.Ticker(symbol)
            info = ticker.info
            
            current_price = info.get('regularMarketPrice', 0)
            total_revenue = info.get('totalRevenue', 0)
            shares = info.get('sharesOutstanding', 1)
            net_debt = info.get('totalDebt', 0) - info.get('totalCash', 0)
            
            if total_revenue <= 0 or shares <= 0:
                return {'error': '财务数据不足'}
            
            # 计算分部价值
            company = self.companies[symbol]
            total_ev = 0
            segment_details = []
            
            for seg_id, seg in company['segments'].items():
                seg_revenue = total_revenue * seg['revenue_share']
                seg_profit = seg_revenue * seg['margin']
                
                if seg['multiple'] > 5:  # 盈利倍数法
                    if seg_profit > 0:
                        seg_value = seg_profit * seg['multiple']
                    else:
                        seg_value = seg_revenue * (seg['multiple'] * 0.5)
                else:  # 收入倍数法
                    seg_value = seg_revenue * seg['multiple']
                
                total_ev += seg_value
                segment_details.append({
                    'name': seg['name'],
                    'value': seg_value,
                    'pct': seg['revenue_share']
                })
            
            # 股权价值
            equity_value = total_ev - net_debt
            iv_per_share = equity_value / shares
            
            # 折价/溢价
            discount = ((iv_per_share - current_price) / current_price * 100) if current_price > 0 else 0
            
            return {
                'symbol': symbol,
                'name': company['name'],
                'current_price': current_price,
                'intrinsic_value': iv_per_share,
                'discount_pct': discount,
                'enterprise_value': total_ev,
                'equity_value': equity_value,
                'segments': segment_details,
                'scenario': scenario,
            }
            
        except Exception as e:
            return {'error': str(e)}


# ===================== 德鲁肯米勒策略分析器 =====================
class DruckenmillerAnalyzer:
    """德鲁肯米勒策略分析器"""
    
    def __init__(self):
        self.config = DruckenmillerConfig()
        self.sotp = EnhancedSOTPValuation()
        
    def calculate_fundamental_score(self, symbol: str) -> Dict[str, Any]:
        """计算基本面得分 (0-2分)"""
        if not YFINANCE_AVAILABLE:
            return {'score': 1.0, 'details': 'yfinance未安装'}
        
        try:
            ticker = yf.Ticker(symbol)
            info = ticker.info
            
            # 护城河指标
            score = 0
            details = []
            
            # 1. 毛利率护城河
            gross_margin = info.get('grossMargins', 0) or 0
            if gross_margin > 0.40:
                score += 0.5
                details.append('高毛利率护城河')
            elif gross_margin > 0.25:
                score += 0.25
                details.append('中等毛利率')
            
            # 2. 盈利能力
            profit_margin = info.get('profitMargins', 0) or 0
            if profit_margin > 0.20:
                score += 0.5
                details.append('高盈利')
            elif profit_margin > 0.10:
                score += 0.25
                details.append('中等盈利')
            
            # 3. ROE护城河
            roe = info.get('returnOnEquity', 0) or 0
            if roe > 0.20:
                score += 0.5
                details.append('高ROE')
            elif roe > 0.15:
                score += 0.25
                details.append('中等ROE')
            
            # 4. 自由现金流
            fcf = info.get('freeCashflow', 0) or 0
            revenue = info.get('totalRevenue', 1) or 1
            fcf_yield = fcf / revenue if revenue > 0 else 0
            if fcf_yield > 0.10:
                score += 0.5
                details.append('强劲FCF')
            elif fcf_yield > 0.05:
                score += 0.25
                details.append('正FCF')
            
            return {
                'score': min(score, 2.0),
                'details': details,
                'metrics': {
                    'gross_margin': gross_margin,
                    'profit_margin': profit_margin,
                    'roe': roe,
                    'fcf_yield': fcf_yield
                }
            }
            
        except Exception as e:
            return {'score': 1.0, 'details': [str(e)]}
    
    def calculate_technical_score(self, symbol: str) -> Dict[str, Any]:
        """计算技术面得分 (0-2分)"""
        if not YFINANCE_AVAILABLE:
            return {'score': 1.0, 'details': 'yfinance未安装'}
        
        try:
            ticker = yf.Ticker(symbol)
            hist = ticker.history(period='1y')
            
            if hist.empty or len(hist) < 200:
                return {'score': 0.5, 'details': ['数据不足']}
            
            score = 0
            details = []
            
            close = hist['Close']
            high = hist['High']
            low = hist['Low']
            volume = hist['Volume']
            
            # 1. 趋势确认
            ma200 = close.rolling(200).mean()
            ma50 = close.rolling(50).mean()
            
            current_price = close.iloc[-1]
            current_ma200 = ma200.iloc[-1]
            current_ma50 = ma50.iloc[-1]
            
            # 股价 > 200日均线
            if current_price > current_ma200:
                score += 0.3
                details.append('价格>200日均线')
            
            # 50日 > 200日均线 (多头排列)
            if current_ma50 > current_ma200:
                score += 0.3
                details.append('多头排列')
            
            # 突破6个月高点
            six_month_high = high.iloc[-126:].max()
            if current_price >= six_month_high * 0.95:
                score += 0.2
                details.append('接近6月高点')
            
            # 2. 动量验证
            # RSI
            delta = close.diff()
            gain = (delta.where(delta > 0, 0)).rolling(14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
            rs = gain / loss
            rsi = 100 - (100 / (1 + rs))
            current_rsi = rsi.iloc[-1]
            
            if 40 < current_rsi < 70:
                score += 0.3
                details.append(f'RSI={current_rsi:.0f}在健康区间')
            
            # MACD
            ema12 = close.ewm(span=12).mean()
            ema26 = close.ewm(span=26).mean()
            macd = ema12 - ema26
            signal = macd.ewm(span=9).mean()
            
            if macd.iloc[-1] > signal.iloc[-1]:
                score += 0.3
                details.append('MACD金叉')
            
            # 3. 成交量
            avg_volume = volume.rolling(20).mean()
            if volume.iloc[-1] > avg_volume.iloc[-1] * 1.3:
                score += 0.2
                details.append('成交量放大')
            
            return {
                'score': min(score, 1.6),
                'details': details,
                'metrics': {
                    'price_vs_ma200': current_price / current_ma200 if current_ma200 > 0 else 0,
                    'rsi': current_rsi,
                    'macd_signal': 'bullish' if macd.iloc[-1] > signal.iloc[-1] else 'bearish',
                }
            }
            
        except Exception as e:
            return {'score': 0.5, 'details': [str(e)]}
    
    def calculate_news_score(self, symbol: str) -> Dict[str, Any]:
        """计算消息面得分 (0-2分)"""
        # 简化版本：基于分析师评级
        if not YFINANCE_AVAILABLE:
            return {'score': 1.0, 'details': ['无数据']}
        
        try:
            ticker = yf.Ticker(symbol)
            info = ticker.info
            
            score = 1.0
            details = []
            
            # 分析师评级
            recommendation = info.get('recommendationKey', 'none')
            if recommendation == 'strongBuy' or recommendation == 'buy':
                score = 2.0
                details.append('分析师强烈推荐')
            elif recommendation == 'hold':
                score = 1.0
                details.append('持有评级')
            else:
                score = 0.5
                details.append('卖出评级')
            
            # 目标价对比
            target = info.get('targetMeanPrice', 0)
            current = info.get('regularMarketPrice', 0)
            
            if target > 0 and current > 0:
                upside = (target - current) / current * 100
                if upside > 30:
                    score = min(score + 0.3, 2.0)
                    details.append(f'目标价上行空间{upside:.0f}%')
            
            return {'score': min(score, 2.0), 'details': details}
            
        except Exception as e:
            return {'score': 1.0, 'details': [str(e)]}
    
    def calculate_macro_score(self) -> Dict[str, Any]:
        """计算宏观得分 (0-2分)"""
        # 简化版本：基于市场整体估值
        return {
            'score': 1.0,
            'details': ['中性宏观环境'],
            'note': '需接入真实宏观数据'
        }
    
    def calculate_confidence_score(self, symbol: str) -> Dict[str, Any]:
        """计算综合置信度评分 (0-10分)"""
        weights = self.config.CONFIDENCE_WEIGHTS
        
        fundamental = self.calculate_fundamental_score(symbol)
        technical = self.calculate_technical_score(symbol)
        news = self.calculate_news_score(symbol)
        macro = self.calculate_macro_score()
        
        # 计算总分
        total_score = (
            fundamental['score'] * weights['fundamental'] +
            technical['score'] * weights['technical'] +
            news['score'] * weights['news'] +
            macro['score'] * weights['macro'] +
            1.0 * weights['liquidity']  # 流动性默认1分
        ) * 5  # 转换为0-10分
        
        # 判断击球区
        if total_score >= 9:
            zone = '重仓区'
            action = '重仓买入'
        elif total_score >= 7:
            zone = '确认区'
            action = '加仓确认'
        elif total_score >= 6:
            zone = '试仓区'
            action = '小仓试错'
        else:
            zone = '观望区'
            action = '等待机会'
        
        return {
            'symbol': symbol,
            'total_score': round(total_score, 1),
            'zone': zone,
            'action': action,
            'breakdown': {
                'fundamental': fundamental,
                'technical': technical,
                'news': news,
                'macro': macro,
            }
        }
    
    def estimate_win_rate(self, confidence_score: float, technical_score: float) -> Dict[str, Any]:
        """估算胜率"""
        # 基于置信度和技术面评分估算胜率
        base_win_rate = 0.40  # 基准胜率40%
        
        # 置信度加分
        confidence_bonus = (confidence_score - 5) * 0.03  # 置信度5分以上每分+3%
        
        # 技术面加分
        technical_bonus = (technical_score - 0.5) * 0.15  # 技术面0.5以上每0.1分+1.5%
        
        # 计算估算胜率
        estimated_win_rate = base_win_rate + confidence_bonus + technical_bonus
        estimated_win_rate = max(0.25, min(0.65, estimated_win_rate))  # 限制在25%-65%
        
        # 计算期望收益
        # 假设平均盈利/亏损 = 2.5:1 (赔率)
        avg_win_loss_ratio = 2.5
        expected_return = (estimated_win_rate * avg_win_loss_ratio) - (1 - estimated_win_rate)
        
        return {
            'estimated_win_rate': round(estimated_win_rate * 100, 1),
            'expected_return': round(expected_return * 100, 1),
            'kelly_fraction': round(max(0, (estimated_win_rate * avg_win_loss_ratio - (1 - estimated_win_rate)) / avg_win_loss_ratio), 3),
            'risk_level': '低' if estimated_win_rate > 0.55 else '中' if estimated_win_rate > 0.45 else '高'
        }
    
    def calculate_kelly_position(self, win_rate: float, win_loss_ratio: float, 
                                 total_capital: float, max_risk: float = 0.02) -> Dict[str, Any]:
        """计算凯利公式仓位"""
        # 凯利公式: f* = (bp - q) / b
        # f* = (胜率 * 赔率 - (1-胜率)) / 赔率
        q = 1 - win_rate
        kelly_fraction = (win_rate * win_loss_ratio - q) / win_loss_ratio
        
        # 半凯利：降低波动
        half_kelly = kelly_fraction / 2
        
        # 限制最大风险
        position_pct = min(half_kelly, max_risk)
        
        # 计算仓位金额
        position_value = total_capital * position_pct
        
        return {
            'full_kelly': round(kelly_fraction * 100, 1),
            'half_kelly': round(half_kelly * 100, 1),
            'recommended_position_pct': round(position_pct * 100, 1),
            'position_value': round(position_value, 0),
            'risk_amount': round(total_capital * max_risk, 0)
        }


# ===================== 综合分析报告生成器 =====================
class ComprehensiveAnalyzer:
    """综合分析报告生成器"""
    
    def __init__(self):
        self.druckenmiller = DruckenmillerAnalyzer()
        self.sotp = EnhancedSOTPValuation()
    
    def analyze_stock(self, symbol: str, total_capital: float = 1000000) -> Dict[str, Any]:
        """综合分析单只股票"""
        print(f"\n🔍 综合分析: {symbol}")
        print("=" * 60)
        
        # 1. SOTP估值
        sotp_result = self.sotp.calculate_sotp(symbol, 'neutral')
        
        # 2. 德鲁肯米勒评分
        confidence = self.druckenmiller.calculate_confidence_score(symbol)
        
        # 3. 胜率估算
        technical_score = confidence['breakdown']['technical']['score']
        win_rate_est = self.druckenmiller.estimate_win_rate(
            confidence['total_score'] / 10,
            technical_score
        )
        
        # 4. 凯利仓位
        kelly_position = self.druckenmiller.calculate_kelly_position(
            win_rate_est['estimated_win_rate'] / 100,
            2.5,  # 假设赔率2.5:1
            total_capital
        )
        
        # 5. 击球区判断
        current_price = sotp_result.get('current_price', 0)
        iv = sotp_result.get('intrinsic_value', current_price)
        
        if iv > 0 and current_price < iv * 0.8:
            batting_zone = '深度价值区'
            zone_score = 10
        elif iv > 0 and current_price < iv:
            batting_zone = '价值区'
            zone_score = 7
        elif iv > 0 and current_price < iv * 1.1:
            batting_zone = '合理区'
            zone_score = 5
        else:
            batting_zone = '高估区'
            zone_score = 2
        
        # 综合建议
        final_score = (confidence['total_score'] * 0.5 + 
                       win_rate_est['estimated_win_rate'] / 10 * 0.3 +
                       zone_score * 0.2)
        
        result = {
            'symbol': symbol,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            
            # 估值分析
            'valuation': {
                'current_price': current_price,
                'intrinsic_value': iv,
                'discount_pct': sotp_result.get('discount_pct', 0),
                'sotp_valid': 'error' not in sotp_result,
            },
            
            # 德鲁肯米勒评分
            'druckenmiller': {
                'confidence_score': confidence['total_score'],
                'zone': confidence['zone'],
                'action': confidence['action'],
                'fundamental_score': confidence['breakdown']['fundamental']['score'],
                'technical_score': technical_score,
                'news_score': confidence['breakdown']['news']['score'],
            },
            
            # 击球区
            'batting_zone': {
                'zone': batting_zone,
                'score': zone_score,
                'price_vs_iv': round(current_price / iv, 2) if iv > 0 else 'N/A',
            },
            
            # 胜率与仓位
            'position_sizing': {
                'estimated_win_rate': win_rate_est['estimated_win_rate'],
                'expected_return': win_rate_est['expected_return'],
                'kelly_fraction': win_rate_est['kelly_fraction'],
                'risk_level': win_rate_est['risk_level'],
                'recommended_position_pct': kelly_position['recommended_position_pct'],
                'position_value': kelly_position['position_value'],
            },
            
            # 综合评分
            'final_score': round(final_score, 1),
        }
        
        # 打印结果
        print(f"📊 估值: ${current_price:.2f} → 内在价值 ${iv:.2f} (折价{sotp_result.get('discount_pct', 0):+.1f}%)")
        print(f"🎯 击球区: {batting_zone} | 置信度: {confidence['total_score']}/10")
        print(f"📈 胜率: {win_rate_est['estimated_win_rate']}% | 预期收益: {win_rate_est['expected_return']}%")
        print(f"💰 建议仓位: {kelly_position['recommended_position_pct']}% (${kelly_position['position_value']:,.0f})")
        
        return result
    
    def generate_report(self, symbols: List[str], total_capital: float = 1000000) -> pd.DataFrame:
        """生成批量报告"""
        results = []
        
        for symbol in symbols:
            try:
                result = self.analyze_stock(symbol, total_capital)
                results.append(result)
            except Exception as e:
                print(f"❌ {symbol} 分析失败: {e}")
        
        # 转换为DataFrame
        df = pd.DataFrame(results)
        
        # 按综合评分排序
        if not df.empty:
            df = df.sort_values('final_score', ascending=False)
        
        return df


# ===================== 主程序 =====================
def main():
    """主程序"""
    print("=" * 80)
    print("🚀 Alpha Forest - SOTP估值 + 德鲁肯米勒策略系统")
    print("=" * 80)
    
    # 检查依赖
    if not YFINANCE_AVAILABLE:
        print("❌ 请安装 yfinance: pip install yfinance")
        return
    
    # 分析目标列表
    TARGET_STOCKS = ['BABA', 'BIDU', 'DIDIY', '0700.HK', 'PDD', 'JD']
    
    # 创建分析器
    analyzer = ComprehensiveAnalyzer()
    
    # 设置总资金
    TOTAL_CAPITAL = 1000000  # 100万
    
    # 生成报告
    print(f"\n📊 开始分析 {len(TARGET_STOCKS)} 只股票...")
    
    report_df = analyzer.generate_report(TARGET_STOCKS, TOTAL_CAPITAL)
    
    if not report_df.empty:
        # 保存报告
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # Excel报告
        excel_path = f'./reports/sotp_druckenmiller_report_{timestamp}.xlsx'
        os.makedirs('./reports', exist_ok=True)
        report_df.to_excel(excel_path, index=False)
        
        # 打印Top机会
        print("\n" + "=" * 80)
        print("🏆 Top投资机会 (按综合评分排序)")
        print("=" * 80)
        
        for i, row in report_df.head(5).iterrows():
            print(f"\n{row['symbol']}:")
            print(f"  评分: {row['final_score']}/10 | 击球区: {row['batting_zone']['zone']}")
            print(f"  置信度: {row['druckenmiller']['confidence_score']}/10 | 建议: {row['druckenmiller']['action']}")
            print(f"  胜率: {row['position_sizing']['estimated_win_rate']}% | 仓位: {row['position_sizing']['recommended_position_pct']}%")
            print(f"  估值: ${row['valuation']['current_price']:.2f} → ${row['valuation']['intrinsic_value']:.2f} ({row['valuation']['discount_pct']:+.1f}%)")
        
        print(f"\n✅ 报告已保存至: {excel_path}")
    
    return report_df


if __name__ == "__main__":
    main()