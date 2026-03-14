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

# ==============================
# Phase 3 增强功能导入
# ==============================
try:
    from alpha_forest_phase3_enhancements import (
        Phase3Enhancer,
        SentimentAnalyzer,
        SentimentConfig,
        SensitivityAnalyzer,
        SensitivityConfig,
        ParameterSpace
    )
    PHASE3_AVAILABLE = True
    print("[Phase3] Enhancement module loaded")
except ImportError as e:
    PHASE3_AVAILABLE = False
    print(f"[Phase3] Enhancement module load failed: {e}")
    print("[Phase3] Using basic features")


# ==============================
# Phase 3 集成配置
# ==============================

class Phase3IntegrationConfig:
    """Phase 3 Integration Configuration"""
    ENABLE_SENTIMENT_ADJUSTMENT = True
    ENABLE_SENSITIVITY_ANALYSIS = True
    ENABLE_PARAM_OPTIMIZATION = False
    
    SENTIMENT_WEIGHTS = {
        'alpha_vantage': 0.25,
        'news': 0.20,
        'options': 0.25,
        'fund_flow': 0.15,
        'twitter': 0.15
    }
    
    SENSITIVITY_THRESHOLD = 0.3
    
    PARAMETER_RECOMMENDATIONS = {
        'margin_of_safety': {
            'high_impact': (0.25, 0.40),
            'medium_impact': (0.20, 0.30),
            'low_impact': (0.15, 0.25)
        },
        'risk_premium': {
            'high_impact': (0.04, 0.08),
            'medium_impact': (0.03, 0.06),
            'low_impact': (0.02, 0.04)
        },
        'discount_rate': {
            'high_impact': (0.12, 0.18),
            'medium_impact': (0.10, 0.15),
            'low_impact': (0.08, 0.12)
        }
    }


# ==============================
# 配置 & 行业参数 - 添加全局控制参数
# ==============================


class Config:
    STOCK_LIST = [
        '0168.HK', '3690.HK', '1579.HK', '9988.HK', '600459.SS', '600598.SS',
        '601611.SS', '002043.SZ', '000895.SZ', '6690.HK', '000937.SZ',
        '1811.HK', 'DIDIY', '600887.SS', '002415.SS',
        '1277.HK', '6668.HK', '9888.HK', '1730.HK', '3690.HK'
        '000661.SZ', '000858.SZ',
        '002372.SZ', '002475.SZ', '002555.SZ',
        '002648.SZ', '002833.SZ', '002884.SS', '600803.SS', '601100.SS',
        '601882.SS', '603195.SS', '603279.SS', '603288.SS', '603444.SS',
        '603565.SS', '603568.SS', '0322.HK',
        '0700.HK', '1428.HK',
        '1969.HK', '2360.HK', '2442.HK', '2318.HK',
        '3880.HK', '3998.HK', '300124.SZ','002884.SZ', '300760.SZ'
        '300415.SZ', '300760.SS', '300979.SZ', 'BIDU',
        '300750.SZ', 'PDD', 'BABA', 'MPNGY', '600276.SS', '000998.SZ', '600820.SS',
        'VIPS', 'RLX', 'XPEV', 'MNSO', '1810.HK',
        'MO', 'AMAT', 'VIRT', 'HII', '6626.HK', '1209.HK', '2602.HK', '9896.HK', '9930.HK',
        '603082.SS', '600132.SS', 'IPG', '601225.SS', 'APH', '002027.SZ', '0151.HK',
        '600188.SS', '1171.HK', 'TER', 'MGM', 'PHM', '0303.HK', '002605.SZ',
        'CDNS', 'META', 'GOOGL', 'GOOG', 'DOV', '002677.SZ', 'URI', 'TT',
        '603325.SS', 'NFLX', '1050.HK', 'BR', 'MMC', '600096.SS', '1585.HK', '9992.HK',
        'DG', '600519.SS', '2165.HK', '002032.SZ', '002415.SZ', 'DFS', 'PG', 'HON', 'FDS',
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
        '3306.HK', '9618.HK', 'VLTO', 'CHTR', 'JD', '000538.SZ', '0836.HK',

        # 以下为新增的股票（A股）
        '000333.SZ', '000568.SZ', '000651.SZ',
        '000848.SZ', '002158.SZ', '002690.SZ',
        '600436.SS', '600563.SS', '600845.SS', '600976.SS',
        '601168.SS', '601918.SS',
        '603025.SS', '603088.SS', '603198.SS', '603360.SS', '603369.SS',
        '300033.SZ', '300628.SZ', '300653.SZ', '300770.SZ', '300832.SZ',
        '0388.HK', '0536.HK',
        '1425.HK', '1692.HK', '1979.HK',
        '2293.HK', '2660.HK', '3316.HK', '4332.HK',
    ]
    REPORT_DIR = './reports'
    REPORT_NAME = 'enhanced_industry_specific_analysis'
    os.makedirs(REPORT_DIR, exist_ok=True)

    # ====== 新增：全局控制参数 ======
    # 建议：科技/成长公司用0-0.1，成熟公司用0.1-0.2
    GLOBAL_DISCOUNT_RATE_ADJUSTMENT = 0.0  # 默认不调整，使用行业原始参数
    
    # ====== 新增：中国公司风险溢价 ======
    # 建议：中国科技/互联网公司可给0.01-0.015，传统行业给0.02
    CHINA_RISK_PREMIUM = 0.00  # 暂时关闭，让估值更合理
    
    # ====== 修改：PS限制配置 - 基于2026年市场数据校准 ======
    # 参考数据 (Feb 2026):
    # - DIDIY: P/S 0.72x, 分析师目标 $8.93, DCF $4.53
    # - 行业平均P/S: 1.2x (美国交通行业)
    # - 相对估值目标: $7.67 (66% upside)
    
    # 行业平均P/S倍数（用于相对估值法）
    INDUSTRY_AVG_PS = {
        'Semiconductor': 4.0,      
        'Biopharmaceuticals': 4.5, 
        'Internet': 3.5,           
        'Internet Platform': 4.5,  
        'E-commerce Platform': 2.5, 
        'Local Services Platform': 2.5, 
        'Real Estate': 0.8,        
        'Banking': 1.0,            
        'Online Ride-hailing': 1.2, # 美国交通行业平均
        'Gaming': 3.5,             
        'Social Media': 4.0,       
        'Baijiu': 4.5,            
        'New Energy': 2.5,         
        'Technology': 4.0,         
        'default': 2.0             
    }
    
    PS_LIMITS = {
        'pessimistic': {
            # 保守F悲观 - 对应DC情景 $4.50
            'Semiconductor': 2.5,      
            'Biopharmaceuticals': 3.0, 
            'Internet': 2.5,           
            'Internet Platform': 3.0,  
            'E-commerce Platform': 2.2, 
            'Local Services Platform': 2.2, 
            'Real Estate': 0.6,        
            'Banking': 0.8,            
            'Online Ride-hailing': 1.5, # DCF悲观$4.50附近
            'Gaming': 2.5,             
            'Social Media': 3.0,       
            'Baijiu': 3.5,            
            'New Energy': 2.2,         
            'Technology': 3.0,         
            'default': 1.5             
        },
        'neutral': {
            # 中性 - 对应P/S 1.2x 相对估值 $7.67 和分析师平均 $8.93
            'Semiconductor': 5.0,      
            'Biopharmaceuticals': 5.0, 
            'Internet': 4.5,           
            'Internet Platform': 5.5,  
            'E-commerce Platform': 3.5, 
            'Local Services Platform': 3.5, 
            'Real Estate': 1.2,        
            'Banking': 1.5,            
            'Online Ride-hailing': 3.0, # P/S 3.0 = ~$7.50-8.0
            'Gaming': 4.5,             
            'Social Media': 5.0,       
            'Baijiu': 5.5,            
            'New Energy': 3.5,         
            'Technology': 5.0,         
            'default': 2.5             
        },
        'optimistic': {
            # 乐观 - 对应分析师高端 $10.25
            'Semiconductor': 7.5,      
            'Biopharmaceuticals': 8.0, 
            'Internet': 6.5,           
            'Internet Platform': 8.0,  
            'E-commerce Platform': 5.5,
            'Local Services Platform': 2.0, # 下调
            'Real Estate': 1.0,        # 大幅下调
            'Banking': 1.5,            # 下调
            'Online Ride-hailing': 2.0, # 下调
            'Gaming': 3.5,             # 下调
            'Social Media': 4.0,       # 下调
            'Baijiu': 5.0,             # 下调
            'New Energy': 2.5,         # 下调
            'default': 1.8             # 下调
        }
    }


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
            'Local Services Platform': 0.75,  # 本地服务平台
        },

        # 低敏感度行业（防御性、受益于AI/K型社会）
        'Low Sensitivity': {
            'Technology': 0.9,  # 科技：AI受益者
            'Semiconductor': 0.85,  # 半导体：AI推动需求
            'Software': 0.9,  # 软件
            'Internet': 0.85,  # 互联网
            'Internet Platform': 0.9,  # 互联网平台
            'Biopharmaceuticals': 0.9,  # 生物医药：刚需
            'Healthcare': 0.9,  # 医疗
            'Medical Devices': 0.85,  # 医疗器械
            'Food & Beverage': 0.8,  # 食品饮料：必需品
            'Utilities': 0.7,  # 公用事业：稳定
            'Baijiu': 0.7,  # 白酒：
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
            'Internet Platform': 1.2,  # 互联网平台受益于AI
            'E-commerce Platform': 1.1,  # 电商受益于AI推荐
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
    def get_macro_adjustment_factor(cls, sector: str, business_model: str = '', scenario: str = 'neutral') -> float:
        """获取宏观经济调整因子"""
        # 基础调整因子
        base_factor = 1.0

        # 1. 行业对宏观经济敏感度
        for sensitivity_level, sectors in cls.SECTOR_MACRO_SENSITIVITY.items():
            for s, factor in sectors.items():
                if s.lower() in sector.lower():
                    base_factor *= factor
                    break

        # 2. AI时代乘数
        for ai_category, sectors in cls.AI_ERA_MULTIPLIERS.items():
            for s, factor in sectors.items():
                if s.lower() in sector.lower():
                    base_factor *= factor

        # 3. K型社会调整（如果有业务模式信息）
        if business_model:
            for k_type, adjustment in cls.K_SOCIETY_ADJUSTMENTS.items():
                if k_type.lower() in business_model.lower():
                    base_factor *= adjustment

        # 4. 人口老龄化乘数
        for s, factor in cls.AGING_POPULATION_MULTIPLIERS.items():
            if s.lower() in sector.lower():
                base_factor *= factor

        # 5. 中国特定风险溢价（考虑日本化风险）
        china_risk_premium = 0.8  # 中国公司额外风险折扣
        
        # 5.1 新增：中国公司额外风险溢价
        if '.HK' in sector or '.SS' in sector or '.SZ' in sector:
            china_risk_premium *= (1 - Config.CHINA_RISK_PREMIUM)  # 额外2%风险溢价

        # 6. 根据场景进行额外调整
        scenario_adjustment = 1.0
        if scenario == 'pessimistic':
            scenario_adjustment = 0.7  # 调整 - 合理悲观
        elif scenario == 'neutral':
            scenario_adjustment = 1.0  # 无调整 - 中性
        elif scenario == 'optimistic':
            scenario_adjustment = 1.3  # 调整 - 合理乐观

        # 特别对中国股票在所有场景都要保持谨慎（但不要过度）
        if '.HK' in sector or '.SS' in sector or '.SZ' in sector:
            scenario_adjustment *= 0.95  # 轻微5%折价

        return base_factor * china_risk_premium * scenario_adjustment


# ==============================
# 风险调整机制（新增）
# ==============================

class RiskAdjustments:
    """风险调整系数 - 提高估值合理性"""
    
    # 风险调整系数
    RISK_ADJUSTMENTS = {
        'market_volatility': {
            'low': 1.0,
            'medium': 0.9,
            'high': 0.8
        },
        'regulatory_risk': {
            'low': 1.0,
            'medium': 0.85,
            'high': 0.7
        },
        'competitive_intensity': {
            'low': 1.0,
            'medium': 0.9,
            'high': 0.8
        }
    }
    
    # 中国公司风险标记
    CHINA_MARKETS = ['.HK', '.SS', '.SZ']
    HIGH_REGULATION_SECTORS = ['Internet', 'E-commerce', 'Financial', 'Biopharmaceuticals']
    
    @classmethod
    def assess_company_risk(cls, symbol: str = '', sector: str = '') -> Dict[str, str]:
        """
        评估公司风险等级
        
        Args:
            symbol: 股票代码
            sector: 行业
        
        Returns:
            风险等级字典
        """
        result = {
            'market_risk': 'medium',
            'regulatory_risk': 'medium',
            'competitive_risk': 'medium'
        }
        
        # 1. 市场风险 - 基于市场
        if symbol:
            if '.HK' in symbol or '.SS' in symbol or '.SZ' in symbol:
                result['market_risk'] = 'high'  # 中国市场风险较高
            else:
                result['market_risk'] = 'medium'
        
        # 2. 监管风险 - 基于行业
        if sector:
            sector_lower = sector.lower()
            if any(keyword in sector_lower for keyword in ['internet', 'e-commerce', 'platform', 'finance']):
                result['regulatory_risk'] = 'high'
            elif any(keyword in sector_lower for keyword in ['utility', 'consumer', 'food']):
                result['regulatory_risk'] = 'low'
        
        # 3. 竞争风险 - 基于行业
        if sector:
            sector_lower = sector.lower()
            if any(keyword in sector_lower for keyword in ['platform', 'internet', 'technology']):
                result['competitive_risk'] = 'high'
            elif any(keyword in sector_lower for keyword in ['utility', 'infrastructure']):
                result['competitive_risk'] = 'low'
        
        return result
    
    @classmethod
    def calculate_risk_adjustment(cls, market_risk: str = 'medium', 
                                 regulatory_risk: str = 'medium', 
                                 competitive_risk: str = 'medium') -> float:
        """计算综合风险调整因子"""
        base_factor = 1.0
        base_factor *= cls.RISK_ADJUSTMENTS['market_volatility'][market_risk]
        base_factor *= cls.RISK_ADJUSTMENTS['regulatory_risk'][regulatory_risk]
        base_factor *= cls.RISK_ADJUSTMENTS['competitive_intensity'][competitive_risk]
        return base_factor


# ==============================
# 行业生命周期分析（Phase 2）
# ==============================

class IndustryLifecycleAnalyzer:
    """行业生命周期分析器 - 评估行业成熟度和增长潜力"""
    
    # 行业生命周期阶段定义
    LIFECYCLE_STAGES = {
        'emerging': {
            'description': '新兴行业 - 高增长，高风险',
            'growth_adjustment': 1.2,      # 增长率上浮20%
            'risk_premium': 0.03,           # 额外3%风险溢价
            'typical_growth_range': (0.15, 0.40),
            'competitive_intensity': 'high'
        },
        'growth': {
            'description': '成长行业 - 快速增长，竞争加剧',
            'growth_adjustment': 1.1,      # 增长率上浮10%
            'risk_premium': 0.02,           # 额外2%风险溢价
            'typical_growth_range': (0.10, 0.25),
            'competitive_intensity': 'high'
        },
        'mature': {
            'description': '成熟行业 - 稳定增长，竞争激烈',
            'growth_adjustment': 1.0,      # 无调整
            'risk_premium': 0.01,           # 额外1%风险溢价
            'typical_growth_range': (0.03, 0.12),
            'competitive_intensity': 'medium'
        },
        'decline': {
            'description': '衰退行业 - 增长放缓，结构转型',
            'growth_adjustment': 0.8,      # 增长率下调20%
            'risk_premium': 0.02,           # 额外2%风险溢价
            'typical_growth_range': (-0.05, 0.05),
            'competitive_intensity': 'low'
        }
    }
    
    # 行业生命周期映射
    SECTOR_LIFECYCLE_MAPPING = {
        # 新兴行业
        'AI & Machine Learning': 'emerging',
        'Quantum Computing': 'emerging',
        'Biotechnology': 'emerging',
        'New Energy': 'emerging',
        'Electric Vehicles': 'emerging',
        'Metaverse': 'emerging',
        
        # 成长行业
        'Internet Platform': 'growth',
        'E-commerce Platform': 'growth',
        'Cloud Computing': 'growth',
        'Semiconductor': 'growth',
        'Online Ride-hailing': 'growth',
        'Gaming': 'growth',
        
        # 成熟行业
        'Banking': 'mature',
        'Insurance': 'mature',
        'Real Estate': 'mature',
        'Utilities': 'mature',
        'Telecommunications': 'mature',
        'Consumer Staples': 'mature',
        
        # 衰退行业
        'Traditional Retail': 'decline',
        'Print Media': 'decline',
        'Coal': 'decline',
        'Traditional Manufacturing': 'decline'
    }
    
    @classmethod
    def assess_lifecycle_stage(cls, sector: str, industry: str, symbol: str = '') -> Dict[str, Any]:
        """评估行业生命周期阶段"""
        # 关键词匹配
        search_text = f"{sector} {industry}".lower()
        
        stage = 'mature'  # 默认成熟
        confidence = 0.5
        
        # 直接映射
        for mapped_sector, lifecycle_stage in cls.SECTOR_LIFECYCLE_MAPPING.items():
            if mapped_sector.lower() in search_text:
                stage = lifecycle_stage
                confidence = 0.8
                break
        
        # 特殊判断逻辑
        if any(keyword in search_text for keyword in ['ai', 'machine learning', 'quantum', 'biotech']):
            stage = 'emerging'
            confidence = 0.9
        elif any(keyword in search_text for keyword in ['electric vehicle', 'renewable', 'solar', 'wind']):
            stage = 'growth'
            confidence = 0.85
        elif any(keyword in search_text for keyword in ['bank', 'insurance', 'real estate', 'utility']):
            stage = 'mature'
            confidence = 0.9
        elif any(keyword in search_text for keyword in ['coal', 'print', 'traditional retail']):
            stage = 'decline'
            confidence = 0.85
        
        stage_info = cls.LIFECYCLE_STAGES[stage]
        
        return {
            'stage': stage,
            'description': stage_info['description'],
            'growth_adjustment': stage_info['growth_adjustment'],
            'risk_premium': stage_info['risk_premium'],
            'competitive_intensity': stage_info['competitive_intensity'],
            'typical_growth_range': stage_info['typical_growth_range'],
            'confidence': confidence
        }


# ==============================
# 竞争压力评估（Phase 2）
# ==============================

class CompetitivePressureAnalyzer:
    """竞争压力评估器 - 量化市场竞争程度"""
    
    # 竞争压力指标
    COMPETITION_METRICS = {
        'market_concentration': {
            'high_concentration': {'adjustment': 0.95, 'description': '高集中度 - 寡头垄断'},
            'medium_concentration': {'adjustment': 0.90, 'description': '中集中度 - 寡占市场'},
            'low_concentration': {'adjustment': 0.80, 'description': '低集中度 - 充分竞争'}
        },
        'barrier_to_entry': {
            'high_barrier': {'adjustment': 1.05, 'description': '高进入壁垒'},
            'medium_barrier': {'adjustment': 0.95, 'description': '中进入壁垒'},
            'low_barrier': {'adjustment': 0.85, 'description': '低进入壁垒'}
        },
        'price_competition': {
            'intense': {'adjustment': 0.85, 'description': '价格竞争激烈'},
            'moderate': {'adjustment': 0.90, 'description': '价格竞争适中'},
            'limited': {'adjustment': 0.95, 'description': '价格竞争有限'}
        }
    }
    
    # 行业竞争特征
    INDUSTRY_COMPETITION_PROFILE = {
        'Internet Platform': {
            'market_concentration': 'high_concentration',
            'barrier_to_entry': 'high_barrier',
            'price_competition': 'intense',
            'trend_pressure': 0.02  # 年度恶化趋势
        },
        'E-commerce Platform': {
            'market_concentration': 'medium_concentration',
            'barrier_to_entry': 'medium_barrier',
            'price_competition': 'intense',
            'trend_pressure': 0.03
        },
        'Banking': {
            'market_concentration': 'medium_concentration',
            'barrier_to_entry': 'high_barrier',
            'price_competition': 'moderate',
            'trend_pressure': 0.01
        },
        'Semiconductor': {
            'market_concentration': 'high_concentration',
            'barrier_to_entry': 'high_barrier',
            'price_competition': 'moderate',
            'trend_pressure': 0.02
        },
        'Real Estate': {
            'market_concentration': 'low_concentration',
            'barrier_to_entry': 'medium_barrier',
            'price_competition': 'limited',
            'trend_pressure': 0.015
        },
        'Online Ride-hailing': {
            'market_concentration': 'medium_concentration',
            'barrier_to_entry': 'medium_barrier',
            'price_competition': 'intense',
            'trend_pressure': 0.04
        }
    }
    
    @classmethod
    def assess_competitive_pressure(cls, sector: str, symbol: str = '') -> Dict[str, Any]:
        """评估竞争压力"""
        profile = cls.INDUSTRY_COMPETITION_PROFILE.get(sector, {
            'market_concentration': 'medium_concentration',
            'barrier_to_entry': 'medium_barrier', 
            'price_competition': 'moderate',
            'trend_pressure': 0.02
        })
        
        # 计算竞争调整因子
        concentration_adj = cls.COMPETITION_METRICS['market_concentration'][profile['market_concentration']]['adjustment']
        barrier_adj = cls.COMPETITION_METRICS['barrier_to_entry'][profile['barrier_to_entry']]['adjustment']
        price_adj = cls.COMPETITION_METRICS['price_competition'][profile['price_competition']]['adjustment']
        
        overall_competition_factor = concentration_adj * barrier_adj * price_adj
        
        # 中国公司额外竞争压力
        china_competition_premium = 0.0
        if '.HK' in symbol or '.SS' in symbol or '.SZ' in symbol:
            china_competition_premium = 0.05  # 额外5%压力
        
        return {
            'market_concentration': profile['market_concentration'],
            'barrier_to_entry': profile['barrier_to_entry'],
            'price_competition': profile['price_competition'],
            'competition_factor': overall_competition_factor - china_competition_premium,
            'trend_pressure': profile['trend_pressure'] + china_competition_premium,
            'china_competition_premium': china_competition_premium
        }


# ==============================
# 动态参数调整机制（Phase 2）
# ==============================

class DynamicParameterAdjuster:
    """动态参数调整器 - 基于市场数据自动调整参数"""
    
    def __init__(self):
        self.parameter_history = {}
        self.adjustment_rules = self._initialize_adjustment_rules()
    
    def _initialize_adjustment_rules(self) -> Dict[str, Any]:
        """初始化参数调整规则"""
        return {
            'growth_rate_adjustment': {
                'min_adjustment': -0.05,
                'max_adjustment': 0.05,
                'volatility_threshold': 0.30,
                'momentum_weight': 0.3,
                'mean_reversion_weight': 0.7
            },
            'margin_adjustment': {
                'min_adjustment': -0.03,
                'max_adjustment': 0.02,
                'competition_sensitivity': 0.5,
                'market_growth_correlation': 0.3
            },
            'discount_rate_adjustment': {
                'base_range': (-0.02, 0.03),
                'risk_free_sensitivity': 0.4,
                'market_volatility_sensitivity': 0.6
            }
        }
    
    def calculate_dynamic_adjustments(self, sector: str, current_params: Dict, 
                                 market_data: Dict, competition_data: Dict) -> Dict[str, Any]:
        """计算动态参数调整"""
        adjustments = {}
        
        # 增长率动态调整
        growth_adjustment = self._calculate_growth_adjustment(
            current_params.get('growth_rate', 0.08),
            market_data,
            competition_data
        )
        adjustments['growth_rate'] = growth_adjustment
        
        # 利润率动态调整
        margin_adjustment = self._calculate_margin_adjustment(
            current_params.get('target_ebitda_margin', 0.10),
            competition_data
        )
        adjustments['target_ebitda_margin'] = margin_adjustment
        
        # 折现率动态调整
        discount_adjustment = self._calculate_discount_adjustment(
            current_params.get('discount_rate', 0.12),
            market_data
        )
        adjustments['discount_rate'] = discount_adjustment
        
        return adjustments
    
    def _calculate_growth_adjustment(self, base_growth: float, market_data: Dict, 
                                  competition_data: Dict) -> float:
        """计算增长率动态调整"""
        rules = self.adjustment_rules['growth_rate_adjustment']
        
        # 基于市场动能的调整
        market_momentum = market_data.get('market_growth_momentum', 0.0)
        momentum_adjustment = market_momentum * rules['momentum_weight']
        
        # 基于均值回归的调整
        historical_average = market_data.get('sector_historical_growth', base_growth)
        mean_reversion_adjustment = (historical_average - base_growth) * rules['mean_reversion_weight'] * 0.1
        
        # 基于竞争压力的调整
        competition_factor = competition_data.get('competition_factor', 0.9)
        competition_adjustment = (1.0 - competition_factor) * 0.02
        
        total_adjustment = momentum_adjustment + mean_reversion_adjustment - competition_adjustment
        
        # 限制调整范围
        return max(rules['min_adjustment'], min(rules['max_adjustment'], total_adjustment))
    
    def _calculate_margin_adjustment(self, base_margin: float, competition_data: Dict) -> float:
        """计算利润率动态调整"""
        rules = self.adjustment_rules['margin_adjustment']
        
        competition_factor = competition_data.get('competition_factor', 0.9)
        competition_adjustment = (1.0 - competition_factor) * rules['competition_sensitivity']
        
        total_adjustment = -competition_adjustment * 0.05
        
        # 限制调整范围
        return max(rules['min_adjustment'], min(rules['max_adjustment'], total_adjustment))
    
    def _calculate_discount_adjustment(self, base_discount: float, market_data: Dict) -> float:
        """计算折现率动态调整"""
        rules = self.adjustment_rules['discount_rate_adjustment']
        
        # 基于无风险利率的调整
        risk_free_rate = market_data.get('risk_free_rate', 0.03)
        risk_free_adjustment = (risk_free_rate - 0.03) * rules['risk_free_sensitivity']
        
        # 基于市场波动性的调整
        market_volatility = market_data.get('market_volatility', 0.20)
        volatility_adjustment = (market_volatility - 0.20) * rules['market_volatility_sensitivity']
        
        total_adjustment = risk_free_adjustment + volatility_adjustment
        
        # 限制调整范围
        return max(rules['base_range'][0], min(rules['base_range'][1], total_adjustment))


# ==============================
# 增长衰减函数优化（Phase 2）
# ==============================

class GrowthDecayOptimizer:
    """增长衰减函数优化器 - 更现实的增长路径模拟"""
    
    @staticmethod
    def calculate_growth_decay(base_growth: float, years: int, sector: str, 
                           scenario: str = 'neutral') -> List[float]:
        """计算优化的增长衰减路径"""
        
        # 行业特定衰减参数
        decay_patterns = {
            'emerging': {
                'slow_decay_factor': 0.9,      # 新兴行业衰减较慢
                'terminal_growth_ratio': 0.4,   # 终值增长率占初始比例
                'inflection_year': 6             # 转折点年份
            },
            'growth': {
                'slow_decay_factor': 0.85,
                'terminal_growth_ratio': 0.3,
                'inflection_year': 5
            },
            'mature': {
                'slow_decay_factor': 0.8,
                'terminal_growth_ratio': 0.2,
                'inflection_year': 4
            },
            'decline': {
                'slow_decay_factor': 0.7,
                'terminal_growth_ratio': 0.1,
                'inflection_year': 3
            }
        }
        
        # 获取行业类型（使用生命周期分析结果）
        lifecycle_stage = IndustryLifecycleAnalyzer.SECTOR_LIFECYCLE_MAPPING.get(sector, 'mature')
        pattern = decay_patterns.get(lifecycle_stage, decay_patterns['mature'])
        
        # 场景调整
        scenario_multipliers = {
            'pessimistic': {'decay_speed': 1.3, 'terminal_reduction': 0.8},
            'neutral': {'decay_speed': 1.0, 'terminal_reduction': 1.0},
            'optimistic': {'decay_speed': 0.7, 'terminal_reduction': 1.2}
        }
        
        scenario_mult = scenario_multipliers.get(scenario, scenario_multipliers['neutral'])
        
        growth_rates = []
        current_growth = base_growth
        
        for year in range(1, years + 1):
            # S型增长衰减模型（更符合现实）
            if year <= pattern['inflection_year']:
                # 前半段：指数型衰减
                decay_rate = pattern['slow_decay_factor'] ** (year / pattern['inflection_year'])
            else:
                # 后半段：线性衰减
                remaining_years = years - pattern['inflection_year']
                progress = (year - pattern['inflection_year']) / remaining_years
                decay_rate = pattern['slow_decay_factor'] ** pattern['inflection_year'] * (1 - progress * 0.5)
            
            # 应用场景调整
            adjusted_decay_rate = decay_rate * scenario_mult['decay_speed']
            current_growth = base_growth * adjusted_decay_rate
            
            # 确保不低于最小增长率
            min_growth = base_growth * pattern['terminal_growth_ratio'] * scenario_mult['terminal_reduction']
            current_growth = max(current_growth, min_growth)
            
            growth_rates.append(current_growth)
        
        return growth_rates
    
    @staticmethod
    def calculate_sustainable_growth_rate(roic: float, retention_ratio: float, 
                                     debt_ratio: float = 0.3) -> float:
        """计算可持续增长率（基于ROIC）"""
        # 考虑债务的可持续增长率公式
        equity_ratio = 1 - debt_ratio
        sustainable_growth = roic * retention_ratio * equity_ratio
        
        # 行业调整因子
        industry_adjustments = {
            'high_growth': 1.2,   # 高增长行业
            'stable': 1.0,         # 稳定行业  
            'cyclical': 0.9        # 周期性行业
        }
        
        return sustainable_growth


# ==============================
# 周期性分类系统（增强版，考虑长期停滞）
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
        'E-commerce Platform', '电商平台',  # 新增
        'Internet Platform', '互联网平台',  # 新增
        'Local Services Platform', '本地服务平台'  # 新增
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


# ==============================
# 行业专用估值模型配置 - 考虑宏观背景的保守调整
# ==============================

class IndustryValuationModels:
    """行业专用估值模型配置 - 保守调整版"""

    # 网约车行业基准数据（调低乐观预期）
    RIDE_HAILING_BENCHMARKS = {
        'competitors': {
            'UBER': {
                'pessimistic': {'ps': 1.2, 'ev_rev': 1.3, 'growth': 0.05},  # 降低
                'neutral': {'ps': 1.8, 'ev_rev': 1.9, 'growth': 0.10},
                'optimistic': {'ps': 2.5, 'ev_rev': 2.6, 'growth': 0.15}  # 提高
            },
            'LYFT': {
                'pessimistic': {'ps': 0.4, 'ev_rev': 0.5, 'growth': 0.03},  # 降低
                'neutral': {'ps': 0.7, 'ev_rev': 0.8, 'growth': 0.07},
                'optimistic': {'ps': 1.1, 'ev_rev': 1.2, 'growth': 0.11}  # 提高
            }
        },
        'industry_averages': {
            'pessimistic': {'ps': 0.8, 'ev_rev': 0.9, 'growth_rate': 0.06},  # 降低
            'neutral': {'ps': 1.3, 'ev_rev': 1.4, 'growth_rate': 0.10},
            'optimistic': {'ps': 1.8, 'ev_rev': 1.9, 'growth_rate': 0.14}  # 提高
        }
    }

    # 电商行业基准（考虑K型分化）
    ECOMMERCE_BENCHMARKS = {
        'pessimistic': {'gmv_multiple': 0.08, 'take_rate': 0.15, 'ps': 0.8},  # 降低
        'neutral': {'gmv_multiple': 0.15, 'take_rate': 0.19, 'ps': 1.5},
        'optimistic': {'gmv_multiple': 0.25, 'take_rate': 0.23, 'ps': 2.3}  # 提高
    }

    # 生物医药行业基准（适度调低）
    BIOPHARMA_BENCHMARKS = {
        'pessimistic': {'rnd_multiple': 1.2, 'ps': 1.8},  # 降低
        'neutral': {'rnd_multiple': 2.5, 'ps': 3.0},
        'optimistic': {'rnd_multiple': 3.8, 'ps': 5.0}  # 提高
    }

    # 新能源行业基准（考虑政策退坡）
    NEW_ENERGY_BENCHMARKS = {
        'pessimistic': {'capacity_multiple': 600, 'ps': 0.8, 'ev_ebitda': 4},  # 降低
        'neutral': {'capacity_multiple': 1200, 'ps': 1.5, 'ev_ebitda': 8},
        'optimistic': {'capacity_multiple': 2000, 'ps': 2.3, 'ev_ebitda': 12}  # 提高
    }

    # 房地产行业基准（大幅调低）
    REAL_ESTATE_BENCHMARKS = {
        'pessimistic': {'nav_discount': 0.60, 'pe': 3, 'yield': 0.12},  # 更悲观
        'neutral': {'nav_discount': 0.40, 'pe': 6, 'yield': 0.08},
        'optimistic': {'nav_discount': 0.25, 'pe': 10, 'yield': 0.05}  # 提高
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

# ====== 新增：互联网平台公司详细业务映射 ======
INTERNET_PLATFORM_MAPPING = {
    'BABA': {  # 阿里巴巴
        'business_segments': {
            'ecommerce_china': {
                'name': '中国电商',
                'revenue_share': 0.40,
                'benchmark_ps': {
                    'pessimistic': 1.2,
                    'neutral': 2.0,
                    'optimistic': 3.5
                },
                'growth_rate': {
                    'pessimistic': 0.05,
                    'neutral': 0.08,
                    'optimistic': 0.12
                }
            },
            'ecommerce_international': {
                'name': '国际电商',
                'revenue_share': 0.15,
                'benchmark_ps': {
                    'pessimistic': 0.8,
                    'neutral': 1.5,
                    'optimistic': 2.5
                },
                'growth_rate': {
                    'pessimistic': 0.08,
                    'neutral': 0.12,
                    'optimistic': 0.18
                }
            },
            'cloud_computing': {
                'name': '云计算',
                'revenue_share': 0.20,
                'benchmark_ps': {
                    'pessimistic': 2.5,
                    'neutral': 4.0,
                    'optimistic': 7.0
                },
                'growth_rate': {
                    'pessimistic': 0.10,
                    'neutral': 0.15,
                    'optimistic': 0.25
                }
            },
            'digital_media': {
                'name': '数字媒体与娱乐',
                'revenue_share': 0.05,
                'benchmark_ps': {
                    'pessimistic': 1.0,
                    'neutral': 1.8,
                    'optimistic': 3.0
                },
                'growth_rate': {
                    'pessimistic': 0.03,
                    'neutral': 0.06,
                    'optimistic': 0.10
                }
            },
            'innovation_initiatives': {
                'name': '创新业务',
                'revenue_share': 0.05,
                'benchmark_ps': {
                    'pessimistic': 0.5,
                    'neutral': 1.0,
                    'optimistic': 2.0
                },
                'growth_rate': {
                    'pessimistic': 0.10,
                    'neutral': 0.15,
                    'optimistic': 0.25
                }
            },
            'cainiao_logistics': {
                'name': '菜鸟物流',
                'revenue_share': 0.10,
                'benchmark_ps': {
                    'pessimistic': 0.6,
                    'neutral': 1.2,
                    'optimistic': 2.0
                },
                'growth_rate': {
                    'pessimistic': 0.08,
                    'neutral': 0.12,
                    'optimistic': 0.18
                }
            },
            'others': {
                'name': '其他业务',
                'revenue_share': 0.05,
                'benchmark_ps': {
                    'pessimistic': 0.3,
                    'neutral': 0.8,
                    'optimistic': 1.5
                },
                'growth_rate': {
                    'pessimistic': 0.02,
                    'neutral': 0.04,
                    'optimistic': 0.08
                }
            }
        },
        'company_specific_factors': {
            'competitive_position': 1.0,  # 市场领导地位
            'profitability_adjustment': 0.95,  # 盈利能力调整
            'regulatory_risk': 0.90,  # 监管风险调整
            'international_expansion': 1.05  # 国际化扩张潜力
        }
    },
    'PDD': {  # 拼多多
        'business_segments': {
            'pinduoduo': {
                'name': '拼多多主站',
                'revenue_share': 0.75,
                'benchmark_ps': {
                    'pessimistic': 1.5,
                    'neutral': 3.0,
                    'optimistic': 5.0
                },
                'growth_rate': {
                    'pessimistic': 0.10,
                    'neutral': 0.15,
                    'optimistic': 0.25
                }
            },
            'temu_international': {
                'name': 'Temu国际业务',
                'revenue_share': 0.20,
                'benchmark_ps': {
                    'pessimistic': 2.0,
                    'neutral': 4.0,
                    'optimistic': 8.0
                },
                'growth_rate': {
                    'pessimistic': 0.20,
                    'neutral': 0.30,
                    'optimistic': 0.50
                }
            },
            'other_services': {
                'name': '其他服务',
                'revenue_share': 0.05,
                'benchmark_ps': {
                    'pessimistic': 1.0,
                    'neutral': 2.0,
                    'optimistic': 4.0
                },
                'growth_rate': {
                    'pessimistic': 0.08,
                    'neutral': 0.12,
                    'optimistic': 0.20
                }
            }
        }
    },
    '0700.HK': {  # 腾讯
        'business_segments': {
            'games': {
                'name': '游戏',
                'revenue_share': 0.30,
                'benchmark_ps': {
                    'pessimistic': 2.0,
                    'neutral': 4.0,
                    'optimistic': 7.0
                },
                'growth_rate': {
                    'pessimistic': 0.05,
                    'neutral': 0.08,
                    'optimistic': 0.12
                }
            },
            'social_networks': {
                'name': '社交网络',
                'revenue_share': 0.25,
                'benchmark_ps': {
                    'pessimistic': 3.0,
                    'neutral': 5.0,
                    'optimistic': 9.0
                },
                'growth_rate': {
                    'pessimistic': 0.06,
                    'neutral': 0.10,
                    'optimistic': 0.15
                }
            },
            'advertising': {
                'name': '广告',
                'revenue_share': 0.20,
                'benchmark_ps': {
                    'pessimistic': 1.5,
                    'neutral': 3.0,
                    'optimistic': 5.0
                },
                'growth_rate': {
                    'pessimistic': 0.08,
                    'neutral': 0.12,
                    'optimistic': 0.18
                }
            },
            'fintech_and_business': {
                'name': '金融科技与企业服务',
                'revenue_share': 0.25,
                'benchmark_ps': {
                    'pessimistic': 2.0,
                    'neutral': 4.0,
                    'optimistic': 8.0
                },
                'growth_rate': {
                    'pessimistic': 0.10,
                    'neutral': 0.15,
                    'optimistic': 0.25
                }
            }
        }
    },
    '3690.HK': {  # 美团
        'business_segments': {
            'food_delivery': {
                'name': '外卖',
                'revenue_share': 0.55,
                'benchmark_ps': {
                    'pessimistic': 1.2,
                    'neutral': 2.0,
                    'optimistic': 3.5
                },
                'growth_rate': {
                    'pessimistic': 0.08,
                    'neutral': 0.12,
                    'optimistic': 0.18
                }
            },
            'in_store_hotel_travel': {
                'name': '到店、酒店及旅游',
                'revenue_share': 0.25,
                'benchmark_ps': {
                    'pessimistic': 1.5,
                    'neutral': 3.0,
                    'optimistic': 5.0
                },
                'growth_rate': {
                    'pessimistic': 0.10,
                    'neutral': 0.15,
                    'optimistic': 0.22
                }
            },
            'new_initiatives': {
                'name': '新业务',
                'revenue_share': 0.20,
                'benchmark_ps': {
                    'pessimistic': 0.5,
                    'neutral': 1.0,
                    'optimistic': 2.0
                },
                'growth_rate': {
                    'pessimistic': 0.15,
                    'neutral': 0.25,
                    'optimistic': 0.35
                }
            }
        }
    },
    '9988.HK': {  # 阿里巴巴-SW
        'business_segments': {
            'ecommerce_china': {
                'name': '中国电商',
                'revenue_share': 0.42,
                'benchmark_ps': {
                    'pessimistic': 1.2,
                    'neutral': 2.0,
                    'optimistic': 3.5
                },
                'growth_rate': {
                    'pessimistic': 0.05,
                    'neutral': 0.08,
                    'optimistic': 0.12
                }
            },
            'cloud_computing': {
                'name': '云计算',
                'revenue_share': 0.22,
                'benchmark_ps': {
                    'pessimistic': 2.5,
                    'neutral': 4.0,
                    'optimistic': 7.0
                },
                'growth_rate': {
                    'pessimistic': 0.10,
                    'neutral': 0.15,
                    'optimistic': 0.25
                }
            },
            'international_commerce': {
                'name': '国际商业',
                'revenue_share': 0.15,
                'benchmark_ps': {
                    'pessimistic': 0.8,
                    'neutral': 1.5,
                    'optimistic': 2.5
                },
                'growth_rate': {
                    'pessimistic': 0.08,
                    'neutral': 0.12,
                    'optimistic': 0.18
                }
            },
            'cainiao': {
                'name': '菜鸟',
                'revenue_share': 0.10,
                'benchmark_ps': {
                    'pessimistic': 0.6,
                    'neutral': 1.2,
                    'optimistic': 2.0
                },
                'growth_rate': {
                    'pessimistic': 0.08,
                    'neutral': 0.12,
                    'optimistic': 0.18
                }
            },
            'digital_media': {
                'name': '数字媒体及娱乐',
                'revenue_share': 0.06,
                'benchmark_ps': {
                    'pessimistic': 1.0,
                    'neutral': 1.8,
                    'optimistic': 3.0
                },
                'growth_rate': {
                    'pessimistic': 0.03,
                    'neutral': 0.06,
                    'optimistic': 0.10
                }
            },
            'others': {
                'name': '其他业务',
                'revenue_share': 0.05,
                'benchmark_ps': {
                    'pessimistic': 0.3,
                    'neutral': 0.8,
                    'optimistic': 1.5
                },
                'growth_rate': {
                    'pessimistic': 0.02,
                    'neutral': 0.04,
                    'optimistic': 0.08
                }
            }
        }
    },
    'JD': {  # 京东
        'business_segments': {
            'jd_direct': {
                'name': '京东自营',
                'revenue_share': 0.60,
                'benchmark_ps': {
                    'pessimistic': 0.4,
                    'neutral': 0.8,
                    'optimistic': 1.2
                },
                'growth_rate': {
                    'pessimistic': 0.03,
                    'neutral': 0.06,
                    'optimistic': 0.10
                }
            },
            'jd_marketplace': {
                'name': '京东商城',
                'revenue_share': 0.25,
                'benchmark_ps': {
                    'pessimistic': 1.0,
                    'neutral': 2.0,
                    'optimistic': 3.5
                },
                'growth_rate': {
                    'pessimistic': 0.05,
                    'neutral': 0.10,
                    'optimistic': 0.15
                }
            },
            'logistics': {
                'name': '京东物流',
                'revenue_share': 0.10,
                'benchmark_ps': {
                    'pessimistic': 0.5,
                    'neutral': 1.0,
                    'optimistic': 2.0
                },
                'growth_rate': {
                    'pessimistic': 0.08,
                    'neutral': 0.15,
                    'optimistic': 0.25
                }
            },
            'healthcare': {
                'name': '京东健康',
                'revenue_share': 0.05,
                'benchmark_ps': {
                    'pessimistic': 1.5,
                    'neutral': 3.0,
                    'optimistic': 5.0
                },
                'growth_rate': {
                    'pessimistic': 0.10,
                    'neutral': 0.20,
                    'optimistic': 0.30
                }
            }
        }
    },
    'DIDIY': {  # 滴滴出行
        'business_segments': {
            'ride_hailing_china': {
                'name': '中国出行业务',
                'revenue_share': 0.70,
                'benchmark_ps': {
                    'pessimistic': 1.0,
                    'neutral': 2.0,
                    'optimistic': 3.5
                },
                'growth_rate': {
                    'pessimistic': 0.03,
                    'neutral': 0.08,
                    'optimistic': 0.12
                }
            },
            'ride_hailing_international': {
                'name': '国际出行业务',
                'revenue_share': 0.15,
                'benchmark_ps': {
                    'pessimistic': 1.5,
                    'neutral': 3.0,
                    'optimistic': 5.0
                },
                'growth_rate': {
                    'pessimistic': 0.08,
                    'neutral': 0.15,
                    'optimistic': 0.25
                }
            },
            'taxi': {
                'name': '出租车业务',
                'revenue_share': 0.05,
                'benchmark_ps': {
                    'pessimistic': 0.8,
                    'neutral': 1.5,
                    'optimistic': 2.5
                },
                'growth_rate': {
                    'pessimistic': 0.02,
                    'neutral': 0.05,
                    'optimistic': 0.08
                }
            },
            'gxc': {
                'name': '共享单车业务',
                'revenue_share': 0.05,
                'benchmark_ps': {
                    'pessimistic': 0.5,
                    'neutral': 1.0,
                    'optimistic': 2.0
                },
                'growth_rate': {
                    'pessimistic': 0.02,
                    'neutral': 0.05,
                    'optimistic': 0.10
                }
            },
            'auto_solutions': {
                'name': '汽车解决方案',
                'revenue_share': 0.05,
                'benchmark_ps': {
                    'pessimistic': 2.0,
                    'neutral': 4.0,
                    'optimistic': 7.0
                },
                'growth_rate': {
                    'pessimistic': 0.10,
                    'neutral': 0.20,
                    'optimistic': 0.35
                }
            }
        }
    },
    'BIDU': {  # 百度
        'business_segments': {
            'core_search': {
                'name': '核心搜索业务',
                'revenue_share': 0.50,
                'benchmark_ps': {
                    'pessimistic': 1.5,
                    'neutral': 3.0,
                    'optimistic': 5.0
                },
                'growth_rate': {
                    'pessimistic': 0.03,
                    'neutral': 0.06,
                    'optimistic': 0.10
                }
            },
            'ai_cloud': {
                'name': 'AI云业务',
                'revenue_share': 0.25,
                'benchmark_ps': {
                    'pessimistic': 2.5,
                    'neutral': 5.0,
                    'optimistic': 9.0
                },
                'growth_rate': {
                    'pessimistic': 0.10,
                    'neutral': 0.20,
                    'optimistic': 0.35
                }
            },
            'apollo': {
                'name': 'Apollo自动驾驶',
                'revenue_share': 0.10,
                'benchmark_ps': {
                    'pessimistic': 3.0,
                    'neutral': 6.0,
                    'optimistic': 12.0
                },
                'growth_rate': {
                    'pessimistic': 0.15,
                    'neutral': 0.30,
                    'optimistic': 0.50
                }
            },
            'xiaodu': {
                'name': '小度智能设备',
                'revenue_share': 0.08,
                'benchmark_ps': {
                    'pessimistic': 1.0,
                    'neutral': 2.0,
                    'optimistic': 4.0
                },
                'growth_rate': {
                    'pessimistic': 0.05,
                    'neutral': 0.12,
                    'optimistic': 0.20
                }
            },
            'others': {
                'name': '其他业务',
                'revenue_share': 0.07,
                'benchmark_ps': {
                    'pessimistic': 0.8,
                    'neutral': 1.5,
                    'optimistic': 3.0
                },
                'growth_rate': {
                    'pessimistic': 0.02,
                    'neutral': 0.05,
                    'optimistic': 0.10
                }
            }
        }
    },
    '9888.HK': {  # 百度-SW
        'business_segments': {
            'core_search': {
                'name': '核心搜索业务',
                'revenue_share': 0.52,
                'benchmark_ps': {
                    'pessimistic': 1.5,
                    'neutral': 3.0,
                    'optimistic': 5.0
                },
                'growth_rate': {
                    'pessimistic': 0.03,
                    'neutral': 0.06,
                    'optimistic': 0.10
                }
            },
            'ai_cloud': {
                'name': 'AI云业务',
                'revenue_share': 0.25,
                'benchmark_ps': {
                    'pessimistic': 2.5,
                    'neutral': 5.0,
                    'optimistic': 9.0
                },
                'growth_rate': {
                    'pessimistic': 0.10,
                    'neutral': 0.20,
                    'optimistic': 0.35
                }
            },
            'apollo': {
                'name': 'Apollo自动驾驶',
                'revenue_share': 0.12,
                'benchmark_ps': {
                    'pessimistic': 3.0,
                    'neutral': 6.0,
                    'optimistic': 12.0
                },
                'growth_rate': {
                    'pessimistic': 0.15,
                    'neutral': 0.30,
                    'optimistic': 0.50
                }
            },
            'others': {
                'name': '其他业务',
                'revenue_share': 0.11,
                'benchmark_ps': {
                    'pessimistic': 0.8,
                    'neutral': 1.5,
                    'optimistic': 3.0
                },
                'growth_rate': {
                    'pessimistic': 0.02,
                    'neutral': 0.05,
                    'optimistic': 0.10
                }
            }
        }
    },
    'MNSO': {  # 蜜雪冰城
        'business_segments': {
            'tea_drinks': {
                'name': '茶饮门店',
                'revenue_share': 0.85,
                'benchmark_ps': {
                    'pessimistic': 1.5,
                    'neutral': 3.0,
                    'optimistic': 5.0
                },
                'growth_rate': {
                    'pessimistic': 0.10,
                    'neutral': 0.18,
                    'optimistic': 0.25
                }
            },
            'supply_chain': {
                'name': '供应链业务',
                'revenue_share': 0.10,
                'benchmark_ps': {
                    'pessimistic': 1.0,
                    'neutral': 2.0,
                    'optimistic': 3.5
                },
                'growth_rate': {
                    'pessimistic': 0.08,
                    'neutral': 0.15,
                    'optimistic': 0.25
                }
            },
            'franchise': {
                'name': '加盟授权',
                'revenue_share': 0.05,
                'benchmark_ps': {
                    'pessimistic': 2.0,
                    'neutral': 4.0,
                    'optimistic': 7.0
                },
                'growth_rate': {
                    'pessimistic': 0.05,
                    'neutral': 0.10,
                    'optimistic': 0.18
                }
            }
        }
    }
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
        'INTERNET_PLATFORM_SOTP',  # 使用增强的SOTP模型
        'DCF',
        'PE_Growth',
        'GMV_BASED',
        'RELATIVE_COMP'
    ],
    'Internet Platform': [
        'INTERNET_PLATFORM_SOTP',
        'DCF',
        'PE_Growth',
        'RELATIVE_COMP',
        'USER_BASED'
    ],
    'Local Services Platform': [
        'GMV_BASED',
        'DCF',
        'UNIT_ECONOMICS',
        'RELATIVE_COMP',
        'SOTP_SEGMENTS'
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

ENHANCED_INDUSTRY_PARAMS = {
    'Online Ride-hailing': {
        'pessimistic': {
            'growth_rate': 0.02,          # 更保守增长
            'discount_rate': 0.18,        # 提高风险溢价
            'terminal_growth': 0.015,     # 适度永续增长
            'target_ebitda_margin': 0.05, # 更保守利润率
            'years_to_profit': 7,         # 延长盈利时间
            'gmv_multiple': 0.08,         # 更保守倍数
            'take_rate': 0.15,
            'avg_order_value': 8,
            'contribution_margin': 0.04
        },
        'neutral': {
            'growth_rate': 0.06,          # 适度增长
            'discount_rate': 0.15,        # 提高折现率
            'terminal_growth': 0.015,     # 降低永续增长
            'target_ebitda_margin': 0.08, # 更保守利润率
            'years_to_profit': 5,
            'gmv_multiple': 0.15,         # 更保守倍数
            'take_rate': 0.18,
            'avg_order_value': 12,
            'contribution_margin': 0.10
        },
        'optimistic': {
            'growth_rate': 0.10,          # 限制最高增长
            'discount_rate': 0.12,        # 仍需12%折现率
            'terminal_growth': 0.02,       # 限制永续增长
            'target_ebitda_margin': 0.12, # 限制利润率上限
            'years_to_profit': 4,
            'gmv_multiple': 0.25,         # 限制倍数
            'take_rate': 0.22,
            'avg_order_value': 16,
            'contribution_margin': 0.15
        }
    },
    'E-commerce Platform': {
        'pessimistic': {
            'growth_rate': 0.03,          # 更保守
            'discount_rate': 0.16,        # 提高风险溢价
            'terminal_growth': 0.015,     # 适度永续增长
            'gmv_multiple': 0.08,         # 更保守倍数
            'take_rate': 0.14,
            'target_net_margin': 0.02     # 更保守利润率
        },
        'neutral': {
            'growth_rate': 0.07,          # 适度增长
            'discount_rate': 0.13,        # 提高折现率
            'terminal_growth': 0.015,     # 降低永续增长
            'gmv_multiple': 0.12,         # 更保守倍数
            'take_rate': 0.18,
            'target_net_margin': 0.05    # 更保守利润率
        },
        'optimistic': {
            'growth_rate': 0.12,          # 限制最高增长
            'discount_rate': 0.10,        # 仍需10%折现率
            'terminal_growth': 0.025,     # 限制永续增长
            'gmv_multiple': 0.20,         # 限制倍数
            'take_rate': 0.22,
            'target_net_margin': 0.08    # 限制利润率
        }
    },
    'Internet Platform': {
        'pessimistic': {
            'growth_rate': 0.04,          # 更保守增长
            'discount_rate': 0.16,        # 提高风险溢价
            'terminal_growth': 0.015,     # 适度永续增长
            'target_pe': 15,              # 更保守PE
            'target_ps': 2.0              # 大幅下调PS
        },
        'neutral': {
            'growth_rate': 0.08,          # 适度增长
            'discount_rate': 0.13,        # 提高折现率
            'terminal_growth': 0.015,     # 降低永续增长
            'target_pe': 20,              # 适度PE
            'target_ps': 3.0              # 大幅下调PS
        },
        'optimistic': {
            'growth_rate': 0.12,          # 限制最高增长
            'discount_rate': 0.10,        # 仍需10%折现率
            'terminal_growth': 0.025,     # 限制永续增长
            'target_pe': 28,              # 限制PE
            'target_ps': 4.5              # 限制PS
        }
    },
    'Local Services Platform': {
        'pessimistic': {
            'growth_rate': 0.09,          # ↑ from 0.08
            'discount_rate': 0.13,        # ↓ from 0.14
            'terminal_growth': 0.015,     # ↑ from 0.01
            'gmv_multiple': 0.14,         # ↑ from 0.12
            'take_rate': 0.19
        },
        'neutral': {
            'growth_rate': 0.13,
            'discount_rate': 0.10,        # ↓ from 0.11
            'terminal_growth': 0.02,
            'gmv_multiple': 0.20,         # ↑ from 0.18
            'take_rate': 0.23
        },
        'optimistic': {
            'growth_rate': 0.19,
            'discount_rate': 0.07,        # ↓ from 0.08
            'terminal_growth': 0.03,
            'gmv_multiple': 0.28,         # ↑ from 0.25
            'take_rate': 0.27
        }
    },
    'Gaming': {
        'pessimistic': {
            'growth_rate': 0.03,          # ↑ from 0.02
            'discount_rate': 0.13,        # ↓ from 0.14
            'terminal_growth': 0.01,      # ↑ from 0.005
            'arpu_growth': 0.02,
            'user_acquisition_cost': 15,  # ↓ from 16
            'ltv_multiple': 1.4           # ↑ from 1.2
        },
        'neutral': {
            'growth_rate': 0.07,
            'discount_rate': 0.10,        # ↓ from 0.11
            'terminal_growth': 0.02,
            'arpu_growth': 0.04,
            'user_acquisition_cost': 11,
            'ltv_multiple': 2.2
        },
        'optimistic': {
            'growth_rate': 0.13,
            'discount_rate': 0.07,        # ↓ from 0.08
            'terminal_growth': 0.035,
            'arpu_growth': 0.07,
            'user_acquisition_cost': 8,
            'ltv_multiple': 3.2
        }
    },
    'Biopharmaceuticals': {
        'pessimistic': {
            'growth_rate': 0.02,          # 更保守增长
            'discount_rate': 0.15,        # 提高风险溢价
            'terminal_growth': 0.01,
            'rnd_success_rate': 0.05,     # 降低成功率
            'peak_sales_multiple': 1.2,   # 更保守倍数
            'pipeline_discount_rate': 0.18 # 提高风险折扣
        },
        'neutral': {
            'growth_rate': 0.05,          # 适度增长
            'discount_rate': 0.12,        # 提高折现率
            'terminal_growth': 0.015,     # 降低永续增长
            'rnd_success_rate': 0.07,     # 降低成功率
            'peak_sales_multiple': 2.0,   # 更保守倍数
            'pipeline_discount_rate': 0.14 # 提高风险折扣
        },
        'optimistic': {
            'growth_rate': 0.10,          # 限制最高增长
            'discount_rate': 0.09,        # 仍需9%折现率
            'terminal_growth': 0.025,     # 限制永续增长
            'rnd_success_rate': 0.10,     # 限制成功率
            'peak_sales_multiple': 3.0,   # 限制倍数
            'pipeline_discount_rate': 0.11 # 提高风险折扣
        }
    },
    'New Energy': {
        'pessimistic': {
            'growth_rate': 0.07,          # ↑ from 0.06
            'discount_rate': 0.13,        # ↓ from 0.14
            'terminal_growth': 0.01,      # ↑ from 0.005
            'capacity_value_per_mw': 700,
            'capex_per_mw': 1300,
            'green_premium': 0.03
        },
        'neutral': {
            'growth_rate': 0.13,
            'discount_rate': 0.10,        # ↓ from 0.11
            'terminal_growth': 0.02,
            'capacity_value_per_mw': 1300,
            'capex_per_mw': 1000,
            'green_premium': 0.09
        },
        'optimistic': {
            'growth_rate': 0.22,
            'discount_rate': 0.07,        # ↓ from 0.08
            'terminal_growth': 0.035,
            'capacity_value_per_mw': 2200,
            'capex_per_mw': 800,
            'green_premium': 0.16
        }
    },
    'Real Estate': {
        'pessimistic': {
            'growth_rate': -0.03,         # ↑ from -0.05
            'discount_rate': 0.13,        # ↓ from 0.14
            'terminal_growth': 0.00,
            'nav_discount': 0.55,         # ↓ from 0.60 (折价减少)
            'target_yield': 0.10,         # ↓ from 0.12
            'rental_growth': -0.01
        },
        'neutral': {
            'growth_rate': 0.01,
            'discount_rate': 0.09,
            'terminal_growth': 0.01,
            'nav_discount': 0.35,
            'target_yield': 0.07,
            'rental_growth': 0.02
        },
        'optimistic': {
            'growth_rate': 0.05,
            'discount_rate': 0.06,
            'terminal_growth': 0.02,
            'nav_discount': 0.20,
            'target_yield': 0.04,
            'rental_growth': 0.04
        }
    },
    'Baijiu': {
        'pessimistic': {
            'growth_rate': 0.00,          # ↑ from -0.02
            'discount_rate': 0.12,        # ↓ from 0.13
            'terminal_growth': 0.00,
            'brand_premium': 0.05,
            'price_increase': 0.01,
            'volume_growth': -0.03
        },
        'neutral': {
            'growth_rate': 0.04,
            'discount_rate': 0.08,        # ↓ from 0.09
            'terminal_growth': 0.01,
            'brand_premium': 0.18,
            'price_increase': 0.04,
            'volume_growth': 0.02
        },
        'optimistic': {
            'growth_rate': 0.09,
            'discount_rate': 0.05,        # ↓ from 0.06
            'terminal_growth': 0.02,
            'brand_premium': 0.35,
            'price_increase': 0.07,
            'volume_growth': 0.05
        }
    },
    'Banking': {
        'pessimistic': {
            'growth_rate': -0.01,         # ↑ from -0.03
            'discount_rate': 0.12,        # ↓ from 0.13
            'terminal_growth': 0.00,
            'roe_target': 0.06,
            'cost_of_equity': 0.12,       # ↓ from 0.14
            'dividend_payout': 0.15
        },
        'neutral': {
            'growth_rate': 0.03,
            'discount_rate': 0.08,        # ↓ from 0.09
            'terminal_growth': 0.01,
            'roe_target': 0.09,
            'cost_of_equity': 0.09,
            'dividend_payout': 0.30
        },
        'optimistic': {
            'growth_rate': 0.07,
            'discount_rate': 0.05,        # ↓ from 0.06
            'terminal_growth': 0.02,
            'roe_target': 0.13,
            'cost_of_equity': 0.06,
            'dividend_payout': 0.45
        }
    },
    'Internet': {
        'pessimistic': {
            'growth_rate': 0.04,          # ↑ from 0.03
            'discount_rate': 0.14,        # ↓ from 0.15
            'terminal_growth': 0.01,      # ↑ from 0.005
            'user_growth': 0.02,
            'arpu_growth': 0.02,
            'target_net_margin': 0.07     # ↑ from 0.05
        },
        'neutral': {
            'growth_rate': 0.08,
            'discount_rate': 0.10,        # ↓ from 0.11
            'terminal_growth': 0.02,
            'user_growth': 0.06,
            'arpu_growth': 0.05,
            'target_net_margin': 0.14
        },
        'optimistic': {
            'growth_rate': 0.14,
            'discount_rate': 0.07,        # ↓ from 0.08
            'terminal_growth': 0.035,
            'user_growth': 0.11,
            'arpu_growth': 0.08,
            'target_net_margin': 0.22
        }
    },
    'Semiconductor': {
        'pessimistic': {
            'growth_rate': -0.10,         # ↑ from -0.15
            'discount_rate': 0.16,        # ↓ from 0.18
            'terminal_growth': 0.00,
            'target_pe': 10,              # ↑ from 8
            'target_ps': 1.5              # ↑ from 1.0
        },
        'neutral': {
            'growth_rate': 0.06,
            'discount_rate': 0.11,        # ↓ from 0.12
            'terminal_growth': 0.02,
            'target_pe': 18,
            'target_ps': 4.0              # ↑ from 3.0
        },
        'optimistic': {
            'growth_rate': 0.22,
            'discount_rate': 0.08,        # ↓ from 0.09
            'terminal_growth': 0.04,
            'target_pe': 28,
            'target_ps': 7.5              # ↑ from 6.0
        }
    },
    'default': {
        'pessimistic': {
            'growth_rate': 0.01,          # ↑ from 0.00
            'discount_rate': 0.13,        # ↓ from 0.14
            'terminal_growth': 0.01,      # ↑ from 0.005
            'target_pe': 10.0,            # ↑ from 8.0
            'target_ps': 1.0              # ↑ from 0.6 → 关键修复！
        },
        'neutral': {
            'growth_rate': 0.04,
            'discount_rate': 0.09,        # ↓ from 0.10
            'terminal_growth': 0.01,
            'target_pe': 14.0,
            'target_ps': 1.8              # ↑ from 1.2
        },
        'optimistic': {
            'growth_rate': 0.09,
            'discount_rate': 0.06,        # ↓ from 0.07
            'terminal_growth': 0.02,
            'target_pe': 20.0,
            'target_ps': 2.8              # ↑ from 2.0
        }
    }
}


INDUSTRY_MODEL_WEIGHTS = {
    'Online Ride-hailing': {
        'pessimistic': [0.25, 0.25, 0.20, 0.20, 0.10],  # PS↑ to 25%
        'neutral':     [0.25, 0.30, 0.20, 0.15, 0.10],
        'optimistic':  [0.20, 0.35, 0.20, 0.15, 0.10]   # PS↑ to 35%
    },
    'E-commerce Platform': {
        'pessimistic': [0.30, 0.30, 0.15, 0.15, 0.10],
        'neutral':     [0.25, 0.35, 0.15, 0.15, 0.10],
        'optimistic':  [0.20, 0.40, 0.15, 0.15, 0.10]
    },
    'Internet Platform': {
        'pessimistic': [0.25, 0.35, 0.15, 0.15, 0.10],
        'neutral':     [0.20, 0.40, 0.15, 0.15, 0.10],
        'optimistic':  [0.15, 0.45, 0.15, 0.15, 0.10]
    },
    'Local Services Platform': {
        'pessimistic': [0.25, 0.30, 0.15, 0.20, 0.10],
        'neutral':     [0.20, 0.35, 0.15, 0.20, 0.10],
        'optimistic':  [0.15, 0.40, 0.15, 0.20, 0.10]
    },
    'Gaming': {
        'pessimistic': [0.20, 0.20, 0.30, 0.20, 0.10],
        'neutral':     [0.15, 0.25, 0.30, 0.20, 0.10],
        'optimistic':  [0.10, 0.30, 0.30, 0.20, 0.10]
    },
    'Social Media': {
        'pessimistic': [0.20, 0.25, 0.25, 0.20, 0.10],
        'neutral':     [0.15, 0.30, 0.25, 0.20, 0.10],
        'optimistic':  [0.10, 0.35, 0.25, 0.20, 0.10]
    },
    'Biopharmaceuticals': {
        'pessimistic': [0.30, 0.15, 0.25, 0.20, 0.10],
        'neutral':     [0.25, 0.20, 0.25, 0.20, 0.10],
        'optimistic':  [0.20, 0.25, 0.25, 0.20, 0.10]
    },
    'New Energy': {
        'pessimistic': [0.30, 0.20, 0.20, 0.20, 0.10],
        'neutral':     [0.25, 0.25, 0.20, 0.20, 0.10],
        'optimistic':  [0.20, 0.30, 0.20, 0.20, 0.10]
    },
    'Real Estate': {
        'pessimistic': [0.35, 0.15, 0.20, 0.20, 0.10],  # PS > 0!
        'neutral':     [0.30, 0.20, 0.20, 0.20, 0.10],
        'optimistic':  [0.25, 0.25, 0.20, 0.20, 0.10]
    },
    'Baijiu': {
        'pessimistic': [0.25, 0.15, 0.35, 0.15, 0.10],
        'neutral':     [0.20, 0.20, 0.35, 0.15, 0.10],
        'optimistic':  [0.15, 0.25, 0.35, 0.15, 0.10]
    },
    'Banking': {
        'pessimistic': [0.20, 0.10, 0.35, 0.25, 0.10],
        'neutral':     [0.15, 0.15, 0.35, 0.25, 0.10],
        'optimistic':  [0.10, 0.20, 0.35, 0.25, 0.10]
    },
    'Semiconductor': {
        'pessimistic': [0.25, 0.25, 0.25, 0.15, 0.10],
        'neutral':     [0.20, 0.30, 0.25, 0.15, 0.10],
        'optimistic':  [0.15, 0.35, 0.25, 0.15, 0.10]
    },
    'Internet': {
        'pessimistic': [0.25, 0.30, 0.20, 0.15, 0.10],
        'neutral':     [0.20, 0.35, 0.20, 0.15, 0.10],
        'optimistic':  [0.15, 0.40, 0.20, 0.15, 0.10]
    },
    'default': {
        'pessimistic': [0.30, 0.20, 0.25, 0.15, 0.10],  # PS ≥ 20%
        'neutral':     [0.25, 0.25, 0.25, 0.15, 0.10],
        'optimistic':  [0.20, 0.30, 0.25, 0.15, 0.10]
    }
}

# ==============================
# 行业专用估值模型类
# ==============================

class IndustrySpecificValuation:
    """行业专用估值模型实现 - 集成Phase 2优化功能"""

    def __init__(self):
        self.industry_benchmarks = IndustryValuationModels()
        self.macro_adjuster = MacroEconomicAdjustments()
        self.risk_adjuster = RiskAdjustments()
        
        # Phase 2 新增组件
        self.lifecycle_analyzer = IndustryLifecycleAnalyzer()
        self.competition_analyzer = CompetitivePressureAnalyzer()
        self.dynamic_adjuster = DynamicParameterAdjuster()
        self.growth_optimizer = GrowthDecayOptimizer()

    def apply_macro_adjustments(self, iv_per_share: float, sector: str, scenario: str,
                                business_model: str = '', symbol: str = '', 
                                info: Dict = None, market_data: Dict = None) -> float:
        """应用宏观经济调整 + 风险调整 + Phase 2优化"""
        # 1. 宏观经济调整
        macro_factor = self.macro_adjuster.get_macro_adjustment_factor(sector, business_model, scenario)
        adjusted_value = iv_per_share * macro_factor
        
        # 2. 风险调整
        risk_assessment = self.risk_adjuster.assess_company_risk(symbol, sector)
        risk_factor = self.risk_adjuster.calculate_risk_adjustment(
            risk_assessment['market_risk'],
            risk_assessment['regulatory_risk'],
            risk_assessment['competitive_risk']
        )
        adjusted_value *= risk_factor
        
        # 3. Phase 2: 行业生命周期调整
        lifecycle_info = self.lifecycle_analyzer.assess_lifecycle_stage(
            sector, info.get('industry', '') if info else '', symbol
        )
        lifecycle_adjustment = lifecycle_info['growth_adjustment']
        
        # 4. Phase 2: 竞争压力调整
        competition_info = self.competition_analyzer.assess_competitive_pressure(sector, symbol)
        competition_adjustment = competition_info['competition_factor']
        
        # 5. 综合调整
        final_value = adjusted_value * lifecycle_adjustment * competition_adjustment
        
        # 输出调整信息（调试用）
        print(f"    🔧 Phase 2调整应用:")
        print(f"       生命周期: {lifecycle_info['stage']} (调整×{lifecycle_adjustment:.3f})")
        print(f"       竞争压力: {competition_info['competition_factor']:.3f}")
        print(f"       综合调整: ×{lifecycle_adjustment * competition_adjustment:.3f}")
        
        return final_value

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

            # 根据场景大幅调整倍数
            if scenario == 'pessimistic':
                gmv_multiple *= 0.6  # 悲观场景打6折
            elif scenario == 'optimistic':
                gmv_multiple *= 1.3  # 乐观场景增加30%

            # 基于增长阶段调整
            growth_rate = info.get('revenueGrowth', sector_params.get('growth_rate', 0.14))
            if growth_rate > 0.20:
                gmv_multiple *= 1.1
            elif growth_rate < 0.05:
                gmv_multiple *= 0.7

            # 地区调整（特别对中国公司）
            symbol = ticker.ticker
            if symbol in ['DIDIY', 'BABA', 'PDD'] or '.HK' in symbol or '.SS' in symbol or '.SZ' in symbol:
                if scenario == 'pessimistic':
                    gmv_multiple *= 0.5  # 更大折价
                elif scenario == 'neutral':
                    gmv_multiple *= 0.7
                else:
                    gmv_multiple *= 0.85  # 乐观场景也折价

            # 计算企业价值
            estimated_gmv = revenue / take_rate if take_rate > 0 else 0
            enterprise_value = estimated_gmv * gmv_multiple

            # 转换为股权价值
            net_debt = info.get('totalDebt', 0) - info.get('totalCash', 0)
            equity_value = enterprise_value - net_debt

            shares = info.get('sharesOutstanding', 1)
            iv_per_share = equity_value / shares if shares > 0 else 0

        # 应用宏观调整 + 风险调整
            sector_name = 'E-commerce Platform' if 'commerce' in str(
                info.get('sector', '')).lower() else 'Online Ride-hailing'
            iv_per_share = self.apply_macro_adjustments(iv_per_share, sector_name, scenario, '', ticker.ticker)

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

            # 根据场景大幅调整
            if scenario == 'pessimistic':
                revenue_growth *= 0.5
                discount_rate *= 1.25
                terminal_growth = 0.005
                years_to_profit += 3
                target_ebitda_margin *= 0.7
            elif scenario == 'optimistic':
                revenue_growth = min(revenue_growth * 1.3, 0.25)
                discount_rate *= 0.85
                terminal_growth = min(terminal_growth * 1.3, 0.045)
                years_to_profit = max(years_to_profit - 2, 2)
                target_ebitda_margin *= 1.2

            current_ebitda_margin = info.get('ebitdaMargins', -0.05) or -0.05

            # 构建5年预测
            forecast_years = 5
            cash_flows = []
            current_revenue = revenue

            for year in range(1, forecast_years + 1):
                # 收入增长（逐渐放缓）
                if scenario == 'pessimistic':
                    decay_factor = max(0.3, 1 - (year - 1) / 6)  # 快速衰减
                elif scenario == 'optimistic':
                    decay_factor = max(0.7, 1 - (year - 1) / 12)  # 缓慢衰减
                else:
                    decay_factor = max(0.5, 1 - (year - 1) / 10)  # 中等衰减

                current_revenue *= (1 + revenue_growth * decay_factor)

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

            # 应用宏观调整
            sector_name = 'Online Ride-hailing'  # 假设是网约车
            iv_per_share = self.apply_macro_adjustments(iv_per_share, sector_name, scenario)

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
        """分部加总估值（SOTP）- 使用INTERNET_PLATFORM_MAPPING进行精确分部估值"""
        try:
            # 获取股票代码
            symbol = info.get('symbol', '')
            
            # 检查是否有详细的分部映射
            if symbol in INTERNET_PLATFORM_MAPPING:
                return self._calculate_sotp_with_mapping(symbol, info, sector, scenario)
            
            # 否则使用原有的简化分部逻辑
            return self._calculate_sotp_simple(info, sector, scenario)
            
        except Exception as e:
            print(f"SOTP估值失败: {e}")
            return 0, {}
    
    def _calculate_sotp_with_mapping(self, symbol: str, info: Dict, sector: str, scenario: str = 'neutral') -> Tuple[float, Dict[str, Any]]:
        """使用详细的分部映射进行SOTP估值"""
        try:
            # 获取公司详细信息
            revenue = info.get('totalRevenue', 0)
            shares = info.get('sharesOutstanding', 1)
            net_debt = info.get('totalDebt', 0) - info.get('totalCash', 0)
            
            if revenue <= 0 or shares <= 0:
                return 0, {}
            
            # 获取货币转换（如需要）
            financial_currency = info.get('financialCurrency', 'USD')
            currency = info.get('currency', 'USD')
            
            # 处理中国公司货币转换
            if financial_currency == 'CNY' and currency == 'USD':
                revenue_usd = revenue * 0.14  # CNY to USD
                net_debt_usd = net_debt * 0.14
            else:
                revenue_usd = revenue
                net_debt_usd = net_debt
            
            # 获取分部映射
            company_mapping = INTERNET_PLATFORM_MAPPING[symbol]
            business_segments = company_mapping.get('business_segments', {})
            
            # 计算每个分部
            total_ev = 0
            segment_details = {}
            
            for seg_key, seg_info in business_segments.items():
                seg_name = seg_info.get('name', seg_key)
                revenue_share = seg_info.get('revenue_share', 0)
                benchmark_ps = seg_info.get('benchmark_ps', {})
                growth_rate = seg_info.get('growth_rate', {})
                
                # 获取该场景的PS倍数
                ps_multiple = benchmark_ps.get(scenario, benchmark_ps.get('neutral', 2.0))
                
                # 计算分部收入和价值
                seg_revenue = revenue_usd * revenue_share
                seg_ev = seg_revenue * ps_multiple
                
                # 累加到总EV
                total_ev += seg_ev
                
                # 记录分部详情
                segment_details[seg_key] = {
                    'name': seg_name,
                    'revenue_share': revenue_share,
                    'revenue': seg_revenue,
                    'ps_multiple': ps_multiple,
                    'ev_contribution': seg_ev,
                    'growth_rate': growth_rate.get(scenario, growth_rate.get('neutral', 0.05))
                }
            
            # 扣除净债务
            equity_value = total_ev - net_debt_usd
            
            # 计算每股价值
            iv_per_share = equity_value / shares if shares > 0 else 0
            
            return iv_per_share, {
                'method': 'SOTP_SEGMENTS',
                'scenario': scenario,
                'total_ev': total_ev,
                'net_debt': net_debt_usd,
                'equity_value': equity_value,
                'shares': shares,
                'segments': segment_details,
                'implied_ps': total_ev / revenue_usd if revenue_usd > 0 else 0,
                'source': 'INTERNET_PLATFORM_MAPPING'
            }
            
        except Exception as e:
            print(f"SOTP详细分部估值失败: {e}")
            return 0, {}
    
    def _calculate_sotp_simple(self, info: Dict, sector: str, scenario: str = 'neutral') -> Tuple[float, Dict[str, Any]]:
        """简化的SOTP估值（用于没有详细映射的公司）"""
        try:
            revenue = info.get('totalRevenue', 0)
            shares = info.get('sharesOutstanding', 1)

            if revenue <= 0 or shares <= 0:
                return 0, {}

            # 根据不同行业定义业务分部
            if sector == 'Online Ride-hailing':
                base_multiple = 1.8
                if scenario == 'pessimistic':
                    base_multiple = 1.2  # 降低
                elif scenario == 'optimistic':
                    base_multiple = 2.5  # 提高

                segments = {
                    'core_mobility': {'revenue_share': 0.7, 'ps_multiple': base_multiple},
                    'delivery': {'revenue_share': 0.2, 'ps_multiple': base_multiple * 0.7},
                    'other_services': {'revenue_share': 0.1, 'ps_multiple': base_multiple * 1.1}
                }
            elif sector == 'E-commerce Platform':
                base_multiple = 2.0
                if scenario == 'pessimistic':
                    base_multiple = 1.2  # 降低
                elif scenario == 'optimistic':
                    base_multiple = 3.0  # 提高

                segments = {
                    'marketplace': {'revenue_share': 0.6, 'ps_multiple': base_multiple},
                    'cloud_services': {'revenue_share': 0.2, 'ps_multiple': base_multiple * 3.0},
                    'logistics': {'revenue_share': 0.1, 'ps_multiple': base_multiple * 0.5},
                    'others': {'revenue_share': 0.1, 'ps_multiple': base_multiple * 0.75}
                }
            elif sector == 'Gaming':
                base_multiple = 3.0
                if scenario == 'pessimistic':
                    base_multiple = 1.8  # 降低
                elif scenario == 'optimistic':
                    base_multiple = 4.5  # 提高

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
                    base_multiple = 0.8  # 降低
                elif scenario == 'optimistic':
                    base_multiple = 2.5  # 提高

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

            # 应用宏观调整
            iv_per_share = self.apply_macro_adjustments(iv_per_share, sector, scenario)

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
            Tuple[float, Dict[str, Any]]:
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

            # 根据场景大幅调整
            if scenario == 'pessimistic':
                avg_order_value *= 0.8  # 降低
                take_rate *= 0.8
                contribution_margin *= 0.6
                value_per_order_multiple = 8  # 大幅降低
            elif scenario == 'optimistic':
                avg_order_value *= 1.2  # 提高
                take_rate *= 1.2
                contribution_margin *= 1.4
                value_per_order_multiple = 25  # 大幅提高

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

            # 应用宏观调整
            sector_name = 'Online Ride-hailing'
            iv_per_share = self.apply_macro_adjustments(iv_per_share, sector_name, scenario)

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
                    target_ps = 0.8  # 降低
                elif scenario == 'optimistic':
                    target_ps = 2.5  # 提高

            # 基于增长调整
            growth_rate = info.get('revenueGrowth', 0)
            if growth_rate > 0.20:
                if scenario == 'pessimistic':
                    target_ps *= 1.1
                elif scenario == 'neutral':
                    target_ps *= 1.3
                else:
                    target_ps *= 1.5
            elif growth_rate > 0.10:
                if scenario == 'pessimistic':
                    target_ps *= 1.0
                elif scenario == 'neutral':
                    target_ps *= 1.1
                else:
                    target_ps *= 1.3

            # 基于盈利能力调整
            profit_margin = info.get('profitMargins', 0)
            if profit_margin > 0.10:
                if scenario == 'pessimistic':
                    target_ps *= 1.1
                elif scenario == 'neutral':
                    target_ps *= 1.2
                else:
                    target_ps *= 1.3
            elif profit_margin < 0:
                if scenario == 'pessimistic':
                    target_ps *= 0.7
                elif scenario == 'neutral':
                    target_ps *= 0.8
                else:
                    target_ps *= 0.9

            # 计算估值
            target_market_cap = revenue * target_ps
            iv_per_share = target_market_cap / shares

            # 应用宏观调整
            iv_per_share = self.apply_macro_adjustments(iv_per_share, sector, scenario)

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

            # 根据场景大幅调整
            if scenario == 'pessimistic':
                arpu *= 0.7  # 降低
                value_per_user = 50  # 大幅降低
            elif scenario == 'optimistic':
                arpu *= 1.3  # 提高
                value_per_user = 160  # 大幅提高

            # 估计用户数
            estimated_users = revenue / arpu if arpu > 0 else 0

            # 计算用户总价值
            total_user_value = estimated_users * value_per_user

            # 转换为每股价值
            shares = info.get('sharesOutstanding', 1)
            iv_per_share = total_user_value / shares if shares > 0 else 0

            # 应用宏观调整
            sector_name = 'Gaming' if 'game' in str(info.get('industry', '')).lower() else 'Internet'
            iv_per_share = self.apply_macro_adjustments(iv_per_share, sector_name, scenario)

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

    # ====== 新增：互联网平台综合估值模型 ======

    def calculate_internet_platform_valuation(self, ticker, info: Dict, sector: str,
                                              scenario: str = 'neutral') -> Tuple[float, Dict[str, Any]]:
        """互联网平台公司综合估值模型（SOTP + DCF + 相对估值）"""
        try:
            symbol = ticker.ticker
            current_price = info.get('regularMarketPrice', 0)
            shares = info.get('sharesOutstanding', 1)
            total_revenue = info.get('totalRevenue', 0)

            if total_revenue <= 0 or shares <= 0:
                return 0, {}

            # 检查是否有详细的分部信息
            if symbol in INTERNET_PLATFORM_MAPPING:
                # 使用详细SOTP模型
                return self._calculate_detailed_sotp_valuation(symbol, info, scenario)
            else:
                # 使用通用互联网估值模型
                return self._calculate_general_internet_valuation(ticker, info, sector, scenario)

        except Exception as e:
            print(f"互联网平台估值失败 {symbol}: {e}")
            return 0, {}

    def _calculate_detailed_sotp_valuation(self, symbol: str, info: Dict,
                                           scenario: str = 'neutral') -> Tuple[float, Dict[str, Any]]:
        """详细的SOTP估值"""
        try:
            total_revenue = info.get('totalRevenue', 0)
            shares = info.get('sharesOutstanding', 1)
            net_debt = info.get('totalDebt', 0) - info.get('totalCash', 0)

            platform_info = INTERNET_PLATFORM_MAPPING.get(symbol)
            if not platform_info:
                return 0, {}

            segment_details = {}
            total_ev = 0

            # 计算各业务分部价值
            for segment_id, segment_data in platform_info['business_segments'].items():
                segment_revenue = total_revenue * segment_data['revenue_share']
                segment_ps = segment_data['benchmark_ps'][scenario]

                # 调整因子
                adjustment_factors = []

                # 增长调整
                growth_rate = segment_data['growth_rate'][scenario]
                if growth_rate > 0.20:
                    adjustment_factors.append(1.2)
                elif growth_rate > 0.10:
                    adjustment_factors.append(1.1)
                elif growth_rate < 0.05:
                    adjustment_factors.append(0.9)

                # 盈利能力调整（如果有数据）
                profit_margin = info.get('profitMargins', 0)
                if profit_margin > 0.15:
                    adjustment_factors.append(1.1)
                elif profit_margin < 0.05:
                    adjustment_factors.append(0.95)

                # 应用调整因子
                adjusted_ps = segment_ps
                for factor in adjustment_factors:
                    adjusted_ps *= factor

                # 公司特定调整
                company_factors = platform_info.get('company_specific_factors', {})
                for factor_name, factor_value in company_factors.items():
                    adjusted_ps *= factor_value

                # 计算分部企业价值
                segment_ev = segment_revenue * adjusted_ps

                segment_details[segment_data['name']] = {
                    'revenue': segment_revenue,
                    'revenue_share': segment_data['revenue_share'],
                    'base_ps': segment_ps,
                    'adjusted_ps': adjusted_ps,
                    'growth_rate': growth_rate,
                    'segment_ev': segment_ev
                }

                total_ev += segment_ev

            # 转换为股权价值
            equity_value = total_ev - net_debt
            iv_per_share = equity_value / shares if shares > 0 else 0

            # 应用宏观调整
            iv_per_share = self.apply_macro_adjustments(iv_per_share, 'E-commerce Platform', scenario)

            # 添加交叉验证（与DCF比较）
            from IndustryEnhancedStockAnalyzer import IndustryEnhancedStockAnalyzer
            analyzer = IndustryEnhancedStockAnalyzer()
            dcf_valuation = analyzer._validate_with_dcf(info, scenario)
            if dcf_valuation > 0:
                # 加权平均：SOTP占70%，DCF占30%
                final_valuation = iv_per_share * 0.7 + dcf_valuation * 0.3
                print(
                    f"  💡 {symbol} SOTP估值交叉验证: SOTP=${iv_per_share:.2f}, DCF=${dcf_valuation:.2f}, 综合=${final_valuation:.2f}")
                iv_per_share = final_valuation

            return iv_per_share, {
                'method': 'DETAILED_SOTP',
                'scenario': scenario,
                'total_ev': total_ev,
                'implied_ps': total_ev / total_revenue if total_revenue > 0 else 0,
                'segments': segment_details,
                'cross_validation': dcf_valuation > 0
            }

        except Exception as e:
            print(f"详细SOTP估值失败 {symbol}: {e}")
            return 0, {}

    def _calculate_general_internet_valuation(self, ticker, info: Dict, sector: str,
                                              scenario: str = 'neutral') -> Tuple[float, Dict[str, Any]]:
        """通用互联网公司估值"""
        try:
            # 使用多种方法加权平均
            valuations = []
            weights = []
            method_details = {}

            # 1. DCF方法（35%权重）
            fcf = IndustryEnhancedStockAnalyzer().calculate_free_cash_flow(ticker, info)
            if fcf > 0:
                # 获取增长率和折现率
                sector_params_all = ENHANCED_INDUSTRY_PARAMS.get('Internet', ENHANCED_INDUSTRY_PARAMS['default'])
                sector_params = sector_params_all.get(scenario, sector_params_all['neutral'])

                dcf_iv = IndustryEnhancedStockAnalyzer().calculate_dcf_iv(
                    fcf,
                    sector_params.get('growth_rate', 0.08),
                    sector_params.get('discount_rate', 0.12),
                    sector_params.get('terminal_growth', 0.02),
                    scenario=scenario,
                    sector=sector
                )
                if dcf_iv > 0:
                    valuations.append(dcf_iv)
                    weights.append(0.35)
                    method_details['dcf'] = dcf_iv

            # 2. PE增长方法（30%权重）
            eps = info.get('trailingEps', 0)
            if eps > 0:
                pe_growth_iv = IndustryEnhancedStockAnalyzer().calculate_pe_growth_iv(
                    eps,
                    sector_params.get('growth_rate', 0.08),
                    scenario=scenario,
                    sector=sector
                )
                if pe_growth_iv > 0:
                    valuations.append(pe_growth_iv)
                    weights.append(0.30)
                    method_details['pe_growth'] = pe_growth_iv

            # 3. 相对估值方法（25%权重）
            relative_iv, rel_details = self.calculate_relative_valuation(
                ticker, info, sector, scenario
            )
            if relative_iv > 0:
                valuations.append(relative_iv)
                weights.append(0.25)
                method_details['relative'] = relative_iv

            # 4. PS增长方法（10%权重 - 降低权重）
            revenue_per_share = info.get('totalRevenue', 0) / info.get('sharesOutstanding', 1)
            ps = info.get('priceToSalesTrailing12Months', 0)
            if ps <= 0:
                ps = IndustryEnhancedStockAnalyzer().calculate_ps_ratio(info)

            ps_growth_iv = IndustryEnhancedStockAnalyzer().calculate_ps_growth_iv(
                revenue_per_share, ps,
                sector_params.get('growth_rate', 0.08),
                sector_params.get('discount_rate', 0.12),
                scenario=scenario,
                sector=sector
            )
            if ps_growth_iv > 0:
                valuations.append(ps_growth_iv)
                weights.append(0.10)
                method_details['ps_growth'] = ps_growth_iv

            # 计算加权平均
            if valuations and weights:
                # 归一化权重
                total_weight = sum(weights)
                normalized_weights = [w / total_weight for w in weights]

                weighted_iv = sum(v * w for v, w in zip(valuations, normalized_weights))

                # 应用宏观调整
                weighted_iv = self.apply_macro_adjustments(weighted_iv, sector, scenario)

                return weighted_iv, {
                    'method': 'GENERAL_INTERNET_MULTI',
                    'scenario': scenario,
                    'weighted_average': weighted_iv,
                    'component_valuations': method_details,
                    'weights': normalized_weights
                }
            else:
                # 回退到简单方法
                return self._calculate_fallback_valuation(ticker, info, scenario)

        except Exception as e:
            print(f"通用互联网估值失败: {e}")
            return 0, {}

    def _calculate_fallback_valuation(self, ticker, info: Dict, scenario: str) -> Tuple[float, Dict[str, Any]]:
        """回退估值方法"""
        try:
            revenue = info.get('totalRevenue', 0)
            shares = info.get('sharesOutstanding', 1)

            if revenue <= 0 or shares <= 0:
                return 0, {}

            # 简单PS估值
            target_ps = 1.5
            if scenario == 'pessimistic':
                target_ps = 0.8
            elif scenario == 'optimistic':
                target_ps = 2.5

            target_market_cap = revenue * target_ps
            iv_per_share = target_market_cap / shares

            return iv_per_share, {
                'method': 'FALLBACK_PS',
                'scenario': scenario,
                'target_ps': target_ps
            }
        except:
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
                iv *= 0.7  # 大幅折价
            elif scenario == 'optimistic':
                iv *= 1.3  # 大幅溢价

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
# 核心分析类（考虑宏观背景） - 添加全局discount rate控制
# ==============================

class IndustryEnhancedStockAnalyzer:

    def __init__(self):
        self.industry_valuation = IndustrySpecificValuation()
        self.analyst_consensus = EnhancedAnalystConsensus()
        self.industry_models = INDUSTRY_SPECIFIC_MODELS
        self.model_weights = INDUSTRY_MODEL_WEIGHTS
        self.industry_params = self._get_adjusted_industry_params()  # 应用全局调整
        self.cyclicality_classifier = CyclicalityClassifier()
        self.cycle_analyzer = CyclePositionAnalyzer()
        self.macro_adjuster = MacroEconomicAdjustments()
        self.risk_adjuster = RiskAdjustments()
        
        # Phase 2 新增组件
        self.lifecycle_analyzer = IndustryLifecycleAnalyzer()
        self.competition_analyzer = CompetitivePressureAnalyzer()
        self.growth_optimizer = GrowthDecayOptimizer()
        self.pyramid_strategy = PyramidStrategy()

    def _get_adjusted_industry_params(self):
        """获取经过全局调整的行业参数"""
        global_adjustment = Config.GLOBAL_DISCOUNT_RATE_ADJUSTMENT

        if global_adjustment <= 0:
            return ENHANCED_INDUSTRY_PARAMS

        # 深度复制原始参数
        adjusted_params = copy.deepcopy(ENHANCED_INDUSTRY_PARAMS)

        # 对所有行业的折现率进行全局调整
        for sector, scenarios in adjusted_params.items():
            for scenario, params in scenarios.items():
                if 'discount_rate' in params:
                    # 调高折现率：乘以 (1 + 调整比例)
                    params['discount_rate'] *= (1 + global_adjustment)

                    # 对特定模型中的折现率也进行调整
                    if 'pipeline_discount_rate' in params:
                        params['pipeline_discount_rate'] *= (1 + global_adjustment)
                    if 'cost_of_equity' in params:
                        params['cost_of_equity'] *= (1 + global_adjustment)

        print(f"[OK] Applied global discount rate adjustment: +{global_adjustment * 100:.0f}%")
        print(
            f"   调整前示例 - 网约车中性场景折现率: {ENHANCED_INDUSTRY_PARAMS['Online Ride-hailing']['neutral']['discount_rate']:.3f}")
        print(
            f"   调整后示例 - 网约车中性场景折现率: {adjusted_params['Online Ride-hailing']['neutral']['discount_rate']:.3f}")

        return adjusted_params

    # ========== 基础估值模型（完整实现） ==========

    def calculate_dcf_iv(self, fcf, growth_rate, discount_rate, terminal_growth, years=5, scenario='neutral',
                         cyclicality_info=None, cycle_position=None, sector='', symbol: str = ''):
        """标准DCF模型（考虑宏观背景）"""
        if fcf <= 0 or discount_rate <= terminal_growth:
            return 0

        # 应用全局折现率调整
        discount_rate = self._apply_global_discount_adjustment(discount_rate)

        # 根据场景大幅调整参数
        if scenario == 'pessimistic':
            growth_rate *= 0.5  # 大幅降低增长率
            discount_rate = max(discount_rate * 1.25, 0.3)  # 提高折现率
            terminal_growth = 0.005  # 极低永续增长
            years = 3  # 缩短预测期
        elif scenario == 'neutral':
            growth_rate *= 0.85
            discount_rate = discount_rate * 1.05
            terminal_growth = terminal_growth * 0.9
            years = 5
        elif scenario == 'optimistic':
            growth_rate = min(growth_rate * 1.2, 0.25)  # 提高但设上限
            discount_rate = max(discount_rate * 0.85, 0.16)  # 降低折现率
            terminal_growth = min(terminal_growth * 1.2, 0.03)  # 提高永续增长
            years = 7  # 延长预测期

        # 宏观调整因子
        macro_factor = self.macro_adjuster.get_macro_adjustment_factor(sector, '', scenario)
        growth_rate *= macro_factor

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

        # Phase 2: 使用增强的增长衰减函数
        print(f"    📈 Phase 2增长衰减分析 (行业: {sector})")
        
        # 使用优化的增长衰减
        growth_rates = self.growth_optimizer.calculate_growth_decay(
            adjusted_growth_rate, years, sector, scenario
        )
        
        pv = 0.0
        current_fcf = fcf
        
        for i in range(1, years + 1):
            year_growth = growth_rates[i-1]  # 获取对应年份的增长率
            current_fcf *= (1 + year_growth)
            pv += current_fcf / ((1 + adjusted_discount_rate) ** i)
            
            if i <= 5:  # 只显示前5年
                print(f"       Year {i}: 增长率={year_growth:.1%}, FCF={current_fcf:,.0f}")

        # 计算终值
        terminal_value = current_fcf * (1 + terminal_growth) / (adjusted_discount_rate - terminal_growth)
        pv += terminal_value / ((1 + adjusted_discount_rate) ** years)
        
        # 输出Phase 2分析摘要
        final_growth_rate = growth_rates[-1] if growth_rates else adjusted_growth_rate
        print(f"    📊 DCF Phase 2摘要:")
        print(f"       初始增长率: {adjusted_growth_rate:.1%}")
        print(f"       终期增长率: {final_growth_rate:.1%}")
        print(f"       增长衰减比: {final_growth_rate/adjusted_growth_rate:.3f}")
        print(f"       预测期数: {years}年")

        return pv

    def calculate_ddm_iv(self, dividend, dividend_growth, discount_rate, scenario='neutral'):
        """股息折现模型（根据场景调整）"""
        if dividend <= 0 or discount_rate <= dividend_growth:
            return 0

        # 应用全局折现率调整
        discount_rate = self._apply_global_discount_adjustment(discount_rate)

        # 根据场景调整
        if scenario == 'pessimistic':
            dividend_growth *= 0.6  # 大幅降低
            discount_rate *= 1.2
        elif scenario == 'optimistic':
            dividend_growth *= 1.4  # 大幅提高
            discount_rate *= 0.8

        return dividend * (1 + dividend_growth) / (discount_rate - dividend_growth)

    def calculate_pb_roe_iv(self, book_value_per_share, roe, required_return, scenario='neutral'):
        """PB-ROE模型（根据场景调整）"""
        if book_value_per_share <= 0 or roe <= 0 or required_return <= 0:
            return np.nan

        # 应用全局折现率调整
        required_return = self._apply_global_discount_adjustment(required_return)

        # 根据场景调整
        if scenario == 'pessimistic':
            roe *= 0.8  # 大幅降低
            required_return *= 1.2
        elif scenario == 'optimistic':
            roe *= 1.2  # 大幅提高
            required_return *= 0.8

        justified_pb = roe / required_return
        return book_value_per_share * justified_pb

    def calculate_pe_growth_iv(self, eps, growth_rate, years=5, scenario='neutral',
                               cyclicality_info=None, cycle_position=None, sector=''):
        """PE增长模型（考虑周期性）"""
        if eps <= 0 or growth_rate < -0.5:
            return 0

        # 根据场景调整
        if scenario == 'pessimistic':
            growth_rate *= 0.6
            years = 3
        elif scenario == 'optimistic':
            growth_rate = min(growth_rate * 1.3, 0.25)
            years = 7

        # 宏观调整因子
        macro_factor = self.macro_adjuster.get_macro_adjustment_factor(sector, '', scenario)
        growth_rate *= macro_factor

        # 调整增长率（考虑周期性）
        adjusted_growth_rate = self._adjust_growth_for_cycle(
            growth_rate, cyclicality_info, cycle_position, scenario
        )

        # 根据场景和周期性调整PE倍数
        if scenario == 'pessimistic':
            reasonable_pe = max(4, min(12, adjusted_growth_rate * 40))
        elif scenario == 'optimistic':
            reasonable_pe = max(15, min(45, adjusted_growth_rate * 180))
        else:
            if cyclicality_info and cyclicality_info.get('strength', 0) >= 2:
                # 周期性行业PE调整
                phase = cycle_position.get('phase', 'neutral') if cycle_position else 'neutral'

                if phase == 'peak':
                    reasonable_pe = max(6, min(15, adjusted_growth_rate * 50))
                elif phase == 'trough':
                    reasonable_pe = max(10, min(30, adjusted_growth_rate * 100))
                else:
                    reasonable_pe = max(8, min(25, adjusted_growth_rate * 80))
            else:
                # 非周期行业
                reasonable_pe = max(8, min(30, adjusted_growth_rate * 100))

        adjusted_growth_rate = min(adjusted_growth_rate, 0.25)

        future_eps = eps * ((1 + adjusted_growth_rate) ** years)
        future_price = future_eps * reasonable_pe

        # 折现率
        if scenario == 'pessimistic':
            discount_rate = max(adjusted_growth_rate + 0.06, 0.24)
        elif scenario == 'optimistic':
            discount_rate = max(adjusted_growth_rate + 0.02, 0.14)
        else:
            discount_rate = max(adjusted_growth_rate + 0.04, 0.18)

        # 应用全局折现率调整
        discount_rate = self._apply_global_discount_adjustment(discount_rate)

        return future_price / ((1 + discount_rate) ** years)

    def calculate_ps_growth_iv(self, revenue_per_share: float, current_ps: float,
                               growth_rate: float, discount_rate: float, years: int = 5,
                               scenario: str = 'neutral', sector: str = '') -> float:
        """PS增长模型 - 确保场景差异化"""
        if revenue_per_share <= 0:
            return 0.0

        # 应用全局折现率调整
        discount_rate = self._apply_global_discount_adjustment(discount_rate)

        # ====== 修改：确保不同场景有明显差异 ======
        # 不同场景使用完全不同的参数
        scenario_params = {
            'pessimistic': {
                'target_ps_multiplier': 0.6,  # 悲观场景PS倍数
                'growth_decay_factor': 0.3,  # 增长衰减快
                'discount_rate_multiplier': 1.3,
                'terminal_growth_multiplier': 0.3
            },
            'neutral': {
                'target_ps_multiplier': 1.0,
                'growth_decay_factor': 0.5,
                'discount_rate_multiplier': 1.1,
                'terminal_growth_multiplier': 0.6
            },
            'optimistic': {
                'target_ps_multiplier': 1.5,
                'growth_decay_factor': 0.7,
                'discount_rate_multiplier': 0.9,
                'terminal_growth_multiplier': 1.0
            }
        }

        params = scenario_params.get(scenario, scenario_params['neutral'])

        # 基础目标PS（基于行业）
        base_ps_targets = {
            'Real Estate': 0.5,
            'Banking': 0.8,
            'Online Ride-hailing': 1.2,
            'E-commerce Platform': 1.5,
            'Internet Platform': 2.0,
            'Gaming': 1.8,
            'Semiconductor': 1.5,
            'Biopharmaceuticals': 2.5,
            'New Energy': 1.2,
            'default': 1.0
        }

        base_target_ps = base_ps_targets.get(sector, base_ps_targets['default'])

        # 应用场景差异化
        target_ps = base_target_ps * params['target_ps_multiplier']
        discount_rate *= params['discount_rate_multiplier']

        # 确保折现率有足够差异
        if scenario == 'pessimistic':
            discount_rate = max(discount_rate, 0.15)
        elif scenario == 'optimistic':
            discount_rate = min(discount_rate, 0.10)

        # 计算收入现值
        revenue_pv = 0
        current_rev = revenue_per_share

        for i in range(1, years + 1):
            # 应用场景差异化的增长衰减
            decay_factor = max(params['growth_decay_factor'], 1 - (i - 1) / 10)
            year_growth = growth_rate * decay_factor
            current_rev *= (1 + year_growth)
            revenue_pv += current_rev / ((1 + discount_rate) ** i)

        # 终值计算（场景差异化）
        terminal_growth = growth_rate * 0.3 * params['terminal_growth_multiplier']
        terminal_growth = min(terminal_growth, 0.03)

        if discount_rate > terminal_growth:
            terminal_value = current_rev * (1 + terminal_growth) / (discount_rate - terminal_growth)
            revenue_pv += terminal_value / ((1 + discount_rate) ** years)

        # 最终估值
        value = revenue_pv * target_ps

        # 输出场景差异化信息
        print(f"    PS模型场景参数: 目标PS={target_ps:.2f}, 折现率={discount_rate:.3f}, 终值增长={terminal_growth:.3f}")

        return value

    def _apply_global_discount_adjustment(self, discount_rate: float) -> float:
        """应用全局折现率调整"""
        global_adjustment = Config.GLOBAL_DISCOUNT_RATE_ADJUSTMENT
        if global_adjustment > 0:
            adjusted_rate = discount_rate * (1 + global_adjustment)
            return adjusted_rate
        return discount_rate

    # ========== 其他方法 ==========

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

            return self._apply_global_discount_adjustment(base_discount + risk_premium)

        return self._apply_global_discount_adjustment(base_discount)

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

        # 优先检查互联网平台公司
        if symbol in ['BABA', 'PDD', 'JD', '0700.HK', '3690.HK', '9988.HK']:
            # 对这些公司进一步细分
            if symbol in ['BABA', 'PDD', 'JD', '9988.HK']:
                return 'E-commerce Platform'
            elif symbol in ['0700.HK']:
                return 'Internet Platform'  # 新增类别
            elif symbol in ['3690.HK']:
                return 'Local Services Platform'  # 新增类别

        # 特定公司识别
        if symbol in ['DIDIY', 'UBER', 'LYFT', 'GRAB']:
            return 'Online Ride-hailing'
        elif symbol in ['AMZN']:
            return 'E-commerce Platform'
        elif symbol in ['NTES', 'ATVI']:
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

            # 尝试不同可能的列名
            if 'Free Cash Flow' in cashflow.index:
                fcf = cashflow.loc['Free Cash Flow'].iloc[0]
            elif 'Operating Cash Flow' in cashflow.index and 'Capital Expenditure' in cashflow.index:
                operating_cash = cashflow.loc['Operating Cash Flow'].iloc[0]
                capex = abs(cashflow.loc['Capital Expenditure'].iloc[0])
                fcf = operating_cash - capex
            else:
                # 如果找不到具体列，使用简化估计
                revenue = info.get('totalRevenue', 0)
                fcf = revenue * 0.05  # 假设FCF为收入的5%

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
    
    # ========== 基于行业P/S的公允价值计算 ==========
    
    def _calculate_fair_value_ps(self, info: Dict, sector: str, current_price: float, 
                                  revenue_per_share: float) -> Dict[str, Any]:
        """
        基于行业P/S倍数的公允价值计算
        
        Returns:
            包含公允价值和相关信息的字典
        """
        try:
            market_cap = info.get('marketCap', 0)
            shares = info.get('sharesOutstanding', 1)
            
            # 获取股票代码检测货币
            symbol = info.get('symbol', '')
            financial_currency = info.get('financialCurrency', 'USD')
            
            # 处理货币转换（中国公司）
            revenue = info.get('totalRevenue', 0)
            if symbol in ['DIDIY', 'BABA', 'JD', 'PDD', 'NIO', 'XPEV', 'LI', 'BILI', 'TAL', 'EDU', 'VIPS'] or \
               '.HK' in symbol or '.SS' in symbol or '.SZ' in symbol:
                if financial_currency == 'CNY':
                    revenue = revenue * 0.14  # CNY to USD approximate rate
            
            # 如果没有revenue_per_share，计算它
            if revenue_per_share <= 0 and shares > 0:
                revenue_per_share = revenue / shares
            elif revenue_per_share > 0 and shares > 0:
                # 重新计算以确保使用正确的货币
                revenue_per_share = revenue / shares
            
            # 获取当前P/S (使用转换后的收入)
            current_ps = market_cap / revenue if revenue > 0 else 0
            
            # 获取行业P/S目标值（使用行业平均P/S倍数）
            industry_ps = Config.INDUSTRY_AVG_PS.get(sector, Config.INDUSTRY_AVG_PS['default'])
            
            # 计算公允价值
            if revenue_per_share > 0:
                fair_value = revenue_per_share * industry_ps
            else:
                fair_value = 0
            
            # 计算上行空间
            upside = ((fair_value - current_price) / current_price * 100) if current_price > 0 else 0
            
            return {
                'fair_value': fair_value,
                'industry_ps': industry_ps,
                'current_ps': current_ps,
                'upside_pct': upside,
                'method': 'Industry P/S'
            }
            
        except Exception as e:
            return {
                'fair_value': 0,
                'industry_ps': 0,
                'current_ps': 0,
                'upside_pct': 0,
                'error': str(e)
            }
    
    # ========== 验证和修正PS值 ==========

    def validate_ps_values(self, info: Dict) -> Dict[str, Any]:
        """验证和修正PS值"""
        try:
            # 计算正确的PS
            market_cap = info.get('marketCap', 0)
            revenue = info.get('totalRevenue', 0)
            shares = info.get('sharesOutstanding', 1)
            current_price = info.get('regularMarketPrice', 0)
            
            # 检测并处理货币不匹配问题（中国公司）
            symbol = info.get('symbol', '')
            financial_currency = info.get('financialCurrency', 'USD')
            currency = info.get('currency', 'USD')
            
            # 如果是CNY公司但市值是USD，需要转换
            # 包括：.HK, .SS, .SZ 后缀的股票，以及某些美国上市的ADR
            is_chinese_stock = (
                '.HK' in symbol or '.SS' in symbol or '.SZ' in symbol or
                symbol in ['DIDIY', 'BABA', 'JD', 'PDD', 'NIO', 'XPEV', 'LI', 'BILI', 'TAL', 'EDU', 'VIPS']
            )
            
            # 估算CNY到USD的汇率（简化处理）
            cny_to_usd = 0.14  # 约7.2 CNY/USD
            
            if is_chinese_stock and financial_currency == 'CNY' and currency == 'USD':
                # 市值是USD，收入是CNY，需要转换收入到USD
                revenue_usd = revenue * cny_to_usd
                print(f"  [货币转换] {symbol}: 收入CNY {revenue/1e9:.1f}B -> USD {revenue_usd/1e9:.1f}B")
                revenue = revenue_usd
            
            if revenue <= 0:
                return {'ps': 0, 'is_valid': False, 'reason': '收入为0或无效'}

            # 方法1：使用直接计算的PS
            if market_cap > 0 and revenue > 0:
                actual_ps = market_cap / revenue
            else:
                # 方法2：使用股价和股数计算
                if current_price > 0 and shares > 0:
                    market_cap = current_price * shares
                    actual_ps = market_cap / revenue if revenue > 0 else 0
                else:
                    return {'ps': 0, 'is_valid': False, 'reason': '无法计算PS'}

            # 检查yfinance提供的PS值
            yf_ps = info.get('priceToSalesTrailing12Months', 0)

            # 打印调试信息
            print(
                f"  收入: ${revenue:,.0f}, 市值: ${market_cap:,.0f}, 计算PS: {actual_ps:.2f}, yfinance PS: {yf_ps:.2f}")

            # 选择PS值：如果yfinance PS明显错误（超过100或为0），使用计算值
            if yf_ps <= 0 or yf_ps > 100 or abs(actual_ps - yf_ps) / max(actual_ps, yf_ps) > 5:
                ps_to_use = actual_ps
                if yf_ps > 0:
                    print(f"  ⚠️  yfinance PS值可能错误({yf_ps:.1f})，使用计算值{actual_ps:.1f}")
            else:
                ps_to_use = yf_ps

            # PS合理性检查
            industry = info.get('industry', '').lower()

            # 根据行业设置合理的PS上限
            industry_ps_limits = {
                'technology': 12,
                'internet': 10,
                'software': 15,
                'semiconductor': 8,
                'biotechnology': 20,
                'pharmaceutical': 8,
                'medical': 6,
                'bank': 3,
                'financial': 4,
                'insurance': 2,
                'real estate': 2,
                'retail': 1,
                'consumer': 3,
                'industrial': 2,
                'energy': 1,
                'utilities': 2,
                'telecom': 2,
                'automotive': 1,
                'default': 5
            }

            # 找到最匹配的行业限制
            max_ps = 5  # 默认上限
            for key, limit in industry_ps_limits.items():
                if key in industry:
                    max_ps = limit
                    break

            # 检查是否需要调整
            if ps_to_use > max_ps:
                print(f"  ⚠️  PS值{ps_to_use:.1f}超过行业上限{max_ps:.1f}，进行调整")
                ps_to_use = max_ps

            return {
                'ps': ps_to_use,
                'is_valid': True,
                'actual_ps': actual_ps,
                'yf_ps': yf_ps,
                'market_cap': market_cap,
                'revenue': revenue
            }

        except Exception as e:
            print(f"PS验证失败: {e}")
            return {'ps': 0, 'is_valid': False, 'reason': str(e)}

    def calculate_ps_ratio(self, info: Dict) -> float:
        """正确计算市销率（PS）"""
        try:
            market_cap = info.get('marketCap', 0)
            revenue = info.get('totalRevenue', 0)

            if revenue <= 0:
                return 0.0

            # 确保市值是正数
            if market_cap <= 0:
                # 尝试用股价和股数计算
                current_price = info.get('regularMarketPrice', 0)
                shares = info.get('sharesOutstanding', 1)
                if current_price > 0 and shares > 0:
                    market_cap = current_price * shares
                else:
                    return 0.0

            # 计算PS（市销率 = 市值 / 总收入）
            ps = market_cap / revenue

            # 合理性检查：PS通常不会超过50
            if ps > 50:
                # 查找类似公司的PS范围
                industry = info.get('industry', '').lower()
                if 'technology' in industry or 'internet' in industry:
                    max_ps = 15
                elif 'biotech' in industry or 'pharma' in industry:
                    max_ps = 12
                elif 'bank' in industry or 'financial' in industry:
                    max_ps = 5
                else:
                    max_ps = 8

                if ps > max_ps:
                    print(f"  ⚠️  PS值异常高({ps:.1f})，修正为行业上限{max_ps:.1f}")
                    return max_ps

            return ps

        except Exception as e:
            print(f"PS计算失败: {e}")
            return 0.0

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

            # === 新增：验证和修正PS值 ===
            ps_validation = self.validate_ps_values(info)
            if ps_validation['is_valid']:
                info['priceToSalesTrailing12Months'] = ps_validation['ps']
                if abs(ps_validation['actual_ps'] - ps_validation.get('yf_ps', 0)) > 0.1:
                    print(
                        f"  PS值: {ps_validation.get('yf_ps', 0):.1f} → {ps_validation['ps']:.1f} (计算值:{ps_validation['actual_ps']:.1f})")
            else:
                print(f"  ⚠️  PS验证失败: {ps_validation.get('reason', '未知原因')}")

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

                # 获取场景参数并打印差异
                sector_params_all = self.industry_params.get(sector, self.industry_params['default'])
                if scenario in sector_params_all:
                    sector_params = sector_params_all[scenario]
                    print(f"      增长: {sector_params.get('growth_rate', 0):.3f}, "
                          f"折现: {sector_params.get('discount_rate', 0):.3f}, "
                          f"终值: {sector_params.get('terminal_growth', 0):.3f}")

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
                        scenario_valuation, cyclicality_info, cycle_position, scenario, sector
                    )

                    # 合理性检查
                    scenario_valuation = self._sanity_check_valuation(
                        symbol, scenario_valuation, current_price, info, sector, scenario,
                        cyclicality_info, cycle_position
                    )

                    scenario_valuations[scenario] = scenario_valuation
                    scenario_model_details[scenario] = model_details

                    print(f"      {scenario}估值: ${scenario_valuation:.2f}")

                    # 输出各模型结果差异
                    print(f"      各模型估值:")
                    for model, value in valuation_results.items():
                        print(f"        {model}: ${value:.2f}")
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
                
                # ====== 新增：基于行业P/S的公允价值 ======
                'fair_value_ps': self._calculate_fair_value_ps(info, sector, current_price, revenue_per_share),
                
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
            
            # 获取基于行业P/S的公允价值
            fair_value_ps = result.get('fair_value_ps', {})
            fair_value = fair_value_ps.get('fair_value', 0) if fair_value_ps else 0

            if iv_pess > 0 and iv_neu > 0:
                discount_neu = ((iv_neu - current_price) / iv_neu * 100) if iv_neu > 0 else 0
                print(f"  ✓ {symbol}: ${current_price:.2f} → 悲观${iv_pess:.2f} 中性${iv_neu:.2f} 乐观${iv_opt:.2f}")
                # 显示基于行业P/S的公允价值
                if fair_value > 0:
                    fair_upside = ((fair_value - current_price) / current_price * 100) if current_price > 0 else 0
                    print(f"     公允价值(P/S): ${fair_value:.2f} (上行空间{fair_upside:+.1f}%)")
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
        """根据模型类型计算估值（集成周期性），确保返回每股内在价值（per-share）"""

        # === 安全获取 sharesOutstanding ===
        shares = info.get('sharesOutstanding', None)
        market_cap = info.get('marketCap', None)

        # 如果 shares 无效，尝试用 marketCap / price 反推
        if shares is None or shares <= 0:
            if market_cap and current_price > 0:
                shares = market_cap / current_price
                shares_source = 'estimated_from_marketCap'
            else:
                shares = 1.0
                shares_source = 'fallback_to_1_due_to_missing_data'
        else:
            shares_source = 'from_yfinance'

        if shares <= 0:
            shares = 1.0
            shares_source = 'forced_to_1_because_negative'

        # === Helper: 将总市值转换为每股价值 ===
        def _convert_total_to_per_share(total_value: float, base_details: dict = None) -> Tuple[float, dict]:
            if base_details is None:
                base_details = {}
            if total_value is None or total_value <= 0:
                return 0.0, {**base_details, 'error': 'total_value <= 0'}
            iv_per_share = total_value / shares
            return iv_per_share, {
                **base_details,
                'total_market_cap': total_value,
                'shares_used_for_conversion': shares,
                'shares_source': shares_source
            }

        # === 模型分发 ===
        try:
            if model == 'DCF':
                iv = self.calculate_dcf_iv(
                    fcf, sector_params.get('growth_rate', 0.05),
                    sector_params.get('discount_rate', 0.10),
                    sector_params.get('terminal_growth', 0.02),
                    scenario=scenario,
                    cyclicality_info=cyclicality_info,
                    cycle_position=cycle_position,
                    sector=sector
                )
                return iv, {'method': 'DCF', 'scenario': scenario, 'fcf_used': fcf}

            elif model == 'DCF_PROFIT_PATH':
                iv, details = self.industry_valuation.calculate_profit_path_dcf(
                    ticker, info, sector_params, scenario
                )
                return iv, details

            # --- 以下模型假设返回 TOTAL MARKET CAP ---
            elif model == 'GMV_BASED':
                total_iv, details = self.industry_valuation.calculate_gmv_valuation(
                    ticker, info, sector_params, scenario
                )
                return _convert_total_to_per_share(total_iv, {**details, 'method': 'GMV_BASED'})

            elif model == 'SOTP_SEGMENTS':
                total_iv, details = self.industry_valuation.calculate_sotp_valuation(
                    ticker, info, sector, scenario
                )
                return _convert_total_to_per_share(total_iv, {**details, 'method': 'SOTP_SEGMENTS'})

            elif model == 'UNIT_ECONOMICS':
                total_iv, details = self.industry_valuation.calculate_unit_economics_valuation(
                    ticker, info, sector_params, scenario
                )
                return _convert_total_to_per_share(total_iv, {**details, 'method': 'UNIT_ECONOMICS'})

            elif model == 'USER_BASED':
                total_iv, details = self.industry_valuation.calculate_user_based_valuation(
                    ticker, info, sector_params, scenario
                )
                return _convert_total_to_per_share(total_iv, {**details, 'method': 'USER_BASED'})

            # --- 以下模型应已返回 PER-SHARE VALUE ---
            elif model == 'RELATIVE_COMP':
                iv, details = self.industry_valuation.calculate_relative_valuation(
                    ticker, info, sector, scenario
                )
                return iv, details

            elif model == 'PE_Growth':
                iv = self.calculate_pe_growth_iv(
                    eps, sector_params.get('growth_rate', 0.05),
                    scenario=scenario,
                    cyclicality_info=cyclicality_info,
                    cycle_position=cycle_position,
                    sector=sector
                )
                return iv, {'method': 'PE_Growth', 'scenario': scenario, 'eps_used': eps}

            elif model == 'PS_GROWTH':
                iv = self.calculate_ps_growth_iv(
                    revenue_per_share, ps,
                    sector_params.get('growth_rate', 0.05),
                    sector_params.get('discount_rate', 0.10),
                    scenario=scenario,
                    sector=sector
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
                except Exception:
                    pass
                return 0.0, {'method': 'DDM', 'scenario': scenario, 'error': 'No valid dividends'}

            elif model == 'ANALYST_CONSENSUS':
                iv, details = self.analyst_consensus.calculate_analyst_valuation(
                    ticker, current_price, sector, scenario
                )
                return iv, details

            # --- 行业专用模型（默认返回 TOTAL MARKET CAP）---
            industry_models = {
                'rNPV': lambda: self.calculate_rnpv_valuation(ticker, info, sector_params, scenario),
                'PIPELINE_VALUE': lambda: self.calculate_pipeline_valuation(ticker, info, sector_params, scenario),
                'CAPACITY_BASED': lambda: self.calculate_capacity_valuation(ticker, info, sector_params, scenario),
                'NAV': lambda: self.calculate_nav_valuation(ticker, info, sector_params, scenario),
                'BRAND_VALUE': lambda: self.calculate_brand_valuation(ticker, info, sector_params, scenario),
                'EMBEDDED_VALUE': lambda: self.calculate_embedded_value(ticker, info, sector_params, scenario),
            }

            if model in industry_models:
                try:
                    total_iv = industry_models[model]()
                    return _convert_total_to_per_share(total_iv, {'method': model, 'scenario': scenario})
                except Exception as e:
                    return 0.0, {'method': model, 'scenario': scenario, 'error': str(e)}

            else:
                # 未知模型 fallback to DCF
                iv = self.calculate_dcf_iv(
                    fcf, sector_params.get('growth_rate', 0.05),
                    sector_params.get('discount_rate', 0.10),
                    sector_params.get('terminal_growth', 0.02),
                    scenario=scenario,
                    cyclicality_info=cyclicality_info,
                    cycle_position=cycle_position,
                    sector=sector
                )
                return iv, {'method': 'DCF_FALLBACK', 'scenario': scenario, 'original_model': model}

        except Exception as e:
            return 0.0, {'method': model, 'scenario': scenario,
                         'error': f'Exception in _calculate_model_valuation: {str(e)}'}    # ========== 行业专用估值方法 ==========

    def calculate_rnpv_valuation(self, ticker, info: Dict, sector_params: Dict, scenario: str) -> float:
        """风险调整NPV估值（生物医药）"""
        try:
            revenue = info.get('totalRevenue', 0)
            rnd = info.get('researchAndDevelopment', revenue * 0.15)  # 假设研发费用占收入15%
            success_rate = sector_params.get('rnd_success_rate', 0.10)

            # 根据场景大幅调整
            if scenario == 'pessimistic':
                success_rate *= 0.7
                peak_sales_multiple = sector_params.get('peak_sales_multiple', 3.0) * 0.6
            elif scenario == 'optimistic':
                success_rate *= 1.3
                peak_sales_multiple = sector_params.get('peak_sales_multiple', 3.0) * 1.4
            else:
                peak_sales_multiple = sector_params.get('peak_sales_multiple', 3.0)

            # 简化rNPV计算
            pipeline_value = rnd * peak_sales_multiple * success_rate

            shares = info.get('sharesOutstanding', 1)
            iv_per_share = pipeline_value / shares if shares > 0 else 0

            # 应用宏观调整
            iv_per_share = self.apply_macro_adjustments(iv_per_share, 'Biopharmaceuticals', scenario)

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

            # 根据场景大幅调整
            if scenario == 'pessimistic':
                capacity_multiple *= 0.6
            elif scenario == 'optimistic':
                capacity_multiple *= 1.4

            # 假设收入与产能成正比
            implied_capacity = revenue * 100  # 简化假设
            capacity_value = implied_capacity * capacity_multiple

            shares = info.get('sharesOutstanding', 1)
            iv_per_share = capacity_value / shares if shares > 0 else 0

            # 应用宏观调整
            iv_per_share = self.apply_macro_adjustments(iv_per_share, 'New Energy', scenario)

            return iv_per_share
        except:
            return 0

    def calculate_nav_valuation(self, ticker, info: Dict, sector_params: Dict, scenario: str) -> float:
        """净资产价值（房地产）"""
        try:
            book_value = info.get('totalStockholderEquity', 0)
            nav_discount = sector_params.get('nav_discount', 0.30)

            # 根据场景大幅调整
            if scenario == 'pessimistic':
                nav_discount = min(nav_discount * 1.3, 0.8)  # 更大折价
            elif scenario == 'optimistic':
                nav_discount = nav_discount * 0.7  # 更小折价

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

            # 根据场景大幅调整
            if scenario == 'pessimistic':
                brand_premium *= 0.5
            elif scenario == 'optimistic':
                brand_premium *= 1.5

            brand_value = revenue * 3 * (1 + brand_premium)  # 3倍收入 × 品牌溢价

            shares = info.get('sharesOutstanding', 1)
            iv_per_share = brand_value / shares if shares > 0 else 0

            # 应用宏观调整
            iv_per_share = self.apply_macro_adjustments(iv_per_share, 'Baijiu', scenario)

            return iv_per_share
        except:
            return 0

    def calculate_embedded_value(self, ticker, info: Dict, sector_params: Dict, scenario: str) -> float:
        """内含价值（保险）"""
        try:
            book_value = info.get('totalStockholderEquity', 0)

            # 根据场景调整倍数
            if scenario == 'pessimistic':
                multiplier = 1.2
            elif scenario == 'optimistic':
                multiplier = 1.8
            else:
                multiplier = 1.5

            embedded_value = book_value * multiplier

            shares = info.get('sharesOutstanding', 1)
            iv_per_share = embedded_value / shares if shares > 0 else 0

            return iv_per_share
        except:
            return 0

    def apply_macro_adjustments(self, iv_per_share: float, sector: str, scenario: str,
                                business_model: str = '') -> float:
        """应用宏观经济调整"""
        macro_factor = self.macro_adjuster.get_macro_adjustment_factor(sector, business_model, scenario)
        return iv_per_share * macro_factor

    # ========== 新增：交叉验证方法 ==========

    def _validate_with_dcf(self, info: Dict, scenario: str) -> float:
        """用DCF方法进行交叉验证"""
        try:
            # 简化DCF计算用于验证
            fcf = info.get('operatingCashflow', info.get('freeCashflow', 0))
            if fcf <= 0:
                fcf = info.get('totalRevenue', 0) * 0.05  # 假设FCF为收入的5%

            growth_rates = {
                'pessimistic': 0.05,
                'neutral': 0.08,
                'optimistic': 0.12
            }

            discount_rates = {
                'pessimistic': 0.15,
                'neutral': 0.12,
                'optimistic': 0.09
            }

            growth_rate = growth_rates.get(scenario, 0.08)
            discount_rate = discount_rates.get(scenario, 0.12)

            # 简单DCF计算（3阶段）
            pv = 0
            current_fcf = fcf

            for i in range(1, 6):  # 5年显式预测
                if i <= 3:
                    year_growth = growth_rate
                else:
                    year_growth = growth_rate * (0.7 if i == 4 else 0.5)

                current_fcf *= (1 + year_growth)
                pv += current_fcf / ((1 + discount_rate) ** i)

            # 终值
            terminal_growth = min(growth_rate * 0.3, 0.02)
            terminal_value = current_fcf * (1 + terminal_growth) / (discount_rate - terminal_growth)
            pv += terminal_value / ((1 + discount_rate) ** 5)

            shares = info.get('sharesOutstanding', 1)
            iv_per_share = pv / shares if shares > 0 else 0

            return iv_per_share

        except:
            return 0

    # ========== 辅助方法 ==========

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

    # ====== 修改：大幅调整合理性检查，确保场景差异化 ======
    def _sanity_check_valuation(self, symbol: str, iv: float, current_price: float,
                                info: Dict, sector: str, scenario: str,
                                cyclicality_info: Dict = None,
                                cycle_position: Dict = None) -> float:
        """估值合理性检查 - 修复场景差异化问题"""
        if pd.isna(iv) or iv <= 0:
            # 根据场景设置不同的回退估值
            if scenario == 'pessimistic':
                return current_price * 0.7
            elif scenario == 'neutral':
                return current_price * 1.0
            else:
                return current_price * 1.3

        # ====== 修改：移除过于严格的限制，允许场景差异化 ======
        # 基于PS的检查 - 不同场景不同上限，允许更大差异
        revenue = info.get('totalRevenue', 0)
        shares = info.get('sharesOutstanding', 1)

        if iv > 1e6 and shares >= 1:
            # 尝试自动修正：假设 iv 是总市值
            corrected_iv = iv / shares
            print(f"⚠️ 自动修正 {symbol}: iv={iv:.2f} → {corrected_iv:.2f} (assumed total market cap)")
            iv = corrected_iv

        if revenue > 0 and shares > 0:
            implied_market_cap = iv * shares
            implied_ps = implied_market_cap / revenue

            # 使用配置的PS限制，但不强制调整
            scenario_limits = Config.PS_LIMITS.get(scenario, Config.PS_LIMITS['neutral'])
            ps_limit = scenario_limits.get(sector, scenario_limits['default'])

            if implied_ps > ps_limit:
                # 超过上限时标记但不强制调整，仅记录
                print(f"  ⚠️  {symbol} {scenario}: PS值 {implied_ps:.1f} 超过行业上限 {ps_limit:.1f}")
                # 只在极度过高时调整
                if implied_ps > ps_limit * 1.5:
                    adjustment = ps_limit * 1.5 / implied_ps
                    iv *= adjustment
                    print(f"      → 调整系数: {adjustment:.2f}x")

        # 确保估值在合理范围（放宽限制，允许更大差异）
        range_multipliers = {
            'pessimistic': {'min': 0.3, 'max': 2.0},  # 放宽范围
            'neutral': {'min': 0.5, 'max': 3.0},
            'optimistic': {'min': 0.8, 'max': 5.0}
        }

        range_mult = range_multipliers.get(scenario, {'min': 0.5, 'max': 2.0})

        if cyclicality_info and cyclicality_info.get('strength', 0) >= 2:
            # 强周期行业允许更大波动
            range_mult['max'] = min(range_mult['max'] * 1.5, 8.0)
            range_mult['min'] *= 0.8

        min_price = current_price * range_mult['min']
        max_price = current_price * range_mult['max']

        # 最后检查，但不强制限制（仅记录极端情况）
        if iv < min_price:
            print(f"  ℹ️  {symbol} {scenario}: 估值${iv:.2f} 低于下限${min_price:.2f}")
            iv = max(iv, min_price * 0.8)  # 允许低于下限
        elif iv > max_price:
            print(f"  ℹ️  {symbol} {scenario}: 估值${iv:.2f} 高于上限${max_price:.2f}")
            iv = min(iv, max_price * 1.2)  # 允许高于上限

        return iv

    def calculate_risk_score_with_cycle(self, info: Dict, sector: str,
                                        cyclicality_info: Dict, cycle_position: Dict) -> Dict[str, Any]:
        """计算风险评分（考虑宏观背景）"""
        score = 5.0
        factors = []
        cycle_warning = ""

        # 1. 宏观背景风险
        macro_factor = self.macro_adjuster.get_macro_adjustment_factor(sector, '', 'neutral')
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
        """金字塔加仓策略 - 修改版"""
        try:
            symbol = stock_data['symbol']
            price = stock_data['current_price']
            iv_pess = stock_data['intrinsic_value_pessimistic']

            # 获取周线技术指标
            ticker = yf.Ticker(symbol)
            weekly_indicators = self.pyramid_strategy.calculate_weekly_indicators(ticker, price)

            # 检查各买入点
            entry_points = self.pyramid_strategy.check_entry_points(
                weekly_indicators, price, iv_pess, stock_data['technical']['support']
            )

            # 计算仓位
            position_plan = self.pyramid_strategy.calculate_position_size(stock_data, entry_points)

            # 检查特殊条件：股价比内在悲观估值低，同时进入B点和C点
            special_condition = self._check_special_condition(
                price, iv_pess, entry_points, weekly_indicators
            )

            return {
                **position_plan,
                'entry_points': entry_points,
                'weekly_indicators': weekly_indicators,
                'special_condition': special_condition,
                'special_highlight': special_condition['active']
            }

        except Exception as e:
            print(f"金字塔策略计算失败 {symbol}: {e}")
            # 返回默认值
            return {
                'A_level': {'price': 0, 'shares': 0, 'position_value': 0, 'active': False},
                'B_level': {'price': 0, 'shares': 0, 'position_value': 0, 'active': False},
                'C_level': {'price': 0, 'shares': 0, 'position_value': 0, 'active': False},
                'entry_points': {'A_point': False, 'B_point': False, 'C_point': False},
                'weekly_indicators': {},
                'special_condition': {'active': False, 'reason': '计算失败'},
                'special_highlight': False
            }

    def _check_special_condition(self, current_price: float, iv_pessimistic: float,
                                 entry_points: Dict, weekly_indicators: Dict) -> Dict[str, Any]:
        """检查特殊条件：当前股价比内在悲观估值低，同时进入B点和C点"""

        # 条件1：当前股价比内在悲观估值低
        condition1 = current_price < iv_pessimistic

        # 条件2：同时进入B点和C点
        condition2 = entry_points['B_point'] and entry_points['C_point']

        active = condition1 and condition2

        if active:
            reason = f"💎 特殊机会: 股价${current_price:.2f} < 悲观估值${iv_pessimistic:.2f}，且同时满足B点(布林下轨)和C点(趋势走稳)"
            recommendation = "强烈关注"
            color = "🟢"
        else:
            reason_parts = []
            if not condition1:
                reason_parts.append(f"股价${current_price:.2f} ≥ 悲观估值${iv_pessimistic:.2f}")
            if not condition2:
                missing_points = []
                if not entry_points['B_point']:
                    missing_points.append("B点")
                if not entry_points['C_point']:
                    missing_points.append("C点")
                reason_parts.append(f"未同时满足B点和C点(缺: {', '.join(missing_points)})")

            reason = f"条件不满足: {'; '.join(reason_parts)}"
            recommendation = "继续观察"
            color = "⚪"

        return {
            'active': active,
            'condition1': condition1,
            'condition2': condition2,
            'reason': reason,
            'recommendation': recommendation,
            'color': color,
            'price_vs_iv_pess': current_price / iv_pessimistic if iv_pessimistic > 0 else None
        }

    # ========== 报告生成（完整功能） ==========

    def run_full_analysis(self):
        """运行完整分析"""
        print("=" * 80)
        print("行业专用估值分析系统 - 宏观背景保守版")
        print("考虑以下宏观背景调整：")
        print("1. 日本失去的30年：长期低增长、低通胀、低利率环境")
        print("2. AI时代贫富分化：科技公司受益，传统行业受压")
        print("3. K型社会：高端消费坚挺，中低端消费承压")
        print("4. 自动化替代：制造业、服务业岗位被AI替代")
        print("5. 中国特定风险：地产泡沫、人口老龄化、中美脱钩")
        print(f"6. 全局折现率调整：{Config.GLOBAL_DISCOUNT_RATE_ADJUSTMENT * 100:.0f}% (调高)")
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

        print(f"\n[OK] All reports generated in {Config.REPORT_DIR} directory")

    def generate_comprehensive_report(self, results: List[Dict], timestamp: str):
        """生成综合报告 - 修改版（添加特殊条件标记）"""
        report_data = []
        special_stocks = []  # 记录特殊条件股票

        for stock in results:
            # 运行金字塔策略获取特殊条件
            pyramid_plan = self.run_pyramid_plan(stock)
            special_condition = pyramid_plan.get('special_condition', {})

            current = stock['current_price']
            iv_pess = stock['intrinsic_value_pessimistic']
            iv_neutral = stock['intrinsic_value_neutral']
            iv_opt = stock['intrinsic_value_optimistic']

            # 计算折价率
            discount_neutral = ((iv_neutral - current) / iv_neutral * 100) if iv_neutral > 0 else None

            # 周期性信息
            cyclicality = stock.get('cyclicality_info', {})
            cycle_position = stock.get('cycle_position', {})

            # 特殊条件标记
            special_flag = ""
            if special_condition.get('active', False):
                special_flag = "💎"
                special_stocks.append(stock['symbol'])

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
                'Symbol': f"{special_flag} {stock['symbol']}",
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
                'Special Condition': '💎 是' if special_flag else '否',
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

        # 按特殊条件优先排序
        df['Special_Sort'] = df['Special Condition'].apply(lambda x: 0 if '💎' in str(x) else 1)
        df['Discount_Num'] = df['Discount (%)'].apply(
            lambda x: float(x) if isinstance(x, (int, float)) and str(x) != 'N/A' else -1000
        )
        df = df.sort_values(['Special_Sort', 'Discount_Num'], ascending=[True, False])
        df = df.drop(['Special_Sort', 'Discount_Num'], axis=1)

        # 保存
        excel_path = os.path.join(Config.REPORT_DIR, f'comprehensive_analysis_{timestamp}.xlsx')
        html_path = os.path.join(Config.REPORT_DIR, f'comprehensive_analysis_{timestamp}.html')

        df.to_excel(excel_path, index=False)

        # 生成HTML（添加特殊条件说明）
        special_summary = ""
        if special_stocks:
            special_summary = f"""
            <div style="background-color: #d4edda; padding: 15px; border-radius: 5px; margin: 20px 0; border-left: 4px solid #28a745;">
                <h3>💎 特殊买入机会股票（共 {len(special_stocks)} 只）</h3>
                <p><strong>筛选条件：</strong>当前股价 < 内在悲观估值，且同时进入B点(布林下轨)和C点(趋势走稳)</p>
                <p><strong>股票列表：</strong> {', '.join(special_stocks)}</p>
                <p><em>这些股票同时满足价值面和技术面的买入条件，建议重点关注</em></p>
            </div>
            """

        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="UTF-8">
            <title>行业专用估值分析报告 - 宏观背景保守版</title>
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
                .special {{ background-color: #d4edda !important; font-weight: bold; }}
            </style>
        </head>
        <body>
            <h1>📊 行业专用估值分析报告 - 宏观背景保守版</h1>
            <p><strong>生成时间：</strong>{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            <p><strong>分析股票：</strong>{len(results)} 只</p>
            <p><strong>全局折现率调整：</strong>调高 {Config.GLOBAL_DISCOUNT_RATE_ADJUSTMENT * 100:.0f}%</p>

            <div style="background-color: #e8f4f8; padding: 15px; border-radius: 5px; margin: 20px 0;">
                <h3>🎯 新增功能：金字塔策略特殊机会识别</h3>
                <p><strong>识别条件：</strong></p>
                <ol>
                    <li><strong>A点：</strong>价格接近或低于20周均线</li>
                    <li><strong>B点：</strong>价格接近或低于周布林下轨</li>
                    <li><strong>C点：</strong>趋势走稳（价格在布林中轨附近，波动率下降）</li>
                    <li><strong>💎 特殊机会：</strong>当前股价 < 内在悲观估值，且同时满足B点和C点</li>
                </ol>
            </div>

            {special_summary}

            {df.to_html(index=False, escape=False, classes='dataframe')}

            <script>
                // 高亮特殊机会股票
                document.addEventListener('DOMContentLoaded', function() {{
                    const rows = document.querySelectorAll('tr');
                    rows.forEach(row => {{
                        const symbolCell = row.cells[0];
                        if (symbolCell && symbolCell.textContent.includes('💎')) {{
                            row.classList.add('special');
                        }}
                    }});
                }});
            </script>
        </body>
        </html>
        """

        with open(html_path, 'w', encoding='utf-8') as f:
            f.write(html_content)

        print(f"📊 综合报告: {excel_path}")
        if special_stocks:
            print(f"💎 发现特殊机会股票: {', '.join(special_stocks)}")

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
        """生成金字塔策略报告 - 修改版"""
        pyramid_data = []
        special_opportunities = []  # 记录特殊机会股票

        for stock in results:
            plan = self.run_pyramid_plan(stock)
            a, b, c = plan['A_level'], plan['B_level'], plan['C_level']
            entry_points = plan['entry_points']
            special = plan['special_condition']

            current = stock['current_price']
            iv_pess = stock['intrinsic_value_pessimistic']
            iv_neutral = stock['intrinsic_value_neutral']
            cyclicality = stock.get('cyclicality_info', {})

            # 记录特殊机会
            if special['active']:
                special_opportunities.append({
                    'symbol': stock['symbol'],
                    'name': stock['name'],
                    'current_price': current,
                    'iv_pessimistic': iv_pess,
                    'discount': ((iv_pess - current) / iv_pess * 100) if iv_pess > 0 else 0,
                    'reason': special['reason']
                })

            # 获取周线指标
            weekly = plan.get('weekly_indicators', {})
            ma20 = weekly.get('ma20_weekly')
            bollinger_lower = weekly.get('bollinger_lower')

            pyramid_data.append({
                'Symbol': stock['symbol'],
                'Name': stock['name'][:15],
                'Sector': stock['sector'],
                'Cyclicality': cyclicality.get('level', '未知'),
                'Current Price': round(current, 2),
                'IV Pessimistic': round(iv_pess, 2),
                'Price/IV_Pess': round(current / iv_pess, 2) if iv_pess > 0 else 'N/A',
                'A_Active': '✅' if a['active'] else '❌',
                'A_Price': a['price'],
                'A_Shares': a['shares'],
                'A_Position': a['position_value'],
                'A_Condition': '接近20周均线' if entry_points['A_point'] else '等待',
                'B_Active': '✅' if b['active'] else '❌',
                'B_Price': b['price'],
                'B_Shares': b['shares'],
                'B_Position': b['position_value'],
                'B_Condition': '布林下轨附近' if entry_points['B_point'] else '等待',
                'C_Active': '✅' if c['active'] else '❌',
                'C_Price': c['price'] if c['price'] else 'N/A',
                'C_Shares': c['shares'],
                'C_Position': c['position_value'],
                'C_Condition': '趋势走稳' if entry_points['C_point'] else '等待',
                'MA20_Weekly': round(ma20, 2) if ma20 else 'N/A',
                'Bollinger_Lower': round(bollinger_lower, 2) if bollinger_lower else 'N/A',
                'Special_Condition': special['color'] + ' ' + special['recommendation'],
                'Special_Reason': special['reason'][:50] + '...' if len(special['reason']) > 50 else special['reason'],
                'Risk_Score': stock['risk_score']
            })

        df = pd.DataFrame(pyramid_data)

        # 按特殊条件活跃度排序
        df['Special_Sort'] = df['Special_Condition'].apply(lambda x: 0 if '🟢' in str(x) else 1)
        df = df.sort_values(['Special_Sort', 'Price/IV_Pess']).drop('Special_Sort', axis=1)

        excel_path = os.path.join(Config.REPORT_DIR, f'pyramid_strategy_{timestamp}.xlsx')
        df.to_excel(excel_path, index=False)

        # 生成特殊机会单独报告
        if special_opportunities:
            self.generate_special_opportunities_report(special_opportunities, timestamp)

        print(f"🏛️  金字塔策略报告: {excel_path}")

    def generate_special_opportunities_report(self, opportunities: List[Dict], timestamp: str):
        """生成特殊机会报告"""
        if not opportunities:
            return

        special_data = []
        for opp in opportunities:
            special_data.append({
                'Symbol': opp['symbol'],
                'Name': opp['name'][:20],
                'Current Price': round(opp['current_price'], 2),
                'IV Pessimistic': round(opp['iv_pessimistic'], 2),
                'Discount (%)': round(opp['discount'], 1),
                'Price/IV_Pess': round(opp['current_price'] / opp['iv_pessimistic'], 2) if opp[
                                                                                               'iv_pessimistic'] > 0 else 'N/A',
                'Opportunity': '💎 特殊买入机会',
                'Reason': opp['reason']
            })

        df_special = pd.DataFrame(special_data)
        df_special = df_special.sort_values('Discount (%)', ascending=True)  # 折价最多的排前面

        # 保存特殊机会报告
        excel_path = os.path.join(Config.REPORT_DIR, f'special_opportunities_{timestamp}.xlsx')
        df_special.to_excel(excel_path, index=False)

        # 在HTML中高亮显示
        html_path = os.path.join(Config.REPORT_DIR, f'special_opportunities_{timestamp}.html')

        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="UTF-8">
            <title>💎 特殊买入机会报告</title>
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
                .criteria {{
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
                .highlight {{ 
                    background-color: #d4edda !important; 
                    font-weight: bold;
                    border-left: 4px solid #28a745;
                }}
                .discount-high {{ color: #28a745; font-weight: bold; }}
                .discount-medium {{ color: #ffc107; font-weight: bold; }}
                .discount-low {{ color: #dc3545; font-weight: bold; }}
                .badge {{
                    display: inline-block;
                    padding: 5px 10px;
                    background-color: #28a745;
                    color: white;
                    border-radius: 15px;
                    font-size: 12px;
                    font-weight: bold;
                }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>💎 特殊买入机会报告</h1>
                <div class="subtitle">生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</div>
            </div>

            <div class="criteria">
                <h3>🎯 筛选条件（同时满足）：</h3>
                <ol>
                    <li><strong>价格条件：</strong>当前股价 < 内在悲观估值（折价状态）</li>
                    <li><strong>技术条件：</strong>同时进入B点（周布林下轨附近）和C点（趋势走稳）</li>
                </ol>
                <p><em>满足以上条件的股票被视为"特殊买入机会"，建议重点关注</em></p>
            </div>

            <h3>📋 符合条件的股票（共 {len(opportunities)} 只）</h3>
            {df_special.to_html(index=False, escape=False, classes='dataframe')}

            <script>
                // 添加高亮和颜色
                document.addEventListener('DOMContentLoaded', function() {{
                    const rows = document.querySelectorAll('tr');
                    rows.forEach((row, index) => {{
                        if (index > 0) {{  // 跳过表头
                            const discountCell = row.cells[4];  // Discount (%) 列
                            if (discountCell) {{
                                const discount = parseFloat(discountCell.textContent);
                                if (!isNaN(discount)) {{
                                    if (discount > 20) {{
                                        discountCell.className = 'discount-high';
                                        row.classList.add('highlight');
                                    }} else if (discount > 10) {{
                                        discountCell.className = 'discount-medium';
                                    }} else {{
                                        discountCell.className = 'discount-low';
                                    }}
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

        print(f"💎 特殊机会报告: {excel_path} (共{len(opportunities)}只股票)")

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


class PyramidStrategy:
    """倒金字塔加仓策略 - 修改版"""

    @staticmethod
    def calculate_weekly_indicators(ticker, current_price: float) -> Dict[str, Any]:
        """计算周线技术指标"""
        try:
            # 获取周线数据
            weekly_data = ticker.history(period="1y", interval="1wk")

            if weekly_data.empty or len(weekly_data) < 20:
                return {
                    'ma20_weekly': None,
                    'bollinger_lower': None,
                    'bollinger_middle': None,
                    'bollinger_upper': None,
                    'trend_stable': False,
                    'error': '数据不足'
                }

            # 1. 计算20周均线（MA20）
            ma20_weekly = weekly_data['Close'].rolling(window=20).mean().iloc[-1]

            # 2. 计算周布林带（20周，2倍标准差）
            bollinger_middle = weekly_data['Close'].rolling(window=20).mean()
            bollinger_std = weekly_data['Close'].rolling(window=20).std()
            bollinger_upper = bollinger_middle + 2 * bollinger_std
            bollinger_lower = bollinger_middle - 2 * bollinger_std

            current_bollinger_lower = bollinger_lower.iloc[-1]
            current_bollinger_middle = bollinger_middle.iloc[-1]
            current_bollinger_upper = bollinger_upper.iloc[-1]

            # 3. 判断趋势是否走稳（价格在布林带中轨附近，波动率下降）
            # 计算最近5周的波动率
            recent_volatility = weekly_data['Close'].tail(5).pct_change().std()
            historical_volatility = weekly_data['Close'].tail(20).pct_change().std()

            # 趋势走稳的条件：
            # 1) 当前价格在布林中轨附近（±5%）
            # 2) 近期波动率下降
            # 3) 价格连续2周没有大幅下跌
            price_vs_middle = abs(current_price - current_bollinger_middle) / current_bollinger_middle

            # 检查最近2周价格变化
            if len(weekly_data) >= 3:
                price_2w_ago = weekly_data['Close'].iloc[-3]
                price_change_2w = (current_price - price_2w_ago) / price_2w_ago
                price_stable = price_change_2w > -0.05  # 最近2周跌幅不超过5%
            else:
                price_stable = True

            volatility_decreasing = recent_volatility < historical_volatility * 0.8
            trend_stable = (price_vs_middle < 0.05 and volatility_decreasing and price_stable)

            return {
                'ma20_weekly': ma20_weekly,
                'bollinger_lower': current_bollinger_lower,
                'bollinger_middle': current_bollinger_middle,
                'bollinger_upper': current_bollinger_upper,
                'bollinger_width': (current_bollinger_upper - current_bollinger_lower) / current_bollinger_middle,
                'trend_stable': trend_stable,
                'price_vs_ma20': current_price / ma20_weekly if ma20_weekly else None,
                'price_vs_bollinger_lower': current_price / current_bollinger_lower if current_bollinger_lower else None,
                'price_vs_bollinger_middle': current_price / current_bollinger_middle if current_bollinger_middle else None,
                'recent_volatility': recent_volatility,
                'historical_volatility': historical_volatility,
                'volatility_ratio': recent_volatility / historical_volatility if historical_volatility > 0 else None
            }

        except Exception as e:
            print(f"周线指标计算失败: {e}")
            return {
                'ma20_weekly': None,
                'bollinger_lower': None,
                'bollinger_middle': None,
                'bollinger_upper': None,
                'trend_stable': False,
                'error': str(e)
            }

    @staticmethod
    def check_entry_points(weekly_indicators: Dict, current_price: float,
                           iv_pessimistic: float, support: float) -> Dict[str, bool]:
        """检查各个买入点条件"""
        ma20_weekly = weekly_indicators.get('ma20_weekly')
        bollinger_lower = weekly_indicators.get('bollinger_lower')
        trend_stable = weekly_indicators.get('trend_stable', False)

        # A点条件：当前价格接近或低于20周均线
        a_point_active = False
        if ma20_weekly and ma20_weekly > 0:
            price_vs_ma20 = current_price / ma20_weekly
            # 价格在20周均线附近（±3%）或低于20周均线
            a_point_active = price_vs_ma20 <= 1.03

        # B点条件：当前价格接近或低于周布林下轨
        b_point_active = False
        if bollinger_lower and bollinger_lower > 0:
            price_vs_bollinger_lower = current_price / bollinger_lower
            # 价格在布林下轨附近（±3%）或低于布林下轨
            b_point_active = price_vs_bollinger_lower <= 1.03

        # C点条件：趋势走稳
        c_point_active = trend_stable

        return {
            'A_point': a_point_active,
            'B_point': b_point_active,
            'C_point': c_point_active,
            'A_point_detail': f"价格${current_price:.2f} vs MA20 ${ma20_weekly:.2f}" if ma20_weekly else "MA20数据缺失",
            'B_point_detail': f"价格${current_price:.2f} vs 布林下轨${bollinger_lower:.2f}" if bollinger_lower else "布林带数据缺失",
            'C_point_detail': f"趋势走稳: {trend_stable}"
        }

    @staticmethod
    def calculate_position_size(stock_data: Dict, entry_points: Dict) -> Dict[str, Any]:
        """计算各点位的仓位大小（倒金字塔）"""
        price = stock_data['current_price']
        iv_pess = stock_data['intrinsic_value_pessimistic']

        # 根据周期性调整基础仓位
        cyclicality = stock_data.get('cyclicality_info', {})
        if cyclicality.get('strength', 0) >= 2:
            base_shares = 60  # 强周期行业减仓
        else:
            base_shares = 80

        # A点仓位：最大仓位（价格低于20周均线）
        if entry_points['A_point']:
            a_price = max(iv_pess * 0.8, price * 0.9)  # 取悲观估值8折和现价9折的较低者
            a_shares = base_shares * 2  # 倒金字塔：A点仓位最大
            a_position_value = a_price * a_shares
            a_active = True
        else:
            a_price = max(iv_pess * 0.8, price * 0.85)
            a_shares = base_shares * 2
            a_position_value = a_price * a_shares
            a_active = False

        # B点仓位：中等仓位（价格在布林下轨附近）
        if entry_points['B_point']:
            b_price = price  # B点使用当前价格
            b_shares = base_shares  # B点中等仓位
            b_position_value = b_price * b_shares
            b_active = True
        else:
            b_price = max(iv_pess * 0.9, price * 0.95)
            b_shares = base_shares
            b_position_value = b_price * b_shares
            b_active = False

        # C点仓位：最小仓位（趋势走稳后）
        if entry_points['C_point']:
            c_price = price  # C点使用当前价格
            c_shares = base_shares // 2  # C点最小仓位
            c_position_value = c_price * c_shares
            c_active = True
        else:
            c_price = iv_pess * 1.1  # C点价格参考悲观估值上浮10%
            c_shares = base_shares // 2
            c_position_value = c_price * c_shares
            c_active = False

        return {
            'A_level': {
                'price': round(a_price, 2),
                'shares': a_shares,
                'position_value': round(a_position_value, 0),
                'active': a_active,
                'condition': entry_points['A_point_detail']
            },
            'B_level': {
                'price': round(b_price, 2),
                'shares': b_shares,
                'position_value': round(b_position_value, 0),
                'active': b_active,
                'condition': entry_points['B_point_detail']
            },
            'C_level': {
                'price': round(c_price, 2),
                'shares': c_shares,
                'position_value': round(c_position_value, 0),
                'active': c_active,
                'condition': entry_points['C_point_detail']
            }
        }


# ==============================
# Phase 3 集成功能
# ==============================

class Phase3ValuationIntegrator:
    """Phase 3估值集成器 - 将情绪和敏感性分析集成到估值中"""
    
    def __init__(self):
        self.config = Phase3IntegrationConfig()
        self.sentiment_analyzer = None
        self.sensitivity_analyzer = None
        self.phase3_enhancer = None
        
        if PHASE3_AVAILABLE:
            try:
                self.sentiment_config = SentimentConfig(
                    aggregation_method='weighted',
                    max_sentiment_impact=0.25
                )
                self.sentiment_analyzer = SentimentAnalyzer(self.sentiment_config)
                self.sensitivity_analyzer = SensitivityAnalyzer(
                    SensitivityConfig(n_scenarios=50)
                )
                self.phase3_enhancer = Phase3Enhancer()
                print("[Phase3] Integrator initialized")
            except Exception as e:
                print(f"[Phase3] Integrator init failed: {e}")
    
    def apply_sentiment_to_valuation(self, base_iv: float, symbol: str,
                                     market_volatility: float = 0.20) -> Dict[str, Any]:
        """
        应用市场情绪调整到估值
        
        Args:
            base_iv: 基础内在价值
            symbol: 股票代码
            market_volatility: 市场波动率
        
        Returns:
            调整后的估值结果
        """
        if not PHASE3_AVAILABLE or not self.sentiment_analyzer:
            return {
                'base_iv': base_iv,
                'adjusted_iv': base_iv,
                'sentiment_score': 0.0,
                'sentiment_label': 'N/A',
                'adjustment_pct': 0.0,
                'available': False
            }
        
        try:
            sentiment_data = self._fetch_sentiment_data(symbol)
            
            if not sentiment_data:
                return {
                    'base_iv': base_iv,
                    'adjusted_iv': base_iv,
                    'sentiment_score': 0.0,
                    'sentiment_label': '无数据',
                    'adjustment_pct': 0.0,
                    'available': True,
                    'note': '使用默认中性情绪'
                }
            
            sentiment_result = self.sentiment_analyzer.calculate_sentiment_score(
                symbol, sentiment_data
            )
            
            adjusted_iv = self.sentiment_analyzer.apply_sentiment_adjustment(
                base_iv,
                sentiment_result['composite_score'],
                market_volatility
            )
            
            adjustment_pct = (adjusted_iv - base_iv) / base_iv if base_iv > 0 else 0
            
            return {
                'base_iv': base_iv,
                'adjusted_iv': adjusted_iv,
                'sentiment_score': sentiment_result['composite_score'],
                'sentiment_label': sentiment_result['sentiment_label'],
                'adjustment_pct': adjustment_pct,
                'confidence': sentiment_result['confidence'],
                'available': True,
                'component_sentiments': sentiment_result.get('component_scores', {})
            }
            
        except Exception as e:
            print(f"[Phase3] Sentiment adjustment failed: {e}")
            return {
                'base_iv': base_iv,
                'adjusted_iv': base_iv,
                'sentiment_score': 0.0,
                'sentiment_label': 'Calc Error',
                'adjustment_pct': 0.0,
                'available': True,
                'error': str(e)
            }
    
    def _fetch_sentiment_data(self, symbol: str) -> Dict[str, pd.DataFrame]:
        """获取情绪数据（模拟实现）"""
        return {}
    
    def get_parameter_recommendations(self, sector: str, 
                                     sensitivity_results: Dict = None) -> Dict[str, Any]:
        """
        Get parameter recommendations based on sensitivity analysis
        
        Args:
            sector: Industry
            sensitivity_results: Sensitivity analysis results
        
        Returns:
            Parameter recommendations
        """
        recommendations = {
            'sector': sector,
            'recommended_params': {},
            'confidence_level': 'medium',
            'sensitivity_insights': []
        }
        
        if not PHASE3_AVAILABLE or not sensitivity_results:
            return self._get_default_recommendations(sector)
        
        try:
            if 'parameters' in sensitivity_results:
                params = sensitivity_results['parameters']
                
                for param_name, thresholds in Phase3IntegrationConfig.PARAMETER_RECOMMENDATIONS.items():
                    if param_name in params:
                        importance = params[param_name].get('average_importance', 0)
                        
                        if importance > 0.7:
                            level = 'high_impact'
                            confidence = 'high'
                        elif importance > 0.3:
                            level = 'medium_impact'
                            confidence = 'medium'
                        else:
                            level = 'low_impact'
                            confidence = 'low'
                        
                        recommendations['recommended_params'][param_name] = {
                            'range': thresholds[level],
                            'importance': importance,
                            'confidence': confidence
                        }
                        
                        recommendations['sensitivity_insights'].append(
                            f"{param_name}: 重要性={importance:.2f}, 建议范围={thresholds[level]}"
                        )
                
                recommendations['confidence_level'] = 'high'
                
        except Exception as e:
            print(f"[Phase3] 参数推荐生成失败: {e}")
            return self._get_default_recommendations(sector)
        
        return recommendations
    
    def _get_default_recommendations(self, sector: str) -> Dict[str, Any]:
        """获取默认参数推荐"""
        return {
            'sector': sector,
            'recommended_params': {
                'margin_of_safety': {'range': (0.20, 0.30), 'source': 'default'},
                'discount_rate': {'range': (0.10, 0.15), 'source': 'default'},
                'risk_premium': {'range': (0.03, 0.05), 'source': 'default'}
            },
            'confidence_level': 'low',
            'sensitivity_insights': ['使用默认推荐']
        }
    
    def analyze_parameter_sensitivity(self, params: Dict) -> Dict[str, Any]:
        """
        分析参数敏感性
        
        Args:
            params: 参数字典
        
        Returns:
            敏感性分析结果
        """
        if not PHASE3_AVAILABLE or not self.sensitivity_analyzer:
            return {'available': False}
        
        try:
            param_space = ParameterSpace()
            for name, value in params.items():
                if isinstance(value, (int, float)):
                    param_space.add_parameter(name, value * 0.5, value * 1.5)
            
            def model_func(x):
                return sum(x) / len(x) if x else 0
            
            result = self.sensitivity_analyzer.analyze(model_func, param_space)
            return result
            
        except Exception as e:
            print(f"[Phase3] 敏感性分析失败: {e}")
            return {'available': False, 'error': str(e)}


class MarketSentimentTracker:
    """市场情绪跟踪器"""
    
    def __init__(self):
        self.sentiment_cache = {}
        self.last_update = None
    
    def get_market_sentiment(self, symbol: str = '') -> Dict[str, Any]:
        """
        获取市场情绪指标
        
        Returns:
            市场情绪字典
        """
        sentiment = {
            'fear_greed_index': 50,
            'put_call_ratio': 1.0,
            'vix_level': 20,
            'flow_sentiment': 0,
            'overall_sentiment': 'neutral'
        }
        
        if PHASE3_AVAILABLE:
            try:
                import yfinance as yf
                
                if not symbol:
                    symbol = '^GSPC'
                
                ticker = yf.Ticker(symbol)
                
                try:
                    info = ticker.info
                    sentiment['market_cap'] = info.get('marketCap', 0)
                except:
                    pass
                
                try:
                    hist = ticker.history(period='1mo')
                    if not hist.empty:
                        returns = hist['Close'].pct_change().dropna()
                        sentiment['monthly_return'] = returns.sum()
                        sentiment['volatility'] = returns.std() * np.sqrt(252)
                except:
                    pass
                
            except Exception as e:
                print(f"[SentimentTracker] 获取情绪失败: {e}")
        
        sentiment['overall_sentiment'] = self._classify_sentiment(sentiment)
        self.last_update = datetime.now()
        
        return sentiment
    
    def _classify_sentiment(self, sentiment: Dict) -> str:
        """分类情绪"""
        score = 0
        
        monthly_return = sentiment.get('monthly_return', 0)
        if monthly_return > 0.05:
            score += 2
        elif monthly_return > 0:
            score += 1
        elif monthly_return < -0.05:
            score -= 2
        elif monthly_return < 0:
            score -= 1
        
        vix = sentiment.get('vix_level', 20)
        if vix < 15:
            score += 1
        elif vix > 30:
            score -= 1
        
        if score >= 2:
            return 'bullish'
        elif score <= -2:
            return 'bearish'
        else:
            return 'neutral'


# ==============================
# 运行入口 - 添加使用说明
# ==============================

if __name__ == "__main__":
    # Handle encoding for Windows console
    import sys
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    
    print("=" * 80)
    print("Industry-specific Valuation Analysis System - Phase 3 Enhanced")
    print("=" * 80)
    print("Macro background adjustments:")
    print("1. Japan lost 30 years: Low growth, low inflation, low interest rates")
    print("2. AI era wealth gap: Tech benefits, traditional sectors under pressure")
    print("3. K-society: Premium consumption stable, mid/low-end under pressure")
    print("4. Automation: Manufacturing and service jobs replaced by AI")
    print("5. China-specific risks: Real estate bubble, aging, decoupling")
    print("=" * 80)
    print("Three-scenario valuation differences:")
    print("  Pessimistic: Growth 0.01-0.05, Discount rate 0.12-0.18")
    print("  Neutral: Growth 0.03-0.10, Discount rate 0.09-0.13")
    print("  Optimistic: Growth 0.08-0.15, Discount rate 0.07-0.10")
    print("=" * 80)
    print("Global discount rate control (in Config class):")
    print("  1. No adjustment: Config.GLOBAL_DISCOUNT_RATE_ADJUSTMENT = 0.0")
    print("  2. +50%: Config.GLOBAL_DISCOUNT_RATE_ADJUSTMENT = 0.5")
    print("  3. +100%: Config.GLOBAL_DISCOUNT_RATE_ADJUSTMENT = 1.0")
    print(f"  Current setting: +{Config.GLOBAL_DISCOUNT_RATE_ADJUSTMENT * 100:.0f}%")
    print("=" * 80)
    
    # ===== Phase 3 Enhancement =====
    if PHASE3_AVAILABLE:
        print("\n" + "=" * 80)
        print("Phase 3 Enhancement Features")
        print("=" * 80)
        
        # 1. Initialize integrator
        integrator = Phase3ValuationIntegrator()
        
        # 2. Sensitivity analysis demo
        print("\n[1] Parameter Sensitivity Analysis...")
        test_params = {
            'discount_rate': 0.12,
            'terminal_growth_rate': 0.025,
            'risk_premium': 0.04,
            'margin_of_safety': 0.25
        }
        sensitivity_result = integrator.analyze_parameter_sensitivity(test_params)
        
        if sensitivity_result.get('available', False):
            print("\n  Sensitivity Results:")
            for param, info in sensitivity_result.get('parameters', {}).items():
                print(f"    - {param}: Importance={info.get('average_importance', 0):.4f}")
        
        # 3. Parameter recommendations
        print("\n[2] Parameter Recommendations...")
        recommendations = integrator.get_parameter_recommendations('Technology', sensitivity_result)
        print(f"  Confidence: {recommendations['confidence_level']}")
        for param, rec in recommendations.get('recommended_params', {}).items():
            print(f"    - {param}: {rec.get('range', 'N/A')}")
        
        # 4. Market sentiment
        print("\n[3] Market Sentiment Analysis...")
        sentiment_tracker = MarketSentimentTracker()
        market_sentiment = sentiment_tracker.get_market_sentiment()
        print(f"  Overall Sentiment: {market_sentiment.get('overall_sentiment', 'N/A')}")
        
        # 5. Sentiment-adjusted valuation demo
        print("\n[4] Sentiment-Adjusted Valuation Demo...")
        sample_symbol = "0700.HK"
        sample_base_iv = 450.0
        sentiment_valuation = integrator.apply_sentiment_to_valuation(
            sample_base_iv, sample_symbol, 0.20
        )
        print(f"  Symbol: {sample_symbol}")
        print(f"  Base IV: {sentiment_valuation['base_iv']:.2f}")
        print(f"  Adjusted IV: {sentiment_valuation['adjusted_iv']:.2f}")
        print(f"  Adjustment: {sentiment_valuation['adjustment_pct']:.2%}")
        print(f"  Sentiment Label: {sentiment_valuation.get('sentiment_label', 'N/A')}")
        
        print("\n" + "=" * 80)
        print("Phase 3 Enhancement Demo Complete")
        print("=" * 80)
    else:
        print("\n[Note] Phase 3 Enhancement not available, using basic version")
    
    print("\n" + "=" * 80)
    print("Starting core analysis...")
    print("=" * 80 + "\n")

    # Config.GLOBAL_DISCOUNT_RATE_ADJUSTMENT = 0.5  # Increase by 50%
    # Config.GLOBAL_DISCOUNT_RATE_ADJUSTMENT = 1.0  # Increase by 100%

    analyzer = IndustryEnhancedStockAnalyzer()
    analyzer.run_full_analysis()