"""
Comprehensive Stock Analysis System with Industry-Specific Valuation Models
Install dependencies: pip install yfinance pandas numpy schedule requests beautifulsoup4 lxml
"""
import yfinance as yf
import pandas as pd
import numpy as np
import schedule
import time
from datetime import datetime, timedelta
import warnings
import os
import json
import requests
from bs4 import BeautifulSoup
import math

warnings.filterwarnings('ignore')


# Configuration class
class Config:
    # Report configuration
    REPORT_DIR = "stock_reports"
    REPORT_NAME = "comprehensive_stock_analysis"

    # Updated stock list
    STOCK_LIST = [
        '0168.HK', '1579.HK', '9988.HK', '600459.SS', '600598.SS',
        '601611.SS', '002043.SZ', '000895.SZ', '6690.HK', '000937.SZ',
        '1811.HK', 'DIDIY', '600887.SS', '002415.SZ',
        '1277.HK', '1922.HK', '4336.HK', '6668.HK','0331.HK', '1730.HK',
        '000661.SZ', '000858.SZ',
        '002043.SZ', '002372.SZ', '002415.SZ', '002475.SZ', '002555.SZ',
        '002648.SZ', '002833.SZ', '002884.SZ', '600803.SS', '601100.SS',
        '601882.SS', '603195.SS', '603279.SS', '603288.SS', '603444.SS',
        '603565.SS', '603568.SS', '0322.HK', '0382.HK', '0635.HK',
        '0700.HK', '1161.HK', '1354.HK', '1428.HK', '1692.HK',
        '1969.HK', '2360.HK', '2442.HK', '2529.HK', '3316.HK',
        '3880.HK', '3998.HK', '4333.HK', '4338.HK', '300124.SZ',
        '300415.SZ', '300760.SS', '300979.SZ'
    ]

    # Stock configuration
    STOCK_CONFIGS = {
        '0168.HK': {'name': 'Tsingtao Brewery', 'target_price': 75, 'check_news': True, 'check_dividend': True,
                    'industry': 'Food & Beverage'},
        '1579.HK': {'name': 'Yi Hai International', 'target_price': 15, 'check_news': True, 'check_dividend': True,
                    'industry': 'Food'},
        '9988.HK': {'name': 'Alibaba', 'target_price': 90, 'check_news': True, 'check_dividend': False,
                    'industry': 'Internet'},
        '600459.SS': {'name': 'Guizhou Platinum Industry', 'target_price': 18, 'check_news': True,
                      'check_dividend': True,
                      'industry': 'Non-ferrous Metals'},
        '600598.SS': {'name': 'Beida荒', 'target_price': 15, 'check_news': True, 'check_dividend': True,
                      'industry': 'Agriculture'},
        '601611.SS': {'name': 'China Nuclear Construction', 'target_price': 8, 'check_news': True,
                      'check_dividend': True,
                      'industry': 'Construction'},
        '002043.SZ': {'name': 'Tubao', 'target_price': 12, 'check_news': True, 'check_dividend': True,
                      'industry': 'Building Materials'},
        '000895.SZ': {'name': 'Shuanghui Development', 'target_price': 28, 'check_news': True, 'check_dividend': True,
                      'industry': 'Food Processing'},
        '6690.HK': {'name': 'Haier Smart Home', 'target_price': 30, 'check_news': True, 'check_dividend': True,
                    'industry': 'Home Appliances'},
        '000937.SZ': {'name': 'Jizhong Energy', 'target_price': 8, 'check_news': True, 'check_dividend': True,
                      'industry': 'Coal'},
        '1811.HK': {'name': 'CGNPC Power', 'target_price': 2.5, 'check_news': True, 'check_dividend': True,
                    'industry': 'Power'},
        'DIDIY': {'name': 'Didi', 'target_price': 4, 'check_news': True, 'check_dividend': False,
                  'industry': 'Internet Transportation'},
        '600887.SS': {'name': 'Yili Group', 'target_price': 30, 'check_news': True, 'check_dividend': True,
                      'industry': 'Dairy Products'},
        '002415.SZ': {'name': 'Hikvision', 'target_price': 40, 'check_news': True, 'check_dividend': True,
                      'industry': 'Security'},
        '1277.HK': {'name': 'Qilu Expressway', 'target_price': 2.5, 'check_news': True, 'check_dividend': True,
                    'industry': 'Transportation'},
        '1922.HK': {'name': 'Goldwind Technology', 'target_price': 10, 'check_news': True, 'check_dividend': True,
                    'industry': 'New Energy'},
        '4336.HK': {'name': 'Hualian University Group', 'target_price': 1.5, 'check_news': True, 'check_dividend': True,
                    'industry': 'Education'},
        '0331.HK': {'name': 'Panda Express', 'target_price': 0.8, 'check_news': True, 'check_dividend': True,
                    'industry': 'Food Service'},
        '1730.HK': {'name': 'Oriental Garden Health', 'target_price': 1.0, 'check_news': True, 'check_dividend': True,
                    'industry': 'Property Management'},
        '1755.HK': {'name': 'E-house Enterprise', 'target_price': 2.0, 'check_news': True, 'check_dividend': True,
                    'industry': 'Real Estate Services'},
        '2293.HK': {'name': 'Mobvista', 'target_price': 3.0, 'check_news': True, 'check_dividend': True,
                    'industry': 'Internet Advertising'},
        '000661.SZ': {'name': 'Changchun High-tech', 'target_price': 150, 'check_news': True, 'check_dividend': True,
                      'industry': 'Biopharmaceuticals'},
        '000858.SZ': {'name': 'Wuliangye', 'target_price': 180, 'check_news': True, 'check_dividend': True,
                      'industry': 'Baijiu'},
        '002032.SZ': {'name': 'Supor', 'target_price': 35, 'check_news': True, 'check_dividend': True,
                      'industry': 'Small Appliances'},
        '002043.SZ': {'name': 'Tubao', 'target_price': 12, 'check_news': True, 'check_dividend': True,
                      'industry': 'Building Materials'},
        '002372.SZ': {'name': 'Weixing New Material', 'target_price': 20, 'check_news': True, 'check_dividend': True,
                      'industry': 'Building Materials'},
        '002415.SZ': {'name': 'Hikvision', 'target_price': 40, 'check_news': True, 'check_dividend': True,
                      'industry': 'Security'},
        '002475.SZ': {'name': 'Luxshare Precision', 'target_price': 45, 'check_news': True, 'check_dividend': True,
                      'industry': 'Electronics Manufacturing'},
        '002555.SZ': {'name': '37 Interactive', 'target_price': 20, 'check_news': True, 'check_dividend': True,
                      'industry': 'Gaming'},
        '002648.SZ': {'name': 'Satellite Chemical', 'target_price': 25, 'check_news': True, 'check_dividend': True,
                      'industry': 'Chemical'},
        '002833.SZ': {'name': 'Hongya CNC', 'target_price': 30, 'check_news': True, 'check_dividend': True,
                      'industry': 'Machinery'},
        '002884.SZ': {'name': 'Lingxiao Pump', 'target_price': 25, 'check_news': True, 'check_dividend': True,
                      'industry': 'Machinery'},
        '600803.SS': {'name': 'Xinao Energy', 'target_price': 15, 'check_news': True, 'check_dividend': True,
                      'industry': 'Gas'},
        '601100.SS': {'name': 'Hengli Hydraulic', 'target_price': 70, 'check_news': True, 'check_dividend': True,
                      'industry': 'Machinery'},
        '601882.SS': {'name': 'Haitian Precision', 'target_price': 25, 'check_news': True, 'check_dividend': True,
                      'industry': 'Machinery'},
        '603195.SS': {'name': 'Bull Group', 'target_price': 150, 'check_news': True, 'check_dividend': True,
                      'industry': 'Small Appliances'},
        '603279.SS': {'name': 'Changrunfa', 'target_price': 15, 'check_news': True, 'check_dividend': True,
                      'industry': 'Chemical'},
        '603288.SS': {'name': 'Haitian Flavour', 'target_price': 100, 'check_news': True, 'check_dividend': True,
                      'industry': 'Seasoning'},
        '603444.SS': {'name': 'Gibbons', 'target_price': 300, 'check_news': True, 'check_dividend': True,
                      'industry': 'Gaming'},
        '603565.SS': {'name': 'Zhonggu Logistics', 'target_price': 25, 'check_news': True, 'check_dividend': True,
                      'industry': 'Logistics'},
        '603568.SS': {'name': 'Weiming Environmental', 'target_price': 30, 'check_news': True, 'check_dividend': True,
                      'industry': 'Environmental Protection'},
        '0322.HK': {'name': 'Tingyi Holdings', 'target_price': 20, 'check_news': True, 'check_dividend': True,
                    'industry': 'Food & Beverage'},
        '0382.HK': {'name': 'China Fertilizer', 'target_price': 2.5, 'check_news': True, 'check_dividend': True,
                    'industry': 'Fertilizer'},
        '0635.HK': {'name': 'Mass Transit Railway', 'target_price': 2.0, 'check_news': True, 'check_dividend': True,
                    'industry': 'Utilities'},
        '0700.HK': {'name': 'Tencent', 'target_price': 400, 'check_news': True, 'check_dividend': False,
                    'industry': 'Internet'},
        '1161.HK': {'name': 'CGN New Energy', 'target_price': 5.0, 'check_news': True, 'check_dividend': True,
                    'industry': 'New Energy'},
        '1354.HK': {'name': 'Zhongzhou Securities', 'target_price': 3.0, 'check_news': True, 'check_dividend': True,
                    'industry': 'Securities'},
        '1428.HK': {'name': 'Sinochem Holdings', 'target_price': 3.0, 'check_news': True, 'check_dividend': True,
                    'industry': 'Chemical'},
        '1692.HK': {'name': 'China Resources Land', 'target_price': 1.5, 'check_news': True, 'check_dividend': True,
                    'industry': 'Real Estate'},
        '1969.HK': {'name': 'COSCO Shipping', 'target_price': 15, 'check_news': True, 'check_dividend': True,
                    'industry': 'Shipping'},
        '2360.HK': {'name': 'Bank of China', 'target_price': 3.5, 'check_news': True, 'check_dividend': True,
                    'industry': 'Banking'},
        '2442.HK': {'name': 'BOC Hong Kong', 'target_price': 30, 'check_news': True, 'check_dividend': True,
                    'industry': 'Banking'},
        '2529.HK': {'name': 'Guangshen Railway', 'target_price': 3.0, 'check_news': True, 'check_dividend': True,
                    'industry': 'Railway'},
        '3316.HK': {'name': 'SF Express', 'target_price': 60, 'check_news': True, 'check_dividend': True,
                    'industry': 'Courier'},
        '3880.HK': {'name': 'Blue-Harmony Interactive', 'target_price': 1.5, 'check_news': True, 'check_dividend': True,
                    'industry': 'Gaming'},
        '3998.HK': {'name': 'China Coal Energy', 'target_price': 5.0, 'check_news': True, 'check_dividend': True,
                    'industry': 'Coal'},
        '4333.HK': {'name': 'Hualian University Group', 'target_price': 1.2, 'check_news': True, 'check_dividend': True,
                    'industry': 'Education'},
        '4338.HK': {'name': 'Guangdong Construction', 'target_price': 5.0, 'check_news': True, 'check_dividend': True,
                    'industry': 'Construction'},
        '300124.SZ': {'name': 'Inovance Technology', 'target_price': 70, 'check_news': True, 'check_dividend': True,
                      'industry': 'Automation'},
        '300415.SZ': {'name': 'Yizumi', 'target_price': 20, 'check_news': True, 'check_dividend': True,
                      'industry': 'Machinery'},
        '300760.SS': {'name': 'Mindray Medical', 'target_price': 350, 'check_news': True, 'check_dividend': True,
                      'industry': 'Medical Devices'},
        '300979.SZ': {'name': 'Hualite Group', 'target_price': 100, 'check_news': True, 'check_dividend': True,
                      'industry': 'Footwear Manufacturing'}
    }

    # Industry-specific DCF parameters with conservative traditional industry focus
    INDUSTRY_PARAMS = {
        # Traditional industries - Drastically reduced expectations
        'Food & Beverage': {'growth_rate': 0.005, 'discount_rate': 0.10, 'terminal_growth': 0.002,
                            'dividend_weight': 0.8,
                            'dividend_growth': 0.005},  # 增长率下调75%，折现率提高
        'Food': {'growth_rate': 0.005, 'discount_rate': 0.10, 'terminal_growth': 0.002, 'dividend_weight': 0.8,
                 'dividend_growth': 0.005},
        'Food Processing': {'growth_rate': 0.005, 'discount_rate': 0.10, 'terminal_growth': 0.002,
                            'dividend_weight': 0.8,
                            'dividend_growth': 0.005},
        'Dairy Products': {'growth_rate': 0.005, 'discount_rate': 0.10, 'terminal_growth': 0.002,
                           'dividend_weight': 0.8,
                           'dividend_growth': 0.005},
        'Baijiu': {'growth_rate': 0.01, 'discount_rate': 0.09, 'terminal_growth': 0.003, 'dividend_weight': 0.8,
                   'dividend_growth': 0.01},  # 相对防御性较强，但增长率仍下调67%
        'Non-ferrous Metals': {'growth_rate': -0.01, 'discount_rate': 0.11, 'terminal_growth': -0.005,
                               'dividend_weight': 0.6, 'dividend_growth': -0.02},  # 负增长，高风险
        'Agriculture': {'growth_rate': -0.005, 'discount_rate': 0.10, 'terminal_growth': -0.003, 'dividend_weight': 0.6,
                        'dividend_growth': 0.00},
        'Construction': {'growth_rate': -0.02, 'discount_rate': 0.12, 'terminal_growth': -0.01, 'dividend_weight': 0.4,
                         'dividend_growth': -0.03},  # 建筑业负增长，反映日本经验
        'Building Materials': {'growth_rate': -0.02, 'discount_rate': 0.12, 'terminal_growth': -0.01,
                               'dividend_weight': 0.4, 'dividend_growth': -0.03},
        'Home Appliances': {'growth_rate': 0.005, 'discount_rate': 0.11, 'terminal_growth': 0.002,
                            'dividend_weight': 0.7,
                            'dividend_growth': 0.00},
        'Small Appliances': {'growth_rate': 0.003, 'discount_rate': 0.11, 'terminal_growth': 0.001,
                             'dividend_weight': 0.6, 'dividend_growth': 0.00},
        'Seasoning': {'growth_rate': 0.01, 'discount_rate': 0.10, 'terminal_growth': 0.003, 'dividend_weight': 0.8,
                      'dividend_growth': 0.01},  # 品牌忠诚度提供一定防御
        'Coal': {'growth_rate': -0.03, 'discount_rate': 0.12, 'terminal_growth': -0.015, 'dividend_weight': 0.7,
                 'dividend_growth': -0.05},  # 夕阳行业加速下滑
        'Power': {'growth_rate': 0.003, 'discount_rate': 0.09, 'terminal_growth': 0.001, 'dividend_weight': 0.9,
                  'dividend_growth': 0.005},  # 公用事业相对稳定
        'Transportation': {'growth_rate': 0.002, 'discount_rate': 0.10, 'terminal_growth': 0.001,
                           'dividend_weight': 0.7,
                           'dividend_growth': 0.00},
        'Shipping': {'growth_rate': -0.01, 'discount_rate': 0.12, 'terminal_growth': -0.005, 'dividend_weight': 0.5,
                     'dividend_growth': -0.02},  # 高度周期性行业
        'Logistics': {'growth_rate': 0.01, 'discount_rate': 0.10, 'terminal_growth': 0.003, 'dividend_weight': 0.6,
                      'dividend_growth': 0.00},
        'Courier': {'growth_rate': 0.02, 'discount_rate': 0.10, 'terminal_growth': 0.005, 'dividend_weight': 0.6,
                    'dividend_growth': 0.00},  # 相对增速较高但大幅下调
        'Banking': {'growth_rate': 0.00, 'discount_rate': 0.09, 'terminal_growth': 0.000, 'dividend_weight': 0.9,
                    'dividend_growth': 0.00},  # 零增长，反映日本银行困境
        'Securities': {'growth_rate': 0.005, 'discount_rate': 0.11, 'terminal_growth': 0.002, 'dividend_weight': 0.5,
                       'dividend_growth': -0.01},  # 波动性大，增长有限
        'Real Estate': {'growth_rate': -0.03, 'discount_rate': 0.13, 'terminal_growth': -0.015, 'dividend_weight': 0.6,
                        'dividend_growth': -0.04},  # 房地产负增长，高风险
        'Real Estate Services': {'growth_rate': 0.005, 'discount_rate': 0.10, 'terminal_growth': 0.002,
                                 'dividend_weight': 0.6, 'dividend_growth': 0.00},
        'Property Management': {'growth_rate': 0.02, 'discount_rate': 0.10, 'terminal_growth': 0.005,
                                'dividend_weight': 0.7, 'dividend_growth': 0.01},  # 物业仍有一定增长
        'Utilities': {'growth_rate': 0.002, 'discount_rate': 0.08, 'terminal_growth': 0.001, 'dividend_weight': 0.95,
                      'dividend_growth': 0.005},  # 公用事业非常稳定
        'Gas': {'growth_rate': 0.002, 'discount_rate': 0.09, 'terminal_growth': 0.001, 'dividend_weight': 0.9,
                'dividend_growth': 0.005},  # 稳定，高股息
        'Environmental Protection': {'growth_rate': 0.02, 'discount_rate': 0.10, 'terminal_growth': 0.008,
                                     'dividend_weight': 0.5, 'dividend_growth': 0.00},  # 政策支持，但增速下调
        'Education': {'growth_rate': 0.005, 'discount_rate': 0.11, 'terminal_growth': 0.002, 'dividend_weight': 0.3,
                      'dividend_growth': -0.01},  # 监管风险高
        'Food Service': {'growth_rate': 0.003, 'discount_rate': 0.11, 'terminal_growth': 0.001, 'dividend_weight': 0.5,
                         'dividend_growth': -0.01},  # 竞争激烈，增长有限
        'Fertilizer': {'growth_rate': 0.00, 'discount_rate': 0.10, 'terminal_growth': 0.000, 'dividend_weight': 0.6,
                       'dividend_growth': 0.00},  # 商品行业零增长
        'Footwear Manufacturing': {'growth_rate': -0.005, 'discount_rate': 0.12, 'terminal_growth': -0.003,
                                   'dividend_weight': 0.4, 'dividend_growth': -0.02},  # 竞争激烈，负增长

        # Growth industries - Drastically reduced growth expectations
        'Internet': {'growth_rate': 0.04, 'discount_rate': 0.14, 'terminal_growth': 0.015, 'dividend_weight': 0.2,
                     'dividend_growth': 0.00},  # 互联网增长率从12%降至4%
        'Internet Transportation': {'growth_rate': 0.03, 'discount_rate': 0.15, 'terminal_growth': 0.012,
                                    'dividend_weight': 0.1, 'dividend_growth': 0.00},
        'Internet Advertising': {'growth_rate': 0.03, 'discount_rate': 0.13, 'terminal_growth': 0.012,
                                 'dividend_weight': 0.15, 'dividend_growth': 0.00},
        'Security': {'growth_rate': 0.03, 'discount_rate': 0.12, 'terminal_growth': 0.01, 'dividend_weight': 0.3,
                     'dividend_growth': 0.00},  # 安防行业增速下调
        'Biopharmaceuticals': {'growth_rate': 0.04, 'discount_rate': 0.12, 'terminal_growth': 0.015,
                               'dividend_weight': 0.2, 'dividend_growth': 0.00},  # 医药仍有防御性但增速下调
        'Medical Devices': {'growth_rate': 0.03, 'discount_rate': 0.11, 'terminal_growth': 0.01, 'dividend_weight': 0.3,
                            'dividend_growth': 0.00},
        'Gaming': {'growth_rate': 0.03, 'discount_rate': 0.13, 'terminal_growth': 0.01, 'dividend_weight': 0.2,
                   'dividend_growth': 0.00},  # 游戏行业增速大幅下调
        'Electronics Manufacturing': {'growth_rate': 0.02, 'discount_rate': 0.12, 'terminal_growth': 0.008,
                                      'dividend_weight': 0.3, 'dividend_growth': 0.00},  # 制造业增长有限
        'Chemical': {'growth_rate': 0.01, 'discount_rate': 0.11, 'terminal_growth': 0.005, 'dividend_weight': 0.4,
                     'dividend_growth': 0.00},
        'Machinery': {'growth_rate': 0.01, 'discount_rate': 0.12, 'terminal_growth': 0.005, 'dividend_weight': 0.4,
                      'dividend_growth': 0.00},
        'Automation': {'growth_rate': 0.03, 'discount_rate': 0.12, 'terminal_growth': 0.01, 'dividend_weight': 0.3,
                       'dividend_growth': 0.00},  # 自动化仍有一定增长
        'New Energy': {'growth_rate': 0.05, 'discount_rate': 0.13, 'terminal_growth': 0.02, 'dividend_weight': 0.2,
                       'dividend_growth': 0.00},  # 新能源仍有增长但幅度下调

        'default': {'growth_rate': 0.015, 'discount_rate': 0.11, 'terminal_growth': 0.005, 'dividend_weight': 0.5,
                    'dividend_growth': 0.00}
    }

    # Model weights for different industries - Reduced expectations reflecting "Japanization" scenario
    MODEL_WEIGHTS = {
        # Traditional industries - Reduced DCF weight, increased PB weight (资产重估)
        'Food & Beverage': {'pessimistic': [0.3, 0.3, 0.2, 0.2], 'neutral': [0.4, 0.25, 0.2, 0.15],
                            'optimistic': [0.5, 0.2, 0.15, 0.15]},  # DCF权重降低
        'Food': {'pessimistic': [0.3, 0.3, 0.2, 0.2], 'neutral': [0.4, 0.25, 0.2, 0.15],
                 'optimistic': [0.5, 0.2, 0.15, 0.15]},
        'Food Processing': {'pessimistic': [0.3, 0.3, 0.2, 0.2], 'neutral': [0.4, 0.25, 0.2, 0.15],
                            'optimistic': [0.5, 0.2, 0.15, 0.15]},
        'Dairy Products': {'pessimistic': [0.3, 0.3, 0.2, 0.2], 'neutral': [0.4, 0.25, 0.2, 0.15],
                           'optimistic': [0.5, 0.2, 0.15, 0.15]},
        'Baijiu': {'pessimistic': [0.4, 0.25, 0.2, 0.15], 'neutral': [0.5, 0.2, 0.15, 0.15],
                   'optimistic': [0.6, 0.15, 0.15, 0.10]},  # 高毛利行业仍有防御性
        'Non-ferrous Metals': {'pessimistic': [0.2, 0.3, 0.3, 0.2], 'neutral': [0.3, 0.25, 0.3, 0.15],
                               'optimistic': [0.4, 0.2, 0.25, 0.15]},  # 增加PB权重
        'Agriculture': {'pessimistic': [0.2, 0.3, 0.3, 0.2], 'neutral': [0.3, 0.25, 0.3, 0.15],
                        'optimistic': [0.4, 0.2, 0.25, 0.15]},
        'Construction': {'pessimistic': [0.1, 0.3, 0.4, 0.2], 'neutral': [0.2, 0.25, 0.35, 0.2],
                         'optimistic': [0.3, 0.2, 0.3, 0.2]},  # 建筑行业大幅降低DCF
        'Building Materials': {'pessimistic': [0.1, 0.3, 0.4, 0.2], 'neutral': [0.2, 0.25, 0.35, 0.2],
                               'optimistic': [0.3, 0.2, 0.3, 0.2]},
        'Home Appliances': {'pessimistic': [0.2, 0.3, 0.3, 0.2], 'neutral': [0.3, 0.25, 0.3, 0.15],
                            'optimistic': [0.4, 0.2, 0.25, 0.15]},
        'Small Appliances': {'pessimistic': [0.2, 0.3, 0.3, 0.2], 'neutral': [0.3, 0.25, 0.3, 0.15],
                             'optimistic': [0.4, 0.2, 0.25, 0.15]},
        'Seasoning': {'pessimistic': [0.3, 0.3, 0.2, 0.2], 'neutral': [0.4, 0.25, 0.2, 0.15],
                      'optimistic': [0.5, 0.2, 0.15, 0.15]},
        'Coal': {'pessimistic': [0.1, 0.3, 0.4, 0.2], 'neutral': [0.2, 0.25, 0.35, 0.2],
                 'optimistic': [0.3, 0.2, 0.3, 0.2]},  # 夕阳行业大幅降低DCF
        'Power': {'pessimistic': [0.2, 0.3, 0.3, 0.2], 'neutral': [0.3, 0.25, 0.3, 0.15],
                  'optimistic': [0.4, 0.2, 0.25, 0.15]},  # 公用事业相对稳定
        'Transportation': {'pessimistic': [0.2, 0.3, 0.3, 0.2], 'neutral': [0.3, 0.25, 0.3, 0.15],
                           'optimistic': [0.4, 0.2, 0.25, 0.15]},
        'Shipping': {'pessimistic': [0.1, 0.3, 0.4, 0.2], 'neutral': [0.2, 0.25, 0.35, 0.2],
                     'optimistic': [0.3, 0.2, 0.3, 0.2]},  # 周期性行业
        'Logistics': {'pessimistic': [0.2, 0.3, 0.3, 0.2], 'neutral': [0.3, 0.25, 0.3, 0.15],
                      'optimistic': [0.4, 0.2, 0.25, 0.15]},
        'Courier': {'pessimistic': [0.2, 0.3, 0.3, 0.2], 'neutral': [0.3, 0.25, 0.3, 0.15],
                    'optimistic': [0.4, 0.2, 0.25, 0.15]},
        'Banking': {'pessimistic': [0.1, 0.2, 0.5, 0.2], 'neutral': [0.2, 0.15, 0.45, 0.2],
                    'optimistic': [0.3, 0.1, 0.4, 0.2]},  # 银行业主要看PB（日本经验）
        'Securities': {'pessimistic': [0.1, 0.3, 0.4, 0.2], 'neutral': [0.2, 0.25, 0.35, 0.2],
                       'optimistic': [0.3, 0.2, 0.3, 0.2]},
        'Real Estate': {'pessimistic': [0.1, 0.2, 0.5, 0.2], 'neutral': [0.15, 0.15, 0.5, 0.2],
                        'optimistic': [0.2, 0.1, 0.5, 0.2]},  # 房地产主要看PB（日本教训）
        'Real Estate Services': {'pessimistic': [0.2, 0.3, 0.3, 0.2], 'neutral': [0.3, 0.25, 0.3, 0.15],
                                 'optimistic': [0.4, 0.2, 0.25, 0.15]},
        'Property Management': {'pessimistic': [0.2, 0.3, 0.3, 0.2], 'neutral': [0.3, 0.25, 0.3, 0.15],
                                'optimistic': [0.4, 0.2, 0.25, 0.15]},
        'Utilities': {'pessimistic': [0.2, 0.3, 0.3, 0.2], 'neutral': [0.3, 0.25, 0.3, 0.15],
                      'optimistic': [0.4, 0.2, 0.25, 0.15]},
        'Gas': {'pessimistic': [0.2, 0.3, 0.3, 0.2], 'neutral': [0.3, 0.25, 0.3, 0.15],
                'optimistic': [0.4, 0.2, 0.25, 0.15]},
        'Environmental Protection': {'pessimistic': [0.2, 0.3, 0.3, 0.2], 'neutral': [0.3, 0.25, 0.3, 0.15],
                                     'optimistic': [0.4, 0.2, 0.25, 0.15]},
        'Education': {'pessimistic': [0.2, 0.3, 0.3, 0.2], 'neutral': [0.3, 0.25, 0.3, 0.15],
                      'optimistic': [0.4, 0.2, 0.25, 0.15]},
        'Food Service': {'pessimistic': [0.2, 0.3, 0.3, 0.2], 'neutral': [0.3, 0.25, 0.3, 0.15],
                         'optimistic': [0.4, 0.2, 0.25, 0.15]},
        'Fertilizer': {'pessimistic': [0.2, 0.3, 0.3, 0.2], 'neutral': [0.3, 0.25, 0.3, 0.15],
                       'optimistic': [0.4, 0.2, 0.25, 0.15]},
        'Footwear Manufacturing': {'pessimistic': [0.1, 0.3, 0.4, 0.2], 'neutral': [0.2, 0.25, 0.35, 0.2],
                                   'optimistic': [0.3, 0.2, 0.3, 0.2]},

        # Growth industries - Drastically reduced expectations for growth models
        'Internet': {'pessimistic': [0.1, 0.3, 0.3, 0.3], 'neutral': [0.2, 0.25, 0.3, 0.25],
                     'optimistic': [0.3, 0.2, 0.25, 0.25]},  # 互联网增长大幅放缓
        'Internet Transportation': {'pessimistic': [0.1, 0.3, 0.3, 0.3], 'neutral': [0.2, 0.25, 0.3, 0.25],
                                    'optimistic': [0.3, 0.2, 0.25, 0.25]},
        'Internet Advertising': {'pessimistic': [0.1, 0.3, 0.3, 0.3], 'neutral': [0.2, 0.25, 0.3, 0.25],
                                 'optimistic': [0.3, 0.2, 0.25, 0.25]},
        'Security': {'pessimistic': [0.2, 0.3, 0.3, 0.2], 'neutral': [0.3, 0.25, 0.3, 0.15],
                     'optimistic': [0.4, 0.2, 0.25, 0.15]},
        'Biopharmaceuticals': {'pessimistic': [0.2, 0.3, 0.3, 0.2], 'neutral': [0.3, 0.25, 0.3, 0.15],
                               'optimistic': [0.4, 0.2, 0.25, 0.15]},  # 仍有一定防御性
        'Medical Devices': {'pessimistic': [0.2, 0.3, 0.3, 0.2], 'neutral': [0.3, 0.25, 0.3, 0.15],
                            'optimistic': [0.4, 0.2, 0.25, 0.15]},
        'Gaming': {'pessimistic': [0.1, 0.3, 0.3, 0.3], 'neutral': [0.2, 0.25, 0.3, 0.25],
                   'optimistic': [0.3, 0.2, 0.25, 0.25]},  # 娱乐行业受经济影响大
        'Electronics Manufacturing': {'pessimistic': [0.1, 0.3, 0.4, 0.2], 'neutral': [0.2, 0.25, 0.35, 0.2],
                                      'optimistic': [0.3, 0.2, 0.3, 0.2]},  # 制造业
        'Chemical': {'pessimistic': [0.1, 0.3, 0.4, 0.2], 'neutral': [0.2, 0.25, 0.35, 0.2],
                     'optimistic': [0.3, 0.2, 0.3, 0.2]},
        'Machinery': {'pessimistic': [0.1, 0.3, 0.4, 0.2], 'neutral': [0.2, 0.25, 0.35, 0.2],
                      'optimistic': [0.3, 0.2, 0.3, 0.2]},
        'Automation': {'pessimistic': [0.2, 0.3, 0.3, 0.2], 'neutral': [0.3, 0.25, 0.3, 0.15],
                       'optimistic': [0.4, 0.2, 0.25, 0.15]},  # 自动化仍有结构性需求
        'New Energy': {'pessimistic': [0.1, 0.3, 0.3, 0.3], 'neutral': [0.2, 0.25, 0.3, 0.25],
                       'optimistic': [0.3, 0.2, 0.25, 0.25]},  # 新能源增长预期下调

        'default': {'pessimistic': [0.2, 0.3, 0.3, 0.2], 'neutral': [0.3, 0.25, 0.3, 0.15],
                    'optimistic': [0.4, 0.2, 0.25, 0.15]}
    }

    # Monitoring parameters
    CHECK_INTERVAL_MINUTES = 60
    MA_PERIODS = [10, 20, 50]
    PRICE_CHANGE_THRESHOLD = 0.05
    BATCH_SIZE = 3  # Reduced to avoid request limits
    MIN_PRICE = 0.01
    MAX_STOCKS_PER_TABLE = 20

    # News keywords
    KEYWORDS = {
        'buyback': ['buyback', 'share buyback', 'stock repurchase', 'repurchase'],
        'insider_buying': ['insider buying', 'management buying', 'internal buying'],
        'dividend': ['dividend', 'dividend payment', 'dividend distribution'],
        'earnings': ['earnings', 'financial results', 'performance'],
        'warning': ['warning', 'risk', 'decline'],
        'acquisition': ['acquisition', 'merger', 'takeover'],
        'guidance': ['outlook', 'guidance', 'forecast'],
        'management_change': ['management change', 'executive change'],
        'restructuring': ['restructuring', 'reorganization'],
        'new_product': ['new product', 'product launch'],
    }


# Advanced intrinsic value calculator with industry-specific models
class AdvancedIntrinsicValueCalculator:
    @staticmethod
    def calculate_dcf_value(fcf, growth_rate, discount_rate, terminal_growth, years=5):
        """
        修正的DCF计算
        公式: PV = Σ [FCF_t / (1+r)^t] + [TV / (1+r)^n]
        TV = FCF_n * (1+g_terminal) / (r - g_terminal)
        """
        if fcf is None or fcf <= 0 or discount_rate <= 0 or terminal_growth >= discount_rate:
            return None

        # 添加合理性检查
        # 1. 增长率不能超过折现率
        if growth_rate >= discount_rate * 0.8:
            growth_rate = discount_rate * 0.8

        # 2. 永续增长率不能超过经济增长率上限
        terminal_growth = min(terminal_growth, 0.03)  # 不超过3%

        # 3. 市盈率上限检查
        max_pe = discount_rate / (discount_rate - terminal_growth)
        if max_pe > 30:  # 合理上限
            terminal_growth = discount_rate - discount_rate / 30

        try:
            present_values = []

            # 预测期现金流现值
            for year in range(1, years + 1):
                future_fcf = fcf * ((1 + growth_rate) ** year)
                pv = future_fcf / ((1 + discount_rate) ** year)
                present_values.append(pv)

            # 终值计算
            final_fcf = fcf * ((1 + growth_rate) ** years)
            if discount_rate > terminal_growth:
                terminal_value = final_fcf * (1 + terminal_growth) / (discount_rate - terminal_growth)
            else:
                # 如果终值增长率大于折现率，使用更保守的方法
                terminal_value = final_fcf * 10  # 简化的保守估计

            # 终值现值
            pv_terminal = terminal_value / ((1 + discount_rate) ** years)

            # 总现值
            total_pv = sum(present_values) + pv_terminal

            return max(total_pv, 0)
        except Exception as e:
            print(f"DCF计算错误: {e}")
            return None

    @staticmethod
    def calculate_dividend_discount_model(annual_dividend, discount_rate, dividend_growth_rate, years=10):
        """
        修正的股息折现模型
        """
        if annual_dividend is None or annual_dividend <= 0 or discount_rate <= 0:
            return None

        try:
            present_values = []

            for year in range(1, years + 1):
                future_dividend = annual_dividend * ((1 + dividend_growth_rate) ** year)
                pv = future_dividend / ((1 + discount_rate) ** year)
                present_values.append(pv)

            # 终值计算
            if discount_rate > dividend_growth_rate:
                terminal_value = (annual_dividend * ((1 + dividend_growth_rate) ** years) *
                                  (1 + dividend_growth_rate)) / (discount_rate - dividend_growth_rate)
                pv_terminal = terminal_value / ((1 + discount_rate) ** years)
                total_value = sum(present_values) + pv_terminal
            else:
                # 增长过快时仅使用有限期
                total_value = sum(present_values)

            return max(total_value, 0)
        except Exception as e:
            print(f"DDM计算错误: {e}")
            return None

    @staticmethod
    def calculate_pe_value(current_eps, industry_pe):
        """
        修正的PE估值
        """
        if current_eps is None or current_eps <= 0 or industry_pe is None or industry_pe <= 0:
            return None
        return current_eps * industry_pe

    @staticmethod
    def calculate_pb_value(book_value, industry_pb):
        """
        修正的PB估值
        """
        if book_value is None or book_value <= 0 or industry_pb is None or industry_pb <= 0:
            return None
        return book_value * industry_pb

    @staticmethod
    def calculate_scenario_valuations_by_industry(current_price, info, financials, industry):
        """
        修正的场景估值计算
        """
        try:
            # 获取行业参数
            industry_params = Config.INDUSTRY_PARAMS.get(industry, Config.INDUSTRY_PARAMS['default'])
            model_weights = Config.MODEL_WEIGHTS.get(industry, Config.MODEL_WEIGHTS['default'])

            # 获取基础数据
            fcf = info.get('freeCashflow', 0)
            if not fcf or fcf <= 0:
                fcf = info.get('operatingCashflow', 0)

            shares = info.get('sharesOutstanding', 1)
            eps = info.get('trailingEps', 0)
            book_value = info.get('bookValue', 0)
            dividend_yield = info.get('dividendYield', 0)

            # 计算年化股息 - 修正：dividend_yield是百分比
            if dividend_yield and current_price > 0:
                annual_dividend = current_price * (dividend_yield / 100)
            else:
                annual_dividend = 0

            if shares <= 0:
                print(f"警告：股票 {info.get('symbol', 'Unknown')} 的流通股数为0")
                return None

            scenarios = {
                'pessimistic': {'multiplier': 0.5},
                'neutral': {'multiplier': 1.0},
                'optimistic': {'multiplier': 2}
            }

            results = {}

            for scenario_name, scenario_params in scenarios.items():
                multiplier = scenario_params['multiplier']

                # 应用情景调整
                adj_growth = industry_params['growth_rate'] * multiplier
                adj_discount = industry_params['discount_rate'] / multiplier if multiplier > 0 else industry_params[
                    'discount_rate']
                adj_terminal = industry_params['terminal_growth'] * multiplier

                # 限制增长率不能超过折现率
                adj_growth = min(adj_growth, adj_discount * 0.9)
                adj_terminal = min(adj_terminal, adj_discount * 0.8)

                # DCF估值
                dcf_val = AdvancedIntrinsicValueCalculator.calculate_dcf_value(
                    fcf=fcf,
                    growth_rate=adj_growth,
                    discount_rate=adj_discount,
                    terminal_growth=adj_terminal
                )

                # PE估值
                base_pe = 15 * multiplier  # 基础PE
                pe_val = AdvancedIntrinsicValueCalculator.calculate_pe_value(eps, base_pe)

                # PB估值
                base_pb = 2 * multiplier  # 基础PB
                pb_val = AdvancedIntrinsicValueCalculator.calculate_pb_value(book_value, base_pb)

                # DDM估值
                adj_dividend_growth = industry_params['dividend_growth'] * multiplier
                ddm_val = AdvancedIntrinsicValueCalculator.calculate_dividend_discount_model(
                    annual_dividend,
                    adj_discount,
                    adj_dividend_growth
                )

                # 获取权重
                weights = model_weights[scenario_name]
                w_dcf, w_pe, w_pb, w_ddm = weights

                # 计算每股价值并加权
                weighted_value = 0
                models = {}

                if dcf_val and shares > 0:
                    dcf_per_share = dcf_val / shares
                    if dcf_per_share > 0:
                        weighted_value += dcf_per_share * w_dcf
                        models['DCF'] = dcf_per_share

                if pe_val and pe_val > 0:
                    weighted_value += pe_val * w_pe
                    models['PE'] = pe_val

                if pb_val and pb_val > 0:
                    weighted_value += pb_val * w_pb
                    models['PB'] = pb_val

                if ddm_val and ddm_val > 0:
                    weighted_value += ddm_val * w_ddm
                    models['DDM'] = ddm_val

                ebitda = info.get('ebitda', 0)
                enterprise_value = info.get('enterpriseValue', 0)

                if ebitda > 0 and enterprise_value > 0:
                    ev_ebitda_ratio = enterprise_value / ebitda
                    # 如果DCF估值对应的EV/EBITDA过高，需要调整
                    if dcf_val and shares > 0:
                        implied_ev = dcf_val * shares
                        implied_ev_ebitda = implied_ev / ebitda if ebitda > 0 else 0

                        # 限制在合理范围内（如8-15倍）
                        if implied_ev_ebitda > 20:  # 过高
                            dcf_val = (ebitda * 15) / shares
                # 确保价值为正
                final_value = max(weighted_value, 0.01)  # 最小值为0.01

                results[scenario_name] = {
                    'value': final_value,
                    'models': models
                }

            return results
        except Exception as e:
            print(f"场景估值计算错误: {e}")
            return None


# Financial health indicator calculator
class FinancialHealthCalculator:
    @staticmethod
    def calculate_piotroski_f_score(info, financials):
        """
        修正的Piotroski F-Score计算
        Score from 0-9, higher is better
        """
        try:
            score = 0

            # 1. ROA > 0 (Profitability)
            net_income = info.get('netIncomeToCommon', 0)
            total_assets = info.get('totalAssets', 1)
            if total_assets > 0:
                roa = net_income / total_assets
                if roa > 0:
                    score += 1

            # 2. Operating Cash Flow > 0 (Profitability)
            operating_cf = info.get('operatingCashflow', 0)
            if operating_cf > 0:
                score += 1

            # 3. ROA improved (Profitability) - 简化处理
            if 'trailingEps' in info:
                try:
                    trailing_eps = float(info['trailingEps'])
                    if trailing_eps > 0:
                        score += 1
                except:
                    pass

            # 4. Operating Cash Flow > Net Income
            if operating_cf > net_income:
                score += 1

            # 5. Lower leverage ratio
            long_term_debt = info.get('longTermDebt', 0)
            total_equity = info.get('totalStockholderEquity', 1)
            if total_equity > 0:
                debt_to_equity = long_term_debt / total_equity
                if debt_to_equity < 0.5:  # 保守阈值
                    score += 1

            # 6. Higher current ratio
            current_assets = info.get('totalCurrentAssets', 0)
            current_liabilities = info.get('totalCurrentLiabilities', 1)
            if current_liabilities > 0:
                current_ratio = current_assets / current_liabilities
                if current_ratio > 1.0:
                    score += 1

            # 7. No new shares issued - 简化处理
            score += 1  # 假设没有增发

            # 8. Gross margin improved
            gross_profit = info.get('grossProfits', 0)
            revenue = info.get('totalRevenue', 1)
            if revenue > 0:
                gross_margin = gross_profit / revenue
                if gross_margin > 0.3:  # 合理阈值
                    score += 1

            # 9. Asset turnover improved
            if revenue > 0 and total_assets > 0:
                asset_turnover = revenue / total_assets
                if asset_turnover > 0.3:  # 合理阈值
                    score += 1

            return min(score, 9)
        except Exception as e:
            print(f"F-Score计算错误: {e}")
            return 0

    @staticmethod
    def calculate_financial_ratios(info):
        """
        修正的财务比率计算
        """
        try:
            ratios = {}

            # 流动性比率
            current_assets = info.get('totalCurrentAssets', 0)
            current_liabilities = info.get('totalCurrentLiabilities', 0)

            if current_liabilities > 0:
                ratios['current_ratio'] = current_assets / current_liabilities
            else:
                ratios['current_ratio'] = 0

            # 偿债能力比率
            total_debt = info.get('totalDebt', 0)
            total_equity = info.get('totalStockholderEquity', 0)

            if total_equity > 0:
                ratios['debt_to_equity'] = total_debt / total_equity
            else:
                ratios['debt_to_equity'] = 0

            # 盈利能力比率 - 修正：转换为百分比
            net_income = info.get('netIncomeToCommon', 0)
            revenue = info.get('totalRevenue', 0)
            total_assets = info.get('totalAssets', 0)

            if revenue > 0:
                ratios['net_margin'] = (net_income / revenue) * 100  # 百分比
            else:
                ratios['net_margin'] = 0

            if total_assets > 0:
                ratios['roa'] = (net_income / total_assets) * 100  # 百分比
            else:
                ratios['roa'] = 0

            if total_equity > 0:
                ratios['roe'] = (net_income / total_equity) * 100  # 百分比
            else:
                ratios['roe'] = 0

            # 添加市盈率和市净率
            trailing_eps = info.get('trailingEps', 0)
            if trailing_eps and trailing_eps > 0:
                ratios['trailing_pe'] = info.get('currentPrice', 0) / trailing_eps

            book_value = info.get('bookValue', 0)
            if book_value and book_value > 0:
                ratios['pb_ratio'] = info.get('currentPrice', 0) / book_value

            return ratios
        except Exception as e:
            print(f"财务比率计算错误: {e}")
            return {
                'current_ratio': 0,
                'debt_to_equity': 0,
                'net_margin': 0,
                'roa': 0,
                'roe': 0,
                'trailing_pe': 0,
                'pb_ratio': 0
            }


# Technical indicator calculator
class TechnicalIndicatorCalculator:
    @staticmethod
    def calculate_rsi(prices, period=14):
        """
        修正的RSI计算
        """
        if prices is None or len(prices) < period + 1:
            return 50

        try:
            delta = prices.diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()

            # 避免除以零
            rs = gain / loss.replace(0, np.nan)
            rsi = 100 - (100 / (1 + rs))

            last_rsi = rsi.iloc[-1]
            return last_rsi if not pd.isna(last_rsi) else 50
        except:
            return 50

    @staticmethod
    def calculate_bollinger_bands(prices, period=20, std_dev=2):
        if len(prices) < period:
            return {'upper': None, 'middle': None, 'lower': None}

        try:
            ma = prices.rolling(window=period).mean()
            std = prices.rolling(window=period).std()
            upper_band = ma + (std * std_dev)
            lower_band = ma - (std * std_dev)

            return {
                'upper': upper_band.iloc[-1] if not pd.isna(upper_band.iloc[-1]) else None,
                'middle': ma.iloc[-1] if not pd.isna(ma.iloc[-1]) else None,
                'lower': lower_band.iloc[-1] if not pd.isna(lower_band.iloc[-1]) else None
            }
        except:
            return {'upper': None, 'middle': None, 'lower': None}

    @staticmethod
    def calculate_macd(prices, fast=12, slow=26, signal=9):
        if len(prices) < slow:
            return {'macd': None, 'signal': None, 'histogram': None}

        try:
            exp1 = prices.ewm(span=fast, adjust=False).mean()
            exp2 = prices.ewm(span=slow, adjust=False).mean()
            macd_line = exp1 - exp2
            signal_line = macd_line.ewm(span=signal, adjust=False).mean()
            histogram = macd_line - signal_line

            return {
                'macd': macd_line.iloc[-1] if not pd.isna(macd_line.iloc[-1]) else None,
                'signal': signal_line.iloc[-1] if not pd.isna(signal_line.iloc[-1]) else None,
                'histogram': histogram.iloc[-1] if not pd.isna(histogram.iloc[-1]) else None
            }
        except:
            return {'macd': None, 'signal': None, 'histogram': None}

    @staticmethod
    def calculate_stochastic(high, low, close, k_period=14, d_period=3):
        if len(high) < k_period or len(low) < k_period or len(close) < k_period:
            return {'k': 50, 'd': 50}

        try:
            lowest_low = low.rolling(window=k_period).min()
            highest_high = high.rolling(window=k_period).max()
            k = 100 * ((close - lowest_low) / (highest_high - lowest_low))
            d = k.rolling(window=d_period).mean()

            return {
                'k': k.iloc[-1] if not pd.isna(k.iloc[-1]) else 50,
                'd': d.iloc[-1] if not pd.isna(d.iloc[-1]) else 50
            }
        except:
            return {'k': 50, 'd': 50}

    @staticmethod
    def calculate_weekly_keltner_channels(weekly_data, period=20, atr_multiplier=2):
        """
        Calculate Keltner Channels for weekly data
        """
        if weekly_data is None or len(weekly_data) < period:
            return {'upper': None, 'middle': None, 'lower': None}

        try:
            # Calculate ATR (Average True Range)
            high = weekly_data['High']
            low = weekly_data['Low']
            close = weekly_data['Close']

            tr1 = high - low
            tr2 = abs(high - close.shift())
            tr3 = abs(low - close.shift())
            true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
            atr = true_range.rolling(window=period).mean()

            # Middle line (EMA of closing prices)
            ema = close.ewm(span=period).mean()

            # Upper and lower bands
            upper = ema + (atr * atr_multiplier)
            lower = ema - (atr * atr_multiplier)

            return {
                'upper': upper.iloc[-1] if not pd.isna(upper.iloc[-1]) else None,
                'middle': ema.iloc[-1] if not pd.isna(ema.iloc[-1]) else None,
                'lower': lower.iloc[-1] if not pd.isna(lower.iloc[-1]) else None
            }
        except:
            return {'upper': None, 'middle': None, 'lower': None}

    @staticmethod
    def calculate_weekly_bollinger_bands(weekly_data, period=20, std_dev=2):
        """
        Calculate Bollinger Bands for weekly data
        """
        if weekly_data is None or len(weekly_data) < period:
            return {'upper': None, 'middle': None, 'lower': None}

        try:
            prices = weekly_data['Close']
            ma = prices.rolling(window=period).mean()
            std = prices.rolling(window=period).std()
            upper_band = ma + (std * std_dev)
            lower_band = ma - (std * std_dev)

            return {
                'upper': upper_band.iloc[-1] if not pd.isna(upper_band.iloc[-1]) else None,
                'middle': ma.iloc[-1] if not pd.isna(ma.iloc[-1]) else None,
                'lower': lower_band.iloc[-1] if not pd.isna(lower_band.iloc[-1]) else None
            }
        except:
            return {'upper': None, 'middle': None, 'lower': None}

    @staticmethod
    def calculate_kdj(weekly_data):
        """
        Calculate KDJ indicator for weekly data
        """
        if weekly_data is None or len(weekly_data) < 9:
            return {'k': 50, 'd': 50, 'j': 50}

        try:
            high = weekly_data['High']
            low = weekly_data['Low']
            close = weekly_data['Close']

            lowest_low = low.rolling(window=9).min()
            highest_high = high.rolling(window=9).max()
            rsv = (close - lowest_low) / (highest_high - lowest_low) * 100
            k = rsv.ewm(com=2).mean()
            d = k.ewm(com=2).mean()
            j = 3 * k - 2 * d

            return {
                'k': k.iloc[-1] if not pd.isna(k.iloc[-1]) else 50,
                'd': d.iloc[-1] if not pd.isna(d.iloc[-1]) else 50,
                'j': j.iloc[-1] if not pd.isna(j.iloc[-1]) else 50
            }
        except:
            return {'k': 50, 'd': 50, 'j': 50}

    @staticmethod
    def calculate_support_resistance(weekly_data, period=20):
        """
        Calculate support and resistance levels based on weekly data
        """
        if weekly_data is None or len(weekly_data) < period:
            return {'support': None, 'resistance': None}

        try:
            high = weekly_data['High']
            low = weekly_data['Low']

            resistance = high.rolling(window=period).max().iloc[-1]
            support = low.rolling(window=period).min().iloc[-1]

            return {
                'support': support if not pd.isna(support) else None,
                'resistance': resistance if not pd.isna(resistance) else None
            }
        except:
            return {'support': None, 'resistance': None}


# Kelly Criterion-based position management
class KellyPositionManager:
    def __init__(self, initial_capital=100000):
        self.initial_capital = initial_capital
        self.positions = {}
        self.trades = []
        self.capital = initial_capital

    def calculate_kelly_fraction(self, win_rate, avg_win, avg_loss):
        """
        Calculate Kelly Criterion fraction
        """
        if avg_loss == 0:
            return 0
        b = avg_win / avg_loss  # Win/loss ratio
        p = win_rate  # Win probability
        q = 1 - p  # Loss probability

        kelly_fraction = (b * p - q) / b
        return max(0, min(kelly_fraction, 1))  # Cap between 0 and 1

    def calculate_position_size(self, symbol, current_price, expected_return, volatility, risk_free_rate=0.02):
        """
        Calculate position size based on Kelly Criterion and volatility
        """
        # Calculate Kelly fraction based on expected return and volatility
        if volatility == 0:
            kelly_fraction = 0
        else:
            # Simplified Kelly: (expected_return - risk_free_rate) / volatility^2
            kelly_fraction = (expected_return - risk_free_rate) / (volatility ** 2)

        # Cap the Kelly fraction to avoid over-leveraging
        kelly_fraction = max(0, min(kelly_fraction, 0.25))  # Max 25% allocation

        # Calculate position size
        position_value = self.capital * kelly_fraction
        shares = int(position_value / current_price) if current_price > 0 else 0

        return {
            'position_value': position_value,
            'shares': shares,
            'kelly_fraction': kelly_fraction
        }

    def calculate_weekly_kelly_position(self, symbol, weekly_data, current_price, support_level, resistance_level):
        """
        Calculate position based on weekly technical analysis and Kelly Criterion
        """
        if weekly_data is None or len(weekly_data) < 20:
            return {'position_value': 0, 'shares': 0, 'kelly_fraction': 0}

        try:
            # Calculate weekly volatility
            returns = weekly_data['Close'].pct_change().dropna()
            if len(returns) == 0:
                weekly_volatility = 0.2  # Default volatility
            else:
                weekly_volatility = returns.std() * np.sqrt(52)  # Annualized

            # Calculate support/resistance proximity
            if support_level and resistance_level and support_level > 0 and resistance_level > 0:
                price_to_support = (current_price - support_level) / support_level
                price_to_resistance = (resistance_level - current_price) / resistance_level
            else:
                price_to_support = 1
                price_to_resistance = 1

            # Calculate expected return based on technical levels
            if support_level and current_price < support_level:
                expected_return = 0.15  # 15% expected return if below support
            elif resistance_level and current_price > resistance_level:
                expected_return = -0.10  # -10% expected return if above resistance
            else:
                expected_return = 0.05  # 5% expected return if between levels

            # Adjust expected return based on volatility
            adjusted_return = expected_return * (1 - weekly_volatility)

            return self.calculate_position_size(symbol, current_price, adjusted_return, weekly_volatility)
        except:
            return {'position_value': 0, 'shares': 0, 'kelly_fraction': 0}

    def execute_pyramid_strategy(self, symbol, current_price, support_level, resistance_level, weekly_data):
        """
        Execute pyramid strategy based on technical levels and Kelly Criterion
        """
        try:
            # Calculate weekly positions based on technical levels
            weekly_position = self.calculate_weekly_kelly_position(
                symbol, weekly_data, current_price, support_level, resistance_level
            )

            # Define A-level and B-level buy points based on technical levels
            if support_level and support_level > 0:
                a_level = max(support_level * 0.95, current_price * 0.8)
            else:
                a_level = current_price * 0.8

            b_level = a_level * 0.8  # 20% discount from A-level

            # Calculate positions for different levels
            positions = {}

            # A-level buy point (ideal area)
            if current_price <= a_level:
                a_position = self.calculate_position_size(
                    symbol, current_price, 0.12, 0.15  # Higher expected return, moderate volatility
                )
                positions['A_level'] = {
                    'price': a_level,
                    'position_value': a_position['position_value'],
                    'shares': a_position['shares'],
                    'kelly_fraction': a_position['kelly_fraction']
                }

            # B-level buy point (diamond area)
            if current_price <= b_level:
                b_position = self.calculate_position_size(
                    symbol, current_price, 0.20, 0.18  # Higher expected return, higher volatility
                )
                positions['B_level'] = {
                    'price': b_level,
                    'position_value': b_position['position_value'],
                    'shares': b_position['shares'],
                    'kelly_fraction': b_position['kelly_fraction']
                }

            # Observation level (below support)
            if support_level and support_level > 0:
                observation_level = support_level * 0.9  # 10% below support
            else:
                observation_level = current_price * 0.7

            if current_price <= observation_level:
                observation_position = self.calculate_position_size(
                    symbol, current_price, 0.05, 0.20  # Lower expected return, higher volatility
                )
                positions['observation_level'] = {
                    'price': observation_level,
                    'position_value': observation_position['position_value'],
                    'shares': observation_position['shares'],
                    'kelly_fraction': observation_position['kelly_fraction']
                }

            return positions
        except Exception as e:
            print(f"金字塔策略计算错误 {symbol}: {e}")
            return {}


# News analyzer
class NewsAnalyzer:
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })

    def get_company_news(self, symbol, company_name):
        news_items = []
        news_sources = [self._get_sina_news, self._get_eastmoney_news, self._get_yahoo_news]
        for source_func in news_sources:
            try:
                items = source_func(symbol, company_name)
                if items:
                    news_items.extend(items)
                    if len(news_items) >= 10:
                        break
            except Exception as e:
                continue
        return news_items[:10]

    def _get_yahoo_news(self, symbol, company_name):
        try:
            stock = yf.Ticker(symbol)
            yahoo_news = stock.news or []
            news_items = []
            for item in yahoo_news:
                title = item.get('title', '')
                summary = item.get('summary', '')
                content = f"{title} {summary}".lower()
                has_buyback = any(keyword in content for keyword in Config.KEYWORDS['buyback'])
                has_insider = any(keyword in content for keyword in Config.KEYWORDS['insider_buying'])
                if has_buyback or has_insider:
                    news_items.append({
                        'symbol': symbol,
                        'title': title,
                        'source': 'Yahoo Finance',
                        'date': datetime.fromtimestamp(item.get('providerPublishTime', time.time())).strftime(
                            '%Y-%m-%d'),
                        'content': summary,
                        'link': item.get('link', ''),
                        'has_buyback': has_buyback,
                        'has_insider_buying': has_insider
                    })
            return news_items
        except:
            return []

    def _get_sina_news(self, symbol, company_name):
        news_items = []
        try:
            if symbol.endswith('.SS') or symbol.endswith('.SZ'):
                stock_code = symbol.replace('.SS', '').replace('.SZ', '')
                url = f"http://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/Market_Center.getNews"
                params = {'page': 1, 'num': 10, 'sort': 'time', 'asc': 0, 'symbol': stock_code}
                response = self.session.get(url, params=params, timeout=10)
                if response.status_code == 200:
                    try:
                        data = response.json()
                        if isinstance(data, list):
                            for item in data:
                                title = item.get('title', '')
                                content = title.lower()
                                has_buyback = any(keyword in content for keyword in Config.KEYWORDS['buyback'])
                                has_insider = any(keyword in content for keyword in Config.KEYWORDS['insider_buying'])
                                if has_buyback or has_insider:
                                    news_items.append({
                                        'symbol': symbol,
                                        'title': title,
                                        'source': 'Sina Finance',
                                        'date': item.get('date', ''),
                                        'content': item.get('content', ''),
                                        'link': item.get('url', ''),
                                        'has_buyback': has_buyback,
                                        'has_insider_buying': has_insider
                                    })
                    except:
                        pass
        except:
            pass
        return news_items

    def _get_eastmoney_news(self, symbol, company_name):
        return []

    def analyze_news_for_keywords(self, news_items, symbol):
        alerts = []
        for news in news_items:
            content = f"{news['title']} {news.get('content', '')}".lower()
            news_id = f"{symbol}_{news['title'][:50]}_{news['date']}"
            for category, keywords in Config.KEYWORDS.items():
                for keyword in keywords:
                    if keyword.lower() in content:
                        alerts.append({
                            'symbol': symbol,
                            'category': category,
                            'keyword': keyword,
                            'title': news['title'][:100],
                            'date': news['date'],
                            'link': news.get('link', ''),
                            'source': news.get('source', 'Unknown'),
                            'importance': 'high' if category in ['buyback', 'insider_buying'] else 'medium'
                        })
                        break
        return alerts


# Multi-market stock fetcher
class MultiMarketStockFetcher:
    def __init__(self, config):
        self.config = config
        self.value_calculator = AdvancedIntrinsicValueCalculator()
        self.health_calculator = FinancialHealthCalculator()
        self.tech_calculator = TechnicalIndicatorCalculator()
        self.position_manager = KellyPositionManager(initial_capital=100000)
        self.summary_data = []
        self.valuation_data = {}
        self.financial_health_data = {}
        self.technical_data = {}
        self.position_data = {}
        self.alerts = []
        self.news_alerts = []
        self.analysis_stats = {}

    def get_stock_config(self, symbol, info):
        base = Config.STOCK_CONFIGS.get(symbol, {})
        if not base:
            base = {'name': info.get('shortName', symbol), 'industry': 'Unknown'}
        return base

    def calculate_price_change(self, hist_data):
        """
        修正的价格变化计算
        """
        if hist_data is None or len(hist_data) < 2:
            return 0

        try:
            # 获取最近两个收盘价
            closes = hist_data['Close']
            if len(closes) >= 2:
                current_price = closes.iloc[-1]
                previous_price = closes.iloc[-2]

                if previous_price > 0:
                    change_pct = ((current_price - previous_price) / previous_price) * 100
                    return change_pct
            return 0
        except Exception as e:
            print(f"价格变化计算错误: {e}")
            return 0

    def calculate_technical_indicators(self, hist, symbol=""):
        """
        修正的技术指标计算
        """
        if hist is None or len(hist) < 50:
            return {'rsi': 50, 'ma10': None, 'ma20': None, 'ma50': None, 'volume_ratio': 1.0}

        try:
            close = hist['Close']
            volume = hist['Volume']

            rsi = self.tech_calculator.calculate_rsi(close)

            if len(close) >= 10:
                ma10 = close.tail(10).mean()
            else:
                ma10 = None

            if len(close) >= 20:
                ma20 = close.tail(20).mean()
            else:
                ma20 = None

            if len(close) >= 50:
                ma50 = close.tail(50).mean()
            else:
                ma50 = None

            if len(volume) >= 5:
                avg_vol_5d = volume.tail(5).mean()
                current_vol = volume.iloc[-1] if len(volume) > 0 else avg_vol_5d
                volume_ratio = current_vol / avg_vol_5d if avg_vol_5d > 0 else 1.0
            else:
                volume_ratio = 1.0

            return {
                'rsi': rsi,
                'ma10': ma10,
                'ma20': ma20,
                'ma50': ma50,
                'volume_ratio': volume_ratio
            }
        except Exception as e:
            print(f"技术指标计算错误 {symbol}: {e}")
            return {'rsi': 50, 'ma10': None, 'ma20': None, 'ma50': None, 'volume_ratio': 1.0}

    def calculate_weekly_technical_indicators(self, weekly_hist, symbol=""):
        """
        Calculate weekly technical indicators including Bollinger Bands, Keltner Channels, KDJ
        """
        if weekly_hist is None or len(weekly_hist) < 20:
            return {
                'weekly_rsi': 50,
                'weekly_bollinger': {'upper': None, 'middle': None, 'lower': None},
                'weekly_keltner': {'upper': None, 'middle': None, 'lower': None},
                'weekly_kdj': {'k': 50, 'd': 50, 'j': 50},
                'weekly_support_resistance': {'support': None, 'resistance': None}
            }

        try:
            close = weekly_hist['Close']
            high = weekly_hist['High']
            low = weekly_hist['Low']

            weekly_rsi = self.tech_calculator.calculate_rsi(close, period=14)
            weekly_bollinger = self.tech_calculator.calculate_weekly_bollinger_bands(weekly_hist, period=20, std_dev=2)
            weekly_keltner = self.tech_calculator.calculate_weekly_keltner_channels(weekly_hist, period=20,
                                                                                    atr_multiplier=2)
            weekly_kdj = self.tech_calculator.calculate_kdj(weekly_hist)
            weekly_support_resistance = self.tech_calculator.calculate_support_resistance(weekly_hist, period=20)

            return {
                'weekly_rsi': weekly_rsi,
                'weekly_bollinger': weekly_bollinger,
                'weekly_keltner': weekly_keltner,
                'weekly_kdj': weekly_kdj,
                'weekly_support_resistance': weekly_support_resistance
            }
        except Exception as e:
            print(f"周线技术指标计算错误 {symbol}: {e}")
            return {
                'weekly_rsi': 50,
                'weekly_bollinger': {'upper': None, 'middle': None, 'lower': None},
                'weekly_keltner': {'upper': None, 'middle': None, 'lower': None},
                'weekly_kdj': {'k': 50, 'd': 50, 'j': 50},
                'weekly_support_resistance': {'support': None, 'resistance': None}
            }

    def monitor_stocks(self):
        print(
            f"\n🚀 Starting to monitor {len(Config.STOCK_LIST)} stocks... ({datetime.now().strftime('%Y-%m-%d %H:%M:%S')})")
        self.summary_data = []
        self.valuation_data = {}
        self.financial_health_data = {}
        self.technical_data = {}
        self.position_data = {}
        self.alerts = []
        self.news_alerts = []
        total_stocks = len(Config.STOCK_LIST)
        successful_analysis = 0
        valuation_success = 0

        news_analyzer = NewsAnalyzer()

        for i in range(0, len(Config.STOCK_LIST), Config.BATCH_SIZE):
            batch = Config.STOCK_LIST[i:i + Config.BATCH_SIZE]
            batch_data = {}
            print(f"  Processing batch: {batch}")
            for symbol in batch:
                try:
                    ticker = yf.Ticker(symbol)
                    hist_daily = ticker.history(period="6mo", interval="1d")
                    hist_weekly = ticker.history(period="2y", interval="1wk")
                    info = ticker.info

                    if hist_daily.empty or 'Close' not in hist_daily.columns:
                        print(f"    ✗ {symbol} daily data missing")
                        continue

                    current_price = hist_daily['Close'].iloc[-1]
                    if current_price < Config.MIN_PRICE:
                        continue

                    stock_config = self.get_stock_config(symbol, info)

                    # Technical indicators (daily and weekly)
                    daily_indicators = self.calculate_technical_indicators(hist_daily, symbol)
                    weekly_indicators = self.calculate_weekly_technical_indicators(hist_weekly, symbol)

                    # Financial health metrics
                    f_score = self.health_calculator.calculate_piotroski_f_score(info, {})
                    financial_ratios = self.health_calculator.calculate_financial_ratios(info)

                    # Calculate price change - 修正
                    price_change = self.calculate_price_change(hist_daily)

                    # Save batch data
                    batch_data[symbol] = {
                        'price': current_price,
                        'price_change': price_change,
                        'info': info,
                        'hist_daily': hist_daily,
                        'hist_weekly': hist_weekly,
                        'daily_indicators': daily_indicators,
                        'weekly_indicators': weekly_indicators,
                        'financial_health': {
                            'f_score': f_score,
                            'ratios': financial_ratios
                        },
                        'config': stock_config
                    }

                    time.sleep(1)  # Avoid rate limiting

                except Exception as e:
                    print(f"    ✗ {symbol} retrieval failed: {e}")
                    continue

            # Analyze each stock
            for symbol, data in batch_data.items():
                try:
                    current_price = data['price']
                    price_change = data['price_change']
                    info = data['info']
                    hist_daily = data['hist_daily']
                    hist_weekly = data['hist_weekly']
                    daily_ind = data['daily_indicators']
                    weekly_ind = data['weekly_indicators']
                    financial_health = data['financial_health']
                    stock_config = data['config']

                    # Basic indicators
                    rsi = daily_ind.get('rsi', 50)
                    volume_ratio = daily_ind.get('volume_ratio', 1.0)
                    market_cap = info.get('marketCap', 0)

                    # 使用修正后的价格变化计算
                    change_pct = price_change

                    # Financial health
                    f_score = financial_health['f_score']
                    ratios = financial_health['ratios']

                    # Save summary
                    self.summary_data.append({
                        'symbol': symbol,
                        'name': stock_config['name'],
                        'industry': stock_config['industry'],
                        'price': current_price,
                        'change': change_pct,
                        'rsi': rsi,
                        'volume_ratio': volume_ratio,
                        'market_cap': market_cap,
                        'f_score': f_score,
                        'current_ratio': ratios.get('current_ratio', 0),
                        'debt_to_equity': ratios.get('debt_to_equity', 0),
                        'net_margin': ratios.get('net_margin', 0),
                        'roa': ratios.get('roa', 0),
                        'roe': ratios.get('roe', 0),
                        'trailing_pe': ratios.get('trailing_pe', 0),
                        'pb_ratio': ratios.get('pb_ratio', 0),
                        'weekly_rsi': weekly_ind.get('weekly_rsi', 50),
                        'weekly_bollinger_lower': weekly_ind['weekly_bollinger']['lower'] if weekly_ind[
                            'weekly_bollinger'] else None,
                        'weekly_bollinger_middle': weekly_ind['weekly_bollinger']['middle'] if weekly_ind[
                            'weekly_bollinger'] else None,
                        'weekly_bollinger_upper': weekly_ind['weekly_bollinger']['upper'] if weekly_ind[
                            'weekly_bollinger'] else None,
                        'weekly_keltner_lower': weekly_ind['weekly_keltner']['lower'] if weekly_ind[
                            'weekly_keltner'] else None,
                        'weekly_keltner_middle': weekly_ind['weekly_keltner']['middle'] if weekly_ind[
                            'weekly_keltner'] else None,
                        'weekly_keltner_upper': weekly_ind['weekly_keltner']['upper'] if weekly_ind[
                            'weekly_keltner'] else None,
                        'weekly_kdj_k': weekly_ind['weekly_kdj']['k'] if weekly_ind['weekly_kdj'] else 50,
                        'weekly_kdj_d': weekly_ind['weekly_kdj']['d'] if weekly_ind['weekly_kdj'] else 50,
                        'weekly_kdj_j': weekly_ind['weekly_kdj']['j'] if weekly_ind['weekly_kdj'] else 50,
                        'weekly_support': weekly_ind['weekly_support_resistance']['support'] if weekly_ind[
                            'weekly_support_resistance'] else None,
                        'weekly_resistance': weekly_ind['weekly_support_resistance']['resistance'] if weekly_ind[
                            'weekly_support_resistance'] else None
                    })

                    # Scenario valuation with industry-specific models
                    scenario_vals = self.value_calculator.calculate_scenario_valuations_by_industry(
                        current_price, info, {}, stock_config['industry']
                    )
                    if scenario_vals:
                        self.valuation_data[symbol] = scenario_vals
                        valuation_success += 1

                    # Financial health data
                    self.financial_health_data[symbol] = financial_health

                    # Technical data
                    self.technical_data[symbol] = {
                        'daily': daily_ind,
                        'weekly': weekly_ind
                    }

                    # Position management based on Kelly Criterion and pyramid strategy
                    weekly_support = weekly_ind['weekly_support_resistance']['support'] if weekly_ind[
                        'weekly_support_resistance'] else None
                    weekly_resistance = weekly_ind['weekly_support_resistance']['resistance'] if weekly_ind[
                        'weekly_support_resistance'] else None

                    position_strategies = self.position_manager.execute_pyramid_strategy(
                        symbol, current_price,
                        weekly_support,
                        weekly_resistance,
                        hist_weekly
                    )
                    self.position_data[symbol] = position_strategies

                    # Alerts (simplified example)
                    if abs(change_pct) > Config.PRICE_CHANGE_THRESHOLD * 100:
                        self.alerts.append({
                            'symbol': symbol,
                            'type': 'PRICE_CHANGE',
                            'current_price': current_price,
                            'change_pct': change_pct,
                            'importance': 'medium'
                        })

                    successful_analysis += 1

                    # News analysis
                    if stock_config.get('check_news', False):
                        news_items = news_analyzer.get_company_news(symbol, stock_config['name'])
                        alerts = news_analyzer.analyze_news_for_keywords(news_items, symbol)
                        self.news_alerts.extend(alerts)
                        self.alerts.extend(alerts)

                except Exception as e:
                    print(f"    ⚠ {symbol} analysis failed: {e}")

        self.analysis_stats = {
            'total_stocks': total_stocks,
            'successful_analysis': successful_analysis,
            'valuation_success': valuation_success
        }
        print(f"✅ Monitoring complete! Successfully analyzed {successful_analysis}/{total_stocks} stocks.")


# HTML report generator
class HTMLReportGenerator:
    def __init__(self, config):
        self.config = config
        self.report_dir = config.REPORT_DIR
        self.ensure_report_dir()

    def ensure_report_dir(self):
        if not os.path.exists(self.report_dir):
            os.makedirs(self.report_dir)

    def format_number(self, num):
        try:
            num = float(num)
            if num >= 1e12:
                return f"{num / 1e12:.2f}T"
            elif num >= 1e9:
                return f"{num / 1e9:.2f}B"
            elif num >= 1e6:
                return f"{num / 1e6:.2f}M"
            elif num >= 1e3:
                return f"{num / 1e3:.2f}K"
            return f"{num:.2f}"
        except:
            return "N/A"

    def create_summary_table(self, summary_data):
        if not summary_data:
            return "<p>No data available</p>"

        # 按价格变化幅度排序
        sorted_data = sorted(summary_data, key=lambda x: abs(x['change']), reverse=True)

        table_html = """
        <div class="table-container">
        <h3>📊 Stock Performance Summary</h3>
        <div class="table-responsive">
        <table class="summary-table">
        <thead>
        <tr>
            <th>Symbol</th>
            <th>Name</th>
            <th>Industry</th>
            <th class="text-right">Price</th>
            <th class="text-right">Change</th>
            <th class="text-right">RSI(Daily)</th>
            <th class="text-right">RSI(Weekly)</th>
            <th class="text-right">Piotroski F-Score</th>
            <th class="text-right">Current Ratio</th>
            <th class="text-right">Debt/Equity</th>
            <th class="text-right">ROE</th>
            <th class="text-right">P/E</th>
            <th class="text-right">P/B</th>
        </tr>
        </thead>
        <tbody>
        """

        max_stocks = min(self.config.MAX_STOCKS_PER_TABLE, len(sorted_data))
        for stock in sorted_data[:max_stocks]:
            change_color = "negative" if stock['change'] < 0 else "positive"
            change_sign = "+" if stock['change'] > 0 else ""
            rsi_text = f"{stock['rsi']:.1f}"
            weekly_rsi = f"{stock['weekly_rsi']:.1f}" if stock['weekly_rsi'] else "N/A"
            f_score = stock['f_score'] if stock['f_score'] else "N/A"
            current_ratio = f"{stock['current_ratio']:.2f}" if stock['current_ratio'] else "N/A"
            debt_to_equity = f"{stock['debt_to_equity']:.2f}" if stock['debt_to_equity'] else "N/A"
            roe = f"{stock['roe']:.1f}%" if stock['roe'] else "N/A"
            trailing_pe = f"{stock['trailing_pe']:.1f}" if stock['trailing_pe'] else "N/A"
            pb_ratio = f"{stock['pb_ratio']:.2f}" if stock['pb_ratio'] else "N/A"

            table_html += f"""
            <tr>
                <td><strong>{stock['symbol']}</strong></td>
                <td>{stock['name'][:15]}{'...' if len(stock['name']) > 15 else ''}</td>
                <td>{stock['industry'][:10]}{'...' if len(stock['industry']) > 10 else ''}</td>
                <td class="text-right">${stock['price']:.2f}</td>
                <td class="text-right {change_color}">{change_sign}{stock['change']:.1f}%</td>
                <td class="text-right">{rsi_text}</td>
                <td class="text-right">{weekly_rsi}</td>
                <td class="text-right">{f_score}</td>
                <td class="text-right">{current_ratio}</td>
                <td class="text-right">{debt_to_equity}</td>
                <td class="text-right">{roe}</td>
                <td class="text-right">{trailing_pe}</td>
                <td class="text-right">{pb_ratio}</td>
            </tr>
            """
        table_html += """
        </tbody>
        </table>
        </div>
        <p class="table-note">
        Shows main technical and financial indicators including financial health metrics.
        </p>
        </div>
        """
        return table_html

    def create_valuation_scenario_table(self, valuation_data, stock_configs):
        if not valuation_data:
            return "<p>No valuation data available</p>"

        table_html = """
        <div class="table-container">
        <h3>💎 Intrinsic Value Multi-Scenario Analysis (Industry-Specific Models)</h3>
        <div class="table-responsive">
        <table class="valuation-table">
        <thead>
        <tr>
            <th>Symbol</th>
            <th>Name</th>
            <th>Industry</th>
            <th class="text-right">Current Price</th>
            <th class="text-right">Pessimistic</th>
            <th class="text-right">Neutral</th>
            <th class="text-right">Optimistic</th>
            <th class="text-center">Discount/Premium</th>
            <th class="text-center">Model Focus</th>
        </tr>
        </thead>
        <tbody>
        """

        for symbol, scenarios in valuation_data.items():
            # 从summary_data中获取当前价格
            current_price = 0
            for stock in self.summary_data:
                if stock['symbol'] == symbol:
                    current_price = stock['price']
                    break

            pessimistic = scenarios['pessimistic']['value']
            neutral = scenarios['neutral']['value']
            optimistic = scenarios['optimistic']['value']

            stock_config = stock_configs.get(symbol, {})
            stock_name = stock_config.get('name', symbol)
            industry = stock_config.get('industry', 'N/A')

            # Calculate discount/premium based on neutral value
            if neutral > 0 and current_price > 0:
                discount_pct = ((neutral - current_price) / neutral * 100)
                if discount_pct > 30:
                    margin_class = "margin-excellent"
                    margin_text = ">30%"
                elif discount_pct > 20:
                    margin_class = "margin-good"
                    margin_text = ">20%"
                elif discount_pct > 10:
                    margin_class = "margin-fair"
                    margin_text = ">10%"
                elif discount_pct > 0:
                    margin_class = "margin-ok"
                    margin_text = ">0%"
                else:
                    discount_pct = abs(discount_pct)
                    margin_class = "margin-low"
                    margin_text = f"<0%"
            else:
                discount_pct = 0
                margin_class = "margin-low"
                margin_text = "N/A"

            # Determine model focus based on industry
            traditional_industries = [
                'Food & Beverage', 'Food', 'Food Processing', 'Dairy Products', 'Baijiu',
                'Non-ferrous Metals', 'Agriculture', 'Construction', 'Building Materials',
                'Home Appliances', 'Small Appliances', 'Seasoning', 'Coal', 'Power',
                'Transportation', 'Shipping', 'Logistics', 'Courier', 'Banking', 'Securities',
                'Real Estate', 'Real Estate Services', 'Property Management', 'Utilities',
                'Gas', 'Environmental Protection', 'Education', 'Food Service', 'Fertilizer',
                'Footwear Manufacturing'
            ]

            is_traditional = industry in traditional_industries
            model_focus = "Traditional" if is_traditional else "Growth"

            table_html += f"""
            <tr>
                <td><strong>{symbol}</strong></td>
                <td>{stock_name[:15]}{'...' if len(stock_name) > 15 else ''}</td>
                <td>{industry[:10]}{'...' if len(industry) > 10 else ''}</td>
                <td class="text-right">${current_price:.2f}</td>
                <td class="text-right">${pessimistic:.2f}</td>
                <td class="text-right">${neutral:.2f}</td>
                <td class="text-right">${optimistic:.2f}</td>
                <td class="text-center">
                    <span class="badge {margin_class}">{margin_text}</span>
                </td>
                <td class="text-center">
                    <span class="badge model-focus">{model_focus}</span>
                </td>
            </tr>
            """
        table_html += """
        </tbody>
        </table>
        </div>
        <p class="table-note">
        Valuation based on industry-specific models. Traditional industries use DCF-focused models, growth industries use diversified models.
        </p>
        </div>
        """
        return table_html

    def create_financial_health_table(self, summary_data):
        if not summary_data:
            return "<p>No financial health data available</p>"

        # Filter stocks with good financial health (F-Score ≥ 6)
        healthy_stocks = [s for s in summary_data if s['f_score'] and s['f_score'] >= 6]

        if not healthy_stocks:
            return "<p>No stocks with good financial health found (F-Score ≥ 6).</p>"

        table_html = """
        <div class="table-container">
        <h3>🏥 Financial Health Metrics (Piotroski F-Score ≥ 6)</h3>
        <div class="table-responsive">
        <table class="health-table">
        <thead>
        <tr>
            <th>Symbol</th>
            <th>Name</th>
            <th>Industry</th>
            <th class="text-right">F-Score</th>
            <th class="text-right">Current Ratio</th>
            <th class="text-right">Debt/Equity</th>
            <th class="text-right">ROE</th>
            <th class="text-right">Net Margin</th>
            <th class="text-center">Health Status</th>
        </tr>
        </thead>
        <tbody>
        """

        for stock in healthy_stocks:
            f_score = stock['f_score']
            current_ratio = stock['current_ratio']
            debt_to_equity = stock['debt_to_equity']
            roe = stock['roe']
            net_margin = stock['net_margin']

            # Determine health status
            if f_score >= 8:
                health_class = "health-excellent"
                health_text = "Excellent"
            elif f_score >= 7:
                health_class = "health-good"
                health_text = "Good"
            else:
                health_class = "health-fair"
                health_text = "Fair"

            # Format ratios
            current_ratio_text = f"{current_ratio:.2f}" if current_ratio else "N/A"
            debt_to_equity_text = f"{debt_to_equity:.2f}" if debt_to_equity else "N/A"
            roe_text = f"{roe:.1f}%" if roe else "N/A"
            net_margin_text = f"{net_margin:.1f}%" if net_margin else "N/A"

            table_html += f"""
            <tr>
                <td><strong>{stock['symbol']}</strong></td>
                <td>{stock['name'][:15]}{'...' if len(stock['name']) > 15 else ''}</td>
                <td>{stock['industry'][:10]}{'...' if len(stock['industry']) > 10 else ''}</td>
                <td class="text-right">{f_score}</td>
                <td class="text-right">{current_ratio_text}</td>
                <td class="text-right">{debt_to_equity_text}</td>
                <td class="text-right">{roe_text}</td>
                <td class="text-right">{net_margin_text}</td>
                <td class="text-center">
                    <span class="badge {health_class}">{health_text}</span>
                </td>
            </tr>
            """
        table_html += """
        </tbody>
        </table>
        </div>
        <p class="table-note">
        Piotroski F-Score (0-9) measures financial strength. Score ≥ 6 indicates good financial health.
        </p>
        </div>
        """
        return table_html

    def create_technical_indicators_table(self, summary_data):
        if not summary_data:
            return "<p>No technical data available</p>"

        table_html = """
        <div class="table-container">
        <h3>📈 Weekly Technical Indicators</h3>
        <div class="table-responsive">
        <table class="technical-table">
        <thead>
        <tr>
            <th>Symbol</th>
            <th>Name</th>
            <th>Price</th>
            <th class="text-right">Weekly RSI</th>
            <th class="text-right">BB Lower</th>
            <th class="text-right">BB Middle</th>
            <th class="text-right">BB Upper</th>
            <th class="text-right">Support</th>
            <th class="text-right">Resistance</th>
            <th class="text-right">Position</th>
        </tr>
        </thead>
        <tbody>
        """

        for stock in summary_data:
            price = stock['price']
            weekly_rsi = f"{stock['weekly_rsi']:.1f}" if stock['weekly_rsi'] else "N/A"
            bb_lower = f"{stock['weekly_bollinger_lower']:.2f}" if stock['weekly_bollinger_lower'] else "N/A"
            bb_middle = f"{stock['weekly_bollinger_middle']:.2f}" if stock['weekly_bollinger_middle'] else "N/A"
            bb_upper = f"{stock['weekly_bollinger_upper']:.2f}" if stock['weekly_bollinger_upper'] else "N/A"
            support = f"{stock['weekly_support']:.2f}" if stock['weekly_support'] else "N/A"
            resistance = f"{stock['weekly_resistance']:.2f}" if stock['weekly_resistance'] else "N/A"

            # Determine position relative to support/resistance
            position = "N/A"
            if stock['weekly_support'] and stock['weekly_resistance']:
                if price < stock['weekly_support']:
                    position = "Below Support"
                elif price > stock['weekly_resistance']:
                    position = "Above Resistance"
                else:
                    position = "Between Levels"

            table_html += f"""
            <tr>
                <td><strong>{stock['symbol']}</strong></td>
                <td>{stock['name'][:12]}{'...' if len(stock['name']) > 12 else ''}</td>
                <td class="text-right">${price:.2f}</td>
                <td class="text-right">{weekly_rsi}</td>
                <td class="text-right">{bb_lower}</td>
                <td class="text-right">{bb_middle}</td>
                <td class="text-right">{bb_upper}</td>
                <td class="text-right">{support}</td>
                <td class="text-right">{resistance}</td>
                <td class="text-right">{position}</td>
            </tr>
            """
        table_html += """
        </tbody>
        </table>
        </div>
        <p class="table-note">
        Weekly technical indicators including Bollinger Bands, RSI, and support/resistance levels.
        </p>
        </div>
        """
        return table_html

    def create_position_management_table(self, position_data, summary_data):
        if not position_data:
            return "<p>No position management data available</p>"

        table_html = """
        <div class="table-container">
        <h3>🎯 Position Management Recommendations</h3>
        <div class="table-responsive">
        <table class="position-table">
        <thead>
        <tr>
            <th>Symbol</th>
            <th>Name</th>
            <th>Current Price</th>
            <th class="text-right">A-Level</th>
            <th class="text-right">A-Position</th>
            <th class="text-right">B-Level</th>
            <th class="text-right">B-Position</th>
            <th class="text-center">Recommendation</th>
        </tr>
        </thead>
        <tbody>
        """

        for symbol, positions in position_data.items():
            stock_info = next((s for s in summary_data if s['symbol'] == symbol), None)
            if not stock_info:
                continue

            current_price = stock_info['price']
            name = stock_info['name']

            a_level = positions.get('A_level', {})
            b_level = positions.get('B_level', {})

            # Handle potential None values in position data
            a_price = a_level.get('price', 0) if a_level else 0
            a_position = a_level.get('position_value', 0) if a_level else 0
            b_price = b_level.get('price', 0) if b_level else 0
            b_position = b_level.get('position_value', 0) if b_level else 0

            a_position_text = f"${a_position:,.0f}" if a_position > 0 else "-"
            b_position_text = f"${b_position:,.0f}" if b_position > 0 else "-"

            # Format prices
            a_price_text = f"${a_price:.2f}" if a_price > 0 else "-"
            b_price_text = f"${b_price:.2f}" if b_price > 0 else "-"

            # Determine recommendation
            recommendation = "Hold"
            if a_position > 0 and current_price <= a_price:
                recommendation = "Buy (A-Level)"
            elif b_position > 0 and current_price <= b_price:
                recommendation = "Buy (B-Level)"
            elif a_position > 0 and b_position > 0:
                recommendation = "Watch"
            else:
                recommendation = "Hold"

            table_html += f"""
            <tr>
                <td><strong>{symbol}</strong></td>
                <td>{name[:12]}{'...' if len(name) > 12 else ''}</td>
                <td class="text-right">${current_price:.2f}</td>
                <td class="text-right">{a_price_text}</td>
                <td class="text-right">{a_position_text}</td>
                <td class="text-right">{b_price_text}</td>
                <td class="text-right">{b_position_text}</td>
                <td class="text-center">
                    <span class="badge recommendation">{recommendation}</span>
                </td>
            </tr>
            """
        table_html += """
        </tbody>
        </table>
        </div>
        <p class="table-note">
        Position recommendations based on Kelly Criterion and pyramid strategy. A-level is ideal entry, B-level is aggressive entry.
        </p>
        </div>
        """
        return table_html

    def create_alerts_table(self, alerts, stock_configs):
        if not alerts:
            return """
            <div class="no-alerts">
            <div class="alert-icon">✓</div>
            <h3>All Good</h3>
            <p>No abnormal situations detected for monitored stocks.</p>
            </div>
            """

        # Limit to 20 alerts
        recent_alerts = alerts[:20]

        table_html = """
        <div class="table-container">
        <h3>⚠️ Important Alerts</h3>
        <div class="table-responsive">
        <table class="alerts-table">
        <thead>
        <tr>
            <th>Symbol</th>
            <th>Name</th>
            <th>Type</th>
            <th class="text-right">Current Price</th>
            <th>Details</th>
            <th class="text-center">Importance</th>
        </tr>
        </thead>
        <tbody>
        """

        for alert in recent_alerts:
            symbol = alert.get('symbol', '')
            alert_type = alert.get('type', alert.get('category', ''))
            importance = alert.get('importance', 'medium')
            stock_config = stock_configs.get(symbol, {})
            stock_name = stock_config.get('name', symbol)
            current_price = alert.get('current_price', 0)

            if importance == 'high':
                importance_class = "importance-high"
                importance_text = "High"
            elif importance == 'medium':
                importance_class = "importance-medium"
                importance_text = "Medium"
            else:
                importance_class = "importance-low"
                importance_text = "Low"

            details = ""
            if alert_type == 'PRICE_CHANGE':
                details = f"Change: {alert.get('change_pct', 0):.1f}%"
            elif alert_type in ['buyback', 'insider_buying']:
                details = f"{alert.get('title', '')[:30]}..."
            else:
                details = alert.get('keyword', '')

            # Alert icons
            if alert_type == 'PRICE_CHANGE':
                icon = "💰"
            elif alert_type in ['buyback', 'insider_buying']:
                icon = "🔄"
            elif alert_type == 'warning':
                icon = "⚠️"
            else:
                icon = "📝"

            table_html += f"""
            <tr class="alert-row {importance_class}">
                <td><strong>{symbol}</strong></td>
                <td>{stock_name[:12]}{'...' if len(stock_name) > 12 else ''}</td>
                <td>{icon} {alert_type}</td>
                <td class="text-right">${current_price:.2f}</td>
                <td>{details}</td>
                <td class="text-center">
                    <span class="badge {importance_class}">{importance_text}</span>
                </td>
            </tr>
            """
        table_html += f"""
        </tbody>
        </table>
        </div>
        <p class="table-note">
        Showing top 20 alerts. Total {len(alerts)} alerts found.
        </p>
        </div>
        """
        return table_html

    def create_major_events_section(self, news_alerts, stock_configs):
        if not news_alerts:
            return "<p>No major company events found recently.</p>"

        # Get unique events
        unique_alerts = []
        seen = set()
        for alert in news_alerts:
            key = f"{alert['symbol']}_{alert['title'][:50]}"
            if key not in seen:
                seen.add(key)
                unique_alerts.append(alert)

        sorted_alerts = sorted(unique_alerts, key=lambda x: x.get('date', ''), reverse=True)[:10]

        html = """
        <div class="major-events">
        <h3>📢 Recent Company Events</h3>
        <div class="events-list">
        """

        for alert in sorted_alerts:
            symbol = alert['symbol']
            name = stock_configs.get(symbol, {}).get('name', symbol)
            date = alert.get('date', 'Unknown')
            source = alert.get('source', 'Unknown')

            html += f"""
            <div class="event-item">
                <div class="event-header">
                    <strong>{symbol} ({name})</strong>
                    <span class="event-date">{date}</span>
                </div>
                <div class="event-content">
                    <span class="event-type">{alert['category'].upper()}</span>: 
                    {alert['title'][:80]}...
                </div>
                <div class="event-footer">
                    <small>Source: {source}</small>
                </div>
            </div>
            """
        html += "</div></div>"
        return html

    def create_statistics_section(self, analysis_stats, alerts):
        total_stocks = analysis_stats['total_stocks']
        successful_analysis = analysis_stats['successful_analysis']
        valuation_success = analysis_stats['valuation_success']
        alert_count = len(alerts)

        success_rate = (successful_analysis / total_stocks * 100) if total_stocks > 0 else 0
        valuation_rate = (valuation_success / successful_analysis * 100) if successful_analysis > 0 else 0

        # Categorize alerts
        alert_types = {}
        for alert in alerts:
            alert_type = alert.get('type', alert.get('category', 'other'))
            alert_types[alert_type] = alert_types.get(alert_type, 0) + 1

        # Determine color classes
        success_class = "success-high" if success_rate > 80 else "success-medium" if success_rate > 60 else "success-low"
        valuation_class = "success-high" if valuation_rate > 70 else "success-medium" if valuation_rate > 50 else "success-low"
        alert_class = "alert-high" if alert_count > 20 else "alert-medium" if alert_count > 10 else "alert-low"

        stats_html = f"""
        <div class="statistics-section">
        <h3>📈 Monitoring Statistics</h3>
        <div class="stats-grid">
        <div class="stat-card">
            <div class="stat-number">{total_stocks}</div>
            <div class="stat-label">Total Stocks Monitored</div>
        </div>
        <div class="stat-card">
            <div class="stat-number {success_class}">{success_rate:.1f}%</div>
            <div class="stat-label">Analysis Success Rate</div>
            <div class="stat-subtext">({successful_analysis}/{total_stocks})</div>
        </div>
        <div class="stat-card">
            <div class="stat-number {valuation_class}">{valuation_rate:.1f}%</div>
            <div class="stat-label">Valuation Success Rate</div>
            <div class="stat-subtext">({valuation_success}/{successful_analysis})</div>
        </div>
        <div class="stat-card">
            <div class="stat-number {alert_class}">{alert_count}</div>
            <div class="stat-label">Total Alerts Found</div>
        </div>
        </div>
        """

        # Add alert type distribution
        if alert_types:
            stats_html += """
            <div class="alert-distribution">
            <h4>Alert Type Distribution</h4>
            <div class="type-bars">
            """

            total_alerts = sum(alert_types.values())
            for alert_type, count in sorted(alert_types.items(), key=lambda x: x[1], reverse=True):
                if total_alerts > 0:
                    percentage = (count / total_alerts * 100)
                    stats_html += f"""
                    <div class="type-bar">
                        <span class="type-label">{alert_type}: {count}</span>
                        <div class="type-bar-fill" style="width: {percentage:.1f}%"></div>
                    </div>
                    """

            stats_html += """
            </div>
            </div>
            """

        stats_html += "</div>"
        return stats_html

    def generate_html_report(self, summary_data, valuation_data, financial_health_data, technical_data,
                             position_data, alerts, news_alerts, analysis_stats, stock_configs):
        # Pass summary_data to generator so valuation table can access current prices
        self.summary_data = summary_data
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_filename = f"{self.config.REPORT_NAME}_{timestamp}.html"
        report_path = os.path.join(self.report_dir, report_filename)

        # Generate all sections
        statistics_section = self.create_statistics_section(analysis_stats, alerts)
        alerts_section = self.create_alerts_table(alerts, stock_configs)
        major_events_section = self.create_major_events_section(news_alerts, stock_configs)
        valuation_section = self.create_valuation_scenario_table(valuation_data, stock_configs)
        financial_health_section = self.create_financial_health_table(summary_data)
        technical_indicators_section = self.create_technical_indicators_table(summary_data)
        position_management_section = self.create_position_management_table(position_data, summary_data)
        summary_section = self.create_summary_table(summary_data)

        html_content = f"""
        <!DOCTYPE html>
        <html lang="en">
        <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Comprehensive Stock Analysis Report - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</title>
        <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif; line-height: 1.6; color: #333; background-color: #f5f7fa; padding: 20px; }}
        .container {{ max-width: 1400px; margin: 0 auto; }}
        .header {{ background: linear-gradient(135deg, #3498db, #2c3e50); color: white; padding: 30px; border-radius: 10px; margin-bottom: 30px; box-shadow: 0 4px 6px rgba(0,0,0,0.1); }}
        .header h1 {{ margin-bottom: 10px; font-size: 28px; }}
        .header-info {{ font-size: 14px; opacity: 0.9; }}
        .header-info div {{ margin-bottom: 5px; }}
        .section {{ background: white; border-radius: 8px; padding: 25px; margin-bottom: 30px; box-shadow: 0 2px 4px rgba(0,0,0,0.05); }}
        .section h2 {{ color: #2c3e50; border-bottom: 2px solid #3498db; padding-bottom: 10px; margin-bottom: 20px; font-size: 22px; }}
        .section h3 {{ color: #34495e; margin-bottom: 15px; font-size: 18px; }}
        .section h4 {{ color: #7f8c8d; margin-bottom: 10px; font-size: 16px; }}
        .table-container, .major-events {{ margin-bottom: 30px; }}
        .table-responsive {{ overflow-x: auto; margin-bottom: 15px; }}
        table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
        th {{ background-color: #f8f9fa; padding: 12px; text-align: left; font-weight: 600; color: #495057; border-bottom: 2px solid #dee2e6; }}
        td {{ padding: 10px 12px; border-bottom: 1px solid #e9ecef; }}
        tr:hover {{ background-color: #f8f9fa; }}
        .text-right {{ text-align: right; }}
        .text-center {{ text-align: center; }}
        .positive {{ color: #28a745; font-weight: 600; }}
        .negative {{ color: #dc3545; font-weight: 600; }}
        .badge {{ display: inline-block; padding: 4px 8px; border-radius: 4px; font-size: 12px; font-weight: 600; }}
        .margin-excellent {{ background-color: #d4edda; color: #155724; border: 1px solid #c3e6cb; }}
        .margin-good {{ background-color: #d1ecf1; color: #0c5460; border: 1px solid #bee5eb; }}
        .margin-fair {{ background-color: #fff3cd; color: #856404; border: 1px solid #ffeaa7; }}
        .margin-ok {{ background-color: #f8d7da; color: #721c24; border: 1px solid #f5c6cb; }}
        .margin-low {{ background-color: #f8f9fa; color: #6c757d; border: 1px solid #e9ecef; }}
        .model-focus {{ background-color: #e3f2fd; color: #1976d2; border: 1px solid #bbdefb; }}
        .health-excellent {{ background-color: #d4edda; color: #155724; border: 1px solid #c3e6cb; }}
        .health-good {{ background-color: #d1ecf1; color: #0c5460; border: 1px solid #bee5eb; }}
        .health-fair {{ background-color: #fff3cd; color: #856404; border: 1px solid #ffeaa7; }}
        .importance-high {{ background-color: #f8d7da !important; }}
        .importance-medium {{ background-color: #fff3cd !important; }}
        .importance-low {{ background-color: #d1ecf1 !important; }}
        .alert-row {{ border-left: 4px solid #ffc107; }}
        .alert-row.importance-high {{ border-left-color: #dc3545; }}
        .alert-row.importance-medium {{ border-left-color: #ffc107; }}
        .alert-row.importance-low {{ border-left-color: #17a2b8; }}
        .no-alerts {{ text-align: center; padding: 40px; background-color: #f8f9fa; border-radius: 8px; border: 2px dashed #dee2e6; }}
        .alert-icon {{ font-size: 48px; color: #28a745; margin-bottom: 15px; }}
        .statistics-section {{ margin-bottom: 30px; }}
        .stats-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 20px; margin-bottom: 25px; }}
        .stat-card {{ background: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.05); text-align: center; border-top: 4px solid #3498db; }}
        .stat-number {{ font-size: 28px; font-weight: bold; margin-bottom: 5px; }}
        .stat-label {{ font-size: 14px; color: #6c757d; }}
        .stat-subtext {{ font-size: 12px; color: #adb5bd; margin-top: 5px; }}
        .success-high {{ color: #28a745; }}
        .success-medium {{ color: #ffc107; }}
        .success-low {{ color: #dc3545; }}
        .alert-high {{ color: #dc3545; }}
        .alert-medium {{ color: #ffc107; }}
        .alert-low {{ color: #28a745; }}
        .major-events .events-list {{ list-style: none; }}
        .event-item {{ padding: 15px; border-bottom: 1px solid #eee; margin-bottom: 10px; background: #f9f9f9; border-radius: 6px; }}
        .event-header {{ display: flex; justify-content: space-between; margin-bottom: 8px; }}
        .event-date {{ font-size: 12px; color: #6c757d; }}
        .event-type {{ background: #e3f2fd; padding: 2px 6px; border-radius: 3px; font-size: 0.9em; color: #1976d2; }}
        .event-content {{ margin-bottom: 5px; }}
        .event-footer {{ font-size: 12px; color: #6c757d; }}
        .alert-distribution {{ margin-top: 20px; }}
        .type-bars {{ margin-top: 10px; }}
        .type-bar {{ margin-bottom: 8px; }}
        .type-label {{ display: block; font-size: 12px; margin-bottom: 3px; }}
        .type-bar-fill {{ height: 8px; background-color: #3498db; border-radius: 4px; }}
        .recommendation {{ background-color: #d4edda; color: #155724; border: 1px solid #c3e6cb; }}
        .table-note {{ font-size: 12px; color: #6c757d; margin-top: 10px; font-style: italic; }}
        .report-footer {{ text-align: center; color: #6c757d; font-size: 12px; margin-top: 40px; padding-top: 20px; border-top: 1px solid #dee2e6; }}
        @media (max-width: 768px) {{
            .stats-grid {{ grid-template-columns: repeat(2, 1fr); }}
            table {{ font-size: 12px; }}
            .section {{ padding: 15px; }}
            .header {{ padding: 20px; }}
        }}
        </style>
        </head>
        <body>
        <div class="container">
            <div class="header">
                <h1>Comprehensive Stock Analysis Report</h1>
                <div class="header-info">
                    <div>📅 Generated Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</div>
                    <div>📊 Stocks Monitored: {len(Config.STOCK_LIST)} stocks</div>
                    <div>🔍 Analysis: Financial Health + Technical Indicators + Valuation Models</div>
                </div>
            </div>

            {statistics_section}

            <div class="section">
                <h2>📊 Stock Performance Summary</h2>
                {summary_section}
            </div>

            <div class="section">
                <h2>🏥 Financial Health Metrics</h2>
                {financial_health_section}
            </div>

            <div class="section">
                <h2>📈 Technical Indicators (Weekly)</h2>
                {technical_indicators_section}
            </div>

            <div class="section">
                <h2>🎯 Position Management Recommendations</h2>
                {position_management_section}
            </div>

            <div class="section">
                <h2>💎 Intrinsic Value Analysis</h2>
                {valuation_section}
            </div>

            <div class="section">
                <h2>⚠️ Monitoring Alerts</h2>
                {alerts_section}
            </div>

            <div class="section">
                <h2>📢 Recent Company Events</h2>
                {major_events_section}
            </div>

            <div class="report-footer">
                <p>Report generated automatically by comprehensive stock analysis system | Data sources: Yahoo Finance, Sina Finance</p>
                <p>Note: This report is for informational purposes only and should not be considered as investment advice.</p>
            </div>
        </div>
        </body>
        </html>
        """

        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(html_content)

        print(f"📄 HTML report generated: {report_path}")
        return report_path


# Main execution flow
def main():
    print("Starting Comprehensive Stock Analysis System...")
    print(f"Monitoring {len(Config.STOCK_LIST)} stocks")

    fetcher = MultiMarketStockFetcher(Config)
    fetcher.monitor_stocks()

    generator = HTMLReportGenerator(Config)
    generator.generate_html_report(
        summary_data=fetcher.summary_data,
        valuation_data=fetcher.valuation_data,
        financial_health_data=fetcher.financial_health_data,
        technical_data=fetcher.technical_data,
        position_data=fetcher.position_data,
        alerts=fetcher.alerts,
        news_alerts=fetcher.news_alerts,
        analysis_stats=fetcher.analysis_stats,
        stock_configs=Config.STOCK_CONFIGS
    )

    print("\n✅ Analysis complete! Report has been generated.")


if __name__ == "__main__":
    main()