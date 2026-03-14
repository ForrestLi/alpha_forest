"""
SOTP Valuation + Regime Integration
Combines HMM regime detection with SOTP valuation for enhanced stock selection
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional


class SOTPRegimeIntegrator:
    """
    Integrates SOTP valuation with HMM regime detection
    for enhanced investment decisions
    """
    
    def __init__(self, sotp_module_path: str = None):
        """
        Initialize SOTP-Regime integrator
        
        Args:
            sotp_module_path: Path to alpha_forest_pro.py if not in same directory
        """
        # Try to import SOTP from alpha_forest_pro
        self.sotp = None
        self.companies = self._init_company_mappings()
        
    def _init_company_mappings(self) -> Dict[str, Dict]:
        """Initialize company segment mappings"""
        return {
            # Chinese Tech / E-commerce
            'BABA': {
                'name': 'Alibaba Group',
                'segments': {
                    'taobao_tmall': {'name': 'Taobao/Tmall', 'revenue_share': 0.42, 'growth': 0.06, 'margin': 0.20, 'multiple': 2.5},
                    'alibaba_cloud': {'name': 'Alibaba Cloud', 'revenue_share': 0.08, 'growth': 0.25, 'margin': 0.10, 'multiple': 5.0},
                    'international': {'name': 'International', 'revenue_share': 0.12, 'growth': 0.20, 'margin': 0.02, 'multiple': 1.5},
                    'logistics': {'name': 'Cainiao', 'revenue_share': 0.06, 'growth': 0.15, 'margin': 0.05, 'multiple': 2.0},
                    'local_services': {'name': 'Local Services', 'revenue_share': 0.05, 'growth': 0.12, 'margin': -0.05, 'multiple': 1.2},
                    'others': {'name': 'Others', 'revenue_share': 0.27, 'growth': 0.08, 'margin': 0.05, 'multiple': 1.0},
                }
            },
            'BIDU': {
                'name': 'Baidu',
                'segments': {
                    'search': {'name': 'Search', 'revenue_share': 0.60, 'growth': 0.02, 'margin': 0.30, 'multiple': 18},
                    'cloud': {'name': 'Cloud', 'revenue_share': 0.12, 'growth': 0.25, 'margin': 0.08, 'multiple': 4.0},
                    'apollo': {'name': 'Apollo', 'revenue_share': 0.02, 'growth': 0.40, 'margin': -0.20, 'multiple': 10},
                    'iqiyi': {'name': 'iQiyi', 'revenue_share': 0.08, 'growth': 0.02, 'margin': -0.05, 'multiple': 1.5},
                    'xiaodu': {'name': 'DuerOS', 'revenue_share': 0.05, 'growth': 0.20, 'margin': 0.10, 'multiple': 2.0},
                    'others': {'name': 'Others', 'revenue_share': 0.13, 'growth': 0.05, 'margin': 0.10, 'multiple': 1.5},
                }
            },
            'DIDIY': {
                'name': 'DiDi Global',
                'segments': {
                    'china_mobility': {'name': 'China Mobility', 'revenue_share': 0.75, 'growth': 0.10, 'margin': 0.10, 'multiple': 2.0},
                    'international': {'name': 'International', 'revenue_share': 0.15, 'growth': 0.20, 'margin': 0.05, 'multiple': 1.8},
                    'freight': {'name': 'Freight', 'revenue_share': 0.08, 'growth': 0.15, 'margin': 0.08, 'multiple': 2.0},
                    'autonomous': {'name': 'Autonomous', 'revenue_share': 0.02, 'growth': 0.30, 'margin': -0.10, 'multiple': 8},
                }
            },
            '0700.HK': {
                'name': 'Tencent',
                'segments': {
                    'gaming': {'name': 'Gaming', 'revenue_share': 0.32, 'growth': 0.05, 'margin': 0.40, 'multiple': 20},
                    'social': {'name': 'Social', 'revenue_share': 0.25, 'growth': 0.06, 'margin': 0.35, 'multiple': 25},
                    'advertising': {'name': 'Advertising', 'revenue_share': 0.15, 'growth': 0.03, 'margin': 0.25, 'multiple': 18},
                    'fintech': {'name': 'FinTech', 'revenue_share': 0.20, 'growth': 0.10, 'margin': 0.30, 'multiple': 22},
                    'cloud': {'name': 'Cloud', 'revenue_share': 0.05, 'growth': 0.30, 'margin': 0.05, 'multiple': 5.0},
                    'others': {'name': 'Others', 'revenue_share': 0.03, 'growth': 0.10, 'margin': 0.15, 'multiple': 15},
                }
            },
            'PDD': {
                'name': 'Pinduoduo',
                'segments': {
                    'pinduoduo': {'name': 'Main Platform', 'revenue_share': 0.80, 'growth': 0.15, 'margin': 0.25, 'multiple': 3.0},
                    'temu': {'name': 'Temu', 'revenue_share': 0.20, 'growth': 0.30, 'margin': -0.10, 'multiple': 4.0},
                }
            },
            '03690.HK': {
                'name': 'Meituan',
                'segments': {
                    'food_delivery': {'name': 'Food Delivery', 'revenue_share': 0.50, 'growth': 0.08, 'margin': 0.05, 'multiple': 2.5},
                    'in_store': {'name': 'In-Store', 'revenue_share': 0.25, 'growth': 0.12, 'margin': 0.15, 'multiple': 3.0},
                    'travel': {'name': 'Travel', 'revenue_share': 0.15, 'growth': 0.20, 'margin': 0.10, 'multiple': 2.0},
                    'new_retail': {'name': 'New Retail', 'revenue_share': 0.10, 'growth': 0.15, 'margin': 0.02, 'multiple': 1.5},
                }
            },
            'NTES': {
                'name': 'NetEase',
                'segments': {
                    'games': {'name': 'Games', 'revenue_share': 0.75, 'growth': 0.05, 'margin': 0.35, 'multiple': 15},
                    'youdao': {'name': 'Youdao', 'revenue_share': 0.08, 'growth': 0.15, 'margin': 0.05, 'multiple': 3.0},
                    'music': {'name': 'Music', 'revenue_share': 0.07, 'growth': 0.20, 'margin': -0.02, 'multiple': 2.0},
                    'others': {'name': 'Others', 'revenue_share': 0.10, 'growth': 0.10, 'margin': 0.10, 'multiple': 2.0},
                }
            },
            # Chinese Financials
            '601318.SS': {
                'name': 'China Life Insurance',
                'segments': {
                    'life_insurance': {'name': 'Life Insurance', 'revenue_share': 0.85, 'growth': 0.03, 'margin': 0.15, 'multiple': 10},
                    'property': {'name': 'Property', 'revenue_share': 0.10, 'growth': 0.05, 'margin': 0.10, 'multiple': 8},
                    'others': {'name': 'Others', 'revenue_share': 0.05, 'growth': 0.02, 'margin': 0.08, 'multiple': 6},
                }
            },
            '601138.SS': {
                'name': 'Ping An Insurance',
                'segments': {
                    'life_insurance': {'name': 'Life Insurance', 'revenue_share': 0.60, 'growth': 0.05, 'margin': 0.12, 'multiple': 10},
                    'property': {'name': 'Property', 'revenue_share': 0.15, 'growth': 0.08, 'margin': 0.15, 'multiple': 8},
                    'fintech': {'name': 'FinTech', 'revenue_share': 0.15, 'growth': 0.20, 'margin': 0.10, 'multiple': 12},
                    'healthcare': {'name': 'Healthcare', 'revenue_share': 0.10, 'growth': 0.15, 'margin': 0.08, 'multiple': 6},
                }
            },
            '002415.SZ': {
                'name': 'China Fire & Security',
                'segments': {
                    'security': {'name': 'Security', 'revenue_share': 0.70, 'growth': 0.10, 'margin': 0.15, 'multiple': 5},
                    'iot': {'name': 'IoT', 'revenue_share': 0.20, 'growth': 0.25, 'margin': 0.08, 'multiple': 8},
                    'others': {'name': 'Others', 'revenue_share': 0.10, 'growth': 0.05, 'margin': 0.05, 'multiple': 3},
                }
            },
            # US Tech / Global
            'NVDA': {
                'name': 'NVIDIA',
                'segments': {
                    'data_center': {'name': 'Data Center', 'revenue_share': 0.80, 'growth': 0.40, 'margin': 0.55, 'multiple': 25},
                    'gaming': {'name': 'Gaming', 'revenue_share': 0.15, 'growth': 0.10, 'margin': 0.35, 'multiple': 18},
                    'automotive': {'name': 'Automotive', 'revenue_share': 0.03, 'growth': 0.30, 'margin': 0.15, 'multiple': 15},
                    'others': {'name': 'Others', 'revenue_share': 0.02, 'growth': 0.20, 'margin': 0.10, 'multiple': 10},
                }
            },
            'META': {
                'name': 'Meta Platforms',
                'segments': {
                    'advertising': {'name': 'Advertising', 'revenue_share': 0.98, 'growth': 0.15, 'margin': 0.35, 'multiple': 20},
                    'reality': {'name': 'Reality Labs', 'revenue_share': 0.02, 'growth': 0.50, 'margin': -0.50, 'multiple': 5},
                }
            },
            'MU': {
                'name': 'Micron Technology',
                'segments': {
                    'dram': {'name': 'DRAM', 'revenue_share': 0.70, 'growth': 0.15, 'margin': 0.25, 'multiple': 12},
                    'nand': {'name': 'NAND', 'revenue_share': 0.25, 'growth': 0.10, 'margin': 0.10, 'multiple': 8},
                    'others': {'name': 'Others', 'revenue_share': 0.05, 'growth': 0.05, 'margin': 0.05, 'multiple': 6},
                }
            },
            'SE': {
                'name': 'Sea Limited',
                'segments': {
                    'gaming': {'name': 'Garena Gaming', 'revenue_share': 0.45, 'growth': 0.05, 'margin': 0.40, 'multiple': 12},
                    'e-commerce': {'name': 'Shopee', 'revenue_share': 0.45, 'growth': 0.20, 'margin': -0.05, 'multiple': 3},
                    'fintech': {'name': 'SeaMoney', 'revenue_share': 0.10, 'growth': 0.40, 'margin': 0.02, 'multiple': 8},
                }
            },
            'SSNGY': {
                'name': 'Samsung Electronics',
                'segments': {
                    'semiconductors': {'name': 'Semiconductors', 'revenue_share': 0.50, 'growth': 0.15, 'margin': 0.25, 'multiple': 15},
                    'consumer_electronics': {'name': 'Consumer', 'revenue_share': 0.35, 'growth': 0.03, 'margin': 0.12, 'multiple': 8},
                    'display': {'name': 'Display', 'revenue_share': 0.15, 'growth': 0.05, 'margin': 0.10, 'multiple': 6},
                }
            },
            'SFTBY': {
                'name': 'SoftBank Group',
                'segments': {
                    'vision_fund': {'name': 'Vision Fund', 'revenue_share': 0.40, 'growth': 0.20, 'margin': 0.10, 'multiple': 8},
                    'arm': {'name': 'ARM', 'revenue_share': 0.15, 'growth': 0.40, 'margin': 0.25, 'multiple': 30},
                    'holdings': {'name': 'Holdings', 'revenue_share': 0.45, 'growth': 0.02, 'margin': 0.05, 'multiple': 5},
                }
            },
            '000660.KS': {
                'name': 'SK Hynix',
                'segments': {
                    'dram': {'name': 'DRAM', 'revenue_share': 0.75, 'growth': 0.12, 'margin': 0.20, 'multiple': 10},
                    'nand': {'name': 'NAND', 'revenue_share': 0.20, 'growth': 0.08, 'margin': 0.05, 'multiple': 6},
                    'others': {'name': 'Others', 'revenue_share': 0.05, 'growth': 0.10, 'margin': 0.05, 'multiple': 5},
                }
            },
            # ===== NEW STOCKS =====
            # Tier 2 - Secondary Growth (8.0-8.3)
            'UBER': {
                'name': 'Uber Technologies',
                'segments': {
                    'rides': {'name': 'Rides', 'revenue_share': 0.70, 'growth': 0.15, 'margin': 0.05, 'multiple': 3},
                    'delivery': {'name': 'Delivery', 'revenue_share': 0.25, 'growth': 0.12, 'margin': 0.02, 'multiple': 2},
                    'freight': {'name': 'Freight', 'revenue_share': 0.05, 'growth': 0.20, 'margin': 0.02, 'multiple': 3},
                }
            },
            'AMZN': {
                'name': 'Amazon',
                'segments': {
                    'retail': {'name': 'Online Retail', 'revenue_share': 0.50, 'growth': 0.08, 'margin': 0.05, 'multiple': 2},
                    'aws': {'name': 'AWS', 'revenue_share': 0.17, 'growth': 0.25, 'margin': 0.35, 'multiple': 20},
                    'ads': {'name': 'Advertising', 'revenue_share': 0.08, 'growth': 0.20, 'margin': 0.30, 'multiple': 25},
                    'subscription': {'name': 'Subscriptions', 'revenue_share': 0.10, 'growth': 0.15, 'margin': 0.70, 'multiple': 15},
                    'other': {'name': 'Other', 'revenue_share': 0.15, 'growth': 0.05, 'margin': 0.10, 'multiple': 3},
                }
            },
            'MAT': {
                'name': 'Mattel',
                'segments': {
                    'toys': {'name': 'Toys', 'revenue_share': 0.90, 'growth': 0.02, 'margin': 0.12, 'multiple': 2},
                    'entertainment': {'name': 'Entertainment', 'revenue_share': 0.10, 'growth': 0.05, 'margin': 0.05, 'multiple': 3},
                }
            },
            '300308.SZ': {
                'name': 'Shuguang (曙光)',
                'segments': {
                    'core': {'name': 'Core Business', 'revenue_share': 0.80, 'growth': 0.10, 'margin': 0.15, 'multiple': 5},
                    'others': {'name': 'Others', 'revenue_share': 0.20, 'growth': 0.05, 'margin': 0.10, 'multiple': 3},
                }
            },
            'NUS': {
                'name': 'Nu Skin Enterprises',
                'segments': {
                    'direct_sales': {'name': 'Direct Sales', 'revenue_share': 0.85, 'growth': 0.02, 'margin': 0.15, 'multiple': 2},
                    'product': {'name': 'Products', 'revenue_share': 0.15, 'growth': 0.05, 'margin': 0.10, 'multiple': 2},
                }
            },
            'UPXT': {
                'name': 'UP Fintech',
                'segments': {
                    'brokerage': {'name': 'Brokerage', 'revenue_share': 0.70, 'growth': 0.15, 'margin': 0.20, 'multiple': 4},
                    'software': {'name': 'Software', 'revenue_share': 0.30, 'growth': 0.25, 'margin': 0.30, 'multiple': 8},
                }
            },
            'SLAB': {
                'name': 'Silicon Laboratories',
                'segments': {
                    'iot': {'name': 'IoT', 'revenue_share': 0.60, 'growth': 0.10, 'margin': 0.25, 'multiple': 8},
                    'infrastructure': {'name': 'Infrastructure', 'revenue_share': 0.40, 'growth': 0.08, 'margin': 0.20, 'multiple': 6},
                }
            },
            # Tier 3 - Steady (7.5-7.9)
            'GOOGL': {
                'name': 'Alphabet',
                'segments': {
                    'search': {'name': 'Google Search', 'revenue_share': 0.55, 'growth': 0.08, 'margin': 0.30, 'multiple': 22},
                    'youtube': {'name': 'YouTube Ads', 'revenue_share': 0.12, 'growth': 0.12, 'margin': 0.25, 'multiple': 20},
                    'cloud': {'name': 'Google Cloud', 'revenue_share': 0.11, 'growth': 0.28, 'margin': 0.08, 'multiple': 8},
                    'other': {'name': 'Other', 'revenue_share': 0.22, 'growth': 0.05, 'margin': 0.15, 'multiple': 10},
                }
            },
            'UNH': {
                'name': 'UnitedHealth Group',
                'segments': {
                    'insurance': {'name': 'Insurance', 'revenue_share': 0.60, 'growth': 0.08, 'margin': 0.08, 'multiple': 2},
                    'optum': {'name': 'Optum', 'revenue_share': 0.40, 'growth': 0.15, 'margin': 0.12, 'multiple': 3},
                }
            },
            '600690.SS': {
                'name': 'Haier Smart Home',
                'segments': {
                    'smart_home': {'name': 'Smart Home', 'revenue_share': 0.75, 'growth': 0.08, 'margin': 0.08, 'multiple': 2},
                    'cosmetics': {'name': 'Cosmetics', 'revenue_share': 0.25, 'growth': 0.10, 'margin': 0.15, 'multiple': 4},
                }
            },
            'HII': {
                'name': ' Huntington Ingalls',
                'segments': {
                    'shipbuilding': {'name': 'Shipbuilding', 'revenue_share': 0.90, 'growth': 0.03, 'margin': 0.08, 'multiple': 2},
                    'services': {'name': 'Services', 'revenue_share': 0.10, 'growth': 0.05, 'margin': 0.10, 'multiple': 3},
                }
            },
            '300750.SZ': {
                'name': 'CATL (宁德时代)',
                'segments': {
                    'batteries': {'name': 'Batteries', 'revenue_share': 0.85, 'growth': 0.25, 'margin': 0.12, 'multiple': 6},
                    'energy_storage': {'name': 'Energy Storage', 'revenue_share': 0.15, 'growth': 0.30, 'margin': 0.05, 'multiple': 5},
                }
            },
            '600276.SS': {
                'name': 'Hengrui (恒瑞医药)',
                'segments': {
                    'innovation_drugs': {'name': 'Innovation Drugs', 'revenue_share': 0.50, 'growth': 0.15, 'margin': 0.20, 'multiple': 8},
                    'generic_drugs': {'name': 'Generic Drugs', 'revenue_share': 0.40, 'growth': 0.03, 'margin': 0.15, 'multiple': 4},
                    'international': {'name': 'International', 'revenue_share': 0.10, 'growth': 0.20, 'margin': 0.05, 'multiple': 5},
                }
            },
            '207940.KS': {
                'name': 'Samsung Biologics',
                'segments': {
                    'cmo': {'name': 'CMO', 'revenue_share': 0.70, 'growth': 0.20, 'margin': 0.20, 'multiple': 8},
                    'cdmo': {'name': 'CDMO', 'revenue_share': 0.30, 'growth': 0.25, 'margin': 0.15, 'multiple': 10},
                }
            },
            '300760.SZ': {
                'name': 'Mindray (迈瑞医疗)',
                'segments': {
                    'life_monitoring': {'name': 'Life Monitoring', 'revenue_share': 0.45, 'growth': 0.12, 'margin': 0.25, 'multiple': 8},
                    'imaging': {'name': 'Imaging', 'revenue_share': 0.30, 'growth': 0.10, 'margin': 0.20, 'multiple': 7},
                    'surgical': {'name': 'Surgical', 'revenue_share': 0.25, 'growth': 0.15, 'margin': 0.22, 'multiple': 8},
                }
            },
            'LMAT': {
                'name': 'Edwards Lifesciences',
                'segments': {
                    'valve': {'name': 'Heart Valves', 'revenue_share': 0.80, 'growth': 0.10, 'margin': 0.30, 'multiple': 12},
                    'critical_care': {'name': 'Critical Care', 'revenue_share': 0.20, 'growth': 0.08, 'margin': 0.25, 'multiple': 10},
                }
            },
            'TAK': {
                'name': 'Takeda Pharmaceutical',
                'segments': {
                    'oncology': {'name': 'Oncology', 'revenue_share': 0.30, 'growth': 0.08, 'margin': 0.20, 'multiple': 8},
                    'gi': {'name': 'GI', 'revenue_share': 0.25, 'growth': 0.03, 'margin': 0.25, 'multiple': 10},
                    'rare_disease': {'name': 'Rare Disease', 'revenue_share': 0.25, 'growth': 0.12, 'margin': 0.18, 'multiple': 8},
                    'plasma': {'name': 'Plasma', 'revenue_share': 0.20, 'growth': 0.05, 'margin': 0.15, 'multiple': 6},
                }
            },
            '600760.SS': {
                'name': 'AVIC (中航沈飞)',
                'segments': {
                    'military': {'name': 'Military Aircraft', 'revenue_share': 0.85, 'growth': 0.10, 'margin': 0.08, 'multiple': 3},
                    'civilian': {'name': 'Civilian', 'revenue_share': 0.15, 'growth': 0.15, 'margin': 0.05, 'multiple': 4},
                }
            },
            'BILI': {
                'name': 'Bilibili',
                'segments': {
                    'ads': {'name': 'Advertising', 'revenue_share': 0.45, 'growth': 0.20, 'margin': 0.02, 'multiple': 4},
                    'membership': {'name': 'Membership', 'revenue_share': 0.25, 'growth': 0.15, 'margin': 0.20, 'multiple': 6},
                    'gaming': {'name': 'Gaming', 'revenue_share': 0.20, 'growth': 0.02, 'margin': 0.15, 'multiple': 5},
                    'distribution': {'name': 'Distribution', 'revenue_share': 0.10, 'growth': 0.25, 'margin': 0.01, 'multiple': 3},
                }
            },
            '02331.HK': {
                'name': 'China Mengniu',
                'segments': {
                    'milk': {'name': 'Liquid Milk', 'revenue_share': 0.65, 'growth': 0.05, 'margin': 0.08, 'multiple': 3},
                    'yogurt': {'name': 'Yogurt', 'revenue_share': 0.25, 'growth': 0.08, 'margin': 0.06, 'multiple': 3},
                    'others': {'name': 'Others', 'revenue_share': 0.10, 'growth': 0.05, 'margin': 0.05, 'multiple': 2},
                }
            },
            '300730.SZ': {
                'name': 'Isoft (创业慧康)',
                'segments': {
                    'healthcare_it': {'name': 'Healthcare IT', 'revenue_share': 0.90, 'growth': 0.15, 'margin': 0.18, 'multiple': 6},
                    'others': {'name': 'Others', 'revenue_share': 0.10, 'growth': 0.10, 'margin': 0.10, 'multiple': 4},
                }
            },
            '300033.SZ': {
                'name': 'Tonghuashun (同花顺)',
                'segments': {
                    'financial_software': {'name': 'Financial Software', 'revenue_share': 0.70, 'growth': 0.10, 'margin': 0.50, 'multiple': 12},
                    'data': {'name': 'Data Services', 'revenue_share': 0.20, 'growth': 0.15, 'margin': 0.60, 'multiple': 15},
                    'others': {'name': 'Others', 'revenue_share': 0.10, 'growth': 0.05, 'margin': 0.30, 'multiple': 8},
                }
            },
            '002475.SZ': {
                'name': 'Luxshare Precision',
                'segments': {
                    'consumers': {'name': 'Consumer Electronics', 'revenue_share': 0.75, 'growth': 0.12, 'margin': 0.08, 'multiple': 3},
                    'automotive': {'name': 'Auto', 'revenue_share': 0.15, 'growth': 0.25, 'margin': 0.06, 'multiple': 4},
                    'vr_ar': {'name': 'VR/AR', 'revenue_share': 0.10, 'growth': 0.40, 'margin': 0.02, 'multiple': 5},
                }
            },
            '00388.HK': {
                'name': 'HKEX',
                'segments': {
                    'trading': {'name': 'Trading', 'revenue_share': 0.50, 'growth': 0.05, 'margin': 0.70, 'multiple': 25},
                    'clearing': {'name': 'Clearing', 'revenue_share': 0.30, 'growth': 0.06, 'margin': 0.75, 'multiple': 28},
                    'data': {'name': 'Data', 'revenue_share': 0.20, 'growth': 0.10, 'margin': 0.80, 'multiple': 30},
                }
            },
            # Tier 4 - Defensive (6.7-7.4)
            '000538.SZ': {
                'name': 'Yunnan Baiyao',
                'segments': {
                    'pharma': {'name': 'Pharmaceuticals', 'revenue_share': 0.70, 'growth': 0.05, 'margin': 0.15, 'multiple': 5},
                    'consumer': {'name': 'Consumer Health', 'revenue_share': 0.30, 'growth': 0.08, 'margin': 0.20, 'multiple': 6},
                }
            },
            '601088.SS': {
                'name': 'Shanxi Xinghuo (山西汾酒)',
                'segments': {
                    'baijiu': {'name': 'Baijiu', 'revenue_share': 0.95, 'growth': 0.15, 'margin': 0.30, 'multiple': 10},
                    'others': {'name': 'Others', 'revenue_share': 0.05, 'growth': 0.05, 'margin': 0.15, 'multiple': 5},
                }
            },
            'JD': {
                'name': 'JD.com',
                'segments': {
                    'retail': {'name': 'JD Retail', 'revenue_share': 0.90, 'growth': 0.06, 'margin': 0.04, 'multiple': 1},
                    'logistics': {'name': 'JD Logistics', 'revenue_share': 0.10, 'growth': 0.20, 'margin': 0.01, 'multiple': 2},
                }
            },
            'AAPL': {
                'name': 'Apple',
                'segments': {
                    'iphone': {'name': 'iPhone', 'revenue_share': 0.50, 'growth': 0.03, 'margin': 0.35, 'multiple': 18},
                    'services': {'name': 'Services', 'revenue_share': 0.25, 'growth': 0.15, 'margin': 0.70, 'multiple': 25},
                    'mac': {'name': 'Mac', 'revenue_share': 0.10, 'growth': 0.02, 'margin': 0.30, 'multiple': 15},
                    'ipad': {'name': 'iPad', 'revenue_share': 0.08, 'growth': 0.01, 'margin': 0.28, 'multiple': 14},
                    'wearables': {'name': 'Wearables', 'revenue_share': 0.07, 'growth': 0.08, 'margin': 0.25, 'multiple': 12},
                }
            },
            'XOM': {
                'name': 'Exxon Mobil',
                'segments': {
                    'upstream': {'name': 'Upstream', 'revenue_share': 0.55, 'growth': 0.02, 'margin': 0.25, 'multiple': 6},
                    'downstream': {'name': 'Downstream', 'revenue_share': 0.40, 'growth': 0.01, 'margin': 0.08, 'multiple': 4},
                    'chemical': {'name': 'Chemical', 'revenue_share': 0.05, 'growth': 0.02, 'margin': 0.10, 'multiple': 5},
                }
            },
            'VALE': {
                'name': 'Vale SA',
                'segments': {
                    'iron_ore': {'name': 'Iron Ore', 'revenue_share': 0.80, 'growth': 0.02, 'margin': 0.30, 'multiple': 5},
                    'nickel': {'name': 'Nickel', 'revenue_share': 0.15, 'growth': 0.03, 'margin': 0.20, 'multiple': 6},
                    'others': {'name': 'Others', 'revenue_share': 0.05, 'growth': 0.01, 'margin': 0.15, 'multiple': 4},
                }
            },
            'PBR': {
                'name': 'Petrobras',
                'segments': {
                    'oil_gas': {'name': 'Oil & Gas', 'revenue_share': 0.85, 'growth': 0.02, 'margin': 0.20, 'multiple': 4},
                    'refining': {'name': 'Refining', 'revenue_share': 0.15, 'growth': 0.01, 'margin': 0.10, 'multiple': 3},
                }
            },
            'TEPC': {
                'name': 'Tokyo Electric (东京电力)',
                'segments': {
                    'power_gen': {'name': 'Power Generation', 'revenue_share': 0.70, 'growth': 0.02, 'margin': 0.08, 'multiple': 3},
                    'retail': {'name': 'Retail', 'revenue_share': 0.30, 'growth': 0.01, 'margin': 0.05, 'multiple': 2},
                }
            },
            '600519.SS': {
                'name': 'Kweichow Moutai (贵州茅台)',
                'segments': {
                    'moutai': {'name': 'Moutai', 'revenue_share': 0.90, 'growth': 0.15, 'margin': 0.55, 'multiple': 25},
                    'other_liquor': {'name': 'Other Liquor', 'revenue_share': 0.10, 'growth': 0.05, 'margin': 0.30, 'multiple': 10},
                }
            },
            '000858.SZ': {
                'name': 'Wuliangye (五粮液)',
                'segments': {
                    'baijiu': {'name': 'Baijiu', 'revenue_share': 0.95, 'growth': 0.10, 'margin': 0.35, 'multiple': 12},
                    'others': {'name': 'Others', 'revenue_share': 0.05, 'growth': 0.05, 'margin': 0.20, 'multiple': 6},
                }
            },
            '000568.SZ': {
                'name': 'Luzhou Laojiao (泸州老窖)',
                'segments': {
                    'baijiu': {'name': 'Baijiu', 'revenue_share': 0.95, 'growth': 0.12, 'margin': 0.30, 'multiple': 10},
                    'others': {'name': 'Others', 'revenue_share': 0.05, 'growth': 0.05, 'margin': 0.15, 'multiple': 5},
                }
            },
            '600436.SS': {
                'name': 'Pianzihuang (片仔癀)',
                'segments': {
                    'pharma': {'name': 'Pharmaceuticals', 'revenue_share': 0.80, 'growth': 0.12, 'margin': 0.25, 'multiple': 8},
                    'consumer': {'name': 'Consumer', 'revenue_share': 0.20, 'growth': 0.15, 'margin': 0.30, 'multiple': 10},
                }
            },
            '603288.SS': {
                'name': 'Haitian (海天味业)',
                'segments': {
                    'soy_sauce': {'name': 'Soy Sauce', 'revenue_share': 0.50, 'growth': 0.08, 'margin': 0.25, 'multiple': 8},
                    'condiments': {'name': 'Condiments', 'revenue_share': 0.40, 'growth': 0.10, 'margin': 0.22, 'multiple': 7},
                    'others': {'name': 'Others', 'revenue_share': 0.10, 'growth': 0.05, 'margin': 0.15, 'multiple': 5},
                }
            },
            '09633.HK': {
                'name': 'Nongfu Spring (农夫山泉)',
                'segments': {
                    'bottled_water': {'name': 'Bottled Water', 'revenue_share': 0.60, 'growth': 0.08, 'margin': 0.28, 'multiple': 10},
                    'beverages': {'name': 'Beverages', 'revenue_share': 0.35, 'growth': 0.06, 'margin': 0.20, 'multiple': 8},
                    'others': {'name': 'Others', 'revenue_share': 0.05, 'growth': 0.05, 'margin': 0.15, 'multiple': 5},
                }
            },
            '002271.SZ': {
                'name': 'Oriental Yuhong (东方雨虹)',
                'segments': {
                    'waterproofing': {'name': 'Waterproofing', 'revenue_share': 0.85, 'growth': 0.12, 'margin': 0.15, 'multiple': 5},
                    'building_materials': {'name': 'Building Materials', 'revenue_share': 0.15, 'growth': 0.15, 'margin': 0.10, 'multiple': 4},
                }
            },
        }
    
    def get_sotp_valuation(self, symbol: str) -> Dict[str, Any]:
        """
        Calculate SOTP valuation for a symbol
        
        Returns:
            Dictionary with valuation metrics
        """
        if symbol not in self.companies:
            return {'error': f'Unsupported symbol: {symbol}'}
        
        # Currency conversion rates (approximate) - base is USD
        # These are the rates to convert from local currency to USD (divide local by rate)
        currency_rates = {
            'CNY': 7.2,    # CNY per USD (so divide CNY by this to get USD)
            'JPY': 150,    # JPY per USD
            'KRW': 1300,   # KRW per USD
            'HKD': 7.8,    # HKD per USD
            'BRL': 5.0,    # BRL per USD (Brazilian Real)
            'USD': 1.0,
        }
        
        # IMPORTANT: yfinance returns revenue in company's REPORTING currency, not trading currency
        # Many Chinese ADRs trade in USD but report in CNY
        # We need to detect based on symbol, NOT yfinance's currency field
        
        # Chinese ADRs that report in CNY (trading currency is USD but revenue in CNY)
        chinese_adrs_cny = ['BABA', 'BIDU', 'PDD', 'DIDIY', 'NIO', 'XPEV', 'LI', 'BILI', 'TME', 'IQ', 'JD', 'NUS']
        
        # Chinese A-shares (Shanghai)
        chinese_a_shares = ['601318.SS', '601138.SS', '600690.SS', '600276.SS', '600760.SS', '600519.SS', '601088.SS', '600436.SS', '603288.SS']
        
        # Chinese A-shares (Shenzhen)
        chinese_sz = ['300308.SZ', '300750.SZ', '300760.SZ', '300730.SZ', '300033.SZ', '002475.SZ', '002415.SZ', '000538.SZ', '000858.SZ', '000568.SZ', '002271.SZ']
        
        # Korean stocks (KRW)
        korean_stocks = ['000660.KS', '207940.KS']
        
        # Hong Kong stocks (HKD)
        hk_stocks = ['0700.HK', '03690.HK', '02331.HK', '00388.HK', '09633.HK']
        
        # Japanese stocks (JPY)
        japanese_stocks = ['SFTBY', 'TAK']
        
        # Brazilian stocks (BRL)
        brazilian_stocks = ['PBR', 'PETR']
        
        # Determine currency based on symbol
        if symbol in chinese_adrs_cny:
            currency = 'CNY'
            currency_rate = currency_rates['CNY']
        elif symbol in chinese_a_shares or symbol in chinese_sz:
            currency = 'CNY'
            currency_rate = currency_rates['CNY']
        elif symbol in hk_stocks:
            currency = 'HKD'
            currency_rate = currency_rates['HKD']
        elif symbol in korean_stocks:
            currency = 'KRW'
            currency_rate = currency_rates['KRW']
        elif symbol in japanese_stocks:
            currency = 'JPY'
            currency_rate = currency_rates['JPY']
        elif symbol in brazilian_stocks:
            currency = 'BRL'
            currency_rate = currency_rates['BRL']
        else:
            currency = 'USD'
            currency_rate = 1.0
        
        try:
            import yfinance as yf
            ticker = yf.Ticker(symbol)
            info = ticker.info
            
            # Get currency from yfinance and convert price to USD
            stock_currency = info.get('currency', 'USD')
            
            # Price conversion to USD
            price = info.get('regularMarketPrice', 0)
            if stock_currency != 'USD':
                # Convert price to USD
                if stock_currency in currency_rates:
                    current_price = price / currency_rates[stock_currency]
                else:
                    current_price = price  # Unknown currency, use as-is
            else:
                current_price = price
            
            total_revenue = info.get('totalRevenue', 0)
            shares = info.get('sharesOutstanding', 1)
            net_debt = info.get('totalDebt', 0) - info.get('totalCash', 0)
            
            if total_revenue <= 0 or shares <= 0:
                return {'error': 'Insufficient financial data'}
            
            # Convert revenue and debt to USD (revenue is in company's reporting currency)
            total_revenue_usd = total_revenue / currency_rate
            net_debt_usd = net_debt / currency_rate
            
            # Calculate segment values
            company = self.companies[symbol]
            total_ev = 0
            segment_details = []
            
            for seg_id, seg in company['segments'].items():
                seg_revenue = total_revenue_usd * seg['revenue_share']
                seg_profit = seg_revenue * seg['margin']
                
                # Use profit multiple if > 5, otherwise revenue multiple
                if seg['multiple'] > 5:
                    if seg_profit > 0:
                        seg_value = seg_profit * seg['multiple']
                    else:
                        seg_value = seg_revenue * (seg['multiple'] * 0.5)
                else:
                    seg_value = seg_revenue * seg['multiple']
                
                total_ev += seg_value
                segment_details.append({
                    'name': seg['name'],
                    'value': seg_value,
                    'pct': seg['revenue_share']
                })
            
            # Equity value
            equity_value = total_ev - net_debt_usd
            iv_per_share = equity_value / shares
            
            # Discount/Premium: (IV - Price) / Price * 100
            # Positive = undervalued, Negative = overvalued
            discount = ((iv_per_share - current_price) / current_price * 100) if current_price > 0 else 0
            
            return {
                'symbol': symbol,
                'name': company['name'],
                'current_price': current_price,
                'intrinsic_value': iv_per_share,
                'discount_pct': discount,
                'segments': segment_details,
                'total_enterprise_value': total_ev,
                'net_debt': net_debt_usd,
                'shares_outstanding': shares,
                'currency': currency,
                'revenue_usd': total_revenue_usd,
            }

        except ImportError:
            return {'error': 'yfinance not available'}
        except Exception as e:
            return {'error': str(e)}
    
    def get_regime_adjusted_valuation(self, symbol: str, regime_posteriors: np.ndarray) -> Dict[str, Any]:
        """
        Get valuation adjusted for market regime
        
        Args:
            symbol: Stock ticker
            regime_posteriors: [Bull_prob, Bear_prob, HighVol_prob]
            
        Returns:
            Dictionary with regime-adjusted valuation
        """
        sotp = self.get_sotp_valuation(symbol)
        
        if 'error' in sotp:
            return sotp
        
        p_bull, p_bear, p_highvol = regime_posteriors
        
        # Regime-based margin of safety adjustments
        # Bull: can tolerate less margin of safety
        # Bear: need higher margin of safety
        # HighVol: need significant margin of safety
        
        base_mos = 0.25  # 25% base margin of safety
        
        # Adjust MOS based on regime
        mos_adjustment = (
            p_bull * (-0.10) +    # Reduce MOS in bull
            p_bear * 0.15 +       # Increase MOS in bear
            p_highvol * 0.25      # Significant MOS in high volatility
        )
        
        adjusted_mos = base_mos + mos_adjustment
        adjusted_mos = max(0.10, min(0.50, adjusted_mos))  # Clamp between 10-50%
        
        # Calculate regime-adjusted fair value
        iv = sotp['intrinsic_value']
        regime_adj_fair = iv * (1 - adjusted_mos)
        
        # Current rating
        current_price = sotp['current_price']
        
        if current_price <= regime_adj_fair:
            rating = 'UNDERVALUED'
        elif current_price <= iv:
            rating = 'FAIR_VALUE'
        else:
            rating = 'OVERVALUED'
        
        # Dominant regime
        states = ['Bull', 'Bear', 'HighVol']
        dominant_idx = np.argmax(regime_posteriors)
        dominant_state = states[dominant_idx]
        confidence = regime_posteriors[dominant_idx]
        
        return {
            'symbol': symbol,
            'name': sotp['name'],
            'current_price': current_price,
            'intrinsic_value': iv,
            'discount_pct': sotp['discount_pct'],
            'margin_of_safety': adjusted_mos,
            'regime_adj_fair_value': regime_adj_fair,
            'rating': rating,
            'dominant_regime': dominant_state,
            'regime_confidence': confidence,
            'regime_probabilities': {
                'Bull': p_bull,
                'Bear': p_bear,
                'HighVol': p_highvol
            },
            'segments': sotp['segments']
        }
    
    def get_investment_recommendation(self, symbol: str, regime_posteriors: np.ndarray) -> Dict[str, Any]:
        """
        Get comprehensive investment recommendation
        
        Args:
            symbol: Stock ticker
            regime_posteriors: [Bull_prob, Bear_prob, HighVol_prob]
            
        Returns:
            Investment recommendation with position sizing
        """
        valuation = self.get_regime_adjusted_valuation(symbol, regime_posteriors)
        
        if 'error' in valuation:
            return valuation
        
        # Base position sizing from regime
        p_bull, p_bear, p_highvol = regime_posteriors
        
        # Position adjustments by regime (from regime_integrator)
        position_adj = (
            p_bull * 1.0 +        # Full position in bull
            p_bear * 0.5 +        # Reduced in bear
            p_highvol * 0.3       # Conservative in high vol
        )
        
        # Valuation modifier
        rating = valuation['rating']
        val_modifier = {
            'UNDERVALUED': 1.2,
            'FAIR_VALUE': 1.0,
            'OVERVALUED': 0.7
        }.get(rating, 1.0)
        
        # Final position size (0-100%)
        final_position = position_adj * val_modifier
        final_position = max(0.0, min(1.0, final_position))
        
        # Investment score (0-100)
        score = (
            (1 - p_bear) * 40 +           # Higher score when not bearish
            p_bull * 30 +                  # Bonus for bull
            (valuation['discount_pct'] / 100 + 0.5) * 30  # Valuation factor
        )
        score = max(0, min(100, score))
        
        # Recommendation text
        if score >= 70:
            recommendation = 'STRONG_BUY'
        elif score >= 50:
            recommendation = 'BUY'
        elif score >= 30:
            recommendation = 'HOLD'
        else:
            recommendation = 'SELL' if score < 20 else 'REDUCE'
        
        return {
            'symbol': symbol,
            'recommendation': recommendation,
            'score': score,
            'position_size': final_position,
            'position_pct': f"{final_position * 100:.1f}%",
            'valuation': valuation,
            'regime_adjusted': True
        }
    
    def analyze_universe(self, symbols: List[str], regime_data: Dict[str, np.ndarray]) -> pd.DataFrame:
        """
        Analyze multiple stocks with regime-adjusted valuations
        
        Args:
            symbols: List of stock tickers
            regime_data: Dict mapping symbol to regime_posteriors
            
        Returns:
            DataFrame with analysis results
        """
        results = []
        
        for symbol in symbols:
            if symbol not in regime_data:
                continue
                
            result = self.get_investment_recommendation(symbol, regime_data[symbol])
            
            if 'error' not in result:
                results.append({
                    'Symbol': symbol,
                    'Name': result['valuation']['name'],
                    'Price': result['valuation']['current_price'],
                    'IV': result['valuation']['intrinsic_value'],
                    'Discount%': result['valuation']['discount_pct'],
                    'MOS': result['valuation']['margin_of_safety'],
                    'Regime': result['valuation']['dominant_regime'],
                    'RegimeConf': result['valuation']['regime_confidence'],
                    'Rating': result['valuation']['rating'],
                    'Score': result['score'],
                    'Position': result['position_pct'],
                    'Recommendation': result['recommendation']
                })
        
        return pd.DataFrame(results).sort_values('Score', ascending=False)


def run_sotp_regime_demo():
    """Demo of SOTP-Regime integration"""
    print("="*60)
    print("SOTP + Regime Integration Demo")
    print("="*60)
    
    integrator = SOTPRegimeIntegrator()
    
    # Test cases: different regime scenarios
    test_cases = [
        ("BABA", np.array([0.90, 0.05, 0.05])),  # Strong bull
        ("BABA", np.array([0.05, 0.90, 0.05])),  # Strong bear
        ("BABA", np.array([0.05, 0.05, 0.90])),  # High volatility
        ("0700.HK", np.array([0.60, 0.30, 0.10])),  # Bullish
    ]
    
    for symbol, posteriors in test_cases:
        print(f"\n{'='*40}")
        print(f"Symbol: {symbol}")
        print(f"Regime: Bull={posteriors[0]:.0%} Bear={posteriors[1]:.0%} HighVol={posteriors[2]:.0%}")
        
        result = integrator.get_investment_recommendation(symbol, posteriors)
        
        if 'error' in result:
            print(f"Error: {result['error']}")
            continue
        
        print(f"\nRecommendation: {result['recommendation']}")
        print(f"Score: {result['score']:.1f}/100")
        print(f"Position Size: {result['position_pct']}")
        
        val = result['valuation']
        print(f"\nValuation:")
        print(f"  Current Price: ${val['current_price']:.2f}")
        print(f"  Intrinsic Value: ${val['intrinsic_value']:.2f}")
        print(f"  Discount: {val['discount_pct']:.1f}%")
        print(f"  Margin of Safety: {val['margin_of_safety']:.1%}")
        print(f"  Regime-Adj Fair Value: ${val['regime_adj_fair_value']:.2f}")
        print(f"  Rating: {val['rating']}")
    
    return integrator


if __name__ == "__main__":
    run_sotp_regime_demo()
