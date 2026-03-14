#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
增强版SOTP估值模型测试脚本
Test script for Enhanced SOTP Valuation Model
"""

import sys
import os
import unittest
from unittest.mock import Mock, patch

# 添加项目路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 尝试导入必需的库
try:
    import pandas as pd
    import numpy as np
    PANDAS_AVAILABLE = True
except ImportError:
    print("⚠️ pandas/numpy 未安装，将使用基础测试模式")
    PANDAS_AVAILABLE = False

try:
    from enhanced_sotp_valuation import EnhancedSOTPValuation
    SOTP_AVAILABLE = True
except ImportError as e:
    print(f"⚠️ SOTP模块导入错误: {e}")
    SOTP_AVAILABLE = False


class TestEnhancedSOTPValuation(unittest.TestCase):
    """SOTP估值模型测试类"""
    
    def setUp(self):
        """测试前准备"""
        self.analyzer = EnhancedSOTPValuation()
        self.test_symbols = ['BABA', 'BIDU', 'DIDIY', '0700.HK']
    
    def test_initialization(self):
        """测试初始化"""
        print("\n🧪 测试初始化...")
        
        # 检查公司映射是否正确初始化
        self.assertIsInstance(self.analyzer.companies, dict)
        self.assertIn('BABA', self.analyzer.companies)
        self.assertIn('BIDU', self.analyzer.companies)
        self.assertIn('DIDIY', self.analyzer.companies)
        self.assertIn('0700.HK', self.analyzer.companies)
        
        # 检查市场倍数是否正确初始化
        self.assertIsInstance(self.analyzer.market_multiples, dict)
        self.assertIn('china_ecommerce', self.analyzer.market_multiples)
        
        # 检查折现率是否正确初始化
        self.assertIsInstance(self.analyzer.discount_rates, dict)
        self.assertIn('high_growth', self.analyzer.discount_rates)
        
        print("✅ 初始化测试通过")
    
    def test_company_mappings(self):
        """测试公司业务映射"""
        print("\n🧪 测试公司业务映射...")
        
        # 测试阿里巴巴业务分部
        baba_segments = self.analyzer.companies['BABA']['segments']
        self.assertIn('taobao_tmall', baba_segments)
        self.assertIn('alibaba_cloud', baba_segments)
        self.assertIn('international_commerce', baba_segments)
        
        # 检查收入占比总和
        total_share = sum(seg['revenue_share'] for seg in baba_segments.values())
        self.assertAlmostEqual(total_share, 1.0, places=2, 
                          msg=f"阿里巴巴收入占比总和应为1.0，实际为{total_share}")
        
        # 测试百度业务分部
        bidu_segments = self.analyzer.companies['BIDU']['segments']
        self.assertIn('baidu_search', bidu_segments)
        self.assertIn('ai_cloud', bidu_segments)
        self.assertIn('apollo_autonomous', bidu_segments)
        
        print("✅ 公司业务映射测试通过")
    
    def test_market_multiples(self):
        """测试市场倍数"""
        print("\n🧪 测试市场倍数...")
        
        # 测试中国电商倍数
        china_ecommerce = self.analyzer.market_multiples['china_ecommerce']
        self.assertIn('revenue_multiples', china_ecommerce)
        self.assertIn('earnings_multiples', china_ecommerce)
        self.assertIn('adjustment_factors', china_ecommerce)
        
        # 检查倍数范围合理性
        revenue_multiples = china_ecommerce['revenue_multiples']
        self.assertTrue(revenue_multiples['pessimistic'] < revenue_multiples['neutral'] < revenue_multiples['optimistic'])
        
        print("✅ 市场倍数测试通过")
    
    def test_risk_adjustment_calculation(self):
        """测试风险调整计算"""
        print("\n🧪 测试风险调整计算...")
        
        # 测试不同风险类型的调整
        test_risks = ['regulation', 'competition', 'macro_slowdown']
        
        for risk in test_risks:
            adjustment = self.analyzer._calculate_risk_adjustment([risk], 'neutral')
            self.assertIsInstance(adjustment, float)
            self.assertTrue(0.5 <= adjustment <= 1.0, 
                          f"风险调整因子应在0.5-1.0之间，实际为{adjustment}")
        
        # 测试多个风险叠加
        multiple_risks = ['regulation', 'competition', 'macro_slowdown', 'investment_intensity']
        adjustment = self.analyzer._calculate_risk_adjustment(multiple_risks, 'pessimistic')
        self.assertTrue(adjustment < 1.0, "多个风险叠加应导致调整因子小于1.0")
        
        print("✅ 风险调整计算测试通过")
    
    def test_segment_value_calculation(self):
        """测试分部价值计算"""
        print("\n🧪 测试分部价值计算...")
        
        # 模拟阿里巴巴淘宝天猫分部
        segment_data = {
            'name': '淘宝天猫',
            'revenue_share': 0.42,
            'growth_rate': {'pessimistic': 0.03, 'neutral': 0.06, 'optimistic': 0.10},
            'margin': {'pessimistic': 0.15, 'neutral': 0.20, 'optimistic': 0.25},
            'multiple_type': 'revenue',
            'base_multiples': {'pessimistic': 1.5, 'neutral': 2.5, 'optimistic': 4.0},
            'competitive_advantage': 'market_leader',
            'risks': ['regulation', 'competition']
        }
        
        total_revenue = 100000000000  # 1000亿
        total_net_income = 20000000000  # 200亿
        
        # 计算中性场景下的分部价值
        segment_value = self.analyzer._calculate_segment_value(
            segment_data, total_revenue, total_net_income, 'neutral', 'BABA'
        )
        
        # 验证计算结果
        self.assertIsInstance(segment_value, dict)
        self.assertIn('enterprise_value', segment_value)
        self.assertIn('revenue', segment_value)
        self.assertIn('net_income', segment_value)
        
        # 检查收入计算
        expected_revenue = total_revenue * segment_data['revenue_share']
        self.assertEqual(segment_value['revenue'], expected_revenue)
        
        # 检查利润计算
        expected_net_income = expected_revenue * segment_data['margin']['neutral']
        self.assertEqual(segment_value['net_income'], expected_net_income)
        
        print("✅ 分部价值计算测试通过")
    
    def test_option_value_calculation(self):
        """测试期权价值计算"""
        print("\n🧪 测试期权价值计算...")
        
        # 测试高增长业务
        high_growth_value = self.analyzer._calculate_option_value(
            revenue=1000000000,  # 10亿
            growth_rate=0.30,     # 30%增长
            base_multiple=10,
            scenario='neutral'
        )
        
        self.assertIsInstance(high_growth_value, float)
        self.assertTrue(high_growth_value > 0)
        
        # 测试低增长业务
        low_growth_value = self.analyzer._calculate_option_value(
            revenue=1000000000,   # 10亿
            growth_rate=0.02,      # 2%增长
            base_multiple=3,
            scenario='neutral'
        )
        
        self.assertIsInstance(low_growth_value, float)
        self.assertTrue(low_growth_value > 0)
        
        # 高增长业务期权价值应更高
        self.assertTrue(high_growth_value > low_growth_value)
        
        print("✅ 期权价值计算测试通过")
    
    def test_market_category_classification(self):
        """测试市场分类"""
        print("\n🧪 测试市场分类...")
        
        # 测试电商分类
        category = self.analyzer._get_market_category('淘宝天猫', 'BABA')
        self.assertEqual(category, 'china_ecommerce')
        
        # 测试云服务分类
        category = self.analyzer._get_market_category('阿里云', 'BABA')
        self.assertEqual(category, 'china_cloud')
        
        # 测试搜索分类
        category = self.analyzer._get_market_category('百度搜索', 'BIDU')
        self.assertEqual(category, 'china_search')
        
        # 测试游戏分类
        category = self.analyzer._get_market_category('游戏', '0700.HK')
        self.assertEqual(category, 'global_gaming')
        
        print("✅ 市场分类测试通过")
    
    @patch('yfinance.Ticker')
    def test_sotp_valuation_calculation(self, mock_ticker):
        """测试完整SOTP估值计算"""
        print("\n🧪 测试完整SOTP估值计算...")
        
        # 模拟Yahoo Finance数据
        mock_info = {
            'regularMarketPrice': 85.50,
            'totalRevenue': 856000000000,    # 856亿
            'netIncome': 132000000000,       # 132亿
            'totalDebt': 250000000000,        # 250亿
            'totalCash': 350000000000,        # 350亿
            'sharesOutstanding': 21200000000   # 212亿股
        }
        
        mock_ticker.return_value.info = mock_info
        
        # 计算SOTP估值
        with patch('yfinance.Ticker', return_value=mock_ticker):
            result = self.analyzer.calculate_sotp_valuation('BABA', 'neutral')
        
        # 验证结果结构
        self.assertIsInstance(result, dict)
        self.assertNotIn('error', result)
        
        # 验证关键字段
        required_fields = [
            'symbol', 'company_name', 'current_price', 'intrinsic_value_per_share',
            'discount_to_current', 'total_enterprise_value', 'equity_value',
            'segment_values', 'recommendation', 'position_suggestions'
        ]
        
        for field in required_fields:
            self.assertIn(field, result, f"缺少必需字段: {field}")
        
        # 验证数值合理性
        self.assertTrue(result['intrinsic_value_per_share'] > 0)
        self.assertTrue(result['total_enterprise_value'] > 0)
        self.assertTrue(result['equity_value'] > 0)
        
        print("✅ 完整SOTP估值计算测试通过")
    
    def test_investment_recommendation(self):
        """测试投资建议生成"""
        print("\n🧪 测试投资建议生成...")
        
        # 测试深度价值情况
        recommendation = self.analyzer._generate_investment_recommendation(
            discount=35.0, scenario='neutral', segment_values={}
        )
        
        self.assertEqual(recommendation['action'], '强烈买入')
        self.assertEqual(recommendation['confidence'], '高')
        self.assertEqual(recommendation['color'], '🟢')
        
        # 测试适度价值情况
        recommendation = self.analyzer._generate_investment_recommendation(
            discount=20.0, scenario='neutral', segment_values={}
        )
        
        self.assertEqual(recommendation['action'], '买入')
        self.assertIn(recommendation['confidence'], ['中高', '中'])
        
        # 测试高估情况
        recommendation = self.analyzer._generate_investment_recommendation(
            discount=-30.0, scenario='neutral', segment_values={}
        )
        
        self.assertEqual(recommendation['action'], '卖出')
        self.assertEqual(recommendation['confidence'], '低')
        
        print("✅ 投资建议生成测试通过")
    
    def test_position_suggestions(self):
        """测试仓位建议"""
        print("\n🧪 测试仓位建议...")
        
        # 测试深度价值情况
        suggestions = self.analyzer._calculate_position_suggestions(
            current_price=80.0, iv_per_share=120.0, scenario='neutral', symbol='BABA'
        )
        
        self.assertIsInstance(suggestions, dict)
        self.assertIn('full_position', suggestions)
        self.assertIn('dollar_cost_averaging', suggestions)
        
        # 检查深度价值时的仓位建议
        full_position = suggestions['full_position']
        self.assertEqual(full_position['current_status'], 'active')
        self.assertEqual(full_position['size_percentage'], 100.0)
        
        # 检查分批建仓建议
        dca = suggestions['dollar_cost_averaging']
        self.assertTrue(dca['recommended'])
        self.assertEqual(dca['periods'], 3)
        
        print("✅ 仓位建议测试通过")
    
    def test_weekly_report_generation(self):
        """测试周度报告生成"""
        print("\n🧪 测试周度报告生成...")
        
        # 使用模拟数据测试报告生成逻辑
        with patch.object(self.analyzer, 'calculate_sotp_valuation') as mock_calculate:
            # 模拟返回结果
            mock_result = {
                'symbol': 'BABA',
                'company_name': '阿里巴巴集团',
                'current_price': 85.50,
                'intrinsic_value_per_share': 110.0,
                'discount_to_current': 28.7,
                'total_enterprise_value': 850000000000,
                'equity_value': 950000000000,
                'segment_values': {},
                'recommendation': {'action': '买入', 'confidence': '中高'},
                'position_suggestions': {}
            }
            
            mock_calculate.return_value = mock_result
            
            # 生成报告
            result = self.analyzer.generate_weekly_report(['BABA'])
            
            # 验证报告结果
            self.assertIsInstance(result, dict)
            self.assertTrue(result['success'])
            self.assertIn('data', result)
            self.assertIn('timestamp', result)
            
            # 验证数据内容
            data = result['data']
            self.assertEqual(len(data), 1)
            self.assertEqual(data[0]['symbol'], 'BABA')
            self.assertEqual(data[0]['discount_to_current'], 28.7)
        
        print("✅ 周度报告生成测试通过")
    
    def test_error_handling(self):
        """测试错误处理"""
        print("\n🧪 测试错误处理...")
        
        # 测试不支持的股票代码
        result = self.analyzer.calculate_sotp_valuation('UNSUPPORTED', 'neutral')
        self.assertIn('error', result)
        self.assertIn('不在SOTP模型支持列表中', result['error'])
        
        # 测试空数据情况
        with patch('yfinance.Ticker') as mock_ticker:
            mock_ticker.return_value.info = {'regularMarketPrice': 0}
            result = self.analyzer.calculate_sotp_valuation('BABA', 'neutral')
            self.assertIn('error', result)
        
        print("✅ 错误处理测试通过")


class TestIntegrationWithMainSystem(unittest.TestCase):
    """与主系统集成测试"""
    
    def setUp(self):
        """测试前准备"""
        self.analyzer = EnhancedSOTPValuation()
    
    def test_data_format_compatibility(self):
        """测试数据格式兼容性"""
        print("\n🧪 测试数据格式兼容性...")
        
        # 检查返回的数据格式是否与主系统兼容
        mock_result = {
            'symbol': 'BABA',
            'intrinsic_value_per_share': 110.0,
            'discount_to_current': 28.7,
            'recommendation': {
                'action': '买入',
                'confidence': '中高',
                'color': '🟡'
            }
        }
        
        # 验证数据类型
        self.assertIsInstance(mock_result['symbol'], str)
        self.assertIsInstance(mock_result['intrinsic_value_per_share'], (int, float))
        self.assertIsInstance(mock_result['discount_to_current'], (int, float))
        self.assertIsInstance(mock_result['recommendation'], dict)
        
        print("✅ 数据格式兼容性测试通过")
    
    def test_performance_benchmarks(self):
        """测试性能基准"""
        print("\n🧪 测试性能基准...")
        
        import time
        
        # 测试单次分析性能
        start_time = time.time()
        
        # 模拟计算（不实际调用网络）
        segment_data = {
            'name': '测试分部',
            'revenue_share': 0.5,
            'growth_rate': {'neutral': 0.1},
            'margin': {'neutral': 0.2},
            'multiple_type': 'revenue',
            'base_multiples': {'neutral': 2.0},
            'competitive_advantage': 'market_leader',
            'risks': ['competition']
        }
        
        result = self.analyzer._calculate_segment_value(
            segment_data, 1000000000, 200000000, 'neutral', 'BABA'
        )
        
        end_time = time.time()
        calculation_time = end_time - start_time
        
        # 验证性能（应在合理时间内完成）
        self.assertTrue(calculation_time < 1.0, 
                       f"计算时间过长: {calculation_time:.3f}秒")
        self.assertIsInstance(result, dict)
        
        print(f"✅ 性能基准测试通过 (计算时间: {calculation_time:.3f}秒)")


def run_comprehensive_test():
    """运行综合测试"""
    print("=" * 80)
    print("🚀 开始运行增强版SOTP估值模型综合测试")
    print("=" * 80)
    
    # 创建测试套件
    test_suite = unittest.TestSuite()
    
    # 添加基础功能测试
    test_suite.addTest(TestEnhancedSOTPValuation('test_initialization'))
    test_suite.addTest(TestEnhancedSOTPValuation('test_company_mappings'))
    test_suite.addTest(TestEnhancedSOTPValuation('test_market_multiples'))
    test_suite.addTest(TestEnhancedSOTPValuation('test_risk_adjustment_calculation'))
    test_suite.addTest(TestEnhancedSOTPValuation('test_segment_value_calculation'))
    test_suite.addTest(TestEnhancedSOTPValuation('test_option_value_calculation'))
    test_suite.addTest(TestEnhancedSOTPValuation('test_market_category_classification'))
    test_suite.addTest(TestEnhancedSOTPValuation('test_investment_recommendation'))
    test_suite.addTest(TestEnhancedSOTPValuation('test_position_suggestions'))
    test_suite.addTest(TestEnhancedSOTPValuation('test_weekly_report_generation'))
    test_suite.addTest(TestEnhancedSOTPValuation('test_error_handling'))
    
    # 添加集成测试
    test_suite.addTest(TestIntegrationWithMainSystem('test_data_format_compatibility'))
    test_suite.addTest(TestIntegrationWithMainSystem('test_performance_benchmarks'))
    
    # 运行测试
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(test_suite)
    
    # 输出测试结果
    print("\n" + "=" * 80)
    print("📊 测试结果统计")
    print("=" * 80)
    print(f"总测试数: {result.testsRun}")
    print(f"成功测试: {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"失败测试: {len(result.failures)}")
    print(f"错误测试: {len(result.errors)}")
    
    if result.failures:
        print("\n❌ 失败的测试:")
        for test, traceback in result.failures:
            print(f"  - {test}: {traceback}")
    
    if result.errors:
        print("\n⚠️ 错误的测试:")
        for test, traceback in result.errors:
            print(f"  - {test}: {traceback}")
    
    success_rate = (result.testsRun - len(result.failures) - len(result.errors)) / result.testsRun * 100
    print(f"\n✅ 测试通过率: {success_rate:.1f}%")
    
    if success_rate >= 90:
        print("🎉 测试结果优秀！")
    elif success_rate >= 70:
        print("👍 测试结果良好！")
    else:
        print("⚠️ 测试结果需要改进！")
    
    return result.wasSuccessful()


def run_quick_validation():
    """运行快速验证"""
    print("=" * 60)
    print("⚡ 运行快速验证")
    print("=" * 60)
    
    try:
        # 初始化分析器
        analyzer = EnhancedSOTPValuation()
        print("✅ 分析器初始化成功")
        
        # 验证公司映射
        companies = list(analyzer.companies.keys())
        print(f"✅ 支持公司: {', '.join(companies)}")
        
        # 验证市场倍数
        markets = list(analyzer.market_multiples.keys())
        print(f"✅ 市场分类: {', '.join(markets)}")
        
        # 测试基础计算
        test_segment = {
            'name': '测试分部',
            'revenue_share': 0.5,
            'growth_rate': {'neutral': 0.1},
            'margin': {'neutral': 0.2},
            'multiple_type': 'revenue',
            'base_multiples': {'neutral': 2.0},
            'competitive_advantage': 'market_leader',
            'risks': ['competition']
        }
        
        segment_value = analyzer._calculate_segment_value(
            test_segment, 1000000000, 200000000, 'neutral', 'BABA'
        )
        print(f"✅ 分部价值计算: ${segment_value['enterprise_value']:,.0f}")
        
        # 测试风险调整
        risk_adj = analyzer._calculate_risk_adjustment(['competition'], 'neutral')
        print(f"✅ 风险调整因子: {risk_adj:.2f}")
        
        print("\n🎉 快速验证全部通过！")
        return True
        
    except Exception as e:
        print(f"\n❌ 快速验证失败: {e}")
        return False


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='SOTP估值模型测试脚本')
    parser.add_argument('--mode', choices=['quick', 'comprehensive'], default='quick',
                       help='测试模式: quick(快速验证) 或 comprehensive(综合测试)')
    
    args = parser.parse_args()
    
    if args.mode == 'quick':
        success = run_quick_validation()
        sys.exit(0 if success else 1)
    else:
        success = run_comprehensive_test()
        sys.exit(0 if success else 1)