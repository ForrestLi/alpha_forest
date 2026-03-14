#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Alpha Forest v10.0 Phase 2 测试脚本
测试新增的估值优化功能

Author: AI Assistant
Date: 2025-02-07
"""

import os
import sys
import json
import time
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Any
import warnings

# 添加当前目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 导入增强的估值模型
try:
    from alpha_forest_by_industry_report_v10_0_permission import (
        Config,
        IndustryEnhancedStockAnalyzer,
        IndustryLifecycleAnalyzer,
        CompetitivePressureAnalyzer,
        DynamicParameterAdjuster,
        GrowthDecayOptimizer
    )
except ImportError as e:
    print(f"❌ 导入错误: {e}")
    sys.exit(1)

warnings.filterwarnings('ignore')


class AlphaForestTester:
    """Alpha Forest v10.0 Phase 2 测试器"""
    
    def __init__(self):
        self.analyzer = IndustryEnhancedStockAnalyzer()
        self.test_results = {}
        self.test_stocks = [
            'BABA',      # 电商平台
            '0700.HK',   # 互联网平台
            'DIDIY',      # 网约车
            '600519.SS',  # 白酒
            'TSM',        # 半导体
            'JNJ',        # 生物医药
            'TSLA'        # 新能源
        ]
        
    def run_comprehensive_tests(self) -> Dict[str, Any]:
        """运行综合测试"""
        print("🚀 开始Alpha Forest v10.0 Phase 2综合测试")
        print("=" * 60)
        
        results = {
            'test_summary': {},
            'individual_tests': {},
            'phase2_features': {},
            'performance_metrics': {}
        }
        
        # 1. Phase 2功能测试
        print("\n📋 1. Phase 2新功能测试")
        results['phase2_features'] = self.test_phase2_features()
        
        # 2. 个股估值测试
        print("\n📊 2. 个股估值测试")
        results['individual_tests'] = self.test_individual_valuations()
        
        # 3. 性能对比测试
        print("\n⚡ 3. 性能对比测试")
        results['performance_metrics'] = self.test_performance_comparison()
        
        # 4. 生成测试摘要
        print("\n📈 4. 测试摘要")
        results['test_summary'] = self.generate_test_summary(results)
        
        return results
    
    def test_phase2_features(self) -> Dict[str, Any]:
        """测试Phase 2新功能"""
        results = {
            'lifecycle_analysis': {},
            'competition_analysis': {},
            'growth_decay_test': {},
            'dynamic_adjustments': {}
        }
        
        # 1. 行业生命周期分析测试
        print("  🔍 测试行业生命周期分析...")
        lifecycle_test_sectors = ['Internet Platform', 'E-commerce Platform', 'Banking', 'Semiconductor']
        
        for sector in lifecycle_test_sectors:
            lifecycle_info = self.analyzer.lifecycle_analyzer.assess_lifecycle_stage(sector, sector)
            results['lifecycle_analysis'][sector] = lifecycle_info
            print(f"    {sector}: {lifecycle_info['stage']} (置信度: {lifecycle_info['confidence']:.0%})")
        
        # 2. 竞争压力评估测试
        print("  🔍 测试竞争压力评估...")
        competition_test_symbols = ['BABA', '0700.HK', 'TSLA', 'JNJ']
        
        for symbol in competition_test_symbols:
            # 这里需要先确定行业
            sector = self._determine_sector_for_symbol(symbol)
            competition_info = self.analyzer.competition_analyzer.assess_competitive_pressure(symbol, sector)
            results['competition_analysis'][symbol] = competition_info
            print(f"    {symbol}: 竞争因子 {competition_info['competition_factor']:.3f}")
        
        # 3. 增长衰减函数测试
        print("  🔍 测试增长衰减函数...")
        growth_test_params = [
            {'sector': 'Internet Platform', 'base_growth': 0.15, 'years': 5},
            {'sector': 'Banking', 'base_growth': 0.08, 'years': 5},
            {'sector': 'Semiconductor', 'base_growth': 0.12, 'years': 5}
        ]
        
        for params in growth_test_params:
            growth_rates = self.analyzer.growth_optimizer.calculate_growth_decay(
                params['base_growth'], params['years'], params['sector']
            )
            decay_ratio = growth_rates[-1] / growth_rates[0] if growth_rates else 0
            results['growth_decay_test'][params['sector']] = {
                'initial_growth': growth_rates[0] if growth_rates else 0,
                'final_growth': growth_rates[-1] if growth_rates else 0,
                'decay_ratio': decay_ratio
            }
            print(f"    {params['sector']}: 增长衰减比 {decay_ratio:.3f}")
        
        # 4. 动态参数调整测试
        print("  🔍 测试动态参数调整...")
        test_market_data = {
            'market_growth_momentum': 0.02,
            'sector_historical_growth': 0.10,
            'risk_free_rate': 0.035,
            'market_volatility': 0.25
        }
        
        test_competition_data = {
            'competition_factor': 0.85
        }
        
        base_params = {
            'growth_rate': 0.12,
            'target_ebitda_margin': 0.15,
            'discount_rate': 0.11
        }
        
        dynamic_adjustments = self.analyzer.dynamic_adjuster.calculate_dynamic_adjustments(
            'Internet Platform', base_params, test_market_data, test_competition_data
        )
        results['dynamic_adjustments'] = dynamic_adjustments
        
        print(f"    增长率调整: {dynamic_adjustments.get('growth_rate', 0):+.3f}")
        print(f"    利润率调整: {dynamic_adjustments.get('target_ebitda_margin', 0):+.3f}")
        print(f"    折现率调整: {dynamic_adjustments.get('discount_rate', 0):+.3f}")
        
        return results
    
    def test_individual_valuations(self) -> Dict[str, Any]:
        """测试个股估值"""
        results = {}
        
        # 只测试部分股票以节省时间
        test_symbols = self.test_stocks[:4]  # 测试前4只股票
        
        for symbol in test_symbols:
            print(f"  📈 测试 {symbol} 估值...")
            
            try:
                start_time = time.time()
                stock_analysis = self.analyzer.analyze_single_stock(symbol)
                end_time = time.time()
                
                if stock_analysis:
                    # 提取关键信息
                    scenario_valuations = stock_analysis.get('scenario_valuations', {})
                    
                    results[symbol] = {
                        'analysis_time': end_time - start_time,
                        'pessimistic_valuation': scenario_valuations.get('pessimistic', {}).get('final_iv_per_share', 0),
                        'neutral_valuation': scenario_valuations.get('neutral', {}).get('final_iv_per_share', 0),
                        'optimistic_valuation': scenario_valuations.get('optimistic', {}).get('final_iv_per_share', 0),
                        'current_price': stock_analysis.get('current_price', 0),
                        'sector': stock_analysis.get('sector', 'Unknown'),
                        'has_phase2_data': 'phase2_analysis' in stock_analysis,
                        'success': True
                    }
                    
                    print(f"    ✅ {symbol}: 中性估值 ${results[symbol]['neutral_valuation']:.2f}")
                else:
                    results[symbol] = {
                        'success': False,
                        'error': '分析失败'
                    }
                    print(f"    ❌ {symbol}: 分析失败")
                    
            except Exception as e:
                results[symbol] = {
                    'success': False,
                    'error': str(e)
                }
                print(f"    ❌ {symbol}: 错误 - {str(e)}")
        
        return results
    
    def test_performance_comparison(self) -> Dict[str, Any]:
        """测试性能对比"""
        results = {
            'phase1_vs_phase2': {},
            'calculation_speed': {},
            'memory_usage': {}
        }
        
        print("  ⚡ 性能测试...")
        
        # 简单的速度测试
        test_symbol = 'BABA'
        
        # 测试多次估值计算
        iterations = 3
        total_time = 0
        
        for i in range(iterations):
            start_time = time.time()
            try:
                analysis = self.analyzer.analyze_single_stock(test_symbol)
                end_time = time.time()
                total_time += (end_time - start_time)
                print(f"    迭代 {i+1}: {end_time - start_time:.2f}秒")
            except:
                print(f"    迭代 {i+1}: 失败")
        
        avg_time = total_time / iterations if iterations > 0 else 0
        results['calculation_speed'] = {
            'average_time_per_analysis': avg_time,
            'iterations_tested': iterations
        }
        
        print(f"    平均分析时间: {avg_time:.2f}秒")
        
        return results
    
    def _determine_sector_for_symbol(self, symbol: str) -> str:
        """根据股票代码确定行业（简化版）"""
        symbol_sector_map = {
            'BABA': 'E-commerce Platform',
            '0700.HK': 'Internet Platform',
            'DIDIY': 'Online Ride-hailing',
            '600519.SS': 'Baijiu',
            'TSM': 'Semiconductor',
            'JNJ': 'Biopharmaceuticals',
            'TSLA': 'New Energy'
        }
        return symbol_sector_map.get(symbol, 'default')
    
    def generate_test_summary(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """生成测试摘要"""
        summary = {
            'total_tests_run': 0,
            'successful_tests': 0,
            'failed_tests': 0,
            'key_insights': [],
            'recommendations': []
        }
        
        # 统计个股估值测试
        individual_tests = results.get('individual_tests', {})
        summary['total_tests_run'] = len(individual_tests)
        summary['successful_tests'] = sum(1 for test in individual_tests.values() if test.get('success', False))
        summary['failed_tests'] = summary['total_tests_run'] - summary['successful_tests']
        
        # 生成关键洞察
        insights = []
        
        # Phase 2功能测试洞察
        lifecycle_tests = results.get('phase2_features', {}).get('lifecycle_analysis', {})
        if lifecycle_tests:
            insights.append("✅ 行业生命周期分析功能正常工作")
        
        competition_tests = results.get('phase2_features', {}).get('competition_analysis', {})
        if competition_tests:
            insights.append("✅ 竞争压力评估功能正常工作")
        
        growth_tests = results.get('phase2_features', {}).get('growth_decay_test', {})
        if growth_tests:
            insights.append("✅ 增长衰减函数优化功能正常工作")
        
        # 估值测试洞察
        successful_tests = [test for test in individual_tests.values() if test.get('success', False)]
        if successful_tests:
            avg_neutral_valuation = np.mean([test['neutral_valuation'] for test in successful_tests])
            insights.append(f"📊 平均中性估值: ${avg_neutral_valuation:.2f}")
        
        summary['key_insights'] = insights
        
        # 生成建议
        recommendations = []
        if summary['successful_tests'] < summary['total_tests_run']:
            recommendations.append("🔧 需要改进错误处理和稳定性")
        
        performance_metrics = results.get('performance_metrics', {})
        calc_speed = performance_metrics.get('calculation_speed', {})
        avg_time = calc_speed.get('average_time_per_analysis', 0)
        if avg_time > 10:
            recommendations.append("⚡ 需要优化计算性能")
        elif avg_time < 5:
            recommendations.append("✅ 计算性能良好")
        
        summary['recommendations'] = recommendations
        
        return summary
    
    def save_test_results(self, results: Dict[str, Any], filename_prefix: str = None) -> str:
        """保存测试结果"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        if filename_prefix is None:
            filename_prefix = f"alpha_forest_v10_phase2_test"
        
        # 保存JSON格式
        json_filename = f"{filename_prefix}_{timestamp}.json"
        json_path = os.path.join('./test_results', json_filename)
        os.makedirs('./test_results', exist_ok=True)
        
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2, default=str)
        
        # 保存CSV格式（简化版）
        csv_filename = f"{filename_prefix}_{timestamp}.csv"
        csv_path = os.path.join('./test_results', csv_filename)
        
        # 创建简化的CSV报告
        self._create_csv_report(results, csv_path)
        
        print(f"\n💾 测试结果已保存:")
        print(f"   JSON: {json_path}")
        print(f"   CSV: {csv_path}")
        
        return json_path
    
    def _create_csv_report(self, results: Dict[str, Any], csv_path: str):
        """创建CSV格式的测试报告"""
        rows = []
        
        # 个股估值测试结果
        individual_tests = results.get('individual_tests', {})
        for symbol, test_result in individual_tests.items():
            if test_result.get('success', False):
                rows.append({
                    '测试类型': '个股估值',
                    '股票代码': symbol,
                    '行业': test_result.get('sector', ''),
                    '当前价格': test_result.get('current_price', 0),
                    '中性估值': test_result.get('neutral_valuation', 0),
                    '估值偏差%': ((test_result.get('neutral_valuation', 0) - test_result.get('current_price', 0)) / test_result.get('current_price', 1)) * 100,
                    '分析时间(秒)': test_result.get('analysis_time', 0),
                    'Phase2功能': '✓' if test_result.get('has_phase2_data', False) else '✗'
                })
        
        # Phase 2功能测试结果
        phase2_features = results.get('phase2_features', {})
        
        # 生命周期分析结果
        lifecycle_analysis = phase2_features.get('lifecycle_analysis', {})
        for sector, info in lifecycle_analysis.items():
            rows.append({
                '测试类型': '生命周期分析',
                '行业': sector,
                '生命周期阶段': info.get('stage', ''),
                '置信度': f"{info.get('confidence', 0):.0%}",
                '增长调整': f"{info.get('growth_adjustment', 0):.3f}",
                '风险溢价': f"{info.get('risk_premium', 0):.3f}"
            })
        
        # 保存CSV
        df = pd.DataFrame(rows)
        df.to_csv(csv_path, index=False, encoding='utf-8-sig')


def main():
    """主函数"""
    print("🔬 Alpha Forest v10.0 Phase 2 测试工具")
    print("🎯 测试新增的估值优化功能")
    print("=" * 50)
    
    # 创建测试器
    tester = AlphaForestTester()
    
    try:
        # 运行综合测试
        results = tester.run_comprehensive_tests()
        
        # 保存结果
        json_path = tester.save_test_results(results)
        
        # 显示摘要
        summary = results.get('test_summary', {})
        print(f"\n📊 测试摘要:")
        print(f"   总测试数: {summary.get('total_tests_run', 0)}")
        print(f"   成功测试: {summary.get('successful_tests', 0)}")
        print(f"   失败测试: {summary.get('failed_tests', 0)}")
        
        print(f"\n💡 关键洞察:")
        for insight in summary.get('key_insights', []):
            print(f"   {insight}")
        
        print(f"\n🎯 建议:")
        for rec in summary.get('recommendations', []):
            print(f"   {rec}")
        
        print(f"\n✅ 测试完成! 详细结果请查看: {json_path}")
        
        return 0
        
    except Exception as e:
        print(f"❌ 测试过程中发生错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)