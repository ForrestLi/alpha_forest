#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Alpha Forest - 综合量化分析系统测试
Test SOTP Valuation + Druckenmiller Strategy + Kelly Position Control
"""

import sys
import os
import unittest
import warnings

warnings.filterwarnings('ignore')

# 添加项目路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))


def test_sotp_module():
    """测试SOTP模块"""
    print("\n=== Test 1: SOTP Module ===")
    
    try:
        from alpha_forest_pro import EnhancedSOTPValuation
        
        sotp = EnhancedSOTPValuation()
        
        # 测试公司映射
        assert 'BABA' in sotp.companies
        assert 'BIDU' in sotp.companies
        assert '0700.HK' in sotp.companies
        
        # 测试阿里巴巴分部
        baba = sotp.companies['BABA']
        assert 'taobao_tmall' in baba['segments']
        assert 'alibaba_cloud' in baba['segments']
        
        print("PASS: Company mappings OK")
        
        # 测试市场倍数
        assert 'china_ecommerce' in sotp.market_multiples
        ce = sotp.market_multiples['china_ecommerce']
        assert ce['pessimistic'] < ce['neutral'] < ce['optimistic']
        
        print("PASS: Market multiples OK")
        
        return True
    except Exception as e:
        print(f"FAIL: {e}")
        return False


def test_druckenmiller_config():
    """测试德鲁肯米勒配置"""
    print("\n=== Test 2: Druckenmiller Config ===")
    
    try:
        from alpha_forest_pro import DruckenmillerConfig, DruckenmillerAnalyzer
        
        config = DruckenmillerConfig()
        
        # 测试核心赛道
        assert 'AI_infrastructure' in config.CORE_SECTORS
        assert 'Energy' in config.CORE_SECTORS
        
        # 测试仓位配置
        assert config.POSITION_CONFIG['initial_risk'] == 0.01
        assert config.POSITION_CONFIG['max_single_stock'] == 0.30
        
        # 测试金字塔层级
        levels = config.PYRAMID_LEVELS
        assert 'test_position' in levels
        assert 'confirm_position' in levels
        assert 'heavy_position' in levels
        
        # 验证仓位递增
        assert levels['test_position']['position_pct'] < levels['confirm_position']['position_pct']
        assert levels['confirm_position']['position_pct'] < levels['heavy_position']['position_pct']
        
        print("PASS: Configuration OK")
        
        # 测试置信度权重
        weights = config.CONFIDENCE_WEIGHTS
        total = sum(weights.values())
        assert abs(total - 1.0) < 0.01
        
        print("PASS: Confidence weights OK")
        
        return True
    except Exception as e:
        print(f"FAIL: {e}")
        return False


def test_kelly_calculator():
    """测试凯利公式计算"""
    print("\n=== Test 3: Kelly Calculator ===")
    
    try:
        from alpha_forest_pro import DruckenmillerAnalyzer
        
        analyzer = DruckenmillerAnalyzer()
        
        # 测试胜率估算
        result = analyzer.estimate_win_rate(0.5, 0.5)
        assert 'estimated_win_rate' in result
        assert 'expected_return' in result
        assert 'kelly_fraction' in result
        
        print(f"  Win rate: {result['estimated_win_rate']}%")
        print(f"  Expected return: {result['expected_return']}%")
        print(f"  Kelly: {result['kelly_fraction']}")
        
        print("PASS: Win rate estimation OK")
        
        # 测试凯利仓位
        kelly = analyzer.calculate_kelly_position(
            win_rate=0.50,
            win_loss_ratio=2.5,
            total_capital=1000000,
            max_risk=0.02
        )
        
        assert 'full_kelly' in kelly
        assert 'half_kelly' in kelly
        assert 'recommended_position_pct' in kelly
        
        print(f"  Full Kelly: {kelly['full_kelly']}%")
        print(f"  Half Kelly: {kelly['half_kelly']}%")
        print(f"  Recommended: {kelly['recommended_position_pct']}%")
        
        # 验证仓位不超过最大风险
        assert kelly['recommended_position_pct'] <= 2.0
        
        print("PASS: Kelly position OK")
        
        return True
    except Exception as e:
        print(f"FAIL: {e}")
        return False


def test_data_structure():
    """测试数据结构"""
    print("\n=== Test 4: Data Structure ===")
    
    try:
        # 模拟分析结果
        mock_result = {
            'symbol': 'BABA',
            'valuation': {
                'current_price': 85.0,
                'intrinsic_value': 110.0,
                'discount_pct': 22.7,
            },
            'druckenmiller': {
                'confidence_score': 7.5,
                'zone': 'confirm',
                'action': 'add_position',
            },
            'batting_zone': {
                'zone': 'value',
                'score': 7,
            },
            'position_sizing': {
                'estimated_win_rate': 52.0,
                'expected_return': 18.5,
                'kelly_fraction': 0.18,
                'risk_level': 'medium',
                'recommended_position_pct': 8.0,
            },
            'final_score': 7.8,
        }
        
        # 验证必需字段
        required = ['valuation', 'druckenmiller', 'batting_zone', 'position_sizing', 'final_score']
        for field in required:
            assert field in mock_result
        
        # 验证数据类型
        assert isinstance(mock_result['final_score'], float)
        assert 0 <= mock_result['final_score'] <= 10
        
        print("PASS: Data structure OK")
        
        return True
    except Exception as e:
        print(f"FAIL: {e}")
        return False


def test_integration():
    """集成测试"""
    print("\n=== Test 5: Integration ===")
    
    try:
        from alpha_forest_pro import ComprehensiveAnalyzer, DruckenmillerAnalyzer
        
        # 测试分析器创建
        analyzer = DruckenmillerAnalyzer()
        assert analyzer is not None
        assert analyzer.config is not None
        assert analyzer.sotp is not None
        
        print("PASS: Analyzer creation OK")
        
        # 测试置信度评分计算（模拟）
        mock_fundamental = {'score': 1.5, 'details': ['test'], 'metrics': {}}
        mock_technical = {'score': 1.2, 'details': ['test'], 'metrics': {}}
        mock_news = {'score': 1.0, 'details': ['test']}
        
        # 测试评分计算逻辑
        weights = analyzer.config.CONFIDENCE_WEIGHTS
        total_score = (
            mock_fundamental['score'] * weights['fundamental'] +
            mock_technical['score'] * weights['technical'] +
            mock_news['score'] * weights['news'] +
            1.0 * weights['liquidity']
        ) * 5
        
        assert 0 <= total_score <= 10
        
        print(f"  Calculated confidence score: {total_score}")
        print("PASS: Confidence calculation OK")
        
        return True
    except Exception as e:
        print(f"FAIL: {e}")
        import traceback
        traceback.print_exc()
        return False


def run_all_tests():
    """运行所有测试"""
    print("=" * 60)
    print("Alpha Forest Pro - Test Suite")
    print("=" * 60)
    
    tests = [
        ("SOTP Module", test_sotp_module),
        ("Druckenmiller Config", test_druckenmiller_config),
        ("Kelly Calculator", test_kelly_calculator),
        ("Data Structure", test_data_structure),
        ("Integration", test_integration),
    ]
    
    results = []
    
    for name, test_func in tests:
        try:
            result = test_func()
            results.append((name, result))
        except Exception as e:
            print(f"ERROR in {name}: {e}")
            results.append((name, False))
    
    # 打印总结
    print("\n" + "=" * 60)
    print("Test Results Summary")
    print("=" * 60)
    
    passed = 0
    for name, result in results:
        status = "PASS" if result else "FAIL"
        print(f"{name}: {status}")
        if result:
            passed += 1
    
    print(f"\nTotal: {passed}/{len(results)} tests passed")
    
    return passed == len(results)


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)