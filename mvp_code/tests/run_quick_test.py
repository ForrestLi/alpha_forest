#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MVP Quick Test Runner
快速测试计划执行脚本
"""

import sys
import os
import unittest
import numpy as np
import warnings

warnings.filterwarnings('ignore')

# 添加路径 - 使用相对于tests目录的路径
mvp_code_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, mvp_code_dir)


class TestDataPipeline(unittest.TestCase):
    """数据管线测试"""
    
    def test_weekly_feature_engine_init(self):
        """测试特征引擎初始化"""
        from data_pipeline.weekly_features import WeeklyFeatureEngine
        
        engine = WeeklyFeatureEngine()
        self.assertIsNotNone(engine)
        self.assertTrue(len(engine.feature_columns) > 0)
        
        print("✓ WeeklyFeatureEngine 初始化成功")
    
    def test_mock_data_generation(self):
        """测试模拟数据生成"""
        from data_pipeline.weekly_features import WeeklyFeatureEngine
        
        engine = WeeklyFeatureEngine()
        mock_data = engine._generate_mock_data(
            ["AAPL", "MSFT"],
            "2023-01-01",
            "2023-12-31"
        )
        
        self.assertIsNotNone(mock_data)
        self.assertFalse(mock_data.empty)
        
        print("✓ 模拟数据生成成功")


class TestHMMModel(unittest.TestCase):
    """HMM 模型测试"""
    
    def test_hmm_init(self):
        """测试 HMM 初始化"""
        from models.regime_hmm_week import RegimeHMMWeek
        
        hmm = RegimeHMMWeek(n_states=3, obs_dim=10)
        self.assertEqual(hmm.n_states, 3)
        self.assertEqual(hmm.obs_dim, 10)
        
        print("✓ RegimeHMMWeek 初始化成功")
    
    def test_hmm_fit_predict(self):
        """测试 HMM 训练与预测"""
        from models.regime_hmm_week import RegimeHMMWeek
        
        np.random.seed(42)
        observations = np.random.randn(100, 10)
        
        hmm = RegimeHMMWeek(n_states=3, obs_dim=10)
        hmm.fit(observations)
        
        self.assertTrue(hmm.is_fitted)
        
        # 测试预测
        probs = hmm.predict_proba(observations[-5:])
        
        self.assertEqual(probs.shape, (5, 3))
        self.assertTrue(np.allclose(probs.sum(axis=1), 1.0))
        
        print("✓ HMM 训练与预测成功")


class TestRegimeIntegrator(unittest.TestCase):
    """Regime 积分器测试"""
    
    def test_integrator_init(self):
        """测试积分器初始化"""
        from fusion.regime_integrator import RegimeIntegrator
        
        integrator = RegimeIntegrator()
        self.assertIsNotNone(integrator.weights)
        
        print("✓ RegimeIntegrator 初始化成功")
    
    def test_posteriors_mapping(self):
        """测试后验概率映射"""
        from fusion.regime_integrator import RegimeIntegrator
        
        integrator = RegimeIntegrator()
        
        # Bull 市场
        posteriors = np.array([0.6, 0.3, 0.1])
        weights = integrator.map_posteriors_to_weights(posteriors)
        
        self.assertIn('fundamental', weights)
        self.assertIn('technical', weights)
        
        # 验证权重范围
        for v in weights.values():
            self.assertGreater(v, 0)
            
        print("✓ 后验概率映射成功")
    
    def test_position_adjustment(self):
        """测试仓位调整"""
        from fusion.regime_integrator import RegimeIntegrator
        
        integrator = RegimeIntegrator()
        
        # Bull
        adj_bull = integrator.get_position_adjustment(np.array([0.9, 0.05, 0.05]))
        self.assertGreater(adj_bull, 0.8)
        
        # Bear
        adj_bear = integrator.get_position_adjustment(np.array([0.05, 0.9, 0.05]))
        self.assertLess(adj_bear, 0.6)
        
        # HighVol
        adj_hv = integrator.get_position_adjustment(np.array([0.05, 0.05, 0.9]))
        self.assertLess(adj_hv, 0.4)
        
        print("✓ 仓位调整计算成功")


class TestBacktest(unittest.TestCase):
    """回测框架测试"""
    
    def test_backtester_init(self):
        """测试回测引擎初始化"""
        from backtest.week_walk_forward import BacktesterWeekWise
        from data_pipeline.weekly_features import WeeklyFeatureEngine
        from models.regime_hmm_week import RegimeHMMWeek
        from fusion.regime_integrator import RegimeIntegrator
        
        assets = ["AAPL", "MSFT"]
        
        backtester = BacktesterWeekWise(
            assets=assets,
            feature_engine=WeeklyFeatureEngine(),
            regime_model=RegimeHMMWeek(n_states=3),
            regime_integrator=RegimeIntegrator(),
            train_weeks=20,
            test_weeks=10
        )
        
        self.assertEqual(backtester.train_weeks, 20)
        self.assertEqual(backtester.test_weeks, 10)
        
        print("✓ BacktesterWeekWise 初始化成功")


def run_all_tests():
    """运行所有测试"""
    print("=" * 60)
    print("Alpha Forest MVP - 快速测试")
    print("=" * 60)
    
    # 创建测试套件
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # 添加测试
    suite.addTests(loader.loadTestsFromTestCase(TestDataPipeline))
    suite.addTests(loader.loadTestsFromTestCase(TestHMMModel))
    suite.addTests(loader.loadTestsFromTestCase(TestRegimeIntegrator))
    suite.addTests(loader.loadTestsFromTestCase(TestBacktest))
    
    # 运行测试
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # 打印总结
    print("\n" + "=" * 60)
    print("测试结果汇总")
    print("=" * 60)
    print(f"运行测试数: {result.testsRun}")
    print(f"成功: {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"失败: {len(result.failures)}")
    print(f"错误: {len(result.errors)}")
    
    if result.wasSuccessful():
        print("\n✅ 所有测试通过!")
    else:
        print("\n⚠️ 部分测试失败")
    
    return result.wasSuccessful()


def run_quick_backtest():
    """运行快速回测"""
    print("\n" + "=" * 60)
    print("运行快速回测...")
    print("=" * 60)
    
    from backtest.week_walk_forward import BacktesterWeekWise
    from data_pipeline.weekly_features import WeeklyFeatureEngine
    from models.regime_hmm_week import RegimeHMMWeek
    from fusion.regime_integrator import RegimeIntegrator
    
    # 初始化
    assets = ["AAPL", "MSFT", "GOOGL"]
    feature_engine = WeeklyFeatureEngine()
    regime_model = RegimeHMMWeek(n_states=3)
    regime_integrator = RegimeIntegrator()
    
    # 生成模拟数据
    np.random.seed(42)
    n_weeks = 100
    n_features = 12
    
    observations = np.random.randn(n_weeks, n_features)
    
    # 运行回测
    backtester = BacktesterWeekWise(
        assets=assets,
        feature_engine=feature_engine,
        regime_model=regime_model,
        regime_integrator=regime_integrator,
        train_weeks=30,
        test_weeks=15
    )
    
    results = backtester.run_walk_forward(
        observations,
        start_date="2022-01-01",
        end_date="2024-01-01"
    )
    
    print("\n=== 回测结果 ===")
    for k, v in results.items():
        print(f"{k}: {v}")
    
    # 获取时间序列
    ts = backtester.get_regime_time_series()
    print(f"\nRegime 时间序列 (前5行):")
    print(ts.head())
    
    return True


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='MVP Quick Test Runner')
    parser.add_argument('--mode', choices=['test', 'backtest'], default='test',
                       help='运行模式: test(单元测试) 或 backtest(快速回测)')
    
    args = parser.parse_args()
    
    if args.mode == 'test':
        success = run_all_tests()
    else:
        success = run_quick_backtest()
    
    sys.exit(0 if success else 1)
