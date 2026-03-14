"""
Test Suite for Alpha Forest Phase 3 Enhancements
==================================================
Tests for:
1. Parameter Backtesting Framework
2. Machine Learning Parameter Optimization
3. Market Sentiment Adjustment Factor
4. Parameter Sensitivity Analysis
"""

import unittest
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import sys
import os
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from alpha_forest_phase3_enhancements import (
    BacktestConfig,
    MLOptimizationConfig,
    SentimentConfig,
    SensitivityConfig,
    ParameterSpace,
    BacktestEngine,
    MLParameterOptimizer,
    SentimentAnalyzer,
    SentimentAdjustedValuation,
    SensitivityAnalyzer,
    Phase3Enhancer
)


class TestParameterSpace(unittest.TestCase):
    """Test ParameterSpace functionality"""
    
    def test_add_continuous_parameter(self):
        """Test adding continuous parameters"""
        space = ParameterSpace()
        space.add_parameter('discount_rate', 0.05, 0.20, 0.10)
        
        self.assertIn('discount_rate', space.parameters)
        self.assertEqual(space.parameters['discount_rate']['min'], 0.05)
        self.assertEqual(space.parameters['discount_rate']['max'], 0.20)
        self.assertEqual(space.parameters['discount_rate']['default'], 0.10)
    
    def test_add_discrete_parameter(self):
        """Test adding discrete parameters"""
        space = ParameterSpace()
        space.add_discrete_parameter('scenario', ['pessimistic', 'neutral', 'optimistic'], 'neutral')
        
        self.assertIn('scenario', space.parameters)
        self.assertEqual(space.parameters['scenario']['type'], 'discrete')
    
    def test_get_bounds(self):
        """Test getting parameter bounds"""
        space = ParameterSpace()
        space.add_parameter('rate1', 0.1, 0.5)
        space.add_parameter('rate2', 0.2, 0.8)
        
        bounds = space.get_bounds()
        self.assertEqual(len(bounds), 2)
    
    def test_random_sampling(self):
        """Test random sampling"""
        space = ParameterSpace()
        space.add_parameter('param1', 0.0, 1.0)
        space.add_parameter('param2', 1.0, 10.0)
        
        samples = space.sample(50, method='random')
        
        self.assertEqual(samples.shape[0], 50)
        self.assertEqual(samples.shape[1], 2)
        self.assertTrue(samples['param1'].between(0.0, 1.0).all())
        self.assertTrue(samples['param2'].between(1.0, 10.0).all())
    
    def test_lhs_sampling(self):
        """Test Latin Hypercube sampling"""
        space = ParameterSpace()
        space.add_parameter('x', 0.0, 1.0)
        space.add_parameter('y', -5.0, 5.0)
        
        samples = space.sample(100, method='lhs')
        
        self.assertEqual(samples.shape[0], 100)
        self.assertTrue(samples['x'].between(0.0, 1.0).all())
        self.assertTrue(samples['y'].between(-5.0, 5.0).all())


class TestBacktestEngine(unittest.TestCase):
    """Test BacktestEngine functionality"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.config = BacktestConfig(
            start_date="2023-01-01",
            end_date="2023-12-31",
            initial_capital=100000,
            transaction_cost=0.001
        )
        self.engine = BacktestEngine(self.config)
        
        # Generate sample price data
        dates = pd.date_range(start="2023-01-01", end="2023-12-31", freq='D')
        np.random.seed(42)
        
        prices = 100 * np.cumprod(1 + np.random.randn(len(dates)) * 0.02)
        self.price_data = pd.DataFrame({
            'close': prices,
            'open': prices * 0.99,
            'high': prices * 1.02,
            'low': prices * 0.98
        }, index=dates)
    
    def test_calculate_performance(self):
        """Test performance calculation"""
        equity = pd.Series(
            data=[100000, 105000, 103000, 108000, 110000],
            index=self.price_data.index[:5]
        )
        
        result = self.engine._calculate_performance(equity)
        
        self.assertIn('total_return', result)
        self.assertIn('sharpe_ratio', result)
        self.assertIn('max_drawdown', result)
        self.assertGreater(result['total_return'], 0)
    
    def test_simulate_trading(self):
        """Test trade simulation"""
        # Create simple signals: 1 = long, 0 = neutral
        signals = pd.Series(index=self.price_data.index[:10], data=0.0, dtype=float)
        signals.iloc[5] = 1  # Enter position at day 5
        
        equity = self.engine._simulate_trading(signals, self.price_data)
        
        self.assertEqual(len(equity), len(self.price_data))
        self.assertGreater(equity.iloc[-1], 0)


class TestMLParameterOptimizer(unittest.TestCase):
    """Test ML Parameter Optimizer"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.config = MLOptimizationConfig(
            n_iterations=20,
            n_random_starts=5
        )
        self.optimizer = MLParameterOptimizer(self.config)
    
    def test_initialization(self):
        """Test optimizer initialization"""
        self.assertEqual(self.optimizer.config.n_iterations, 20)
        self.assertEqual(self.optimizer.config.n_random_starts, 5)
    
    def test_simple_objective_function(self):
        """Test optimization with simple objective"""
        def objective(x):
            # Simple quadratic function: (x-2)^2 + (y-3)^2
            return -((x[0] - 2)**2 + (x[1] - 3)**2)  # Negative for minimization
        
        space = ParameterSpace()
        space.add_parameter('x', -10, 10)
        space.add_parameter('y', -10, 10)
        
        # Use differential_evolution which is more reliable for tests
        self.optimizer.config.optimization_method = 'differential_evolution'
        
        result = self.optimizer.optimize(objective, space)
        
        self.assertIsNotNone(result['optimal_params'])
        self.assertIn('x', result['optimal_params'])
        self.assertIn('y', result['optimal_params'])
    
    def test_de_optimization(self):
        """Test differential evolution optimization"""
        def simple_quadratic(x):
            # Simple function: (x-2)^2 + (y-3)^2
            return -((x[0] - 2)**2 + (x[1] - 3)**2)
        
        space = ParameterSpace()
        space.add_parameter('x1', -5, 5)
        space.add_parameter('x2', -5, 5)
        
        self.optimizer.config.optimization_method = 'differential_evolution'
        
        result = self.optimizer.optimize(simple_quadratic, space)
        
        self.assertIsNotNone(result['optimal_params'])
        # Should find solution close to (2, 3) giving value close to 0
        self.assertGreater(result['optimal_value'], -5)


class TestSentimentAnalyzer(unittest.TestCase):
    """Test Sentiment Analyzer"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.config = SentimentConfig(
            aggregation_method='weighted',
            max_sentiment_impact=0.3
        )
        self.analyzer = SentimentAnalyzer(self.config)
    
    def test_initialization(self):
        """Test analyzer initialization"""
        self.assertEqual(self.analyzer.config.aggregation_method, 'weighted')
        self.assertEqual(self.analyzer.config.max_sentiment_impact, 0.3)
    
    def test_calculate_weights(self):
        """Test lookback weights calculation"""
        weights = self.analyzer._calculate_lookback_weights()
        
        self.assertIsInstance(weights, dict)
        self.assertTrue(len(weights) > 0)
    
    def test_aggregate_sentiment_equal(self):
        """Test equal aggregation"""
        self.analyzer.config.aggregation_method = 'equal'
        
        scores = {'source1': 0.5, 'source2': 0.3, 'source3': 0.1}
        
        result = self.analyzer._aggregate_sentiment(scores)
        
        self.assertAlmostEqual(result, 0.3, places=1)
    
    def test_aggregate_sentiment_weighted(self):
        """Test weighted aggregation"""
        scores = {'alpha_vantage': 0.5, 'news': 0.3, 'twitter': 0.1}
        
        result = self.analyzer._aggregate_sentiment(scores)
        
        self.assertIsInstance(result, float)
        self.assertGreaterEqual(result, -1)
        self.assertLessEqual(result, 1)
    
    def test_sentiment_label(self):
        """Test sentiment label generation"""
        self.assertEqual(self.analyzer._get_sentiment_label(0.5), "强烈看涨")
        self.assertEqual(self.analyzer._get_sentiment_label(0.2), "看涨")
        self.assertEqual(self.analyzer._get_sentiment_label(0.0), "中性")
        self.assertEqual(self.analyzer._get_sentiment_label(-0.2), "看跌")
        self.assertEqual(self.analyzer._get_sentiment_label(-0.5), "强烈看跌")
    
    def test_apply_sentiment_adjustment(self):
        """Test sentiment adjustment application"""
        base_value = 100.0
        sentiment = 0.5  # Positive sentiment
        volatility = 0.2
        
        adjusted = self.analyzer.apply_sentiment_adjustment(
            base_value, sentiment, volatility
        )
        
        self.assertGreater(adjusted, base_value)
        self.assertLess(adjusted, base_value * 1.3)  # Max 30% impact
    
    def test_negative_sentiment_adjustment(self):
        """Test negative sentiment adjustment"""
        base_value = 100.0
        sentiment = -0.5  # Negative sentiment
        volatility = 0.2
        
        adjusted = self.analyzer.apply_sentiment_adjustment(
            base_value, sentiment, volatility
        )
        
        self.assertLess(adjusted, base_value)
        self.assertGreater(adjusted, base_value * 0.7)  # Min -30% impact


class TestSentimentAdjustedValuation(unittest.TestCase):
    """Test Sentiment Adjusted Valuation"""
    
    def test_calculate_adjusted_iv(self):
        """Test adjusted IV calculation"""
        adjuster = SentimentAdjustedValuation()
        
        base_iv = 100.0
        sentiment_data = {}  # Empty for testing
        
        result = adjuster.calculate_adjusted_iv(
            base_iv=base_iv,
            sentiment_data=sentiment_data,
            symbol="TEST",
            market_volatility=0.2
        )
        
        self.assertIn('base_iv', result)
        self.assertIn('adjusted_iv', result)
        self.assertIn('adjustment_pct', result)
        self.assertIn('sentiment_label', result)


class TestSensitivityAnalyzer(unittest.TestCase):
    """Test Sensitivity Analyzer"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.config = SensitivityConfig(
            n_scenarios=50
        )
        self.analyzer = SensitivityAnalyzer(self.config)
    
    def test_initialization(self):
        """Test analyzer initialization"""
        self.assertEqual(self.analyzer.config.n_scenarios, 50)
    
    def test_monte_carlo_analysis(self):
        """Test Monte Carlo sensitivity analysis"""
        def model_func(x):
            return x[0] * 2 + x[1] * 3 - x[2]
        
        space = ParameterSpace()
        space.add_parameter('a', 0, 10)
        space.add_parameter('b', 0, 10)
        space.add_parameter('c', 0, 10)
        
        result = self.analyzer._monte_carlo_analysis(model_func, space)
        
        self.assertIn('sensitivity', result)
        self.assertIn('a', result['sensitivity'])
        self.assertIn('b', result['sensitivity'])
        self.assertIn('c', result['sensitivity'])
    
    def test_pawn_analysis(self):
        """Test PAWN sensitivity analysis"""
        def model_func(x):
            return x[0] ** 2 + x[1] * 2
        
        space = ParameterSpace()
        space.add_parameter('p1', -5, 5)
        space.add_parameter('p2', -5, 5)
        
        result = self.analyzer._pawn_analysis(model_func, space)
        
        self.assertIn('sensitivity', result)
        self.assertEqual(len(result['sensitivity']), 2)
    
    def test_summarize_sensitivity(self):
        """Test sensitivity summary"""
        mock_results = {
            'monte_carlo': {
                'sensitivity': {
                    'param1': {'correlation': 0.8},
                    'param2': {'correlation': 0.3},
                    'param3': {'correlation': 0.1}
                }
            }
        }
        
        summary = self.analyzer._summarize_sensitivity(mock_results)
        
        self.assertIn('parameters', summary)
        self.assertIn('key_findings', summary)
        self.assertIn('recommendations', summary)


class TestPhase3Enhancer(unittest.TestCase):
    """Test Phase 3 Enhancer Integration"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.enhancer = Phase3Enhancer()
    
    def test_initialization(self):
        """Test enhancer initialization"""
        self.assertIsNotNone(self.enhancer.backtest_engine)
        self.assertIsNotNone(self.enhancer.ml_optimizer)
        self.assertIsNotNone(self.enhancer.sentiment_analyzer)
        self.assertIsNotNone(self.enhancer.sensitivity_analyzer)
    
    def test_create_parameter_space(self):
        """Test parameter space creation"""
        space = self.enhancer.create_parameter_space()
        
        self.assertIsInstance(space, ParameterSpace)
        self.assertGreater(len(space.get_param_names()), 0)
    
    def test_optimize_alpha_forest_params(self):
        """Test parameter optimization"""
        # Create sample historical data
        dates = pd.date_range(start="2023-01-01", end="2023-12-31", freq='D')
        np.random.seed(42)
        
        prices = 100 * np.cumprod(1 + np.random.randn(len(dates)) * 0.01)
        historical_data = pd.DataFrame({'close': prices}, index=dates)
        
        # This will run optimization (may take some time)
        # Using smaller iterations for test
        self.enhancer.ml_config.n_iterations = 10
        
        result = self.enhancer.optimize_alpha_forest_params(historical_data)
        
        # The optimization should complete even if it doesn't converge perfectly
        self.assertIn('optimal_params', result)
    
    def test_run_full_sensitivity_analysis(self):
        """Test full sensitivity analysis"""
        base_params = {
            'discount_rate': 0.12,
            'terminal_growth_rate': 0.025,
            'risk_premium': 0.04,
            'margin_of_safety': 0.25
        }
        
        result = self.enhancer.run_full_sensitivity_analysis(base_params)
        
        self.assertIn('parameters', result)
        self.assertIn('key_findings', result)
    
    def test_calculate_sentiment_adjusted_valuation(self):
        """Test sentiment adjusted valuation"""
        result = self.enhancer.calculate_sentiment_adjusted_valuation(
            symbol="0700.HK",
            base_iv=450.0,
            sentiment_data={},
            market_volatility=0.2
        )
        
        self.assertIn('base_iv', result)
        self.assertIn('adjusted_iv', result)
        self.assertEqual(result['base_iv'], 450.0)


class TestConfigClasses(unittest.TestCase):
    """Test Configuration Classes"""
    
    def test_backtest_config_defaults(self):
        """Test BacktestConfig defaults"""
        config = BacktestConfig()
        
        self.assertEqual(config.initial_capital, 1000000.0)
        self.assertEqual(config.transaction_cost, 0.001)
        self.assertEqual(config.slippage, 0.0005)
    
    def test_ml_optimization_config_defaults(self):
        """Test MLOptimizationConfig defaults"""
        config = MLOptimizationConfig()
        
        self.assertEqual(config.n_iterations, 100)
        self.assertEqual(config.n_random_starts, 20)
        self.assertEqual(config.cv_folds, 5)
    
    def test_sentiment_config_defaults(self):
        """Test SentimentConfig defaults"""
        config = SentimentConfig()
        
        self.assertEqual(config.decay_factor, 0.9)
        self.assertEqual(config.sentiment_threshold, 0.0)
        self.assertEqual(config.max_sentiment_impact, 0.3)
    
    def test_sensitivity_config_defaults(self):
        """Test SensitivityConfig defaults"""
        config = SensitivityConfig()
        
        self.assertEqual(config.n_scenarios, 100)
        self.assertEqual(config.confidence_level, 0.95)


class TestEdgeCases(unittest.TestCase):
    """Test Edge Cases and Error Handling"""
    
    def test_empty_parameter_space(self):
        """Test with empty parameter space"""
        space = ParameterSpace()
        bounds = space.get_bounds()
        
        self.assertEqual(len(bounds), 0)
    
    def test_sentiment_with_empty_data(self):
        """Test sentiment analysis with empty data"""
        analyzer = SentimentAnalyzer()
        
        result = analyzer.calculate_sentiment_score("TEST", {})
        
        # Should handle gracefully with no data sources
        self.assertIn('composite_score', result)
        self.assertEqual(result['composite_score'], 0.0)
    
    def test_backtest_with_single_data_point(self):
        """Test backtest with single data point"""
        config = BacktestConfig(initial_capital=1000)
        engine = BacktestEngine(config)
        
        dates = pd.date_range(start="2023-01-01", periods=2)
        price_data = pd.DataFrame({
            'close': [100, 101]
        }, index=dates)
        
        signals = pd.Series(index=price_data.index, data=0)
        
        equity = engine._simulate_trading(signals, price_data)
        
        self.assertEqual(len(equity), 2)
    
    def test_sensitivity_with_constant_output(self):
        """Test sensitivity with constant model output"""
        def constant_model(x):
            return 5.0
        
        space = ParameterSpace()
        space.add_parameter('p1', 0, 10)
        space.add_parameter('p2', 0, 10)
        
        config = SensitivityConfig(n_scenarios=20)
        analyzer = SensitivityAnalyzer(config)
        
        result = analyzer._monte_carlo_analysis(constant_model, space)
        
        self.assertIn('sensitivity', result)


def run_tests():
    """Run all tests and return results"""
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add all test classes
    suite.addTests(loader.loadTestsFromTestCase(TestParameterSpace))
    suite.addTests(loader.loadTestsFromTestCase(TestBacktestEngine))
    suite.addTests(loader.loadTestsFromTestCase(TestMLParameterOptimizer))
    suite.addTests(loader.loadTestsFromTestCase(TestSentimentAnalyzer))
    suite.addTests(loader.loadTestsFromTestCase(TestSentimentAdjustedValuation))
    suite.addTests(loader.loadTestsFromTestCase(TestSensitivityAnalyzer))
    suite.addTests(loader.loadTestsFromTestCase(TestPhase3Enhancer))
    suite.addTests(loader.loadTestsFromTestCase(TestConfigClasses))
    suite.addTests(loader.loadTestsFromTestCase(TestEdgeCases))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    return result


if __name__ == '__main__':
    print("=" * 70)
    print("Alpha Forest Phase 3 - Test Suite")
    print("=" * 70)
    print()
    
    result = run_tests()
    
    print()
    print("=" * 70)
    print("Test Summary")
    print("=" * 70)
    print(f"Tests Run: {result.testsRun}")
    print(f"Successes: {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print(f"Skipped: {len(result.skipped)}")
    
    if result.wasSuccessful():
        print("\n[PASS] All tests passed!")
    else:
        print("\n[FAIL] Some tests failed!")
        sys.exit(1)
