#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Comprehensive Tests for SOTP Regime Integrator
Tests for multi-currency valuation, company mappings, and recommendations
"""

import sys
import os
import unittest
import numpy as np
import pandas as pd
import warnings

warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fusion.sotp_regime_integrator import SOTPRegimeIntegrator


class TestCompanyMappings(unittest.TestCase):
    """Test company segment mappings"""
    
    def setUp(self):
        self.sotp = SOTPRegimeIntegrator()
    
    def test_tier1_companies(self):
        """Test Tier 1 core holdings exist"""
        tier1 = ['BABA', '0700.HK', 'PDD', 'META']
        for sym in tier1:
            self.assertIn(sym, self.sotp.companies, f"{sym} missing")
            self.assertIn('segments', self.sotp.companies[sym])
    
    def test_tier2_companies(self):
        """Test Tier 2 growth companies exist"""
        tier2 = ['NVDA', 'SE', 'DIDIY', 'UBER', 'AMZN', 'BIDU']
        for sym in tier2:
            self.assertIn(sym, self.sotp.companies, f"{sym} missing")
            self.assertIn('segments', self.sotp.companies[sym])
    
    def test_tier3_companies(self):
        """Test Tier 3 value companies exist"""
        tier3 = ['GOOGL', 'UNH', '601318.SS', 'MU', '000660.KS']
        for sym in tier3:
            self.assertIn(sym, self.sotp.companies, f"{sym} missing")
            self.assertIn('segments', self.sotp.companies[sym])
    
    def test_tier4_companies(self):
        """Test Tier 4 defensive companies exist"""
        tier4 = ['AAPL', 'XOM', '600519.SS', 'JD']
        for sym in tier4:
            self.assertIn(sym, self.sotp.companies, f"{sym} missing")
            self.assertIn('segments', self.sotp.companies[sym])
    
    def test_segment_revenue_shares(self):
        """Test that segment revenue shares sum to ~1.0"""
        for sym, data in self.sotp.companies.items():
            total = sum(seg['revenue_share'] for seg in data['segments'].values())
            self.assertAlmostEqual(total, 1.0, places=2, 
                msg=f"{sym} revenue shares sum to {total}, not 1.0")
    
    def test_all_segments_have_required_fields(self):
        """Test all segments have required fields"""
        required = ['name', 'revenue_share', 'growth', 'margin', 'multiple']
        for sym, data in self.sotp.companies.items():
            for seg_id, seg in data['segments'].items():
                for field in required:
                    self.assertIn(field, seg, 
                        f"{sym}/{seg_id} missing {field}")


class TestCurrencyDetection(unittest.TestCase):
    """Test currency detection for different markets"""
    
    def setUp(self):
        self.sotp = SOTPRegimeIntegrator()
    
    def test_chinese_adrs(self):
        """Test Chinese ADRs use CNY"""
        adrs = ['BABA', 'BIDU', 'PDD', 'DIDIY', 'JD']
        for sym in adrs:
            result = self.sotp.get_sotp_valuation(sym)
            if 'error' not in result:
                self.assertEqual(result.get('currency'), 'CNY', 
                    f"{sym} should be CNY")
    
    def test_hk_stocks(self):
        """Test HK stocks use HKD"""
        hk = ['0700.HK']
        for sym in hk:
            result = self.sotp.get_sotp_valuation(sym)
            if 'error' not in result:
                self.assertEqual(result.get('currency'), 'HKD', 
                    f"{sym} should be HKD")
    
    def test_us_stocks(self):
        """Test US stocks use USD"""
        us = ['META', 'NVDA', 'AAPL', 'AMZN']
        for sym in us:
            result = self.sotp.get_sotp_valuation(sym)
            if 'error' not in result:
                self.assertEqual(result.get('currency'), 'USD', 
                    f"{sym} should be USD")
    
    def test_korean_stocks(self):
        """Test Korean stocks use KRW"""
        kr = ['000660.KS']
        for sym in kr:
            result = self.sotp.get_sotp_valuation(sym)
            if 'error' not in result:
                self.assertEqual(result.get('currency'), 'KRW', 
                    f"{sym} should be KRW")
    
    def test_chinese_a_shares(self):
        """Test Chinese A-shares use CNY"""
        a_shares = ['601318.SS', '600519.SS']
        for sym in a_shares:
            result = self.sotp.get_sotp_valuation(sym)
            if 'error' not in result:
                self.assertEqual(result.get('currency'), 'CNY', 
                    f"{sym} should be CNY")


class TestSOTPValuation(unittest.TestCase):
    """Test SOTP valuation calculations"""
    
    def setUp(self):
        self.sotp = SOTPRegimeIntegrator()
    
    def test_valuation_returns_required_fields(self):
        """Test valuation returns all required fields"""
        result = self.sotp.get_sotp_valuation('META')
        
        if 'error' not in result:
            required = ['symbol', 'name', 'current_price', 'intrinsic_value', 
                      'discount_pct', 'segments', 'currency', 'revenue_usd']
            for field in required:
                self.assertIn(field, result, f"Missing {field}")
    
    def test_price_positive(self):
        """Test current price is positive"""
        stocks = ['META', 'NVDA', 'AAPL', 'AMZN', 'GOOGL']
        for sym in stocks:
            result = self.sotp.get_sotp_valuation(sym)
            if 'error' not in result:
                self.assertGreater(result['current_price'], 0, 
                    f"{sym} price should be positive")
    
    def test_iv_positive(self):
        """Test intrinsic value is positive"""
        stocks = ['META', 'NVDA', 'AAPL', 'AMZN', 'GOOGL']
        for sym in stocks:
            result = self.sotp.get_sotp_valuation(sym)
            if 'error' not in result:
                self.assertGreater(result['intrinsic_value'], 0, 
                    f"{sym} IV should be positive")
    
    def test_revenue_usd_positive(self):
        """Test revenue in USD is positive"""
        stocks = ['META', 'NVDA', 'AAPL', 'AMZN', 'GOOGL']
        for sym in stocks:
            result = self.sotp.get_sotp_valuation(sym)
            if 'error' not in result:
                self.assertGreater(result.get('revenue_usd', 0), 0, 
                    f"{sym} revenue should be positive")
    
    def test_discount_calculation(self):
        """Test discount calculation is reasonable"""
        stocks = ['META', 'NVDA', 'AAPL', 'AMZN', 'GOOGL']
        for sym in stocks:
            result = self.sotp.get_sotp_valuation(sym)
            if 'error' not in result:
                price = result['current_price']
                iv = result['intrinsic_value']
                expected = ((iv - price) / price * 100) if price > 0 else 0
                self.assertAlmostEqual(result['discount_pct'], expected, places=1,
                    msg=f"{sym} discount calculation wrong")


class TestRegimeAdjustedValuation(unittest.TestCase):
    """Test regime-adjusted valuation"""
    
    def setUp(self):
        self.sotp = SOTPRegimeIntegrator()
    
    def test_bull_regime(self):
        """Test bull regime adjustment"""
        posteriors = np.array([0.9, 0.05, 0.05])  # Strong bull
        result = self.sotp.get_regime_adjusted_valuation('META', posteriors)
        
        if 'error' not in result:
            self.assertEqual(result['dominant_regime'], 'Bull')
            self.assertGreater(result['regime_confidence'], 0.8)
    
    def test_bear_regime(self):
        """Test bear regime adjustment"""
        posteriors = np.array([0.05, 0.9, 0.05])  # Strong bear
        result = self.sotp.get_regime_adjusted_valuation('META', posteriors)
        
        if 'error' not in result:
            self.assertEqual(result['dominant_regime'], 'Bear')
            self.assertGreater(result['regime_confidence'], 0.8)
    
    def test_highvol_regime(self):
        """Test high volatility regime adjustment"""
        posteriors = np.array([0.05, 0.05, 0.9])  # Strong highvol
        result = self.sotp.get_regime_adjusted_valuation('META', posteriors)
        
        if 'error' not in result:
            self.assertEqual(result['dominant_regime'], 'HighVol')
            self.assertGreater(result['regime_confidence'], 0.8)
    
    def test_mos_in_bull(self):
        """Test margin of safety is lower in bull"""
        bull_result = self.sotp.get_regime_adjusted_valuation('META', np.array([0.9, 0.05, 0.05]))
        bear_result = self.sotp.get_regime_adjusted_valuation('META', np.array([0.05, 0.9, 0.05]))
        
        if 'error' not in bull_result and 'error' not in bear_result:
            self.assertLess(bull_result['margin_of_safety'], 
                           bear_result['margin_of_safety'],
                           "Bull should have lower MOS than Bear")


class TestInvestmentRecommendation(unittest.TestCase):
    """Test investment recommendations"""
    
    def setSetUp(self):
        self.sotp = SOTPRegimeIntegrator()
    
    def setUp(self):
        self.sotp = SOTPRegimeIntegrator()
    
    def test_recommendation_fields(self):
        """Test recommendation returns all fields"""
        posteriors = np.array([0.6, 0.3, 0.1])
        result = self.sotp.get_investment_recommendation('META', posteriors)
        
        if 'error' not in result:
            required = ['symbol', 'recommendation', 'score', 'position_size', 
                      'position_pct', 'valuation']
            for field in required:
                self.assertIn(field, result, f"Missing {field}")
    
    def test_valid_recommendations(self):
        """Test valid recommendation values"""
        valid_recs = ['STRONG_BUY', 'BUY', 'HOLD', 'REDUCE', 'SELL']
        posteriors = np.array([0.6, 0.3, 0.1])
        
        stocks = ['META', 'NVDA', 'AAPL', 'AMZN', 'GOOGL']
        for sym in stocks:
            result = self.sotp.get_investment_recommendation(sym, posteriors)
            if 'error' not in result:
                self.assertIn(result['recommendation'], valid_recs,
                    f"{sym} has invalid recommendation")
    
    def test_score_range(self):
        """Test score is between 0 and 100"""
        posteriors = np.array([0.6, 0.3, 0.1])
        
        stocks = ['META', 'NVDA', 'AAPL']
        for sym in stocks:
            result = self.sotp.get_investment_recommendation(sym, posteriors)
            if 'error' not in result:
                self.assertGreaterEqual(result['score'], 0)
                self.assertLessEqual(result['score'], 100)
    
    def test_position_range(self):
        """Test position size is between 0 and 1"""
        posteriors = np.array([0.6, 0.3, 0.1])
        
        stocks = ['META', 'NVDA', 'AAPL']
        for sym in stocks:
            result = self.sotp.get_investment_recommendation(sym, posteriors)
            if 'error' not in result:
                self.assertGreaterEqual(result['position_size'], 0)
                self.assertLessEqual(result['position_size'], 1)


class TestUniverseAnalysis(unittest.TestCase):
    """Test universe analysis"""
    
    def setUp(self):
        self.sotp = SOTPRegimeIntegrator()
    
    def test_analyze_universe(self):
        """Test analyze multiple stocks"""
        symbols = ['META', 'NVDA', 'AAPL', 'GOOGL', 'AMZN']
        regime_data = {
            'META': np.array([0.6, 0.3, 0.1]),
            'NVDA': np.array([0.7, 0.2, 0.1]),
            'AAPL': np.array([0.5, 0.3, 0.2]),
            'GOOGL': np.array([0.6, 0.25, 0.15]),
            'AMZN': np.array([0.55, 0.3, 0.15]),
        }
        
        df = self.sotp.analyze_universe(symbols, regime_data)
        
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(len(df), len([s for s in symbols if s in regime_data]))
        
        # Check columns
        expected_cols = ['Symbol', 'Name', 'Price', 'IV', 'Discount%', 'Rating', 
                         'Score', 'Position', 'Recommendation']
        for col in expected_cols:
            self.assertIn(col, df.columns)


class TestEdgeCases(unittest.TestCase):
    """Test edge cases"""
    
    def setUp(self):
        self.sotp = SOTPRegimeIntegrator()
    
    def test_unsupported_symbol(self):
        """Test unsupported symbol returns error"""
        result = self.sotp.get_sotp_valuation('INVALID_SYMBOL')
        self.assertIn('error', result)
    
    def test_empty_posteriors(self):
        """Test empty posteriors"""
        posteriors = np.array([0.0, 0.0, 0.0])
        result = self.sotp.get_regime_adjusted_valuation('META', posteriors)
        # Should handle gracefully
        self.assertIsNotNone(result)
    
    def test_all_bull_posteriors(self):
        """Test all bull posteriors"""
        posteriors = np.array([1.0, 0.0, 0.0])
        result = self.sotp.get_investment_recommendation('META', posteriors)
        if 'error' not in result:
            self.assertIn('BUY', result['recommendation'])
    
    def test_all_bear_posteriors(self):
        """Test all bear posteriors"""
        posteriors = np.array([0.0, 1.0, 0.0])
        result = self.sotp.get_investment_recommendation('META', posteriors)
        if 'error' not in result:
            self.assertIn('SELL', result['recommendation'])


def run_all_tests():
    """Run all tests"""
    print("="*60)
    print("SOTP Regime Integrator - Comprehensive Tests")
    print("="*60)
    
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add all test classes
    suite.addTests(loader.loadTestsFromTestCase(TestCompanyMappings))
    suite.addTests(loader.loadTestsFromTestCase(TestCurrencyDetection))
    suite.addTests(loader.loadTestsFromTestCase(TestSOTPValuation))
    suite.addTests(loader.loadTestsFromTestCase(TestRegimeAdjustedValuation))
    suite.addTests(loader.loadTestsFromTestCase(TestInvestmentRecommendation))
    suite.addTests(loader.loadTestsFromTestCase(TestUniverseAnalysis))
    suite.addTests(loader.loadTestsFromTestCase(TestEdgeCases))
    
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    print("\n" + "="*60)
    print("TEST RESULTS")
    print("="*60)
    print(f"Tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print(f"Success: {result.wasSuccessful()}")
    
    if result.failures:
        print("\nFailures:")
        for test, trace in result.failures:
            print(f"  - {test}")
    
    if result.errors:
        print("\nErrors:")
        for test, trace in result.errors:
            print(f"  - {test}")
            print(f"    {trace[:200]}...")
    
    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
