#!/usr/bin/env python3
"""
Multi-Stock Walk-Forward Backtest
Extends walk-forward to cover multiple stocks in the universe
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional
from datetime import datetime
import warnings

from data_pipeline.weekly_features import WeeklyFeatureEngine
from models.regime_hmm_week import RegimeHMMWeek
from fusion.regime_integrator import RegimeIntegrator
from fusion.sotp_regime_integrator import SOTPRegimeIntegrator
from backtest.week_walk_forward import BacktesterWeekWise


UNIVERSE_TIERS = {
    'Tier 1 - Core Holdings': ['BABA', '0700.HK', 'PDD', 'META'],
    'Tier 2 - Growth': ['NVDA', 'SE', 'DIDIY', 'UBER', 'AMZN', 'MAT', 'BIDU'],
    'Tier 3 - Value': ['601318.SS', '601138.SS', 'MU', '000660.KS', 'GOOGL', 'UNH', '600690.SS', 'HII', '300750.SZ', '600276.SS', 'LMAT', 'TAK', '600760.SS', 'BILI'],
    'Tier 4 - Defensive': ['SFTBY', '002415.SZ', '000538.SS', '601088.SS', 'JD', 'AAPL', 'XOM', 'VALE', 'PBR', '600519.SS', '000858.SS', '000568.SZ', '600436.SS', '603288.SS', '002271.SZ'],
}


class MultiStockBacktester:
    """Multi-stock walk-forward backtester"""
    
    def __init__(
        self,
        stocks: List[str],
        train_weeks: int = 26,
        test_weeks: int = 4,
        start_date: str = "2023-01-01",
        end_date: str = "2025-12-31"
    ):
        self.stocks = stocks
        self.train_weeks = train_weeks
        self.test_weeks = test_weeks
        self.start_date = start_date
        self.end_date = end_date
        
        self.engine = WeeklyFeatureEngine()
        self.integrator = RegimeIntegrator()
        self.sotp = SOTPRegimeIntegrator()
        
        self.results = {}
        self.timelines = {}
        
    def load_stock_data(self, stock: str) -> Optional[np.ndarray]:
        """Load and prepare data for a single stock"""
        try:
            obs = self.engine.get_weekly_observations(
                [stock],
                start=self.start_date,
                end=self.end_date
            )
            return obs
        except Exception as e:
            print(f"  {stock}: Data load failed - {e}")
            return None
    
    def run_single_stock_backtest(self, stock: str, observations: np.ndarray) -> Dict[str, Any]:
        """Run backtest for a single stock"""
        if observations is None or len(observations) < self.train_weeks + self.test_weeks:
            return {'error': 'Insufficient data'}
        
        hmm = RegimeHMMWeek(n_states=3)
        
        backtester = BacktesterWeekWise(
            assets=[stock],
            feature_engine=self.engine,
            regime_model=hmm,
            regime_integrator=self.integrator,
            train_weeks=self.train_weeks,
            test_weeks=self.test_weeks
        )
        
        try:
            summary = backtester.run_walk_forward(
                observations,
                start_date=self.start_date,
                end_date=self.end_date
            )
            timeline = backtester.get_regime_time_series()
            
            return {
                'summary': summary,
                'timeline': timeline,
                'success': True
            }
        except Exception as e:
            return {'error': str(e), 'success': False}
    
    def get_current_signals(self, stock: str) -> Dict[str, Any]:
        """Get current regime and SOTP signals for a stock"""
        try:
            obs = self.engine.get_weekly_observations(
                [stock],
                start="2024-01-01",
                end="2025-12-31"
            )
            
            if obs is None or len(obs) < 30:
                return {'error': 'Insufficient data'}
            
            hmm = RegimeHMMWeek(n_states=3)
            hmm.fit(obs[:30])
            
            if len(obs) > 0:
                posteriors = hmm.predict_proba(obs[-1:])[0]
            else:
                posteriors = np.array([0.33, 0.33, 0.34])
            
            regime_signal = self.integrator.get_signal_summary(posteriors)
            sotp_result = self.sotp.get_investment_recommendation(stock, posteriors)
            
            return {
                'stock': stock,
                'regime': regime_signal,
                'sotp': sotp_result,
                'success': True
            }
        except Exception as e:
            return {'error': str(e), 'success': False}
    
    def run_universe_backtest(self, max_stocks: int = None) -> Dict[str, Any]:
        """Run backtest for full universe"""
        stocks_to_test = self.stocks[:max_stocks] if max_stocks else self.stocks
        
        print("="*60)
        print("Multi-Stock Universe Backtest")
        print("="*60)
        print(f"Stocks to test: {len(stocks_to_test)}")
        print(f"Date range: {self.start_date} to {self.end_date}")
        print()
        
        results = []
        
        for i, stock in enumerate(stocks_to_test):
            print(f"[{i+1}/{len(stocks_to_test)}] Processing {stock}...")
            
            observations = self.load_stock_data(stock)
            
            if observations is None or len(observations) < self.train_weeks + self.test_weeks:
                print(f"  -> Skipping (insufficient data: {observations.shape[0] if observations is not None else 0} weeks)")
                results.append({
                    'stock': stock,
                    'success': False,
                    'error': 'Insufficient data'
                })
                continue
            
            result = self.run_single_stock_backtest(stock, observations)
            
            if result.get('success'):
                print(f"  -> Success: {result['summary']['total_weeks']} test weeks")
                results.append({
                    'stock': stock,
                    'success': True,
                    'summary': result['summary'],
                    'timeline': result['timeline']
                })
                self.results[stock] = result
            else:
                print(f"  -> Failed: {result.get('error')}")
                results.append({
                    'stock': stock,
                    'success': False,
                    'error': result.get('error')
                })
        
        return self._aggregate_results(results)
    
    def _aggregate_results(self, results: List[Dict]) -> Dict[str, Any]:
        """Aggregate results across all stocks"""
        successful = [r for r in results if r.get('success')]
        
        print("\n" + "="*60)
        print("UNIVERSE BACKTEST SUMMARY")
        print("="*60)
        
        print(f"\nTotal stocks tested: {len(results)}")
        print(f"Successful: {len(successful)}")
        print(f"Failed: {len(results) - len(successful)}")
        
        if not successful:
            return {'error': 'No successful backtests'}
        
        all_regimes = {}
        all_positions = []
        
        for r in successful:
            stock = r['stock']
            summary = r['summary']
            
            for state, count in summary.get('regime_distribution', {}).items():
                all_regimes[state] = all_regimes.get(state, 0) + count
            
            all_positions.append(summary.get('avg_position_adjustment', 0.5))
        
        total_weeks = sum(all_regimes.values())
        
        print(f"\nTotal test weeks: {total_weeks}")
        print("\nRegime Distribution:")
        for state, count in sorted(all_regimes.items()):
            pct = count / total_weeks * 100 if total_weeks > 0 else 0
            print(f"  {state}: {count} weeks ({pct:.1f}%)")
        
        avg_position = np.mean(all_positions) if all_positions else 0.5
        print(f"\nAverage Position Adjustment: {avg_position:.1%}")
        
        return {
            'total_stocks': len(results),
            'successful': len(successful),
            'failed': len(results) - len(successful),
            'regime_distribution': all_regimes,
            'avg_position_adjustment': avg_position,
            'stock_results': results
        }
    
    def generate_universe_signals(self) -> pd.DataFrame:
        """Generate current signals for all stocks"""
        print("\n" + "="*60)
        print("Generating Universe Signals")
        print("="*60)
        
        signals = []
        
        for stock in self.stocks:
            print(f"Getting signals for {stock}...")
            signal = self.get_current_signals(stock)
            
            if signal.get('success'):
                sotp = signal.get('sotp', {})
                regime = signal.get('regime', {})
                
                signals.append({
                    'Stock': stock,
                    'Regime': regime.get('dominant_state', 'Unknown'),
                    'PositionAdj': regime.get('position_adjustment', 0),
                    'Confidence': regime.get('dominant_probability', 0),
                    'Price': sotp.get('valuation', {}).get('current_price', 0),
                    'IV': sotp.get('valuation', {}).get('intrinsic_value', 0),
                    'Discount': sotp.get('valuation', {}).get('discount_pct', 0),
                    'Score': sotp.get('score', 0),
                    'Recommendation': sotp.get('recommendation', 'HOLD')
                })
            else:
                signals.append({
                    'Stock': stock,
                    'Regime': 'N/A',
                    'PositionAdj': 0,
                    'Confidence': 0,
                    'Price': 0,
                    'IV': 0,
                    'Discount': 0,
                    'Score': 0,
                    'Recommendation': 'NO DATA'
                })
        
        df = pd.DataFrame(signals)
        
        print("\n" + "="*60)
        print("UNIVERSE SIGNALS")
        print("="*60)
        print(df.to_string(index=False))
        
        df.to_csv('universe_signals.csv', index=False)
        print("\nSaved to: universe_signals.csv")
        
        return df


def run_sample_backtest():
    """Run a quick sample backtest with a few stocks"""
    sample_stocks = ['BABA', 'META', 'AAPL', 'GOOGL', 'NVDA']
    
    backtester = MultiStockBacktester(
        stocks=sample_stocks,
        train_weeks=20,
        test_weeks=4,
        start_date="2023-06-01",
        end_date="2025-12-31"
    )
    
    results = backtester.run_universe_backtest()
    
    return backtester, results


if __name__ == "__main__":
    backtester, results = run_sample_backtest()
