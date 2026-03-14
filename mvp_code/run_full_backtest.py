#!/usr/bin/env python3
"""
Full Backtest with Real Data - BABA
Uses real yfinance data for walk-forward backtesting
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from data_pipeline.weekly_features import WeeklyFeatureEngine
from models.regime_hmm_week import RegimeHMMWeek
from fusion.regime_integrator import RegimeIntegrator
from fusion.sotp_regime_integrator import SOTPRegimeIntegrator
from backtest.week_walk_forward import BacktesterWeekWise
from dashboard.regime_dashboard import generate_dashboard
from dashboard.enhanced_regime_dashboard import generate_enhanced_dashboard


def run_full_backtest():
    print("="*60)
    print("Alpha Forest - Full Backtest with Real Data")
    print("="*60)
    
    # Step 1: Load real data
    print("\n[1] Loading BABA data from yfinance...")
    engine = WeeklyFeatureEngine()
    integrator = RegimeIntegrator()
    
    # Load 2 years of data for better HMM training
    daily_data = engine.load_raw_prices(
        ["BABA"],
        start="2022-01-01",
        end="2025-12-31"
    )
    
    print(f"    Daily data: {daily_data.shape}")
    
    # Step 2: Aggregate to weekly
    print("\n[2] Aggregating to weekly...")
    weekly_data = engine.aggregate_to_weekly(daily_data)
    print(f"    Weekly data: {weekly_data.shape}")
    
    # Step 3: Compute features
    print("\n[3] Computing weekly features...")
    features = engine.compute_features(weekly_data, "BABA")
    print(f"    Features: {features.shape}")
    
    # Step 4: Get observation matrix
    print("\n[4] Preparing observations for HMM...")
    observations = engine.get_weekly_observations(
        ["BABA"],
        start="2022-01-01",
        end="2025-12-31"
    )
    print(f"    Observation matrix: {observations.shape}")
    
    # Step 5: Initialize HMM
    print("\n[5] Initializing HMM (3-state: Bull/Bear/HighVol)...")
    hmm = RegimeHMMWeek(n_states=3)
    
    # Step 6: Run Walk-Forward Backtest
    print("\n[6] Running Walk-Forward Backtest...")
    print("-" * 40)
    
    # Use proper parameters for BacktesterWeekWise
    backtester = BacktesterWeekWise(
        assets=["BABA"],
        feature_engine=engine,
        regime_model=hmm,
        regime_integrator=integrator,
        train_weeks=26,    # 6 months training
        test_weeks=4       # 1 month test
    )
    
    # Run the backtest with dates
    results = backtester.run_walk_forward(
        observations,
        start_date="2023-01-01",
        end_date="2025-12-31"
    )
    
    print("\n" + "="*60)
    print("BACKTEST RESULTS")
    print("="*60)
    
    # Summary statistics
    summary = backtester.summarize_performance()
    
    print(f"\nTotal test weeks: {summary['total_weeks']}")
    print(f"Total folds: {summary['total_folds']}")
    print(f"\nRegime Distribution:")
    for state, count in summary['regime_distribution'].items():
        pct = count / summary['total_weeks'] * 100
        print(f"    {state}: {count} weeks ({pct:.1f}%)")
    
    print(f"\nPosition Adjustments:")
    print(f"    Average: {summary['avg_position_adjustment']:.1%}")
    print(f"    Std Dev: {summary['position_adjustment_std']:.1%}")
    
    print(f"\nBy Regime:")
    for state in ['Bull', 'Bear', 'HighVol']:
        weeks = summary.get(f'{state}_weeks', 0)
        avg_adj = summary.get(f'{state}_avg_adjustment', 0)
        if weeks > 0:
            print(f"    {state}: {weeks} weeks, avg adjustment: {avg_adj:.1%}")
    
    # Step 7: Generate regime timeline
    print("\n[7] Generating regime timeline...")
    timeline = backtester.get_regime_time_series()
    
    print("\nRecent Regime Changes:")
    print(timeline.tail(10).to_string())
    
    # Step 8: Position sizing example
    print("\n[8] Current Position Sizing Recommendation")
    print("-" * 40)
    
    # Get last known regime
    if len(timeline) > 0:
        last_row = timeline.iloc[-1]
        posteriors = np.array([
            last_row['Bull'],
            last_row['Bear'],
            last_row['HighVol']
        ])
        
        signal = integrator.get_signal_summary(posteriors)
        
        print(f"    Dominant Regime: {signal['dominant_state']}")
        print(f"    Confidence: {signal['dominant_probability']:.1%}")
        print(f"    Position Adjustment: {signal['position_adjustment']:.1%}")
        print(f"    Recommendation: {signal['recommendation']}")
        
        print(f"\n    Probabilities:")
        print(f"        Bull: {signal['bull_probability']:.1%}")
        print(f"        Bear: {signal['bear_probability']:.1%}")
        print(f"        HighVol: {signal['highvol_probability']:.1%}")
    
    # Step 9: SOTP Valuation Analysis
    print("\n[9] Running SOTP Valuation Analysis...")
    print("-" * 40)
    
    sotp_integrator = SOTPRegimeIntegrator()
    
    # Get latest regime from timeline
    if len(timeline) > 0:
        last_row = timeline.iloc[-1]
        posteriors = np.array([last_row['Bull'], last_row['Bear'], last_row['HighVol']])
        
        sotp_result = sotp_integrator.get_investment_recommendation("BABA", posteriors)
        
        if 'error' not in sotp_result:
            print(f"\nSOTP Valuation Results for BABA:")
            print(f"  Recommendation: {sotp_result['recommendation']}")
            print(f"  Score: {sotp_result['score']:.1f}/100")
            print(f"  Position Size: {sotp_result['position_pct']}")
            
            val = sotp_result['valuation']
            print(f"\n  Valuation Details:")
            print(f"    Current Price: ${val['current_price']:.2f}")
            print(f"    Intrinsic Value: ${val['intrinsic_value']:.2f}")
            print(f"    Discount: {val['discount_pct']:.1f}%")
            print(f"    Margin of Safety: {val['margin_of_safety']:.1%}")
            print(f"    Regime-Adj Fair Value: ${val['regime_adj_fair_value']:.2f}")
            print(f"    Rating: {val['rating']}")
            
            sotp_data = sotp_result
        else:
            print(f"  SOTP Error: {sotp_result.get('error')}")
            sotp_data = None
    else:
        sotp_data = None
    
    print("\n" + "="*60)
    print("Backtest Complete!")
    print("="*60)
    
    # Step 10: Generate HTML Dashboard
    print("\n[10] Generating HTML Dashboard...")
    output_dir = os.path.dirname(os.path.abspath(__file__))
    dashboard_path = os.path.join(output_dir, "baba_regime_dashboard.html")
    generate_enhanced_dashboard(summary, timeline, sotp_data, dashboard_path)
    
    return summary, timeline, sotp_data


if __name__ == "__main__":
    run_full_backtest()
