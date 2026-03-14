#!/usr/bin/env python3
"""
Multi-Stock Universe Analysis
Analyzes the full universe of stocks with regime-adjusted SOTP valuation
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
from dashboard.enhanced_regime_dashboard import generate_enhanced_dashboard


# Define universe tiers
UNIVERSE_TIERS = {
    'Tier 1 - Core Holdings': ['BABA', '0700.HK', 'PDD', 'META'],
    'Tier 2 - Growth': ['NVDA', 'SE', '03690.HK', 'DIDIY', 'UBER', 'AMZN', 'MAT', '300308.SZ', 'NUS', 'UPXT', 'SLAB', 'BIDU'],
    'Tier 3 - Value': ['601318.SS', '601138.SS', 'MU', '000660.KS', 'GOOGL', 'UNH', '600690.SS', 'HII', '300750.SZ', '600276.SS', '207940.KS', '300760.SZ', 'LMAT', 'TAK', '600760.SS', 'BILI', '02331.HK', '300730.SZ', '300033.SZ', '002475.SZ', '00388.HK'],
    'Tier 4 - Defensive': ['SSNGY', 'SFTBY', '002415.SZ', '000538.SZ', '601088.SS', 'JD', 'AAPL', 'XOM', 'VALE', 'PBR', 'TEPC', '600519.SS', '000858.SZ', '000568.SZ', '600436.SS', '603288.SS', '09633.HK', '002271.SZ'],
}

ALL_STOCKS = [s for tier in UNIVERSE_TIERS.values() for s in tier]


def analyze_universe():
    """Analyze full universe with regime and SOTP"""
    print("="*70)
    print("Alpha Forest - Multi-Stock Universe Analysis")
    print("="*70)
    
    engine = WeeklyFeatureEngine()
    sotp = SOTPRegimeIntegrator()
    regime_integrator = RegimeIntegrator()
    
    # Results storage
    results = []
    
    for stock in ALL_STOCKS:
        print(f"\n--- Analyzing {stock} ---")
        
        try:
            # Get SOTP valuation
            sotp_result = sotp.get_sotp_valuation(stock)
            
            if 'error' in sotp_result:
                print(f"  SOTP Error: {sotp_result['error']}")
                continue
            
            val = sotp_result
            print(f"  Price: ${val['current_price']:.2f}, IV: ${val['intrinsic_value']:.2f}")
            print(f"  Discount: {val['discount_pct']:.1f}%, Rating: {val.get('rating', 'N/A')}")
            
            results.append({
                'Symbol': stock,
                'Name': val['name'],
                'Price': val['current_price'],
                'IntrinsicValue': val['intrinsic_value'],
                'DiscountPct': val['discount_pct'],
                'Segments': val['segments'],
                'HasSOTP': True
            })
            
        except Exception as e:
            print(f"  Error: {e}")
            results.append({
                'Symbol': stock,
                'Name': stock,
                'Price': 0,
                'IntrinsicValue': 0,
                'DiscountPct': 0,
                'Segments': [],
                'HasSOTP': False
            })
    
    # Create results DataFrame
    df = pd.DataFrame(results)
    
    print("\n" + "="*70)
    print("UNIVERSE SUMMARY")
    print("="*70)
    
    # Sort by discount
    df_sorted = df.sort_values('DiscountPct', ascending=False)
    
    print("\nStocks with SOTP Data:")
    for _, row in df_sorted[df_sorted['HasSOTP']].iterrows():
        rating = "UNDERVALUED" if row['DiscountPct'] > 0 else "OVERVALUED"
        print(f"  {row['Symbol']:10} | Price: ${row['Price']:8.2f} | IV: ${row['IntrinsicValue']:10.2f} | Discount: {row['DiscountPct']:7.1f}% | {rating}")
    
    # Tier breakdown
    print("\n" + "-"*70)
    print("BY TIER:")
    for tier_name, stocks in UNIVERSE_TIERS.items():
        tier_df = df[df['Symbol'].isin(stocks) & df['HasSOTP']]
        if not tier_df.empty:
            avg_discount = tier_df['DiscountPct'].mean()
            print(f"\n{tier_name}:")
            for _, row in tier_df.sort_values('DiscountPct', ascending=False).iterrows():
                print(f"  {row['Symbol']}: {row['DiscountPct']:.1f}% discount")
            print(f"  Average: {avg_discount:.1f}%")
    
    # Generate universe dashboard
    print("\n" + "="*70)
    print("Generating Universe Dashboard...")
    
    summary = {
        'total_stocks': len(df[df['HasSOTP']]),
        'total_tiers': len(UNIVERSE_TIERS),
        'avg_discount': df[df['HasSOTP']]['DiscountPct'].mean() if not df[df['HasSOTP']].empty else 0,
        'tier_data': {}
    }
    
    for tier_name, stocks in UNIVERSE_TIERS.items():
        tier_df = df[df['Symbol'].isin(stocks) & df['HasSOTP']]
        if not tier_df.empty:
            summary['tier_data'][tier_name] = {
                'count': len(tier_df),
                'avg_discount': tier_df['DiscountPct'].mean(),
                'stocks': tier_df['Symbol'].tolist()
            }
    
    # Save universe analysis to CSV
    df_sorted.to_csv('universe_analysis.csv', index=False)
    print("Universe analysis saved to: universe_analysis.csv")
    
    return df, summary


def run_regime_for_universe(stocks: list = None):
    """Run regime detection for a subset of stocks"""
    if stocks is None:
        stocks = ['BABA', '0700.HK', 'PDD', 'META', 'NVDA']  # Sample
    
    print(f"\nRunning regime detection for: {stocks}")
    
    engine = WeeklyFeatureEngine()
    
    # Load data for each stock
    observations_dict = {}
    
    for stock in stocks:
        try:
            daily = engine.load_raw_prices([stock], start="2024-01-01", end="2025-01-01")
            weekly = engine.aggregate_to_weekly(daily)
            features = engine.compute_features(weekly, stock)
            obs = engine.get_weekly_observations([stock], start="2024-01-01", end="2025-01-01")
            observations_dict[stock] = obs
            print(f"  {stock}: {obs.shape[0]} weeks of data")
        except Exception as e:
            print(f"  {stock}: Error - {e}")
    
    return observations_dict


if __name__ == "__main__":
    # Run universe analysis
    df, summary = analyze_universe()
    
    print("\n" + "="*70)
    print("Analysis Complete!")
    print("="*70)
