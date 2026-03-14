"""Quick test for SOTP companies"""
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import os
os.chdir('D:/another_forest/alpha_forest/yfinance_tutorial')
import importlib.util

spec = importlib.util.spec_from_file_location("m", "alpha-forest-by-industry-report-v10.0-permission.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

analyzer = m.IndustryEnhancedStockAnalyzer()

# Test JD (京东)
print("=== Testing JD (京东) ===")
result = analyzer.analyze_single_stock('JD')
if result:
    print(f"Sector: {result.get('sector')}")
    print(f"Neutral IV: {result.get('intrinsic_value_neutral')}")
    print(f"Fair Value P/S: {result.get('fair_value_ps', {}).get('fair_value', 0)}")
