"""Quick test for DIDIY valuation"""
import sys
import io

# Handle encoding for Windows console
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import os
os.chdir('D:/another_forest/alpha_forest/yfinance_tutorial')
import importlib.util

# Load the module dynamically
spec = importlib.util.spec_from_file_location("main_module", "alpha-forest-by-industry-report-v10.0-permission.py")
main_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(main_module)

# Get the analyzer class
analyzer = main_module.IndustryEnhancedStockAnalyzer()

# Analyze DIDIY
print("Analyzing DIDIY...")
result = analyzer.analyze_single_stock('DIDIY')

print("\n=== RESULT ===")
if result:
    print(f"Current Price: {result.get('current_price', 'N/A')}")
    print(f"Pessimistic IV: {result.get('pessimistic_iv', 'N/A')}")
    print(f"Neutral IV: {result.get('neutral_iv', 'N/A')}")
    print(f"Optimistic IV: {result.get('optimistic_iv', 'N/A')}")
    print(f"Sector: {result.get('sector', 'N/A')}")
else:
    print("No result returned")
