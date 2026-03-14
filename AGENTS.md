# AGENTS.md - Alpha Forest Development Guide

This file provides essential information for agentic coding agents working in the Alpha Forest quantitative trading repository.

## Project Overview

Alpha Forest is a Python-based quantitative trading system that implements Warren Buffett-style value investing strategies combined with machine learning techniques. The system filters stocks based on ROE indicators, applies Piotroski scoring, and uses ML models for optimal entry/exit timing.

## Build & Development Commands

### Environment Setup
```bash
# Install dependencies using Poetry
poetry install

# Activate virtual environment
poetry shell
```

### Running the System
```bash
# Step 1: Run ROE filter to select stocks
python fundamental_analysis/run_filters.py

# Step 2: Store target stocks data to local database  
python fundamental_analysis/alpha_pipeline.py

# Step 3: Train ML models and identify important features
python fundamental_analysis/run_forest.py
```

### Testing
```bash
# Run specific test file
python test_sotp_valuation.py --mode quick

# Run comprehensive test suite
python test_sotp_valuation.py --mode comprehensive

# Run tests using unittest (standard Python testing)
python -m unittest test_sotp_valuation.py
```

### Code Quality
```bash
# Format code (if black is configured)
poetry run black .

# Type checking (if mypy is configured)  
poetry run mypy fundamental_analysis/

# Linting (if flake8/ruff is configured)
poetry run flake8 fundamental_analysis/
```

## Code Structure & Conventions

### Package Organization
```
fundamental_analysis/     # Core analysis modules
├── run_filters.py       # Stock filtering logic
├── alpha_pipeline.py    # Data pipeline
├── run_forest.py        # ML model training
├── stock_info.py        # Stock data analysis
├── utility.py           # Helper functions
└── config.py            # Configuration constants

yfinance_tutorial/       # Tutorial and example scripts
option_pricing/          # Options pricing strategies
sample_teaching_scripts/ # Educational examples
```

### Import Style
- Use relative imports for modules within the same package
- Standard library imports first, then third-party, then local imports
- Group imports by category with blank lines between groups

```python
# Standard library
import time
import os
from asyncio.log import logger

# Third-party
import pandas as pd
import numpy as np
import yfinance as yf

# Local imports
from stock_info import Stock_Info
from utility import vaid_hk_ticker_generator, get_data, TOSQL
```

### Naming Conventions
- **Classes**: PascalCase (e.g., `Stock_Info`, `DataQualityController`)
- **Functions/Variables**: snake_case (e.g., `roe_filter`, `stock_watch_list`)
- **Constants**: UPPER_SNAKE_CASE (e.g., `MIN_ROE_THRESHOLD`, `MAX_POSITION_SIZE`)
- **Private methods**: prefix with underscore (e.g., `_calculate_risk_adjustment`)

### Error Handling
- Use specific exception handling with descriptive error messages
- Log failures but continue processing other stocks
- Include ticker symbols in error messages for debugging

```python
try:
    stock = Stock_Info(ticker)
    roe = stock.roe_filter(0.15, 0.1)
    if roe[0]:
        average_roe = roe[1]
        stock_watch_list.append((ticker, average_roe))
except Exception as e:
    print(f"Failed to analyze {ticker}: {str(e)}")
```

### Data Processing Patterns
- Use pandas DataFrames for financial data manipulation
- Implement data quality checks and validation
- Handle missing data gracefully with appropriate defaults
- Use type hints for better code documentation

### Function Design
- Keep functions focused on single responsibilities
- Use descriptive parameter names and docstrings
- Return structured data (tuples, dicts) for multiple values
- Implement proper input validation

```python
def buffett_style_filter(min_score=7):
    """
    Applies Warren Buffett style filtering with comprehensive analysis
    Returns a list of stocks that meet Buffett's criteria with their scores and analysis
    """
    # Implementation
```

## Configuration Management

### Constants Location
- Store configuration values in `fundamental_analysis/config.py`
- Include market data, filtering thresholds, and model parameters
- Use descriptive names for all configuration values

### Market Data
- Stock tickers use market suffixes: `.SS` (Shanghai), `.SZ` (Shenzhen), `.HK` (Hong Kong)
- Generator functions create market-specific ticker lists
- Combined lists store target stocks with Piotroski scores

## Testing Guidelines

### Test Structure
- Use `unittest` framework for test organization
- Create separate test classes for different components
- Include both unit tests and integration tests
- Mock external API calls (yfinance) for reliable testing

### Test Coverage
- Test initialization and configuration
- Validate data processing logic
- Include error handling scenarios
- Performance benchmarking for critical functions

### Test Data
- Use realistic but minimal test datasets
- Mock Yahoo Finance API responses
- Test edge cases and boundary conditions

## Performance Considerations

### API Rate Limiting
- Include `time.sleep(1)` between API calls to respect rate limits
- Implement retry logic for network failures
- Cache frequently accessed data when possible

### Data Processing
- Use vectorized operations with pandas/numpy
- Avoid nested loops for large datasets
- Implement efficient data storage with pickle/SQL

## Security Best Practices

- Never commit API keys or sensitive credentials
- Use environment variables for configuration secrets
- Validate all external data inputs
- Implement proper error handling to prevent information leakage

## Development Workflow

1. **Feature Development**: Create new functions in appropriate modules
2. **Testing**: Add corresponding unit tests
3. **Integration**: Update pipeline scripts to use new functionality
4. **Documentation**: Update docstrings and comments
5. **Quality Check**: Run linting and type checking tools

## Common Patterns

### Stock Analysis Pattern
```python
stock = Stock_Info(ticker)
try:
    result = stock.analysis_method()
    if result[0]:  # Success condition
        # Process successful result
except Exception as e:
    # Handle failure gracefully
```

### Data Pipeline Pattern
```python
# Get data
data = get_data(target_list)

# Create database connection
engine = create_engine("database_name")

# Store data
TOSQL(data, engine)
```

### ML Training Pattern
```python
# Prepare features and targets
X = data[feature_columns]
y = data[target_column]

# Train model
model = XGBoostClassifier()
model.fit(X, y)

# Evaluate feature importance
importance = model.feature_importances_
```

## Dependencies

### Core Libraries
- `yfinance`: Market data retrieval
- `pandas`: Data manipulation and analysis  
- `numpy`: Numerical computing
- `xgboost`: Machine learning models
- `sqlalchemy`: Database operations

### Analysis Libraries
- `pandas-ta`: Technical analysis indicators
- `talib`: Advanced technical analysis
- `matplotlib`/`seaborn`: Data visualization

## Important Notes

- This is an educational system - emphasize risk management in all implementations
- Market data requires careful handling of missing values and outliers
- Backtesting should account for transaction costs and slippage
- All trading strategies require thorough validation before deployment

## File Naming

- Use descriptive names with underscores: `run_filters.py`, `stock_info.py`
- Tutorial files include version numbers: `alpha_forest_v2.0.py`
- Test files prefix with `test_`: `test_sotp_valuation.py`

## Git Workflow

- Use feature branches for new developments
- Commit messages should follow conventional commit format
- Include test updates with feature changes
- Document breaking changes in commit messages