@echo off
REM Alpha Forest MVP - Quick Start Script
REM 快速启动脚本

echo ========================================
echo Alpha Forest MVP - Quick Start
echo ========================================

REM Set Python path
set PYTHONPATH=%~dp0..;%PYTHONPATH%

echo.
echo Running MVP tests...
python -c "
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath('.'))))

import numpy as np

# Test imports
print('Testing imports...')
from data_pipeline.weekly_features import WeeklyFeatureEngine
print('OK: WeeklyFeatureEngine')
from models.regime_hmm_week import RegimeHMMWeek
print('OK: RegimeHMMWeek')
from fusion.regime_integrator import RegimeIntegrator
print('OK: RegimeIntegrator')
from backtest.week_walk_forward import BacktesterWeekWise
print('OK: BacktesterWeekWise')

print('\nTesting basic functionality...')

# Test HMM
np.random.seed(42)
obs = np.random.randn(50, 8)
hmm = RegimeHMMWeek(n_states=3, obs_dim=8)
hmm.fit(obs)
probs = hmm.predict_proba(obs[-2:])
print(f'HMM probs shape: {probs.shape}')

# Test Integrator
integrator = RegimeIntegrator()
posteriors = np.array([0.5, 0.3, 0.2])
weights = integrator.map_posteriors_to_weights(posteriors)
print(f'Weights: fundamental={weights[\"fundamental\"]:.2f}, technical={weights[\"technical\"]:.2f}')

# Test Backtester
assets = ['AAPL', 'MSFT', 'GOOGL']
observations = np.random.randn(80, 12)

backtester = BacktesterWeekWise(
    assets=assets,
    feature_engine=WeeklyFeatureEngine(),
    regime_model=RegimeHMMWeek(n_states=3),
    regime_integrator=RegimeIntegrator(),
    train_weeks=20,
    test_weeks=10
)

print('\nBacktest configuration OK!')
print('\nAll tests passed!')
"

echo.
echo ========================================
echo MVP modules ready!
echo ========================================
echo.
echo Documentation: mvp_docs\
echo Config: mvp_code\config\
echo Tests: mvp_code\tests\

pause
