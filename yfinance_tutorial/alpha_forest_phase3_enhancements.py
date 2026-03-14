"""
Phase 3 Advanced Enhancements for Alpha Forest
==============================================
Professional Quantitative Analysis Framework implementing:
1. Parameter Backtesting Framework
2. Machine Learning Parameter Optimization
3. Market Sentiment Adjustment Factor
4. Parameter Sensitivity Analysis

Author: Alpha Forest Quant Team
Date: 2026-02-10
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional, Tuple, Callable
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
from scipy import stats
from scipy.optimize import minimize, differential_evolution
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import hashlib
import pickle
import copy

warnings.filterwarnings('ignore')


# ============================================
# SECTION 1: CONFIGURATION & PARAMETER DEFINITIONS
# ============================================

@dataclass
class BacktestConfig:
    """回测框架配置"""
    start_date: str = "2020-01-01"
    end_date: str = "2025-12-31"
    initial_capital: float = 1000000.0
    transaction_cost: float = 0.001  # 0.1% 交易成本
    slippage: float = 0.0005  # 0.05% 滑点
    rebalance_frequency: str = "monthly"  # daily, weekly, monthly, quarterly
    benchmark_symbol: str = "SPY"
    risk_free_rate: float = 0.02
    output_dir: str = "./backtest_results"


@dataclass
class MLOptimizationConfig:
    """机器学习优化配置"""
    optimization_method: str = "bayesian"  # bayesian, genetic, differential_evolution
    n_iterations: int = 100
    n_random_starts: int = 20
    cv_folds: int = 5
    scoring_metric: str = "sharpe"  # sharpe, sortino, calmar, total_return
    convergence_threshold: float = 1e-6
    parallel_jobs: int = -1
    random_state: int = 42


@dataclass
class SentimentConfig:
    """市场情绪配置"""
    data_sources: List[str] = field(default_factory=lambda: [
        "alpha_vantage", "twitter", "news_sentiment", "options_sentiment", "fund_flow"
    ])
    lookback_periods: List[int] = field(default_factory=lambda: [5, 10, 20, 60])
    aggregation_method: str = "weighted"  # equal, weighted, vol_weighted
    decay_factor: float = 0.9
    sentiment_threshold: float = 0.0  # 情绪阈值，超过此值转为多头
    max_sentiment_impact: float = 0.3  # 最大情绪影响幅度


@dataclass
class SensitivityConfig:
    """敏感性分析配置"""
    parameter_ranges: Dict[str, Tuple[float, float]] = None
    n_scenarios: int = 100
    sensitivity_methods: List[str] = field(default_factory=lambda: [
        "monte_carlo", "sobol", "fast", "pawn"
    ])
    confidence_level: float = 0.95
    output_format: str = "detailed"  # summary, detailed, visualization


# ============================================
# SECTION 2: PARAMETER BACKTESTING FRAMEWORK
# ============================================

class ParameterSpace:
    """参数空间定义与管理"""
    
    def __init__(self):
        self.parameters = {}
        self.constraints = []
        self.discrete_params = {}
        
    def add_parameter(self, name: str, min_val: float, max_val: float, 
                      default: float = None, param_type: str = "continuous"):
        """
        添加参数到参数空间
        
        Args:
            name: 参数名称
            min_val: 最小值
            max_val: 最大值
            default: 默认值
            param_type: 参数类型 (continuous, discrete, categorical)
        """
        self.parameters[name] = {
            'min': min_val,
            'max': max_val,
            'default': default or (min_val + max_val) / 2,
            'type': param_type
        }
    
    def add_discrete_parameter(self, name: str, values: List[Any], default: Any = None):
        """添加离散参数"""
        self.discrete_params[name] = {
            'values': values,
            'default': default or values[0]
        }
        self.parameters[name] = {
            'min': 0,
            'max': len(values) - 1,
            'default': 0 if default is None else values.index(default),
            'type': 'discrete'
        }
    
    def get_bounds(self) -> List[Tuple[float, float]]:
        """获取参数边界"""
        bounds = []
        for name in sorted(self.parameters.keys()):
            param = self.parameters[name]
            bounds.append((param['min'], param['max']))
        return bounds
    
    def get_param_names(self) -> List[str]:
        """获取参数名称列表"""
        return list(self.parameters.keys())
    
    def sample(self, n_samples: int, method: str = "lhs") -> pd.DataFrame:
        """
        采样参数组合
        
        Args:
            n_samples: 采样数量
            method: 采样方法 (lhs, random, sobol)
        
        Returns:
            参数组合DataFrame
        """
        if method == "random":
            return self._random_sample(n_samples)
        elif method == "lhs":
            return self._lhs_sample(n_samples)
        elif method == "sobol":
            return self._sobol_sample(n_samples)
        else:
            return self._random_sample(n_samples)
    
    def _random_sample(self, n_samples: int) -> pd.DataFrame:
        """随机采样"""
        samples = {}
        for name, param in self.parameters.items():
            if param['type'] == 'discrete':
                samples[name] = np.random.choice(
                    self.discrete_params[name]['values'], n_samples
                )
            else:
                samples[name] = np.random.uniform(
                    param['min'], param['max'], n_samples
                )
        return pd.DataFrame(samples)
    
    def _lhs_sample(self, n_samples: int) -> pd.DataFrame:
        """拉丁超立方采样"""
        n_params = len(self.parameters)
        samples = np.zeros((n_samples, n_params))
        
        for i, (name, param) in enumerate(sorted(self.parameters.items())):
            if param['type'] == 'discrete':
                # 对离散参数使用随机采样
                samples[:, i] = np.random.uniform(param['min'], param['max'], n_samples)
            else:
                # 拉丁超立方采样
                points = (np.arange(n_samples) + np.random.rand(n_samples)) / n_samples
                np.random.shuffle(points)
                samples[:, i] = param['min'] + points * (param['max'] - param['min'])
        
        param_names = sorted(self.parameters.keys())
        return pd.DataFrame(samples, columns=param_names)
    
    def _sobol_sample(self, n_samples: int) -> pd.DataFrame:
        """Sobol序列采样"""
        try:
            from scipy.stats import qmc
            sampler = qmc.Sobol(d=len(self.parameters), scramble=True)
            samples = sampler.random_base2(int(np.ceil(np.log2(n_samples))))
            samples = samples[:n_samples]
            
            param_names = sorted(self.parameters.keys())
            scaled_samples = np.zeros_like(samples)
            
            for i, name in enumerate(param_names):
                param = self.parameters[name]
                scaled_samples[:, i] = param['min'] + samples[:, i] * (param['max'] - param['min'])
            
            return pd.DataFrame(scaled_samples, columns=param_names)
        except ImportError:
            return self._lhs_sample(n_samples)


class BacktestEngine:
    """回测引擎"""
    
    def __init__(self, config: BacktestConfig = None):
        self.config = config or BacktestConfig()
        self.results = None
        self.trades = []
        self.equity_curve = None
        
    def run_backtest(self, strategy_func: Callable, param_combinations: pd.DataFrame,
                     price_data: pd.DataFrame) -> Dict[str, Any]:
        """
        运行回测
        
        Args:
            strategy_func: 策略函数，接受参数组合和价格数据，返回交易信号
            param_combinations: 参数组合DataFrame
            price_data: 价格数据
        
        Returns:
            回测结果
        """
        results = []
        
        for idx, params in param_combinations.iterrows():
            try:
                # 运行单次回测
                result = self._single_backtest(strategy_func, params.to_dict(), price_data)
                result['params'] = params.to_dict()
                results.append(result)
            except Exception as e:
                print(f"回测失败 (参数组合 {idx}): {e}")
                continue
        
        # 汇总结果
        self.results = pd.DataFrame(results)
        return self._summarize_results()
    
    def _single_backtest(self, strategy_func: Callable, params: Dict, 
                         price_data: pd.DataFrame) -> Dict[str, Any]:
        """运行单次回测"""
        # 生成交易信号
        signals = strategy_func(params, price_data)
        
        # 模拟交易
        equity = self._simulate_trading(signals, price_data)
        
        # 计算绩效指标
        performance = self._calculate_performance(equity)
        
        return performance
    
    def _simulate_trading(self, signals: pd.Series, price_data: pd.DataFrame) -> pd.Series:
        """模拟交易"""
        equity = pd.Series(index=price_data.index, data=float(self.config.initial_capital), dtype=float)
        position = 0
        
        for i in range(1, len(price_data)):
            date = price_data.index[i]
            price = price_data['close'].iloc[i]
            
            # 执行交易
            if date in signals.index:
                target_position = signals.loc[date]
                if target_position != position:
                    # 计算交易成本
                    trade_value = abs(target_position - position) * price
                    cost = trade_value * self.config.transaction_cost
                    price_impact = price * abs(target_position - position) * self.config.slippage
                    equity.iloc[i] = equity.iloc[i-1] - cost - price_impact
                    position = target_position
            
            # 更新权益
            equity.iloc[i] = equity.iloc[i] * (1 + position * (price / price_data['close'].iloc[i-1] - 1))
        
        return equity
    
    def _calculate_performance(self, equity: pd.Series) -> Dict[str, Any]:
        """计算绩效指标"""
        returns = equity.pct_change().dropna()
        
        # 基本指标
        total_return = (equity.iloc[-1] / equity.iloc[0]) - 1
        annual_return = (1 + total_return) ** (252 / len(equity)) - 1
        volatility = returns.std() * np.sqrt(252)
        
        # 风险调整指标
        sharpe = (annual_return - self.config.risk_free_rate) / volatility if volatility > 0 else 0
        sortino = (annual_return - self.config.risk_free_rate) / (
            returns[returns < 0].std() * np.sqrt(252)
        ) if len(returns[returns < 0]) > 0 else 0
        
        # 最大回撤
        cumulative = (1 + returns).cumprod()
        rolling_max = cumulative.expanding().max()
        drawdown = (cumulative - rolling_max) / rolling_max
        max_drawdown = abs(drawdown.min())
        
        # 卡尔马比率
        calmar = annual_return / max_drawdown if max_drawdown > 0 else 0
        
        # 胜率
        positive_returns = returns[returns > 0]
        win_rate = len(positive_returns) / len(returns) if len(returns) > 0 else 0
        
        return {
            'total_return': total_return,
            'annual_return': annual_return,
            'volatility': volatility,
            'sharpe_ratio': sharpe,
            'sortino_ratio': sortino,
            'max_drawdown': max_drawdown,
            'calmar_ratio': calmar,
            'win_rate': win_rate,
            'n_trades': len(self.trades)
        }
    
    def _summarize_results(self) -> Dict[str, Any]:
        """汇总结果"""
        if self.results.empty:
            return {'error': '无回测结果'}
        
        summary = {
            'n_experiments': len(self.results),
            'best_by_sharpe': self.results.loc[self.results['sharpe_ratio'].idxmax()],
            'best_by_return': self.results.loc[self.results['total_return'].idxmax()],
            'best_by_calmar': self.results.loc[self.results['calmar_ratio'].idxmax()],
            'statistics': {
                'sharpe_mean': self.results['sharpe_ratio'].mean(),
                'sharpe_std': self.results['sharpe_ratio'].std(),
                'return_mean': self.results['total_return'].mean(),
                'return_std': self.results['total_return'].std(),
                'win_rate_mean': self.results['win_rate'].mean()
            },
            'top_10_strategies': self.results.nlargest(10, 'sharpe_ratio')
        }
        
        return summary


# ============================================
# SECTION 3: MACHINE LEARNING PARAMETER OPTIMIZATION
# ============================================

class MLParameterOptimizer:
    """机器学习参数优化器"""
    
    def __init__(self, config: MLOptimizationConfig = None):
        self.config = config or MLOptimizationConfig()
        self.optimal_params = None
        self.optimization_history = []
        self.surrogate_model = None
        self.scaler = StandardScaler()
        
    def optimize(self, objective_func: Callable, param_space: ParameterSpace,
                historical_data: pd.DataFrame = None) -> Dict[str, Any]:
        """
        运行参数优化
        
        Args:
            objective_func: 目标函数
            param_space: 参数空间
            historical_data: 历史数据
        
        Returns:
            优化结果
        """
        if self.config.optimization_method == "bayesian":
            return self._bayesian_optimization(objective_func, param_space, historical_data)
        elif self.config.optimization_method == "genetic":
            return self._genetic_optimization(objective_func, param_space)
        elif self.config.optimization_method == "differential_evolution":
            return self._de_optimization(objective_func, param_space)
        else:
            return self._bayesian_optimization(objective_func, param_space, historical_data)
    
    def _bayesian_optimization(self, objective_func: Callable, 
                               param_space: ParameterSpace,
                               historical_data: pd.DataFrame = None) -> Dict[str, Any]:
        """
        贝叶斯优化
        """
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import Matern, ConstantKernel
        
        param_names = param_space.get_param_names()
        bounds = param_space.get_bounds()
        
        # 初始化
        X_evaluated = []
        y_evaluated = []
        
        # 随机初始点
        n_initial = min(self.config.n_random_starts, self.config.n_iterations // 4)
        initial_samples = param_space.sample(n_initial, "lhs")
        
        for idx, params in initial_samples.iterrows():
            x = params.values
            try:
                y = objective_func(x)
            except Exception as e:
                y = -999999  # 失败时返回极差值
            X_evaluated.append(x)
            y_evaluated.append(y)
        
        # 构建高斯过程模型
        kernel = ConstantKernel(1.0) * Matern(length_scale=1.0, nu=2.5)
        gp = GaussianProcessRegressor(kernel=kernel, alpha=1e-6, random_state=42)
        
        best_y = max(y_evaluated)
        best_x = X_evaluated[np.argmax(y_evaluated)]
        
        # 迭代优化
        for iteration in range(self.config.n_iterations - n_initial):
            # 拟合GP模型
            X_train = np.array(X_evaluated)
            y_train = np.array(y_evaluated)
            gp.fit(X_train, y_train)
            
            # 采集函数 (Expected Improvement)
            def acquisition(x_new):
                x_new = np.array(x_new).reshape(1, -1)
                mu, sigma = gp.predict(x_new, return_std=True)
                mu = mu[0]
                sigma = sigma[0] if hasattr(sigma, '__len__') else sigma
                
                # 计算EI
                z = (mu - best_y) / sigma if sigma > 0 else 0
                ei = (mu - best_y) * stats.norm.cdf(z) + sigma * stats.norm.pdf(z)
                
                # 添加探索项
                ei += 1e-6
                
                return -ei  # 最小化采集函数
            
            # 优化采集函数
            x_try = None
            best_acq = float('inf')
            
            for _ in range(10):  # 多次尝试
                x_candidate = np.array([
                    np.random.uniform(b[0], b[1]) for b in bounds
                ])
                try:
                    acq_val = acquisition(x_candidate)
                    if acq_val < best_acq:
                        best_acq = acq_val
                        x_try = x_candidate
                except:
                    continue
            
            if x_try is None:
                x_try = np.array([np.random.uniform(b[0], b[1]) for b in bounds])
            
            # 评估目标函数
            try:
                y_try = objective_func(x_try)
            except:
                y_try = -999999
            
            X_evaluated.append(x_try)
            y_evaluated.append(y_try)
            
            # 更新最优解
            if y_try > best_y:
                best_y = y_try
                best_x = x_try
            
            self.optimization_history.append({
                'iteration': iteration,
                'best_y': best_y,
                'x': x_try.tolist(),
                'y': y_try
            })
            
            print(f"  贝叶斯优化迭代 {iteration + 1}/{self.config.n_iterations}: "
                  f"最优值={best_y:.4f}")
        
        # 构建替代模型
        X_train = np.array(X_evaluated)
        y_train = np.array(y_evaluated)
        self.surrogate_model = GradientBoostingRegressor(n_estimators=50, random_state=42)
        self.surrogate_model.fit(X_train, y_train)
        
        # 返回结果
        self.optimal_params = dict(zip(param_names, best_x))
        
        return {
            'optimal_params': self.optimal_params,
            'optimal_value': best_y,
            'optimization_history': self.optimization_history,
            'n_evaluations': len(X_evaluated),
            'surrogate_model_score': self.surrogate_model.score(X_train, y_train)
        }
    
    def _genetic_optimization(self, objective_func: Callable,
                              param_space: ParameterSpace) -> Dict[str, Any]:
        """遗传算法优化"""
        param_names = param_space.get_param_names()
        bounds = param_space.get_bounds()
        
        # 遗传算法参数
        population_size = 50
        n_generations = self.config.n_iterations // population_size
        crossover_rate = 0.8
        mutation_rate = 0.1
        
        # 初始化种群
        population = param_space.sample(population_size, "lhs")
        
        best_fitness = -float('inf')
        best_individual = None
        history = []
        
        for generation in range(n_generations):
            # 评估适应度
            fitness = []
            for idx, individual in population.iterrows():
                try:
                    f = objective_func(individual.values)
                except:
                    f = -999999
                fitness.append(f)
                if f > best_fitness:
                    best_fitness = f
                    best_individual = individual.copy()
            
            # 选择 (锦标赛选择)
            selected = self._tournament_selection(population, fitness, population_size // 2)
            
            # 交叉
            offspring = []
            for i in range(0, len(selected), 2):
                if i + 1 < len(selected):
                    child1, child2 = self._crossover(
                        selected.iloc[i], selected.iloc[i + 1], crossover_rate
                    )
                    offspring.append(child1)
                    offspring.append(child2)
            
            # 变异
            for i in range(len(offspring)):
                offspring[i] = self._mutate(offspring[i], bounds, mutation_rate)
            
            # 更新种群
            population = pd.DataFrame(offspring)
            
            history.append({
                'generation': generation,
                'best_fitness': best_fitness,
                'mean_fitness': np.mean(fitness)
            })
            
            print(f"  遗传算法第 {generation + 1}/{n_generations} 代: "
                  f"最优适应度={best_fitness:.4f}")
        
        self.optimal_params = best_individual.to_dict() if best_individual else None
        
        return {
            'optimal_params': self.optimal_params,
            'optimal_value': best_fitness,
            'optimization_history': history
        }
    
    def _de_optimization(self, objective_func: Callable,
                        param_space: ParameterSpace) -> Dict[str, Any]:
        """差分进化优化"""
        param_names = param_space.get_param_names()
        bounds = param_space.get_bounds()
        
        def objective(x):
            try:
                return objective_func(x)
            except:
                return -999999
        
        result = differential_evolution(
            objective,
            bounds,
            maxiter=self.config.n_iterations,
            seed=self.config.random_state,
            polish=True
        )
        
        self.optimal_params = dict(zip(param_names, result.x))
        
        return {
            'optimal_params': self.optimal_params,
            'optimal_value': -result.fun if result.fun < 0 else result.fun,
            'n_iterations': result.nit,
            'converged': result.success
        }
    
    def _tournament_selection(self, population: pd.DataFrame, 
                             fitness: List[float],
                             tournament_size: int) -> pd.DataFrame:
        """锦标赛选择"""
        selected = []
        for _ in range(len(population)):
            candidates_idx = np.random.choice(len(population), tournament_size, replace=False)
            best_idx = candidates_idx[np.argmax([fitness[i] for i in candidates_idx])]
            selected.append(population.iloc[best_idx].copy())
        
        return pd.DataFrame(selected)
    
    def _crossover(self, parent1: pd.Series, parent2: pd.Series, 
                  rate: float) -> Tuple[pd.Series, pd.Series]:
        """交叉操作"""
        child1, child2 = parent1.copy(), parent2.copy()
        
        for col in parent1.index:
            if np.random.rand() < rate:
                child1[col], child2[col] = child2[col], child1[col]
        
        return child1, child2
    
    def _mutate(self, individual: pd.Series, bounds: List[Tuple[float, float]],
               rate: float) -> pd.Series:
        """变异操作"""
        mutated = individual.copy()
        
        for i, col in enumerate(individual.index):
            if np.random.rand() < rate:
                low, high = bounds[i]
                mutated[col] = np.random.uniform(low, high)
        
        return mutated
    
    def analyze_parameter_importance(self, n_samples: int = 1000) -> Dict[str, float]:
        """分析参数重要性"""
        if self.surrogate_model is None:
            return {'error': '无可用替代模型'}
        
        # 生成样本
        importance_scores = {}
        
        for feature_idx in range(self.surrogate_model.n_features_in_):
            # 置换重要性
            X_permuted = self.surrogate_model.X_train_.copy()
            original_scores = self.surrogate_model.predict(X_permuted)
            
            # 置换特征
            np.random.shuffle(X_permuted[:, feature_idx])
            permuted_scores = self.surrogate_model.predict(X_permuted)
            
            # 计算重要性
            importance = np.mean(np.abs(original_scores - permuted_scores))
            importance_scores[f"param_{feature_idx}"] = importance
        
        return importance_scores


# ============================================
# SECTION 4: MARKET SENTIMENT ADJUSTMENT FACTOR
# ============================================

class SentimentAnalyzer:
    """市场情绪分析器"""
    
    def __init__(self, config: SentimentConfig = None):
        self.config = config or SentimentConfig()
        self.sentiment_history = {}
        self.weights = self._calculate_lookback_weights()
        
    def _calculate_lookback_weights(self) -> Dict[int, float]:
        """计算回看周期权重"""
        weights = {}
        total = sum([self.config.decay_factor ** i for i in range(max(self.config.lookback_periods))])
        
        for period in self.config.lookback_periods:
            weight = sum([self.config.decay_factor ** i for i in range(period)]) / total
            weights[period] = weight
        
        return weights
    
    def calculate_sentiment_score(self, symbol: str, 
                                  sentiment_data: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
        """
        计算综合情绪分数
        
        Args:
            symbol: 股票代码
            sentiment_data: 情绪数据字典，包含各数据源
        
        Returns:
            情绪分数
        """
        scores = {}
        
        # 1. Alpha Vantage情绪
        if "alpha_vantage" in sentiment_data:
            scores['alpha_vantage'] = self._calc_alpha_vantage_sentiment(
                sentiment_data["alpha_vantage"]
            )
        
        # 2. Twitter情绪
        if "twitter" in sentiment_data:
            scores['twitter'] = self._calc_social_media_sentiment(
                sentiment_data["twitter"]
            )
        
        # 3. 新闻情绪
        if "news_sentiment" in sentiment_data:
            scores['news'] = self._calc_news_sentiment(
                sentiment_data["news_sentiment"]
            )
        
        # 4. 期权情绪
        if "options_sentiment" in sentiment_data:
            scores['options'] = self._calc_options_sentiment(
                sentiment_data["options_sentiment"]
            )
        
        # 5. 资金流情绪
        if "fund_flow" in sentiment_data:
            scores['fund_flow'] = self._calc_fund_flow_sentiment(
                sentiment_data["fund_flow"]
            )
        
        # 综合评分
        composite_score = self._aggregate_sentiment(scores)
        
        # 记录历史
        self.sentiment_history[symbol] = {
            'timestamp': datetime.now(),
            'composite_score': composite_score,
            'component_scores': scores
        }
        
        return {
            'symbol': symbol,
            'composite_score': composite_score,
            'component_scores': scores,
            'sentiment_label': self._get_sentiment_label(composite_score),
            'confidence': self._calculate_confidence(scores)
        }
    
    def _calc_alpha_vantage_sentiment(self, data: pd.DataFrame) -> float:
        """计算Alpha Vantage情绪"""
        if data.empty:
            return 0.0
        
        # 计算情感得分 (-1 到 1)
        sentiment = data['sentiment_score'].mean() if 'sentiment_score' in data.columns else 0
        
        # 添加时间衰减
        recent_sentiment = data.tail(20)['sentiment_score'].mean() if 'sentiment_score' in data.columns else 0
        
        return (sentiment + recent_sentiment) / 2
    
    def _calc_social_media_sentiment(self, data: pd.DataFrame) -> float:
        """计算社交媒体情绪"""
        if data.empty:
            return 0.0
        
        # 加权平均（最近的数据权重更高）
        weights = np.exp(-np.arange(len(data)) * 0.1)
        weights = weights / weights.sum()
        
        if 'sentiment' in data.columns:
            sentiment = np.average(data['sentiment'].values, weights=weights)
            volume_factor = np.log1p(data['volume'].iloc[-20:].mean()) / 20
            return sentiment * (1 + volume_factor)
        
        return 0.0
    
    def _calc_news_sentiment(self, data: pd.DataFrame) -> float:
        """计算新闻情绪"""
        if data.empty:
            return 0.0
        
        # 计算新闻情感得分
        if 'sentiment' in data.columns:
            sentiment = data['sentiment'].mean()
            relevance = data['relevance'].mean() if 'relevance' in data.columns else 1.0
            
            # 负面新闻权重更高
            negative_weight = len(data[data['sentiment'] < 0]) / len(data)
            adjusted_sentiment = sentiment * (1 + negative_weight * 0.3)
            
            return adjusted_sentiment * relevance
        
        return 0.0
    
    def _calc_options_sentiment(self, data: pd.DataFrame) -> float:
        """计算期权情绪"""
        if data.empty:
            return 0.0
        
        # 计算Put/Call比率
        put_volume = data['put_volume'].sum() if 'put_volume' in data.columns else 0
        call_volume = data['call_volume'].sum() if 'call_volume' in data.columns else 0
        
        if call_volume > 0:
            put_call_ratio = put_volume / call_volume
            # P/C < 1 表示看涨
            sentiment = 1 - put_call_ratio
        else:
            sentiment = 0.0
        
        # 添加波动率偏斜信息
        if 'iv_rank' in data.columns:
            sentiment *= (1 + data['iv_rank'].iloc[-1] / 100)
        
        return np.clip(sentiment, -1, 1)
    
    def _calc_fund_flow_sentiment(self, data: pd.DataFrame) -> float:
        """计算资金流情绪"""
        if data.empty:
            return 0.0
        
        # 计算资金流入/流出
        inflow = data['inflow'].sum() if 'inflow' in data.columns else 0
        outflow = data['outflow'].sum() if 'outflow' in data.columns else 0
        
        if inflow + outflow > 0:
            net_flow = (inflow - outflow) / (inflow + outflow)
        else:
            net_flow = 0.0
        
        # 机构持仓变化
        if 'institutional_holdings_change' in data.columns:
            holdings_change = data['institutional_holdings_change'].mean()
            net_flow = (net_flow + holdings_change) / 2
        
        return np.clip(net_flow, -1, 1)
    
    def _aggregate_sentiment(self, scores: Dict[str, float]) -> float:
        """聚合情绪分数"""
        valid_scores = {k: v for k, v in scores.items() if v != 0}
        
        if not valid_scores:
            return 0.0
        
        if self.config.aggregation_method == "equal":
            return np.mean(list(valid_scores.values()))
        elif self.config.aggregation_method == "weighted":
            # 基于数据源可靠性加权
            weights = {
                'alpha_vantage': 0.25,
                'twitter': 0.15,
                'news': 0.20,
                'options': 0.25,
                'fund_flow': 0.15
            }
            total_weight = sum([weights.get(k, 0.1) for k in valid_scores.keys()])
            weighted_sum = sum([scores[k] * weights.get(k, 0.1) for k in valid_scores.keys()])
            return weighted_sum / total_weight
        elif self.config.aggregation_method == "vol_weighted":
            # 基于波动率加权（低波动时权重更高）
            vol = np.mean([abs(v) for v in valid_scores.values()])
            weighted_sum = sum([v / (1 + vol) for v in valid_scores.values()])
            return weighted_sum / len(valid_scores)
        else:
            return np.mean(list(valid_scores.values()))
    
    def _get_sentiment_label(self, score: float) -> str:
        """获取情绪标签"""
        if score > 0.3:
            return "强烈看涨"
        elif score > 0.1:
            return "看涨"
        elif score > -0.1:
            return "中性"
        elif score > -0.3:
            return "看跌"
        else:
            return "强烈看跌"
    
    def _calculate_confidence(self, scores: Dict[str, float]) -> float:
        """计算置信度"""
        valid_scores = [abs(v) for v in scores.values() if v != 0]
        
        if len(valid_scores) == 0:
            return 0.0
        
        # 基于共识度和数据量计算置信度
        consensus = 1 - np.std(valid_scores) if len(valid_scores) > 1 else 0.5
        data_coverage = len(valid_scores) / len(scores)
        
        return np.clip(consensus * 0.6 + data_coverage * 0.4, 0, 1)
    
    def apply_sentiment_adjustment(self, base_value: float, 
                                   sentiment_score: float,
                                   volatility: float = 0.2) -> float:
        """
        应用情绪调整因子
        
        Args:
            base_value: 基础估值
            sentiment_score: 情绪分数
            volatility: 市场波动率
        
        Returns:
            调整后的估值
        """
        # 计算调整因子
        impact = sentiment_score * self.config.max_sentiment_impact
        
        # 波动率调节：高波动时情绪影响更大
        vol_adjustment = 1 + (volatility - 0.2) * 0.5
        impact *= vol_adjustment
        
        # 应用调整
        adjusted_value = base_value * (1 + impact)
        
        return adjusted_value


class SentimentAdjustedValuation:
    """情绪调整估值模型"""
    
    def __init__(self, sentiment_config: SentimentConfig = None):
        self.sentiment_analyzer = SentimentAnalyzer(sentiment_config)
        
    def calculate_adjusted_iv(self, base_iv: float, sentiment_data: Dict[str, pd.DataFrame],
                             symbol: str = "", market_volatility: float = 0.2) -> Dict[str, Any]:
        """
        计算情绪调整后的内在价值
        
        Returns:
            调整后的IV及详细信息
        """
        # 计算情绪分数
        sentiment_result = self.sentiment_analyzer.calculate_sentiment_score(
            symbol, sentiment_data
        )
        
        # 应用调整
        adjusted_iv = self.sentiment_analyzer.apply_sentiment_adjustment(
            base_iv,
            sentiment_result['composite_score'],
            market_volatility
        )
        
        # 计算调整幅度
        adjustment_pct = (adjusted_iv - base_iv) / base_iv if base_iv > 0 else 0
        
        return {
            'symbol': symbol,
            'base_iv': base_iv,
            'adjusted_iv': adjusted_iv,
            'adjustment_pct': adjustment_pct,
            'sentiment_score': sentiment_result['composite_score'],
            'sentiment_label': sentiment_result['sentiment_label'],
            'confidence': sentiment_result['confidence'],
            'component_sentiments': sentiment_result['component_scores']
        }


# ============================================
# SECTION 5: PARAMETER SENSITIVITY ANALYSIS
# ============================================

class SensitivityAnalyzer:
    """参数敏感性分析器"""
    
    def __init__(self, config: SensitivityConfig = None):
        self.config = config or SensitivityConfig()
        self.results = {}
        
    def analyze(self, model_func: Callable, param_space: ParameterSpace,
                base_params: Dict[str, float] = None) -> Dict[str, Any]:
        """
        运行敏感性分析
        
        Args:
            model_func: 模型函数
            param_space: 参数空间
            base_params: 基础参数
        
        Returns:
            敏感性分析结果
        """
        results = {}
        
        for method in self.config.sensitivity_methods:
            if method == "monte_carlo":
                results[method] = self._monte_carlo_analysis(model_func, param_space, base_params)
            elif method == "sobol":
                results[method] = self._sobol_analysis(model_func, param_space)
            elif method == "fast":
                results[method] = self._fast_analysis(model_func, param_space)
            elif method == "pawn":
                results[method] = self._pawn_analysis(model_func, param_space)
        
        self.results = results
        return self._summarize_sensitivity(results)
    
    def _monte_carlo_analysis(self, model_func: Callable,
                              param_space: ParameterSpace,
                              base_params: Dict[str, float] = None) -> Dict[str, Any]:
        """蒙特卡洛敏感性分析"""
        n_samples = self.config.n_scenarios
        param_names = param_space.get_param_names()
        
        # 采样
        samples = param_space.sample(n_samples, "lhs")
        
        # 评估模型
        outputs = []
        for idx, params in samples.iterrows():
            try:
                y = model_func(params.values)
            except:
                y = 0
            outputs.append(y)
        
        outputs = np.array(outputs)
        
        # 计算敏感性指标
        sensitivity = {}
        
        # 标准化参数范围
        param_ranges = {name: param_space.parameters[name]['max'] - param_space.parameters[name]['min'] 
                       for name in param_names}
        
        for i, name in enumerate(param_names):
            # 回归系数（标准化）
            X = samples[name].values
            X_norm = (X - X.mean()) / X.std() if X.std() > 0 else X
            linreg_result = stats.linregress(X_norm, outputs)
            coef = linreg_result.slope
            
            # 相关性
            corr, p_value = stats.pearsonr(X, outputs)
            
            # 贡献度
            contribution = coef * param_ranges[name] if coef else 0
            
            sensitivity[name] = {
                'regression_coefficient': coef,
                'correlation': corr,
                'p_value': p_value,
                'contribution': contribution,
                'importance_rank': 0  # 待计算
            }
        
        # 计算排名
        sorted_names = sorted(sensitivity.keys(), 
                            key=lambda x: abs(sensitivity[x]['correlation']), 
                            reverse=True)
        for rank, name in enumerate(sorted_names, 1):
            sensitivity[name]['importance_rank'] = rank
        
        return {
            'method': 'monte_carlo',
            'n_samples': n_samples,
            'sensitivity': sensitivity,
            'output_statistics': {
                'mean': outputs.mean(),
                'std': outputs.std(),
                'min': outputs.min(),
                'max': outputs.max(),
                'ci_95': (np.percentile(outputs, 2.5), np.percentile(outputs, 97.5))
            }
        }
    
    def _sobol_analysis(self, model_func: Callable,
                        param_space: ParameterSpace) -> Dict[str, Any]:
        """Sobol敏感性分析"""
        try:
            from SALib.analyze import sobol as sobol_analyze
            
            param_names = param_space.get_param_names()
            
            # 定义问题
            problem = {
                'num_vars': len(param_names),
                'names': param_names,
                'bounds': param_space.get_bounds()
            }
            
            # 生成样本
            n_samples = 2 ** 10  # 1024
            X = param_space.sample(n_samples, "sobol")
            
            # 评估模型
            Y = []
            for idx, params in X.iterrows():
                try:
                    y = model_func(params.values)
                except:
                    y = 0
                Y.append(y)
            
            Y = np.array(Y)
            
            # 分析
            Si = sobol_analyze.analyze(problem, Y, print_to_console=False)
            
            # 整理结果
            sensitivity = {}
            for i, name in enumerate(param_names):
                sensitivity[name] = {
                    'S1': Si['S1'][i],
                    'S1_conf': Si['S1_conf'][i],
                    'ST': Si['ST'][i],
                    'ST_conf': Si['ST_conf'][i],
                    'S2': Si['S2'][i, :].tolist() if hasattr(Si, 'S2') else [],
                    'importance_rank': 0
                }
            
            # 计算排名
            sorted_names = sorted(sensitivity.keys(),
                                key=lambda x: abs(sensitivity[x]['S1']),
                                reverse=True)
            for rank, name in enumerate(sorted_names, 1):
                sensitivity[name]['importance_rank'] = rank
            
            return {
                'method': 'sobol',
                'n_samples': n_samples,
                'sensitivity': sensitivity,
                'conf_intervals': Si.get('conf', {})
            }
            
        except ImportError:
            return self._monte_carlo_analysis(model_func, param_space, None)
    
    def _fast_analysis(self, model_func: Callable,
                      param_space: ParameterSpace) -> Dict[str, Any]:
        """FAST敏感性分析"""
        try:
            from SALib.analyze import fast as fast_analyze
            
            param_names = param_space.get_param_names()
            
            problem = {
                'num_vars': len(param_names),
                'names': param_names,
                'bounds': param_space.get_bounds()
            }
            
            # 生成样本
            n_samples = 2 ** 10
            X = param_space.sample(n_samples, "lhs")
            
            Y = []
            for idx, params in X.iterrows():
                try:
                    y = model_func(params.values)
                except:
                    y = 0
                Y.append(y)
            
            Y = np.array(Y)
            
            Si = fast_analyze.analyze(problem, Y, print_to_console=False)
            
            sensitivity = {}
            for i, name in enumerate(param_names):
                sensitivity[name] = {
                    'S': Si['S'][i],
                    'S_conf': Si['S_conf'][i],
                    'importance_rank': 0
                }
            
            sorted_names = sorted(sensitivity.keys(),
                                key=lambda x: abs(sensitivity[x]['S']),
                                reverse=True)
            for rank, name in enumerate(sorted_names, 1):
                sensitivity[name]['importance_rank'] = rank
            
            return {
                'method': 'fast',
                'n_samples': n_samples,
                'sensitivity': sensitivity
            }
            
        except ImportError:
            return self._monte_carlo_analysis(model_func, param_space, None)
    
    def _pawn_analysis(self, model_func: Callable,
                      param_space: ParameterSpace) -> Dict[str, Any]:
        """PAWN敏感性分析"""
        param_names = param_space.get_param_names()
        
        # PAWN分析：使用无条件分布和条件分布的差异
        n_samples = self.config.n_scenarios
        outputs = []
        inputs = param_space.sample(n_samples, "lhs")
        
        for idx, params in inputs.iterrows():
            try:
                y = model_func(params.values)
            except:
                y = 0
            outputs.append(y)
        
        outputs = np.array(outputs)
        
        sensitivity = {}
        for name in param_names:
            # 计算KS统计量
            param_values = inputs[name].values
            
            # 分箱
            n_bins = 10
            param_bins = pd.qcut(param_values, n_bins, duplicates='drop')
            
            # 计算每箱的输出分布
            output_means = []
            for bin_val in param_bins.unique():
                mask = param_bins == bin_val
                output_means.append(outputs[mask].mean())
            
            # KS统计量
            if len(set(output_means)) > 1:
                ks_stat, _ = stats.kstest(output_means, 'uniform')
            else:
                ks_stat = 0
            
            sensitivity[name] = {
                'pawn_index': ks_stat,
                'importance_rank': 0
            }
        
        sorted_names = sorted(sensitivity.keys(),
                            key=lambda x: sensitivity[x]['pawn_index'],
                            reverse=True)
        for rank, name in enumerate(sorted_names, 1):
            sensitivity[name]['importance_rank'] = rank
        
        return {
            'method': 'pawn',
            'n_samples': n_samples,
            'sensitivity': sensitivity
        }
    
    def _summarize_sensitivity(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """汇总敏感性分析结果"""
        if not results:
            return {'error': '无可用结果'}
        
        # 综合排名
        all_sensitivities = {}
        for method, result in results.items():
            if 'sensitivity' in result:
                for param, metrics in result['sensitivity'].items():
                    if param not in all_sensitivities:
                        all_sensitivities[param] = {}
                    all_sensitivities[param][method] = metrics
        
        # 计算综合得分
        summary = {
            'methods_analyzed': list(results.keys()),
            'parameters': {},
            'key_findings': [],
            'recommendations': []
        }
        
        for param, method_results in all_sensitivities.items():
            scores = []
            for method, metrics in method_results.items():
                if 'correlation' in metrics:
                    scores.append(abs(metrics['correlation']))
                elif 'S1' in metrics:
                    scores.append(metrics['S1'])
                elif 'pawn_index' in metrics:
                    scores.append(metrics['pawn_index'])
            
            avg_score = np.mean(scores) if scores else 0
            
            summary['parameters'][param] = {
                'average_importance': avg_score,
                'method_details': method_results,
                'overall_rank': 0
            }
        
        # 综合排名
        sorted_params = sorted(summary['parameters'].keys(),
                             key=lambda x: summary['parameters'][x]['average_importance'],
                             reverse=True)
        for rank, param in enumerate(sorted_params, 1):
            summary['parameters'][param]['overall_rank'] = rank
        
        # 关键发现
        if sorted_params:
            summary['key_findings'] = [
                f"最重要参数: {sorted_params[0]} (重要性得分: {summary['parameters'][sorted_params[0]]['average_importance']:.4f})",
                f"次重要参数: {sorted_params[1] if len(sorted_params) > 1 else 'N/A'}",
                f"敏感度范围: {summary['parameters'][sorted_params[-1]]['average_importance']:.4f} - {summary['parameters'][sorted_params[0]]['average_importance']:.4f}"
            ]
            
            # 建议
            for param in sorted_params[:3]:
                score = summary['parameters'][param]['average_importance']
                if score > 0.5:
                    summary['recommendations'].append(
                        f"参数 '{param}' 高度敏感，建议精确校准"
                    )
                elif score > 0.2:
                    summary['recommendations'].append(
                        f"参数 '{param}' 中度敏感，建议适当关注"
                    )
        
        return summary


# ============================================
# SECTION 6: INTEGRATION WITH ALPHA FOREST
# ============================================

class Phase3Enhancer:
    """Phase 3增强器 - 将新功能集成到Alpha Forest"""
    
    def __init__(self):
        self.backtest_config = BacktestConfig()
        self.ml_config = MLOptimizationConfig()
        self.sentiment_config = SentimentConfig()
        self.sensitivity_config = SensitivityConfig()
        
        self.backtest_engine = BacktestEngine(self.backtest_config)
        self.ml_optimizer = MLParameterOptimizer(self.ml_config)
        self.sentiment_analyzer = SentimentAnalyzer(self.sentiment_config)
        self.sensitivity_analyzer = SensitivityAnalyzer(self.sensitivity_config)
    
    def create_parameter_space(self) -> ParameterSpace:
        """创建Alpha Forest参数空间"""
        space = ParameterSpace()
        
        # 估值参数
        space.add_parameter('discount_rate', 0.08, 0.20, 0.12)
        space.add_parameter('terminal_growth_rate', 0.01, 0.04, 0.025)
        space.add_parameter('growth_rate_multiplier', 0.5, 1.5, 1.0)
        
        # 风险参数
        space.add_parameter('risk_premium', 0.02, 0.08, 0.04)
        space.add_parameter('margin_of_safety', 0.10, 0.40, 0.25)
        
        # 行业参数
        space.add_discrete_parameter('valuation_scenario', 
                                     ['pessimistic', 'neutral', 'optimistic'], 'neutral')
        
        return space
    
    def optimize_alpha_forest_params(self, historical_data: pd.DataFrame,
                                     metric: str = 'sharpe_ratio') -> Dict[str, Any]:
        """
        优化Alpha Forest参数
        
        Args:
            historical_data: 历史数据
            metric: 优化指标
        
        Returns:
            最优参数
        """
        def objective(params):
            # 构建简化策略
            strategy_params = dict(zip(
                self.create_parameter_space().get_param_names(),
                params
            ))
            
            # 模拟策略表现
            performance = self._simulate_performance(strategy_params, historical_data)
            
            return -performance.get(metric, 0)  # 最小化
        
        param_space = self.create_parameter_space()
        
        result = self.ml_optimizer.optimize(objective, param_space, historical_data)
        
        return result
    
    def _simulate_performance(self, params: Dict, data: pd.DataFrame) -> Dict[str, float]:
        """模拟策略表现"""
        # 简化的表现模拟
        returns = data['close'].pct_change().dropna()
        
        # 根据参数调整收益率
        adj_returns = returns * (1 + params.get('growth_rate_multiplier', 1) - 1)
        
        annual_return = adj_returns.mean() * 252
        volatility = adj_returns.std() * np.sqrt(252)
        sharpe = (annual_return - 0.02) / volatility if volatility > 0 else 0
        max_dd = (adj_returns.cumsum().cummax() - adj_returns.cumsum()).max()
        
        return {
            'annual_return': annual_return,
            'volatility': volatility,
            'sharpe_ratio': sharpe,
            'max_drawdown': max_dd
        }
    
    def run_full_sensitivity_analysis(self, base_params: Dict) -> Dict[str, Any]:
        """运行完整的敏感性分析"""
        param_space = self.create_parameter_space()
        
        def model_func(params):
            # 使用参数计算一个综合得分
            params_dict = dict(zip(param_space.get_param_names(), params))
            params_dict.update(base_params)
            
            # 简化的组合得分
            score = (
                params_dict.get('discount_rate', 0.12) * 2 +
                params_dict.get('risk_premium', 0.04) * 3 +
                params_dict.get('margin_of_safety', 0.25) * 2 +
                (1 - params_dict.get('growth_rate_multiplier', 1)) * 5
            )
            
            return score
        
        return self.sensitivity_analyzer.analyze(model_func, param_space, base_params)
    
    def calculate_sentiment_adjusted_valuation(self, symbol: str, 
                                               base_iv: float,
                                               sentiment_data: Dict[str, pd.DataFrame] = None,
                                               market_volatility: float = 0.2) -> Dict[str, Any]:
        """计算情绪调整估值"""
        if sentiment_data is None:
            sentiment_data = {}
        
        adjuster = SentimentAdjustedValuation(self.sentiment_config)
        
        return adjuster.calculate_adjusted_iv(
            base_iv=base_iv,
            sentiment_data=sentiment_data,
            symbol=symbol,
            market_volatility=market_volatility
        )


# ============================================
# SECTION 7: VISUALIZATION & REPORTING
# ============================================

class SensitivityVisualizer:
    """敏感性可视化"""
    
    @staticmethod
    def plot_tornado_chart(sensitivity_data: Dict[str, float], 
                          output_path: str = None):
        """绘制龙卷风图"""
        import matplotlib.pyplot as plt
        
        # 准备数据
        params = list(sensitivity_data.keys())
        values = list(sensitivity_data.values())
        
        # 排序
        sorted_pairs = sorted(zip(params, values), key=lambda x: abs(x[1]), reverse=True)
        params = [p[0] for p in sorted_pairs]
        values = [p[1] for p in sorted_pairs]
        
        # 绘图
        fig, ax = plt.subplots(figsize=(12, 6))
        
        colors = ['green' if v > 0 else 'red' for v in values]
        ax.barh(range(len(params)), values, color=colors, alpha=0.7)
        
        ax.set_yticks(range(len(params)))
        ax.set_yticklabels(params)
        ax.set_xlabel('Sensitivity Score')
        ax.set_title('Parameter Sensitivity Analysis - Tornado Chart')
        ax.axvline(x=0, color='black', linewidth=0.5)
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
        
        plt.close()
    
    @staticmethod
    def plot_optimization_convergence(history: List[Dict], 
                                     output_path: str = None):
        """绘制优化收敛图"""
        import matplotlib.pyplot as plt
        
        iterations = [h['iteration'] for h in history]
        best_values = [h['best_y'] for h in history]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(iterations, best_values, 'b-', linewidth=2)
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Best Value')
        ax.set_title('Bayesian Optimization Convergence')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
        
        plt.close()


# ============================================
# SECTION 8: MAIN EXECUTION
# ============================================

if __name__ == "__main__":
    print("=" * 60)
    print("Alpha Forest Phase 3 - Professional Quant Enhancements")
    print("=" * 60)
    
    # 初始化增强器
    enhancer = Phase3Enhancer()
    
    # 1. 创建参数空间
    print("\n1. 创建参数空间...")
    param_space = enhancer.create_parameter_space()
    print(f"   参数数量: {len(param_space.get_param_names())}")
    print(f"   参数列表: {param_space.get_param_names()}")
    
    # 2. 示例：敏感性分析
    print("\n2. 运行敏感性分析...")
    base_params = {
        'discount_rate': 0.12,
        'terminal_growth_rate': 0.025,
        'risk_premium': 0.04,
        'margin_of_safety': 0.25
    }
    sensitivity_results = enhancer.run_full_sensitivity_analysis(base_params)
    
    print("\n   敏感性分析结果:")
    for param, info in sensitivity_results.get('parameters', {}).items():
        print(f"   - {param}: 平均重要性={info['average_importance']:.4f}, "
              f"排名={info['overall_rank']}")
    
    if 'key_findings' in sensitivity_results:
        print("\n   关键发现:")
        for finding in sensitivity_results['key_findings']:
            print(f"   - {finding}")
    
    # 3. 示例：情绪调整估值
    print("\n3. 计算情绪调整估值...")
    sample_sentiment_data = {}  # 实际使用时应填充真实数据
    valuation_result = enhancer.calculate_sentiment_adjusted_valuation(
        symbol="0700.HK",
        base_iv=450.0,
        sentiment_data=sample_sentiment_data,
        market_volatility=0.20
    )
    
    print(f"   基础IV: {valuation_result['base_iv']:.2f}")
    print(f"   调整后IV: {valuation_result['adjusted_iv']:.2f}")
    print(f"   调整幅度: {valuation_result['adjustment_pct']:.2%}")
    print(f"   情绪标签: {valuation_result['sentiment_label']}")
    
    print("\n" + "=" * 60)
    print("Phase 3 增强功能加载完成")
    print("=" * 60)
