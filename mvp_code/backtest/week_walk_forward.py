# Backtest Framework - Week-wise Walk-Forward

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Tuple, Optional
from datetime import datetime, timedelta
import warnings

warnings.filterwarnings('ignore')


class BacktesterWeekWise:
    """
    周回测框架 - Walk-Forward 风格
    
    滚动训练/评估窗口
    """
    
    def __init__(
        self,
        assets: List[str],
        feature_engine,
        regime_model,
        regime_integrator,
        train_weeks: int = 104,
        test_weeks: int = 52,
        initial_capital: float = 1000000
    ):
        """
        初始化回测框架
        
        Args:
            assets: 资产列表
            feature_engine: 特征引擎实例
            regime_model: HMM模型实例
            regime_integrator: 信号融合器实例
            train_weeks: 训练窗口周数
            test_weeks: 测试窗口周数
            initial_capital: 初始资金
        """
        self.assets = assets
        self.feature_engine = feature_engine
        self.regime_model = regime_model
        self.regime_integrator = regime_integrator
        
        self.train_weeks = train_weeks
        self.test_weeks = test_weeks
        self.initial_capital = initial_capital
        
        self.results = []
        
    def run_walk_forward(
        self, 
        observations: np.ndarray,
        start_date: str,
        end_date: str
    ) -> Dict[str, Any]:
        """
        运行 Walk-Forward 回测
        
        Args:
            observations: 观测矩阵
            start_date: 开始日期
            end_date: 结束日期
            
        Returns:
            回测结果字典
        """
        n_total = len(observations)
        
        if n_total < self.train_weeks + self.test_weeks:
            raise ValueError(f"数据不足: 需要至少 {self.train_weeks + self.test_weeks} 周")
        
        print(f"开始 Walk-Forward 回测...")
        print(f"总周数: {n_total}, 训练窗口: {self.train_weeks} 周, 测试窗口: {self.test_weeks} 周")
        
        # 滑动窗口
        fold = 0
        position = 0
        
        while position + self.train_weeks + self.test_weeks <= n_total:
            fold += 1
            
            # 训练数据
            train_start = position
            train_end = position + self.train_weeks
            train_data = observations[train_start:train_end]
            
            # 测试数据
            test_start = train_end
            test_end = min(test_start + self.test_weeks, n_total)
            test_data = observations[test_start:test_end]
            
            print(f"\n--- Fold {fold} ---")
            print(f"训练: 周 {train_start}-{train_end}")
            print(f"测试: 周 {test_start}-{test_end}")
            
            # 训练 HMM
            try:
                self.regime_model.fit(train_data)
                print("HMM 训练完成")
            except Exception as e:
                print(f"HMM 训练失败: {e}")
                position += self.test_weeks
                continue
            
            # 在测试期间逐周推断
            for week_idx in range(len(test_data)):
                obs = test_data[week_idx:week_idx+1]
                
                # 推断 regime
                posteriors = self.regime_model.predict_proba(obs)[0]
                
                # 获取信号摘要
                signal_summary = self.regime_integrator.get_signal_summary(posteriors)
                
                # 计算仓位
                position_size = self._calculate_position(
                    signal_summary['position_adjustment']
                )
                
                # 记录结果
                self.results.append({
                    'fold': fold,
                    'week_index': test_start + week_idx,
                    'week_offset': week_idx,
                    'regime_posteriors': posteriors.tolist(),
                    'dominant_state': signal_summary['dominant_state'],
                    'position_adjustment': signal_summary['position_adjustment'],
                    'position_size': position_size,
                    'regime_weights': signal_summary['regime_weights']
                })
            
            position += self.test_weeks
            
        print(f"\n回测完成! 共 {len(self.results)} 周")
        
        return self.summarize_performance()
        
    def _calculate_position(self, adjustment_factor: float) -> float:
        """计算仓位"""
        # 简化: 假设等权重配置
        base_position = 1.0 / len(self.assets)
        adjusted_position = base_position * adjustment_factor
        return adjusted_position
        
    def summarize_performance(self) -> Dict[str, Any]:
        """
        汇总绩效
        
        Returns:
            绩效指标字典
        """
        if not self.results:
            return {'error': 'No results'}
            
        # 转换为 DataFrame
        df = pd.DataFrame(self.results)
        
        # 计算统计
        summary = {
            'total_weeks': len(self.results),
            'total_folds': df['fold'].nunique(),
            'regime_distribution': df['dominant_state'].value_counts().to_dict(),
            'avg_position_adjustment': df['position_adjustment'].mean(),
            'position_adjustment_std': df['position_adjustment'].std(),
        }
        
        # 详细统计
        for state in ['Bull', 'Bear', 'HighVol']:
            mask = df['dominant_state'] == state
            if mask.sum() > 0:
                summary[f'{state}_weeks'] = int(mask.sum())
                summary[f'{state}_avg_adjustment'] = float(
                    df.loc[mask, 'position_adjustment'].mean()
                )
        
        return summary
        
    def get_regime_time_series(self) -> pd.DataFrame:
        """获取 regime 时间序列"""
        if not self.results:
            return pd.DataFrame()
            
        df = pd.DataFrame(self.results)
        
        ts_data = []
        for _, row in df.iterrows():
            posteriors = row['regime_posteriors']
            # Handle NaN or invalid posteriors
            if posteriors is None or (isinstance(posteriors, float) and pd.isna(posteriors)):
                continue
            if isinstance(posteriors, list):
                p_bull, p_bear, p_highvol = posteriors[0], posteriors[1], posteriors[2]
            else:
                continue
                
            ts_data.append({
                'week': row['week_index'],
                'Bull': p_bull,
                'Bear': p_bear,
                'HighVol': p_highvol,
                'dominant': row['dominant_state'],
                'position_adj': row['position_adjustment']
            })
        
        return pd.DataFrame(ts_data)


if __name__ == "__main__":
    # 快速测试
    print("=== Walk-Forward Backtest 测试 ===\n")
    
    # 导入模块
    from data_pipeline.weekly_features import WeeklyFeatureEngine
    from models.regime_hmm_week import RegimeHMMWeek
    from fusion.regime_integrator import RegimeIntegrator
    
    # 初始化
    assets = ["AAPL", "MSFT", "GOOGL"]
    feature_engine = WeeklyFeatureEngine()
    regime_model = RegimeHMMWeek(n_states=3)
    regime_integrator = RegimeIntegrator()
    
    # 生成模拟数据
    np.random.seed(42)
    n_weeks = 200
    n_features = 15
    
    observations = np.random.randn(n_weeks, n_features)
    
    # 运行回测
    backtester = BacktesterWeekWise(
        assets=assets,
        feature_engine=feature_engine,
        regime_model=regime_model,
        regime_integrator=regime_integrator,
        train_weeks=52,
        test_weeks=26
    )
    
    results = backtester.run_walk_forward(
        observations,
        start_date="2020-01-01",
        end_date="2024-01-01"
    )
    
    print("\n=== 绩效汇总 ===")
    for k, v in results.items():
        print(f"{k}: {v}")
