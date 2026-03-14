# Regime Integrator - Maps HMM posteriors to signal weights

import numpy as np
from typing import Dict, Any, List


class RegimeIntegrator:
    """
    将 regime 后验概率映射为信号权重
    
    3 状态: Bull, Bear, HighVol
    """
    
    # 默认权重配置
    DEFAULT_WEIGHTS = {
        'Bull': {
            'fundamental': 1.2,
            'technical': 1.1,
            'macro': 1.0,
            'liquidity': 1.15
        },
        'Bear': {
            'fundamental': 0.7,
            'technical': 0.8,
            'macro': 0.6,
            'liquidity': 0.5
        },
        'HighVol': {
            'fundamental': 0.9,
            'technical': 0.7,
            'macro': 0.8,
            'liquidity': 0.4
        }
    }
    
    # 仓位调整系数
    POSITION_ADJUSTMENTS = {
        'Bull': 1.0,
        'Bear': 0.5,
        'HighVol': 0.3
    }
    
    def __init__(self, custom_weights: Dict = None):
        """
        初始化
        
        Args:
            custom_weights: 自定义权重配置
        """
        self.weights = custom_weights or self.DEFAULT_WEIGHTS
        
    def map_posteriors_to_weights(self, posteriors: np.ndarray) -> Dict[str, float]:
        """
        将后验概率映射为权重
        
        Args:
            posteriors: [p_Bull, p_Bear, p_HighVol]
            
        Returns:
            权重字典
        """
        p_bull, p_bear, p_highvol = posteriors
        
        # 计算加权权重
        result = {
            'fundamental': (
                self.weights['Bull']['fundamental'] * p_bull +
                self.weights['Bear']['fundamental'] * p_bear +
                self.weights['HighVol']['fundamental'] * p_highvol
            ),
            'technical': (
                self.weights['Bull']['technical'] * p_bull +
                self.weights['Bear']['technical'] * p_bear +
                self.weights['HighVol']['technical'] * p_highvol
            ),
            'macro': (
                self.weights['Bull']['macro'] * p_bull +
                self.weights['Bear']['macro'] * p_bear +
                self.weights['HighVol']['macro'] * p_highvol
            ),
            'liquidity': (
                self.weights['Bull']['liquidity'] * p_bull +
                self.weights['Bear']['liquidity'] * p_bear +
                self.weights['HighVol']['liquidity'] * p_highvol
            )
        }
        
        return result
    
    def get_position_adjustment(self, posteriors: np.ndarray) -> float:
        """
        获取仓位调整系数
        
        Args:
            posteriors: [p_Bull, p_Bear, p_HighVol]
            
        Returns:
            仓位调整系数 (0-1)
        """
        p_bull, p_bear, p_highvol = posteriors
        
        adjustment = (
            self.POSITION_ADJUSTMENTS['Bull'] * p_bull +
            self.POSITION_ADJUSTMENTS['Bear'] * p_bear +
            self.POSITION_ADJUSTMENTS['HighVol'] * p_highvol
        )
        
        return adjustment
    
    def get_risk_budget(self, base_risk: float, posteriors: np.ndarray) -> Dict[str, float]:
        """
        获取风险预算
        
        Args:
            base_risk: 基础风险预算
            posteriors: 后验概率
            
        Returns:
            风险预算字典
        """
        adjustment = self.get_position_adjustment(posteriors)
        
        return {
            'single_position_risk': base_risk * adjustment,
            'max_daily_drawdown': 0.03 * adjustment,
            'max_position_pct': 0.30 * adjustment,
            'adjustment_factor': adjustment
        }
    
    def get_signal_summary(self, posteriors: np.ndarray) -> Dict[str, Any]:
        """
        获取信号摘要
        
        Args:
            posteriors: 后验概率
            
        Returns:
            信号摘要字典
        """
        weights = self.map_posteriors_to_weights(posteriors)
        position_adj = self.get_position_adjustment(posteriors)
        
        # 确定主导状态
        states = ['Bull', 'Bear', 'HighVol']
        dominant_idx = posteriors.argmax()
        dominant_state = states[dominant_idx]
        
        return {
            'dominant_state': dominant_state,
            'dominant_probability': float(posteriors[dominant_idx]),
            'regime_weights': weights,
            'position_adjustment': position_adj,
            'bull_probability': float(posteriors[0]),
            'bear_probability': float(posteriors[1]),
            'highvol_probability': float(posteriors[2]),
            'recommendation': self._get_recommendation(dominant_state, position_adj)
        }
        
    def _get_recommendation(self, state: str, adjustment: float) -> str:
        """获取建议"""
        recommendations = {
            'Bull': f"积极配置，仓位系数 {adjustment:.0%}",
            'Bear': f"防御为主，仓位系数 {adjustment:.0%}",
            'HighVol': f"谨慎操作，仓位系数 {adjustment:.0%}"
        }
        return recommendations.get(state, "观望")


if __name__ == "__main__":
    # 测试
    integrator = RegimeIntegrator()
    
    # 测试用例
    test_cases = [
        np.array([0.6, 0.3, 0.1]),  # Bull 市场
        np.array([0.2, 0.7, 0.1]),  # Bear 市场
        np.array([0.2, 0.3, 0.5]),  # HighVol 市场
        np.array([0.33, 0.33, 0.34])  # 中性
    ]
    
    for i, posteriors in enumerate(test_cases):
        print(f"\n=== 测试用例 {i+1} ===")
        print(f"后验概率: Bull={posteriors[0]:.2f}, Bear={posteriors[1]:.2f}, HighVol={posteriors[2]:.2f}")
        
        summary = integrator.get_signal_summary(posteriors)
        print(f"主导状态: {summary['dominant_state']} (概率: {summary['dominant_probability']:.2f})")
        print(f"仓位调整: {summary['position_adjustment']:.1%}")
        print(f"建议: {summary['recommendation']}")
