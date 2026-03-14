# Regime HMM - Hidden Markov Model for Market Regime Detection

import numpy as np
from typing import List, Tuple, Dict, Any, Optional
import warnings

warnings.filterwarnings('ignore')


class RegimeHMMWeek:
    """
    周粒度隐藏马尔可夫模型
    
    3 状态: Bull, Bear, HighVol
    """
    
    STATE_NAMES = ['Bull', 'Bear', 'HighVol']
    
    def __init__(self, n_states: int = 3, obs_dim: int = None, 
                 method: str = 'GaussianHMM', covariance_type: str = 'full'):
        """
        初始化 HMM 模型
        
        Args:
            n_states: 隐藏状态数量 (默认3)
            obs_dim: 观测维度
            method: 实现方法 ('GaussianHMM' 或 'pomegranate')
            covariance_type: 协方差类型
        """
        self.n_states = n_states
        self.obs_dim = obs_dim
        self.method = method
        self.covariance_type = covariance_type
        self.model = None
        self.is_fitted = False
        
    def _init_hmmlearn(self):
        """初始化 hmmlearn 模型"""
        try:
            from hmmlearn.hmm import GaussianHMM
            
            self.model = GaussianHMM(
                n_components=self.n_states,
                covariance_type=self.covariance_type,
                n_iter=100,
                random_state=42
            )
            return True
        except ImportError:
            print("hmmlearn not available, using simple implementation")
            return False
            
    def _init_pomegranate(self):
        """初始化 pomegranate 模型"""
        try:
            from pomegranate import HiddenMarkovModel
            
            self.model = HiddenMarkovModel()
            return True
        except ImportError:
            print("pomegranate not available")
            return False
    
    def fit(self, observations: np.ndarray) -> None:
        """
        训练 HMM 模型
        
        Args:
            observations: 观测矩阵 (n_samples, n_features)
        """
        self.obs_dim = observations.shape[1]
        
        # 尝试使用 hmmlearn
        if self._init_hmmlearn():
            try:
                self.model.fit(observations)
                self.is_fitted = True
                print(f"HMM fitted successfully with hmmlearn")
                return
            except Exception as e:
                print(f"hmmlearn fit failed: {e}")
        
        # 使用简化实现
        self._fit_simple(observations)
        
    def _fit_simple(self, observations: np.ndarray) -> None:
        """简化实现 - 使用高斯混合作为代理"""
        # 计算每个状态的统计量
        n = len(observations)
        
        # 简单聚类为3个状态
        from sklearn.cluster import KMeans
        
        kmeans = KMeans(n_clusters=self.n_states, random_state=42, n_init=10)
        labels = kmeans.fit_predict(observations)
        
        # 计算每个聚类的均值和协方差
        self.state_means = []
        self.state_covs = []
        
        for i in range(self.n_states):
            mask = labels == i
            if mask.sum() > 0:
                self.state_means.append(observations[mask].mean(axis=0))
                self.state_covs.append(np.cov(observations[mask].T))
            else:
                self.state_means.append(observations.mean(axis=0))
                self.state_covs.append(np.eye(self.obs_dim))
        
        self.state_means = np.array(self.state_means)
        
        # 简化转移矩阵 (假设等概率)
        self.transition_matrix = np.ones((self.n_states, self.n_states)) / self.n_states
        
        self.is_fitted = True
        print("HMM fitted with simple K-means proxy")
        
    def predict_proba(self, new_observations: np.ndarray) -> np.ndarray:
        """
        预测后验概率
        
        Args:
            new_observations: 新观测 (n_samples, n_features)
            
        Returns:
            后验概率矩阵 (n_samples, n_states)
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted yet")
        
        # Handle NaN/Inf in observations
        new_observations = np.nan_to_num(new_observations, nan=0.0, posinf=1.0, neginf=-1.0)
        
        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(new_observations)
        
        # 简化实现
        n = len(new_observations)
        probs = np.zeros((n, self.n_states))
        
        for i, obs in enumerate(new_observations):
            for j in range(self.n_states):
                # 计算高斯概率
                diff = obs - self.state_means[j]
                try:
                    cov = self.state_covs[j]
                    # Add small regularization to avoid singular matrix
                    cov_reg = cov + np.eye(self.obs_dim) * 1e-6
                    det = np.linalg.det(cov_reg)
                    if det > 1e-10:
                        inv_cov = np.linalg.inv(cov_reg)
                        prob = np.exp(-0.5 * diff @ inv_cov @ diff)
                    else:
                        # Fallback: use simple distance-based probability
                        prob = np.exp(-0.5 * np.sum(diff**2))
                except:
                    prob = np.exp(-0.5 * np.sum(diff**2))
                probs[i, j] = prob
            
            # 归一化 - handle zero sum case
            prob_sum = probs[i].sum()
            if prob_sum > 1e-10:
                probs[i] = probs[i] / prob_sum
            else:
                # Equal probability if all zeros
                probs[i] = 1.0 / self.n_states
        
        return probs
        
    def predict_path(self, observations: np.ndarray) -> List[int]:
        """
        预测最可能状态序列 (Viterbi)
        
        Args:
            observations: 观测序列
            
        Returns:
            状态索引列表
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted yet")
            
        probs = self.predict_proba(observations)
        return probs.argmax(axis=1).tolist()
        
    def get_regime_labels(self, observations: np.ndarray) -> Dict[str, Any]:
        """
        获取 regime 标签和解释
        
        Args:
            observations: 观测数据
            
        Returns:
            regime 信息字典
        """
        probs = self.predict_proba(observations)
        states = self.predict_path(observations)
        
        # 获取最后一周的状态
        last_probs = probs[-1]
        last_state = states[-1]
        
        # 状态解释
        state_explanations = {
            0: "Bull - 市场扩张/乐观",
            1: "Bear - 市场下行/悲观", 
            2: "HighVol - 高波动/不确定"
        }
        
        return {
            'posteriors': {
                'Bull': float(last_probs[0]),
                'Bear': float(last_probs[1]),
                'HighVol': float(last_probs[2])
            },
            'best_state': self.STATE_NAMES[last_state],
            'best_state_explanation': state_explanations[last_state],
            'all_states': [self.STATE_NAMES[s] for s in states[-10:]],
            'regime_changes': self._detect_regime_changes(states)
        }
        
    def _detect_regime_changes(self, states: List[int]) -> List[int]:
        """检测 regime 转换点"""
        changes = []
        for i in range(1, len(states)):
            if states[i] != states[i-1]:
                changes.append(i)
        return changes


if __name__ == "__main__":
    # 快速测试
    np.random.seed(42)
    
    # 生成模拟观测数据
    n_weeks = 100
    n_features = 10
    
    # 创建3个不同分布的数据
    observations_bull = np.random.randn(40, n_features) + [2]*n_features
    observations_bear = np.random.randn(30, n_features) - [2]*n_features  
    observations_highvol = np.random.randn(30, n_features) + [0, 5]*5
    
    observations = np.vstack([observations_bull, observations_bear, observations_highvol])
    
    # 训练模型
    hmm = RegimeHMMWeek(n_states=3, obs_dim=n_features)
    hmm.fit(observations)
    
    # 预测
    probs = hmm.predict_proba(observations[-5:])
    print(f"后验概率形状: {probs.shape}")
    print(f"最后一期: {probs[-1]}")
    
    # 获取标签
    labels = hmm.get_regime_labels(observations)
    print(f"\nRegime 分析:")
    print(f"  Posteriors: {labels['posteriors']}")
    print(f"  Best State: {labels['best_state']}")
    print(f"  Explanation: {labels['best_state_explanation']}")
