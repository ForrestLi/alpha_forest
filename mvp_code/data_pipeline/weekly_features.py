# Data Pipeline - Weekly Feature Engine

import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional
import warnings

warnings.filterwarnings('ignore')


class WeeklyFeatureEngine:
    """周特征工程引擎 - 将日数据聚合为周特征"""
    
    def __init__(self):
        self.feature_columns = [
            'weekly_return', 'weekly_volatility', 'ATR_week',
            'MA50_week', 'MA200_week', 'MACD_week', 'RSI_week',
            'weekly_volume_change', 'price_vs_ma'
        ]
        
    def load_raw_prices(self, assets: List[str], start: str, end: str) -> pd.DataFrame:
        """
        加载原始价格数据
        
        Args:
            assets: 股票代码列表
            start: 开始日期 (YYYY-MM-DD)
            end: 结束日期 (YYYY-MM-DD)
            
        Returns:
            DataFrame with multi-level columns (asset, field)
        """
        try:
            import yfinance as yf
            data = {}
            for asset in assets:
                try:
                    ticker = yf.Ticker(asset)
                    hist = ticker.history(start=start, end=end)
                    if not hist.empty:
                        data[asset] = hist
                except Exception as e:
                    print(f"Warning: Failed to load {asset}: {e}")
                    
            if not data:
                print("Warning: No data loaded (rate limited?), using mock data")
                return self._generate_mock_data(assets, start, end)
                
            # 合并为多层索引DataFrame
            combined = pd.concat(data, axis=1)
            return combined
            
        except ImportError:
            print("yfinance not available, using mock data")
            return self._generate_mock_data(assets, start, end)
    
    def _generate_mock_data(self, assets: List[str], start: str, end: str) -> pd.DataFrame:
        """生成模拟数据用于测试"""
        import pandas as pd
        import numpy as np
        
        dates = pd.date_range(start=start, end=end, freq='D')
        n = len(dates)
        
        mock_data = {}
        for asset in assets:
            np.random.seed(hash(asset) % 2**32)
            close = 100 + np.cumsum(np.random.randn(n) * 2)
            high = close + np.random.rand(n) * 5
            low = close - np.random.rand(n) * 5
            volume = np.random.randint(1000000, 10000000, n)
            
            df = pd.DataFrame({
                'Open': close - np.random.rand(n),
                'High': high,
                'Low': low,
                'Close': close,
                'Volume': volume
            }, index=dates)
            mock_data[asset] = df
            
        return pd.concat(mock_data, axis=1)
    
    def aggregate_to_weekly(self, daily_df: pd.DataFrame) -> pd.DataFrame:
        """
        将日数据聚合为周数据
        
        Args:
            daily_df: 日数据DataFrame
            
        Returns:
            周数据DataFrame
        """
        # Handle multi-level columns (from yfinance or mock data)
        if isinstance(daily_df.columns, pd.MultiIndex):
            # Multi-level columns: need to handle each asset
            weekly_list = []
            for asset in daily_df.columns.get_level_values(0).unique():
                asset_data = daily_df[asset]
                weekly = asset_data.resample('W').agg({
                    'Open': 'first',
                    'High': 'max',
                    'Low': 'min',
                    'Close': 'last',
                    'Volume': 'sum'
                })
                weekly.columns = pd.MultiIndex.from_product([[asset], weekly.columns])
                weekly_list.append(weekly)
            if weekly_list:
                return pd.concat(weekly_list, axis=1)
            return pd.DataFrame()
        else:
            # Single level columns
            weekly = daily_df.resample('W').agg({
                'Open': 'first',
                'High': 'max',
                'Low': 'min',
                'Close': 'last',
                'Volume': 'sum'
            })
            return weekly
    
    def compute_features(self, weekly_df: pd.DataFrame, asset: str) -> pd.DataFrame:
        """
        计算单个资产的周特征
        
        Args:
            weekly_df: 周数据
            asset: 资产代码
            
        Returns:
            特征DataFrame
        """
        # Handle multi-level columns
        if isinstance(weekly_df.columns, pd.MultiIndex):
            if asset in weekly_df.columns.get_level_values(0):
                weekly_df = weekly_df[asset]
            else:
                # Get first available asset
                first_asset = weekly_df.columns.get_level_values(0)[0]
                weekly_df = weekly_df[first_asset]
        
        close = weekly_df['Close'].copy()
        high = weekly_df['High']
        low = weekly_df['Low']
        volume = weekly_df['Volume']
        
        features = pd.DataFrame(index=close.index)
        
        # 周收益率
        features['weekly_return'] = close.pct_change() * 100
        
        # 周波动率 (简化)
        features['weekly_volatility'] = features['weekly_return'].rolling(5).std()
        
        # ATR (简化)
        tr = pd.DataFrame({
            'high-low': high - low,
            'high-close': (high - close.shift(1)).abs(),
            'low-close': (low - close.shift(1)).abs()
        }).max(axis=1)
        features['ATR_week'] = tr.rolling(5).mean()
        
        # 移动均线
        features['MA50_week'] = close.rolling(50).mean()
        features['MA200_week'] = close.rolling(200).mean()
        
        # MACD (简化)
        ema12 = close.ewm(span=12).mean()
        ema26 = close.ewm(span=26).mean()
        features['MACD_week'] = ema12 - ema26
        
        # RSI
        delta = close.diff()
        gain = delta.where(delta > 0, 0).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / loss
        features['RSI_week'] = 100 - (100 / (1 + rs))
        
        # 成交量变化
        features['weekly_volume_change'] = volume.pct_change() * 100
        
        # 价格相对均线偏离
        ma50 = features['MA50_week']
        features['price_vs_ma'] = ((close - ma50) / ma50 * 100).fillna(0)
        
        return features
    
    def get_weekly_observations(self, assets: List[str], start: str, end: str) -> np.ndarray:
        """
        获取所有资产的周观测向量
        
        Args:
            assets: 资产列表
            start: 开始日期
            end: 结束日期
            
        Returns:
            观测矩阵 (n_weeks, n_features * n_assets)
        """
        # 加载数据
        daily_data = self.load_raw_prices(assets, start, end)
        
        all_features = []
        
        for asset in assets:
            try:
                # 获取该资产的日数据
                asset_daily = daily_data[asset].dropna()
                
                # 聚合为周数据
                weekly = self.aggregate_to_weekly(asset_daily)
                
                # 计算特征
                features = self.compute_features(weekly, asset)
                all_features.append(features)
            except Exception as e:
                print(f"Warning: Failed to process {asset}: {e}")
                continue
        
        if not all_features:
            raise ValueError("No features generated")
            
        # 水平拼接所有资产特征
        combined = pd.concat(all_features, axis=1)
        
        # 标准化
        normalized = (combined - combined.mean()) / combined.std()
        
        # 填充NaN
        normalized = normalized.fillna(0)
        
        return normalized.values


if __name__ == "__main__":
    # 快速测试
    engine = WeeklyFeatureEngine()
    
    # 测试资产
    test_assets = ["AAPL", "MSFT", "GOOGL"]
    
    # 获取观测
    observations = engine.get_weekly_observations(
        test_assets,
        start="2022-01-01",
        end="2024-01-01"
    )
    
    print(f"观测矩阵形状: {observations.shape}")
    print(f"资产数: {len(test_assets)}")
    print(f"特征数/资产: {len(engine.feature_columns)}")
