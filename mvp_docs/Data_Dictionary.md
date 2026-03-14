# Data Dictionary — Weekly Features

本文档定义 MVP 周粒度 HMM 的观测向量字段。

## 技术特征（每资产）

| 字段名 | 描述 | 单位 | 数据来源 |
|--------|------|------|----------|
| weekly_return | 周收益率 | % | (close - close_prev) / close_prev * 100 |
| weekly_volatility | 周波动率 | % | std(daily_returns) * sqrt(5) |
| ATR_week | 周 ATR | 价格 | Average True Range 周均值 |
| MA50_week | 50周均线 | 价格 | 50周简单移动平均 |
| MA200_week | 200周均线 | 价格 | 200周简单移动平均 |
| MACD_week | MACD周线值 | 价格 | EMA12 - EMA26 |
| RSI_week | RSI周线值 | 0-100 | Relative Strength Index |
| weekly_volume_change | 周成交量变化 | % | (vol - vol_prev) / vol_prev * 100 |
| price_vs_ma | 价格相对均线偏离 | % | (price - MA) / MA * 100 |

## 宏观特征

| 字段名 | 描述 | 单位 | 数据来源 |
|--------|------|------|----------|
| m2_growth_weekly | M2周增速 | % | FRED M2 同比 |
| yield_spread_10y_2y | 10Y-2Y利差 | % | 美债收益率差 |
| dxy_weekly | 美元指数周变化 | % | DXY 指数 |
| vix_weekly | VIX周变化 | % | 波动率指数 |
| global_index_return | 全球股指周收益 | % | SPY/EEM 周收益 |

## 跨资产信号

| 字段名 | 描述 | 单位 | 数据来源 |
|--------|------|------|----------|
| cross_asset_corr | 跨资产相关性 | 0-1 | 滚动30日相关 |
| global_volatility_proxy | 全球波动率代理 | % | 主要市场波动率均值 |

## 情绪/事件信号

| 字段名 | 描述 | 单位 | 数据来源 |
|--------|------|------|----------|
| aaii_sentiment_weekly | AAII情绪周值 | -1~1 | AAII 调查 |
| event_flag_weekly | 重大事件标记 | 0/1 | 央行会议等 |

## 数据处理规范

- **标准化**: 每特征做 Z-score 标准化
- **缺失处理**: 前向填充 + 观测掩码
- **更新频率**: 周度（主），日度（可选扩展）

---

**版本**: v1.0  
**日期**: 2024-02-07
