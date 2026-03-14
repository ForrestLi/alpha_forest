# Alpha Forest Pro - 综合量化分析系统

## 概述

Alpha Forest Pro 是一个整合了SOTP分布估值法和德鲁肯米勒策略的量化投资分析系统，旨在识别高置信度的投资机会，提供科学的仓位管理建议。

## 核心功能

### 1. SOTP分布估值法 (Sum-of-the-Parts)

专为阿里巴巴、百度、滴滴、腾讯等多元化业务公司设计，将公司按业务分部拆分，分别估值后加总。

**支持公司:**
- BABA (阿里巴巴)
- BIDU (百度)
- DIDIY (滴滴出行)
- 0700.HK (腾讯控股)
- PDD (拼多多)
- JD (京东)

**估值方法:**
- 收入倍数法: 适用于成长型业务
- 盈利倍数法: 适用于成熟型业务
- 期权价值法: 适用于尚未盈利的新兴业务

### 2. 德鲁肯米勒策略

基于传奇投资者斯坦利·德鲁肯米勒的投资哲学:

**五大支柱:**
1. **基本面筛选**: 预判高增长赛道，筛选有护城河的龙头标的
2. **技术面择时**: 周线级别200日均线多头排列+价格突破
3. **消息面验证**: 利空砸不动=强，利好不涨=弱
4. **动态仓位**: 金字塔加仓（试仓→确认→重仓）
5. **绝对风控**: 单笔风险≤1%，单日回撤≤3%

### 3. 击球区识别

| 击球区 | 价格/内在价值 | 评分 | 建议 |
|--------|---------------|------|------|
| 深度价值区 | <80% | 10 | 重仓买入 |
| 价值区 | 80-100% | 7 | 确认加仓 |
| 合理区 | 100-110% | 5 | 小仓试错 |
| 高估区 | >110% | 2 | 观望等待 |

### 4. 胜率估算

基于多维度评分系统估算胜率:

- 置信度评分 (0-10分)
- 基本面得分 (0-2分): 30%权重
- 技术面得分 (0-2分): 20%权重
- 消息面得分 (0-2分): 20%权重
- 宏观环境 (0-2分): 20%权重
- 流动性 (0-2分): 10%权重

### 5. 凯利仓位控制

使用凯利公式计算最优仓位:

```
f* = (bp - q) / b

其中:
- b = 赔率 (平均盈利/平均亏损)
- p = 胜率
- q = 1 - p
```

**仓位金字塔:**

| 阶段 | 置信度 | 仓位比例 | 风险控制 |
|------|--------|----------|----------|
| 试仓期 | 6-7分 | 1-2% | 单笔风险≤1% |
| 确认期 | 7-9分 | 5-8% | 总风险≤3% |
| 重仓期 | 9-10分 | 15-25% | 单赛道≤50% |

## 使用方法

### 基础分析

```python
from alpha_forest_pro import ComprehensiveAnalyzer

# 初始化分析器
analyzer = ComprehensiveAnalyzer()

# 分析单只股票
result = analyzer.analyze_stock('BABA', total_capital=1000000)

# 打印关键指标
print(f"置信度: {result['druckenmiller']['confidence_score']}/10")
print(f"击球区: {result['batting_zone']['zone']}")
print(f"胜率: {result['position_sizing']['estimated_win_rate']}%")
print(f"建议仓位: {result['position_sizing']['recommended_position_pct']}%")
```

### 批量分析

```python
# 分析多只股票
stocks = ['BABA', 'BIDU', 'DIDIY', '0700.HK', 'PDP', 'JD']
df = analyzer.generate_report(stocks, total_capital=1000000)

# 查看Top机会
print(df[['symbol', 'final_score', 'batting_zone', 'position_sizing']].head())
```

### SOTP单独估值

```python
from alpha_forest_pro import EnhancedSOTPValuation

sotp = EnhancedSOTPValuation()
result = sotp.calculate_sotp('BABA', 'neutral')

print(f"当前价格: ${result['current_price']}")
print(f"内在价值: ${result['intrinsic_value']}")
print(f"折价率: {result['discount_pct']}%")
```

### 德鲁肯米勒评分

```python
from alpha_forest_pro import DruckenmillerAnalyzer

analyzer = DruckenmillerAnalyzer()

# 置信度评分
confidence = analyzer.calculate_confidence_score('BABA')
print(f"置信度: {confidence['total_score']}/10")
print(f"击球区: {confidence['zone']}")
print(f"建议: {confidence['action']}")

# 胜率估算
win_rate = analyzer.estimate_win_rate(0.7, 1.2)
print(f"胜率: {win_rate['estimated_win_rate']}%")
print(f"预期收益: {win_rate['expected_return']}%")

# 凯利仓位
kelly = analyzer.calculate_kelly_position(0.5, 2.5, 1000000)
print(f"建议仓位: {kelly['recommended_position_pct']}%")
```

## 输出指标说明

### 综合分析结果

```python
{
    'symbol': 'BABA',
    'valuation': {
        'current_price': 85.0,        # 当前股价
        'intrinsic_value': 110.0,    # 内在价值(SOTP)
        'discount_pct': 22.7,        # 折价率
    },
    'druckenmiller': {
        'confidence_score': 7.5,      # 置信度(0-10)
        'zone': '确认区',              # 击球区
        'action': '加仓确认',         # 建议操作
    },
    'batting_zone': {
        'zone': '价值区',             # 估值区域
        'score': 7,                  # 区域评分
    },
    'position_sizing': {
        'estimated_win_rate': 52.0,   # 估算胜率
        'expected_return': 18.5,     # 预期收益率
        'kelly_fraction': 0.18,      # 凯利系数
        'risk_level': '中',          # 风险等级
        'recommended_position_pct': 8.0,  # 建议仓位
    },
    'final_score': 7.8               # 综合评分
}
```

## 策略参数配置

### 德鲁肯米勒配置

```python
from alpha_forest_pro import DruckenmillerConfig

config = DruckenmillerConfig()

# 核心赛道
print(config.CORE_SECTORS)
# ['AI_infrastructure', 'Energy', 'Defense', 'Healthcare', 'Cloud Computing', 'Semiconductor']

# 技术参数
print(config.TECH_PARAMS)
# {'atr_period': 14, 'macd_fast': 12, ...}

# 仓位配置
print(config.POSITION_CONFIG)
# {'initial_risk': 0.01, 'max_daily_drawdown': 0.03, ...}

# 金字塔层级
print(config.PYRAMID_LEVELS)
# {'test_position': {...}, 'confirm_position': {...}, 'heavy_position': {...}}
```

## 风险提示

1. **模型风险**: 本系统基于历史数据和假设模型，实际表现可能与预期不符
2. **数据风险**: 依赖Yahoo Finance等外部数据源，可能存在延迟或错误
3. **市场风险**: 量化策略在极端市场条件下可能失效
4. **操作风险**: 实际交易需考虑滑点、手续费等成本

## 依赖安装

```bash
pip install yfinance pandas numpy scipy openpyxl
```

## 文件结构

```
alpha_forest/
├── alpha_forest_pro.py          # 主程序
├── test_alpha_forest_pro.py    # 测试脚本
├── enhanced_sotp_valuation.py  # 增强版SOTP(备用)
├── test_sotp_valuation.py       # SOTP测试(备用)
└── reports/                    # 报告输出目录
```

## 更新日志

### v1.0 (2024-02)
- 初始版本
- 集成SOTP估值
- 集成德鲁肯米勒策略
- 添加击球区识别
- 添加胜率估算
- 添加凯利仓位控制

## 作者

Alpha Forest量化团队

## 许可证

仅供学习研究使用，不构成投资建议
