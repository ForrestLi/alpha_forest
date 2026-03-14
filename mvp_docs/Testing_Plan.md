# Testing Plan — MVP Quick Test

本文档定义 MVP 的快速测试计划。

## 测试目标

验证 MVP 核心组件在周粒度下能够工作：
- WeeklyFeatureEngine 数据管线
- RegimeHMMWeek 模型
- RegimeIntegrator 信号融合
- BacktesterWeekWise 回测框架
- ReportingEngine 报告生成

## 测试环境

- Python 3.8+
- 依赖: pandas, numpy, yfinance, hmmlearn, matplotlib

## 测试用例

### 1. 数据管线测试

```python
def test_weekly_feature_engine():
    # 输入: 模拟日数据
    # 输出: 周特征矩阵
    # 断言: shape 正确, 列名匹配
```

### 2. HMM 模型测试

```python
def test_regime_hmm_week():
    # 输入: 小规模观测向量
    # 输出: 后验概率
    # 断言: 概率和为1, shape=(3,)
```

### 3. 信号融合测试

```python
def test_regime_integrator():
    # 输入: posterior = [0.33, 0.45, 0.22]
    # 输出: 权重字典
    # 断言: 权重非负, 归一化
```

### 4. 回测框架测试

```python
def test_walk_forward():
    # 输入: 小规模历史数据
    # 输出: 回测结果
    # 断言: 结构完整, 字段存在
```

### 5. 报告生成测试

```python
def test_reporting():
    # 输入: 回测结果
    # 输出: HTML/Excel 文件
    # 断言: 文件存在, 非空
```

## 执行步骤

1. 安装依赖:
```bash
pip install pandas numpy yfinance hmmlearn matplotlib
```

2. 运行测试:
```bash
cd mvp_code
python -m pytest tests/ -v
```

3. 运行小规模回测:
```bash
python tests/run_quick_backtest.py
```

## 评估标准

- 所有断言通过
- 回测输出结构正确
- 报告文件可生成

---

**版本**: v1.0  
**日期**: 2024-02-07
