# API Spec — Regimes & Signals (未来扩展用)

本文档定义 Alpha Forest MVP 的 API 接口设计，用于未来系统集成。

## 概述

- **Base URL**: `/api/v1`
- **Format**: JSON
- **Auth**: API Key (未来实现)

## Endpoints

### GET /regimes

获取最近 regime 后验概率。

**Response**:
```json
{
  "week_start": "2024-02-07",
  "posteriors": {
    "Bull": 0.33,
    "Bear": 0.45,
    "HighVol": 0.22
  },
  "best_state": "Bear"
}
```

### GET /signals

获取当前信号权重。

**Response**:
```json
{
  "weights": {
    "Bull": 0.3,
    "Bear": -0.2,
    "HighVol": 0.1
  },
  "scaling_factors": {
    "fundamental": 1.0,
    "technical": 0.95,
    "macro": 1.1
  }
}
```

### GET /backtest

获取回测结果摘要。

**Query Parameters**:
- `start`: 开始日期 (YYYY-MM-DD)
- `end`: 结束日期 (YYYY-MM-DD)

**Response**:
```json
{
  "start": "2020-01-01",
  "end": "2024-02-07",
  "performance": {
    "annualized_return": 0.15,
    "sharpe_ratio": 1.2,
    "max_drawdown": -0.12
  }
}
```

### POST /rebalance

提交周度再平衡请求。

**Request**:
```json
{
  "week_start": "2024-02-07",
  "actions": [
    {"ticker": "PDD", "action": "BUY", "shares": 100},
    {"ticker": "BABA", "action": "SELL", "shares": 50}
  ]
}
```

**Response**:
```json
{
  "status": "success",
  "orders_submitted": 2
}
```

## 安全性

- 未来实现 API Key 认证
- 限流策略：100 请求/分钟

---

**版本**: v1.0  
**日期**: 2024-02-07
