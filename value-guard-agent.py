import yfinance as yf
import pandas as pd
import numpy as np
from scipy import stats
import ta
from datetime import datetime, timedelta

# ===================== 【核心配置区】可根据需求自定义 =====================
CONFIG = {
    "MIN_ROE_YEARS": 3,  # ROE连续N年>15%
    "MIN_ROE": 0.15,  # 净资产收益率阈值 15%
    "MIN_FCF_RATIO": 0.8,  # 自由现金流/净利润 ≥80% (利润是真金白银)
    "MAX_DEBT_RATIO": 0.6,  # 资产负债率 ≤60% (低负债抗风险)
    "MIN_PIOTROSKI": 7,  # 财务健康分≥7分
    "DCF_DISCOUNT_RATE": 0.10,  # DCF折现率(保守10%)
    "DCF_TERM_GROWTH": 0.02,  # DCF永续增长率(保守2%)
    "A_BUY_DISCOUNT": 0.8,  # A级买点：内在价值下沿*0.8
    "B_BUY_DISCOUNT": 0.6,  # B级买点：内在价值下沿*0.6
    "OBSERVE_LINE_MULTI": 0.9,  # 观察线：200日均线*0.9（跌破=触发基本面核验）
    "PYRAMID_FIRST_BUY": 0.2,  # 金字塔第一层建仓比例 20%
    "PYRAMID_SECOND_BUY": 0.3,  # 金字塔第二层加仓比例 30%
    "MAX_CALL_RATIO": 0.05,  # 小资金call期权上限：总资金5%（以小博大，不重仓）
}

# ===================== 【情绪按摩+投资案例库】核心配置 =====================
INVESTMENT_CASES = {
    "段永平_苹果": "段永平在2018年、2020年苹果股价大跌30%+时，坚定加仓苹果，他说「苹果的护城河没变，用户粘性没变，现金流没变，跌下来就是送钱」，最终持仓苹果收益超3倍，这就是价值锚的底气。",
    "巴菲特_可口可乐": "1987年美股股灾，可口可乐暴跌40%，巴菲特非但没卖，反而加仓，持有至今年化收益超15%，他说「股价波动不是风险，基本面恶化才是」。",
    "李泽楷_腾讯": "李泽楷在腾讯涨至10倍时卖出，错失后续千倍收益，核心原因是「没有价值锚，被短期盈利支配」，好公司的利润是非对称的，4%的股票贡献96%的收益，拿住才是核心。",
    "巴菲特_仓位纪律": "巴菲特的伯克希尔持仓中，300只股票里仅12只贡献了十几倍收益，占比4%，他从不轻易卖飞核心仓位，金字塔仓位让他在暴跌时永远有子弹，暴涨时永远有筹码。"
}

EMOTIONAL_SUPPORT = {
    "panic_sell": "当下的下跌90%是市场情绪作祟，公司基本面没变，股价下跌只是「好公司打折」，你的成本已经通过金字塔建仓做到极低，不要交出带血的筹码。记住：账面浮亏≠实际亏损，卖出才是真亏。",
    "want_add_more": "先停手！跌破观察线后首要任务是核验基本面，而不是无脑加仓。价值投资的核心是「买好的，更要买的便宜」，但绝不买「基本面变坏的」。",
    "profit_take": "你的成本优势就是护城河，好公司的上涨是复利的，涨50%/1倍就卖飞，大概率会后悔。让利润奔跑，只有基本面恶化时，才需要考虑减仓。",
    "call_option": "小资金可以用≤5%的仓位买CALL以小博大，但记住：CALL的本质是「锦上添花」，核心仓位永远是正股，不要把CALL当成主要投资方式，归零风险极高。"
}


# ===================== 模块1：核心财务指标计算 + Piotroski F-Score财务健康分【修复核心】 =====================
def calculate_financial_metrics(ticker):
    """计算价值投资核心财务指标：ROE、自由现金流、资产负债率、Piotroski F-Score 【修复字段匹配+空值】"""
    stock = yf.Ticker(ticker)
    try:
        fin = stock.financials.T  # 年度财报
        bal = stock.balance_sheet.T  # 资产负债表
        cash = stock.cashflow.T  # 现金流量表
    except:
        return None

    # 处理数据缺失 - 核心修复1
    if fin.empty or bal.empty or cash.empty:
        return None
    if "Net Income" not in fin.columns or "Total Assets" not in bal.columns:
        return None

    # 1. 连续N年ROE > 15% - 修复：纯英文键名+兜底股东权益计算
    bal["Total Stockholder Equity"] = bal["Total Stockholder Equity"].fillna(bal["Total Equity"].fillna(0))
    fin["Net Income"] = fin["Net Income"].fillna(0)
    roe_series = (fin["Net Income"] / bal["Total Stockholder Equity"].shift(1)).dropna()
    roe_pass = len(roe_series) >= CONFIG["MIN_ROE_YEARS"] and all(
        roe_series[-CONFIG["MIN_ROE_YEARS"]:] > CONFIG["MIN_ROE"])
    roe_3y = roe_series[-3:].mean() if len(roe_series) >= 3 else 0.0

    # 2. 自由现金流强劲：自由现金流/净利润 ≥ 80% - 修复：纯英文键名
    cash["Free Cash Flow"] = cash["Free Cash Flow"].fillna(0)
    fcf_latest = cash["Free Cash Flow"].iloc[-1]
    ni_latest = fin["Net Income"].iloc[-1]
    fcf_ratio = fcf_latest / ni_latest if ni_latest != 0 else 0.0
    fcf_pass = fcf_ratio >= CONFIG["MIN_FCF_RATIO"] and fcf_latest > 0

    # 3. 资产负债率 ≤ 60% (低负债) - 修复：纯英文键名
    bal["Total Liabilities"] = bal["Total Liabilities"].fillna(0)
    debt_ratio = bal["Total Liabilities"].iloc[-1] / bal["Total Assets"].iloc[-1] if bal["Total Assets"].iloc[
                                                                                         -1] != 0 else 1.0
    debt_pass = debt_ratio <= CONFIG["MAX_DEBT_RATIO"]

    # 4. Piotroski F-Score (满分9分，≥7分=财务健康) - 修复：兼容缺失字段+纯英文
    f_score = 0
    # 盈利能力 (4分)
    f_score += 1 if fin["Net Income"].iloc[-1] > 0 else 0
    f_score += 1 if cash["Free Cash Flow"].iloc[-1] > 0 else 0
    f_score += 1 if (fin["Net Income"].iloc[-1] > fin["Net Income"].iloc[-2]) else 0
    f_score += 1 if (cash["Free Cash Flow"].iloc[-1] > fin["Net Income"].iloc[-1]) else 0
    # 财务健康 (3分)
    f_score += 1 if (debt_ratio < (bal["Total Liabilities"].iloc[-2] / bal["Total Assets"].iloc[-2])) else 0 if \
    bal["Total Assets"].iloc[-2] != 0 else 0
    f_score += 1 if (
                "Current Ratio" in bal.columns and bal["Current Ratio"].iloc[-1] > bal["Current Ratio"].iloc[-2]) else 0
    f_score += 1 if (
                "Common Stock" in bal.columns and bal["Common Stock"].iloc[-1] == bal["Common Stock"].iloc[-2]) else 0
    # 运营效率 (2分)
    f_score += 1 if ("Inventory" in bal.columns and bal["Inventory"].iloc[-1] < bal["Inventory"].iloc[-2]) else 0
    f_score += 1 if (
                "Total Revenue" in fin.columns and fin["Total Revenue"].iloc[-1] > fin["Total Revenue"].iloc[-2]) else 0
    piotroski_pass = f_score >= CONFIG["MIN_PIOTROSKI"]

    # 封装结果 - 核心修复2：全部用英文键名，和后续索引完全匹配
    metrics = {
        "ticker": ticker,
        "roe_3y": round(roe_3y, 4),
        "roe_pass": roe_pass,
        "fcf_ratio": round(fcf_ratio, 4),
        "fcf_pass": fcf_pass,
        "debt_ratio": round(debt_ratio, 4),
        "debt_pass": debt_pass,
        "piotroski_score": f_score,
        "piotroski_pass": piotroski_pass,
        "is_qualified": roe_pass and fcf_pass and debt_pass and piotroski_pass
    }
    return metrics


# ===================== 模块2：全市场量化筛选 - 选出5%顶尖核心公司【修复空值报错】 =====================
def screen_core_stocks(ticker_list):
    """全市场筛选：从股票列表中选出符合所有财务指标的核心公司，打造核心观察池【修复0标的报错】"""
    core_pool = []
    total = len(ticker_list)
    print(f"开始筛选全市场 {total} 只股票，筛选标准：ROE连续3年>15%+自由现金流达标+低负债+财务健康分≥7分")

    for ticker in ticker_list:
        try:
            metrics = calculate_financial_metrics(ticker)
            if metrics and metrics["is_qualified"]:
                core_pool.append(metrics)
        except Exception as e:
            continue

    core_df = pd.DataFrame(core_pool)
    print(f"筛选完成！共选出 {len(core_df)} 只核心标的，占比 {len(core_df) / total * 100:.1f}%")
    return core_df


# ===================== 模块3：DCF+PEG双模型估值 - 计算内在价值区间【价值为锚】 =====================
def calculate_intrinsic_value(ticker):
    """计算股票内在价值区间：DCF现金流折现模型（主） + PEG修正（辅），返回内在价值下沿【修复空值】"""
    stock = yf.Ticker(ticker)
    try:
        fin = stock.financials.T
        cash = stock.cashflow.T
    except:
        return None

    if fin.empty or cash.empty or "Free Cash Flow" not in cash.columns:
        return None

    # 1. DCF核心计算（保守估值）
    fcf = cash["Free Cash Flow"].iloc[-1]
    revenue_growth = (fin["Total Revenue"].iloc[-1] / fin["Total Revenue"].iloc[
        -2] - 1) if "Total Revenue" in fin.columns else 0.08
    growth_rate = min(revenue_growth, 0.15)

    fcf_forecast = [fcf * (1 + growth_rate) ** i for i in range(1, 6)]
    terminal_value = fcf_forecast[-1] * (1 + CONFIG["DCF_TERM_GROWTH"]) / (
                CONFIG["DCF_DISCOUNT_RATE"] - CONFIG["DCF_TERM_GROWTH"])
    dcf_value = sum(
        [f / (1 + CONFIG["DCF_DISCOUNT_RATE"]) ** i for i, f in enumerate(fcf_forecast, 1)]) + terminal_value / (
                            1 + CONFIG["DCF_DISCOUNT_RATE"]) ** 5
    shares_outstanding = stock.info.get("sharesOutstanding", 1e9)  # 兜底默认值
    dcf_per_share = dcf_value / shares_outstanding

    # 2. PEG修正
    pe = stock.info.get("trailingPE", 20)
    eps_growth = (fin["Basic EPS"].iloc[-1] / fin["Basic EPS"].iloc[-2] - 1) if "Basic EPS" in fin.columns else 0.05
    peg = pe / (eps_growth * 100) if eps_growth > 0 else 3
    peg_adjust = 0.9 if peg < 1 else 1.1

    intrinsic_value_floor = dcf_per_share * peg_adjust
    return round(intrinsic_value_floor, 2) if intrinsic_value_floor > 0 else None


# ===================== 模块4：技术面分析 - 计算关键价位 =====================
def calculate_technical_levels(ticker, lookback_days=720):
    """计算技术面关键价位：200日均线、布林带下轨、历史强支撑位 + 结合价值的三级关键价位"""
    try:
        hist = yf.download(ticker, period=f"{lookback_days}d", interval="1d", progress=False)
    except:
        return None
    if hist.empty:
        return None

    hist["MA200"] = ta.trend.SMAIndicator(hist["Close"], window=200).sma_indicator()
    bollinger = ta.volatility.BollingerBands(hist["Close"], window=20, window_dev=2)
    hist["BB_low"] = bollinger.bollinger_lband()
    support_level = hist["Low"].rolling(60).min().iloc[-1]

    intrinsic_value = calculate_intrinsic_value(ticker)
    if not intrinsic_value:
        return None

    A_buy = max(intrinsic_value * CONFIG["A_BUY_DISCOUNT"], hist["MA200"].iloc[-1] * 0.9)
    B_buy = max(intrinsic_value * CONFIG["B_BUY_DISCOUNT"], hist["BB_low"].iloc[-1])
    observe_line = hist["MA200"].iloc[-1] * CONFIG["OBSERVE_LINE_MULTI"]

    levels = {
        "ticker": ticker,
        "intrinsic_value": intrinsic_value,
        "MA200": round(hist["MA200"].iloc[-1], 2),
        "support_level": round(support_level, 2),
        "A_buy": round(A_buy, 2),
        "B_buy": round(B_buy, 2),
        "observe_line": round(observe_line, 2),
        "current_price": round(hist["Close"].iloc[-1], 2)
    }
    return levels


# ===================== 模块5：金字塔仓位管理算法【仓位为盾】核心实现 =====================
def pyramid_position_strategy(ticker, total_capital):
    tech_levels = calculate_technical_levels(ticker)
    if not tech_levels:
        return "⚠️ 数据不足，无法生成仓位策略"

    current_price = tech_levels["current_price"]
    A_buy = tech_levels["A_buy"]
    B_buy = tech_levels["B_buy"]
    observe_line = tech_levels["observe_line"]

    position_advice = []
    if current_price >= A_buy:
        action = f"轻仓建仓：买入 {total_capital * CONFIG['PYRAMID_FIRST_BUY']:.0f} 元 (总资金20%)"
        mentality = "成本不错，上车即可，后续涨跌不慌，价值锚兜底"
        position_advice.append(f"✅ 当前价格：{current_price} | A级买点：{A_buy} → {action}")
        position_advice.append(f"💡 心态：{mentality}")

    elif B_buy <= current_price < A_buy:
        first_buy = total_capital * CONFIG["PYRAMID_FIRST_BUY"]
        second_buy = total_capital * CONFIG["PYRAMID_SECOND_BUY"]
        action = f"加仓：在20%基础上再加仓 {second_buy:.0f} 元，累计持仓50%({first_buy + second_buy:.0f}元)"
        mentality = "感谢市场打折，你的平均成本极低，这是钻石坑，越跌越开心（前提基本面不变）"
        position_advice.append(f"✅ 当前价格：{current_price} | B级买点：{B_buy} → {action}")
        position_advice.append(f"💡 心态：{mentality}")

    elif current_price < observe_line:
        action = "🚫 立即止买！一毛钱都不要加仓！优先核验公司基本面是否恶化！"
        mentality = "跌破观察线不是卖出信号，是警报信号。先停手，再分析，情绪杀跌≠基本面变坏"
        position_advice.append(f"⚠️ 当前价格：{current_price} | 观察线：{observe_line} → {action}")
        position_advice.append(f"💡 心态：{mentality}")
        metrics = calculate_financial_metrics(ticker)
        if metrics and metrics["is_qualified"]:
            position_advice.append("✅ 基本面核验结果：无恶化，属于市场情绪错杀，拿住筹码即可，趋势企稳后补仓剩余50%")
        else:
            position_advice.append("❌ 基本面核验结果：已恶化！等待股价反弹至最近压力位，分批减仓/清仓，减少损失")

    position_advice.append("📈 上涨策略：成本优势是护城河，不要轻易卖飞，涨50%/1倍都不是卖点，只有基本面恶化才考虑减仓")
    position_advice.append(
        f"⚡ Call期权建议：可用≤{CONFIG['MAX_CALL_RATIO'] * 100}%总资金买CALL，切记：CALL是锦上添花，核心仓位永远是正股")

    return "\n".join(position_advice)


# ===================== 模块6：基本面恶化判定（唯一止损标准，核心铁律） =====================
def judge_fundamental_deterioration(ticker):
    metrics = calculate_financial_metrics(ticker)
    stock = yf.Ticker(ticker)
    try:
        fin = stock.financials.T
    except:
        return "无法核验基本面"

    if not metrics or fin.empty:
        return "无法核验基本面"

    deterioration_signals = []
    if metrics["roe_3y"] < CONFIG["MIN_ROE"]:
        deterioration_signals.append("ROE连续跌破15%，盈利能力下降")
    if metrics["fcf_ratio"] < 0:
        deterioration_signals.append("自由现金流转负，利润是账面富贵，无真金白银")
    if metrics["debt_ratio"] > CONFIG["MAX_DEBT_RATIO"] + 0.2:
        deterioration_signals.append("资产负债率飙升，抗风险能力大幅下降")
    if "Total Revenue" in fin.columns and fin["Total Revenue"].iloc[-1] < fin["Total Revenue"].iloc[-2] and \
            fin["Total Revenue"].iloc[-2] < fin["Total Revenue"].iloc[-3]:
        deterioration_signals.append("营收连续2年下滑，主营业务增长乏力")

    if len(deterioration_signals) >= 2:
        return f"❌ 基本面已恶化！触发止损条件：{'; '.join(deterioration_signals)} → 建议反弹至压力位分批减仓"
    else:
        return f"✅ 基本面无恶化！当前下跌仅为市场情绪波动 → 坚定持有，无需止损"


# ===================== 模块7：情绪按摩+案例输出 =====================
def emotional_massage(situation_type):
    if situation_type not in EMOTIONAL_SUPPORT:
        return "保持耐心，价值投资的本质是慢慢变富"
    case = np.random.choice(list(INVESTMENT_CASES.values()))
    massage = f"{EMOTIONAL_SUPPORT[situation_type]}\n\n📜 投资大师案例参考：{case}"
    return massage


# ===================== 主函数：整合所有模块，一键运行完整策略【修复核心：0标的判断】 =====================
def value_guard_ai(ticker, total_capital, ticker_list=None):
    print("=" * 80)
    print("🔥 价值守卫者AI (ValueGuard AI) - 价值为锚，仓位为盾 🔥")
    print(f"📅 运行时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"🎯 目标标的：{ticker} | 计划投入资金：{total_capital:,} 元")
    print("=" * 80)

    # 步骤1：筛选核心观察池 - 核心修复3：增加空值判断，解决0标的报错
    if ticker_list:
        core_pool = screen_core_stocks(ticker_list)
        if not core_pool.empty:
            print(
                f"\n【步骤1：核心观察池筛选结果】\n{core_pool[['ticker', 'roe_3y', 'piotroski_score']].to_string(index=False)}")
        else:
            print(f"\n【步骤1：核心观察池筛选结果】\n⚠️ 本次筛选无符合条件的核心标的，跳过筛选步骤")

    # 步骤2：计算内在价值+技术关键价位
    print("\n【步骤2：价值锚+关键作战价位】")
    tech_levels = calculate_technical_levels(ticker)
    if tech_levels:
        for k, v in tech_levels.items():
            print(f"✅ {k}: {v}")
    else:
        print("⚠️ 技术面数据不足，无法计算关键价位")

    # 步骤3：金字塔仓位管理策略
    print("\n【步骤3：核心仓位策略（重中之重）】")
    position_strategy = pyramid_position_strategy(ticker, total_capital)
    print(position_strategy)

    # 步骤4：基本面恶化核验
    print("\n【步骤4：基本面核验（铁律：只看基本面止损）】")
    fundamental_judge = judge_fundamental_deterioration(ticker)
    print(fundamental_judge)

    # 步骤5：情绪按摩+心理建设
    print("\n【步骤5：投资心态建设（穿越周期必备）】")
    print(emotional_massage("panic_sell"))
    print("=" * 80)


# ===================== 测试运行：一键启动 =====================
if __name__ == "__main__":
    # 测试参数：标的=苹果(AAPL)，计划投入资金=100000元
    TARGET_TICKER = "AAPL"
    TOTAL_CAPITAL = 100000
    # 美股核心标的列表（可替换为A股：600519.SS 茅台，港股：0700.HK 腾讯）
    TICKER_LIST = [        '0168.HK', '3690.HK', '1579.HK', '9988.HK', '600459.SS', '600598.SS',
        '601611.SS', '002043.SZ', '000895.SZ', '6690.HK', '000937.SZ',
        '1811.HK', 'DIDIY', '600887.SS', '002415.SS',
        '1277.HK', '6668.HK', '9888.HK', '1730.HK',
        '000661.SZ', '000858.SZ',
        '002372.SZ', '002475.SZ', '002555.SZ',
        '002648.SZ', '002833.SZ', '002884.SS', '600803.SS', '601100.SS',
        '601882.SS', '603195.SS', '603279.SS', '603288.SS', '603444.SS',
        '603565.SS', '603568.SS', '0322.HK',
        '0700.HK', '1428.HK', '1692.HK',
        '1969.HK', '2360.HK', '2442.HK', '2318.HK',
        '3880.HK', '3998.HK', '300124.SZ',
        '300415.SZ', '300760.SS', '300979.SZ', 'BIDU',
        '300750.SZ', 'PDD', 'BABA', 'MPNGY', '600276.SS', '000998.SZ', '600820.SS',
        'VIPS', 'RLX', 'XPEV', 'MNSO', '1810.HK',
        'MO', 'AMAT', 'VIRT', 'HII', '6626.HK', '1209.HK', '2602.HK', '9896.HK', '9930.HK',
        '603082.SS', '600132.SS', 'IPG', '601225.SS', 'APH', '002027.SZ', '0151.HK',
        '600188.SS', '1171.HK', 'TER', 'MGM', 'PHM', '0303.HK', '002605.SZ',
        'CDNS', 'META', 'GOOGL', 'GOOG', 'DOV', '002677.SZ', 'URI', 'TT',
        '603325.SS', 'NFLX', '1050.HK', 'BR', 'MMC', '600096.SS', '1585.HK', '9992.HK',
        'DG', '600519.SS', '2165.HK', '002032.SZ', '002415.SZ', 'DFS', 'PG', 'HON', 'FDS',
        '001326.SZ', 'EMR', 'K', '3658.HK', '000933.SZ', 'TPR',
        'ROL', 'TGT', 'CTAS', 'BX', '600779.SS', 'OMC', 'NKE', 'CHRW',
        'AMT', 'UNP', 'PSA', 'ZTS',
        'ALLE', 'HSY', 'PEP', 'UPS', '600961.SS',
        '1523.HK', 'GWW', 'AMP', '2373.HK', 'SHW', 'SPG', '000707.SZ', '2367.HK',
        'IDXX', 'WAT', 'AMGN', 'AAPL', '0331.HK', 'DVA', 'VRSK', 'CL',
        '601058.SS', '603043.SS', '1283.HK', 'EFX', 'RSG', '000921.SZ', '0921.HK',
        '1044.HK', '002266.SZ', '002959.SZ', '600729.SS', '000807.SZ',
        '300638.SZ', '603119.SS', '600612.SS', '603283.SS', '001311.SZ',
        '0669.HK', 'PH', '601089.SS', 'KR', '601899.SS', '2899.HK', 'MKTX', '1681.HK',
        'PKG', 'CPRT', '2276.HK', 'HUBB', '603193.SS', '001337.SZ',
        '002847.SZ', '603173.SS', '1161.HK', 'AVY', 'FAST', '2669.HK',
        '3306.HK', '9618.HK', 'VLTO', 'CHTR', 'JD', '000538.SZ', '0836.HK',

        # 以下为新增的股票（A股）
        '002056.SZ', '002884.SZ', '600563.SS', '600845.SS', '601168.SS', '603360.SS',
        '300033.SZ', '300628.SZ', '300832.SZ', '000848.SZ', '002158.SZ', '002690.SZ',
        '600436.SS', '600976.SS', '601918.SS', '603025.SS', '603088.SS', '603198.SS',
        '603369.SS', '300653.SZ', '300770.SZ',

        # 以下为新增的股票（港股）
        '1425.HK', '1979.HK', '3316.HK', '0388.HK', '0536.HK',
        '2293.HK', '2660.HK', '4332.HK']

    # 一键运行完整智能体
    value_guard_ai(TARGET_TICKER, TOTAL_CAPITAL, TICKER_LIST)