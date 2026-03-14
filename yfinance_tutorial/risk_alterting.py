import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings

warnings.filterwarnings('ignore')


class AdvancedMarketRiskSystem:
    """
    高级市场风险预测系统
    整合仓位、两融、情绪、历史规律
    """

    def __init__(self):
        # 风险阈值配置（可根据历史回测优化）
        self.thresholds = {
            'private_fund_position': 85.0,  # 私募仓位预警线
            'margin_balance_growth_ratio': 0.15,  # 两融余额短期涨幅阈值（如两周）
            'financing_buy_ratio': 11.0,  # 融资买入占比预警线
            'index_divergence_percentile': 90.0,  # 指数分化度百分位预警线
            'extreme_turnover': 30000,  # 天量成交额阈值（亿元）
        }
        self.history_top_signals = []  # 记录历史顶部信号

    def get_institutional_data(self):
        """
        获取机构仓位数据（示例：需接入专业数据源）
        返回：dict {'private_position':, 'large_private_position':}
        """
        # 示例：此处应替换为从Wind API、私募排排网API或专业数据库获取的真实数据
        # 以下为模拟数据，基于[citation:7]
        data = {
            'private_position': 83.16,  # 股票私募仓位指数(%)
            'large_private_position': 86.11,  # 百亿私募仓位(%)
            'full_position_ratio': 69.44,  # 满仓私募占比(%)
        }
        return data

    def get_margin_data(self):
        """
        获取两融数据（示例：akshare可能提供部分数据）
        返回：dict {'margin_balance':, 'financing_buy_amt':, 'total_turnover':}
        """
        # 示例：akshare接口 (需要检查可用性)
        # import akshare as ak
        # margin_data = ak.stock_margin_sse(start_date="20260101")
        # 以下为模拟数据，基于[citation:2]
        data = {
            'margin_balance': 26047.0,  # 两融余额(亿元)
            'financing_buy_amt': 1800.0,  # 融资买入额(亿元) - 估算
            'total_turnover': 28800.0,  # 市场总成交额(亿元)
        }
        # 计算融资买入占比
        data['financing_buy_ratio'] = (data['financing_buy_amt'] / data['total_turnover']) * 100 if data[
                                                                                                        'total_turnover'] > 0 else 0
        return data

    def calculate_index_divergence(self, lookback_days=60):
        """
        计算风格指数分化度（需历史数据）
        返回当前分化度在历史中的百分位
        """
        # 示例：需要创业板指和中证红利的历史价格数据
        # 此处简化处理，假设已获取数据并计算
        # 逻辑：计算过去N日创业板指/中证红利的收益率差，并求其在历史区间内的百分位
        current_divergence = 0.35  # 模拟当前收益差为35%
        historical_divergence = np.random.normal(0.1, 0.2, 1000)  # 模拟历史数据
        percentile = (current_divergence > historical_divergence).mean() * 100
        return percentile

    def check_extreme_reversal_patterns(self, market_data):
        """
        检查历史极值反转模式
        基于[citation:3][citation:9]中的规律
        """
        warnings = []
        # 模式1：急涨后的调整风险
        if market_data.get('index_short_term_gain', 0) > 30:  # 假设指数短期涨幅超30%
            warnings.append(
                f"⚠️ 指数短期急涨{market_data['index_short_term_gain']}%，触发历史回调模式（平均回调幅度约15%）")

        # 模式2：风格极端分化
        divergence_percentile = self.calculate_index_divergence()
        if divergence_percentile > self.thresholds['index_divergence_percentile']:
            warnings.append(f"⚠️ 风格指数分化度处于历史{divergence_percentile:.1f}%分位，警惕均值回归反转[citation:3]")

        return warnings

    def generate_risk_report(self):
        """生成综合风险报告"""
        print("=" * 70)
        print(f"📊 高级市场风险预测系统报告 - {datetime.now().strftime('%Y-%m-%d')}")
        print("=" * 70)

        # 1. 获取数据
        inst_data = self.get_institutional_data()
        margin_data = self.get_margin_data()

        # 2. 计算风险信号
        risk_signals = []

        # 机构仓位风险
        if inst_data['private_position'] > self.thresholds['private_fund_position']:
            risk_signals.append({
                '指标': '私募仓位',
                '数值': f"{inst_data['private_position']}%",
                '状态': '⚠️高位',
                '影响': '增量资金潜力下降，机构调仓灵活度降低'
            })

        # 杠杆资金风险
        if margin_data.get('financing_buy_ratio', 0) > self.thresholds['financing_buy_ratio']:
            risk_signals.append({
                '指标': '融资买入占比',
                '数值': f"{margin_data['financing_buy_ratio']:.2f}%",
                '状态': '⚠️过热',
                '影响': '杠杆情绪亢奋，市场波动性可能加剧'
            })

        if margin_data['margin_balance'] > 26000:  # 历史新高阈值
            risk_signals.append({
                '指标': '两融余额',
                '数值': f"{margin_data['margin_balance']}亿元",
                '状态': '⚠️历史新高',
                '影响': '杠杆总额已达极致，对后续买盘支持构成压力[citation:2]'
            })

        # 3. 检查历史反转模式
        pattern_warnings = self.check_extreme_reversal_patterns({'index_short_term_gain': 25})  # 示例数据

        # 4. 输出报告
        print("\n🔍【核心风险指标扫描】")
        if risk_signals:
            for sig in risk_signals:
                print(f"- {sig['指标']}: {sig['数值']} ({sig['状态']}) | 影响: {sig['影响']}")
        else:
            print("- 未触发核心风险阈值。")

        print("\n📜【历史模式匹配】")
        if pattern_warnings:
            for warn in pattern_warnings:
                print(warn)
        else:
            print("- 未匹配到典型的历史顶部反转模式。")

        # 5. 综合评分与情景推演（简化版）
        total_risk_score = len(risk_signals) * 20 + len(pattern_warnings) * 15
        print(f"\n🎯【综合风险评分】: {total_risk_score}/100")

        if total_risk_score >= 60:
            print("📢 综合结论：高风险区间")
            print("   建议：降低总体仓位，尤其减持杠杆资金和情绪驱动的热门板块。")
            print("         增加低估值、高股息等防御性资产配置[citation:3][citation:10]。")
            print("         密切关注两融余额变化和成交额是否能持续[citation:2]。")
        elif total_risk_score >= 30:
            print("📢 综合结论：中等风险区间")
            print("   建议：保持中性仓位，优化结构，向有业绩支撑且未过度拥挤的板块倾斜。")
        else:
            print("📢 综合结论：低风险区间")
            print("   建议：在控制整体风险敞口的前提下，可积极寻找结构性机会。")

        print("\n" + "=" * 70)


# 运行系统
if __name__ == "__main__":
    system = AdvancedMarketRiskSystem()
    system.generate_risk_report()