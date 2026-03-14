import pandas as pd
import numpy as np
import akshare as ak
import tushare as ts
import yfinance as yf
import requests
from datetime import datetime, timedelta
import warnings

warnings.filterwarnings('ignore')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


class PositionRiskMonitor:
    """
    仓位风险监控系统
    每天运行一次，提供仓位风险提示
    """

    def __init__(self):
        # 初始化参数
        self.thresholds = {
            'turnover_amount': 30000,  # 3万亿天量阈值（亿元）
            'turnover_rate': 4.0,  # 换手率阈值%
            'margin_buy_ratio': 11.0,  # 融资买入占比阈值%
            'north_outflow': -80,  # 北向净流出阈值（亿元）
            'pcr_ratio': 1.2,  # 期权PCR阈值
            'industry_concentration': 45.0,  # 行业集中度阈值%
            'fund_position': 90.0,  # 基金仓位阈值%
            'volume_drop': 25.0,  # 成交量萎缩阈值%
            'days_to_check': 5,  # 天量后观察天数
        }

        self.risk_levels = {
            'LOW': '🟢 低风险',
            'MEDIUM': '🟡 中风险',
            'HIGH': '🟠 高风险',
            'EXTREME': '🔴 极高风险'
        }

    def get_market_data(self):
        """获取市场基础数据"""
        try:
            # 使用akshare获取A股数据
            # 1. 获取A股成交额
            market_data = ak.stock_zh_a_spot_em()
            total_turnover = market_data['成交额'].astype(float).sum() / 1e8  # 转换为亿元

            # 2. 获取北向资金
            north_data = ak.stock_hsgt_north_net_flow_in_em()
            north_flow = north_data.iloc[-1]['value'] if len(north_data) > 0 else 0

            # 3. 获取融资融券数据
            margin_data = ak.stock_margin_sse(summary="True")
            margin_buy = margin_data.iloc[-1]['rzrqye'] if len(margin_data) > 0 else 0

            # 4. 获取主要指数数据
            index_data = ak.stock_zh_index_spot()
            sh_index = index_data[index_data['名称'] == '上证指数']
            sz_index = index_data[index_data['名称'] == '深证成指']

            sh_close = float(sh_index.iloc[0]['最新价']) if len(sh_index) > 0 else 0
            sz_close = float(sz_index.iloc[0]['最新价']) if len(sz_index) > 0 else 0

            return {
                'total_turnover': total_turnover,  # 亿元
                'north_flow': north_flow,  # 亿元
                'margin_buy': margin_buy,  # 亿元
                'sh_close': sh_close,
                'sz_close': sz_close
            }
        except Exception as e:
            print(f"获取市场数据出错: {e}")
            return None

    def calculate_technical_indicators(self):
        """计算技术指标"""
        try:
            # 获取历史数据计算均线
            sh_index = ak.stock_zh_index_daily(symbol="sh000001")
            sh_index['date'] = pd.to_datetime(sh_index['date'])
            sh_index.set_index('date', inplace=True)

            # 计算20日均线
            ma20 = sh_index['close'].rolling(window=20).mean().iloc[-1]
            current_price = sh_index['close'].iloc[-1]

            # 计算价格相对20日线的位置
            ma20_position = (current_price - ma20) / ma20 * 100

            return {
                'ma20': ma20,
                'current_price': current_price,
                'ma20_position': ma20_position,
                'above_ma20': current_price > ma20
            }
        except Exception as e:
            print(f"计算技术指标出错: {e}")
            return None

    def analyze_liquidity_risk(self, market_data):
        """分析流动性风险"""
        risks = []
        warnings = []

        if not market_data:
            return risks, warnings

        turnover = market_data['total_turnover']

        # 天量成交额检查
        if turnover > self.thresholds['turnover_amount']:
            risks.append({
                '指标': '天量成交额',
                '数值': f"{turnover:.2f}亿元",
                '阈值': f">{self.thresholds['turnover_amount']}亿元",
                '风险': '极高',
                '说明': '流动性极致释放，短期过热风险显著'
            })
            warnings.append("⚠️ 天量成交：警惕短期过热风险")

        # 北向资金检查
        if market_data['north_flow'] < self.thresholds['north_outflow']:
            risks.append({
                '指标': '北向资金净流出',
                '数值': f"{market_data['north_flow']:.2f}亿元",
                '阈值': f"<{self.thresholds['north_outflow']}亿元",
                '风险': '高',
                '说明': '外资大幅流出，市场情绪谨慎'
            })
            warnings.append("⚠️ 北向资金大幅流出")

        # 融资买入占比
        margin_ratio = (market_data['margin_buy'] / (turnover * 100)) * 100 if turnover > 0 else 0
        if margin_ratio > self.thresholds['margin_buy_ratio']:
            risks.append({
                '指标': '融资买入占比',
                '数值': f"{margin_ratio:.2f}%",
                '阈值': f">{self.thresholds['margin_buy_ratio']}%",
                '风险': '高',
                '说明': '杠杆情绪进入危险区域'
            })
            warnings.append("⚠️ 融资买入占比过高，杠杆风险上升")

        return risks, warnings

    def analyze_structure_risk(self):
        """分析结构性风险"""
        risks = []
        warnings = []

        try:
            # 获取行业数据（示例，实际需要更详细的行业数据）
            industry_data = ak.stock_board_industry_name_em()

            # 假设前5大行业成交占比（这里需要实际数据）
            # 实际情况需要获取各行业成交额数据
            top5_concentration = 42.5  # 示例值，实际应从数据计算

            if top5_concentration > self.thresholds['industry_concentration']:
                risks.append({
                    '指标': '行业集中度',
                    '数值': f"{top5_concentration:.1f}%",
                    '阈值': f">{self.thresholds['industry_concentration']}%",
                    '风险': '中',
                    '说明': '资金过度拥挤，轮动失败风险上升'
                })
                warnings.append("⚠️ 行业集中度过高")

            # 基金仓位数据（需要从Wind或其他数据源获取）
            # 这里使用示例数据
            fund_position = 89.5  # 示例值

            if fund_position > self.thresholds['fund_position']:
                risks.append({
                    '指标': '基金仓位',
                    '数值': f"{fund_position:.1f}%",
                    '阈值': f">{self.thresholds['fund_position']}%",
                    '风险': '高',
                    '说明': '公募资金弹药接近枯竭'
                })
                warnings.append("⚠️ 基金仓位处于历史高位")

        except Exception as e:
            print(f"分析结构性风险出错: {e}")

        return risks, warnings

    def check_technical_signals(self, tech_data):
        """检查技术信号"""
        risks = []
        warnings = []

        if not tech_data:
            return risks, warnings

        # 检查是否跌破20日线
        if not tech_data['above_ma20']:
            risks.append({
                '指标': '20日均线',
                '数值': f"当前{tech_data['current_price']:.2f}，均线{tech_data['ma20']:.2f}",
                '阈值': '跌破20日线',
                '风险': '中',
                '说明': '技术性抛压可能触发负反馈'
            })
            warnings.append("⚠️ 已跌破20日均线")

        return risks, warnings

    def get_market_sentiment(self):
        """获取市场情绪指标"""
        sentiment = {
            'liquidity': '正常',
            'leverage': '适中',
            'foreign': '中性',
            'technical': '正常',
            'structure': '正常'
        }

        try:
            # 这里可以添加更多情绪指标
            # 如期权PCR、股指期货基差等
            pass

        except Exception as e:
            print(f"获取情绪指标出错: {e}")

        return sentiment

    def generate_scenario_analysis(self, risks):
        """生成情景分析"""
        scenarios = []

        # 计算风险分数
        risk_score = 0
        for risk in risks:
            if risk['风险'] == '极高':
                risk_score += 4
            elif risk['风险'] == '高':
                risk_score += 3
            elif risk['风险'] == '中':
                risk_score += 2
            else:
                risk_score += 1

        # 根据风险分数确定情景
        if risk_score >= 10:
            scenario = {
                '情景': '深度调整(>10%)',
                '概率': '15%',
                '条件': '多重风险共振',
                '操作': '降低仓位至中性，增加对冲'
            }
        elif risk_score >= 6:
            scenario = {
                '情景': '短期回调(-5%~-8%)',
                '概率': '55%',
                '条件': '部分风险指标触发',
                '操作': '减仓拥挤板块，增配防御资产'
            }
        else:
            scenario = {
                '情景': '高位震荡后突破',
                '概率': '30%',
                '条件': '风险可控，资金轮动有序',
                '操作': '聚焦景气赛道，控制仓位'
            }

        scenarios.append(scenario)
        return scenarios, risk_score

    def generate_recommendations(self, risk_score, scenarios):
        """生成投资建议"""
        recommendations = []

        if risk_score >= 10:
            recommendations.extend([
                "🔴 极高风险区域建议：",
                "1. 立即降低整体仓位至50%以下",
                "2. 增加黄金、国债等防御性资产配置",
                "3. 避免追高，特别是拥挤赛道",
                "4. 设置严格止损位",
                "5. 密切关注北向资金和政策变化"
            ])
        elif risk_score >= 6:
            recommendations.extend([
                "🟠 高风险区域建议：",
                "1. 适度降低仓位至60-70%",
                "2. 向低估值、高股息板块倾斜",
                "3. 减少杠杆使用",
                "4. 分批减仓而非一次性清仓",
                "5. 关注20日均线支撑"
            ])
        else:
            recommendations.extend([
                "🟡 中风险区域建议：",
                "1. 维持中性仓位70-80%",
                "2. 优化持仓结构，去弱留强",
                "3. 关注行业轮动机会",
                "4. 设置动态止盈止损",
                "5. 控制单一个股仓位"
            ])

        return recommendations

    def run_daily_check(self):
        """执行每日检查"""
        print("=" * 60)
        print(f"📊 仓位风险监控报告 - {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        print("=" * 60)

        # 获取数据
        print("\n📈 正在获取市场数据...")
        market_data = self.get_market_data()
        tech_data = self.calculate_technical_indicators()

        if not market_data:
            print("❌ 无法获取市场数据，请检查网络连接")
            return

        # 分析各项风险
        print("\n🔍 正在分析流动性风险...")
        liquidity_risks, liquidity_warnings = self.analyze_liquidity_risk(market_data)

        print("🔍 正在分析结构性风险...")
        structure_risks, structure_warnings = self.analyze_structure_risk()

        print("🔍 正在分析技术风险...")
        tech_risks, tech_warnings = self.check_technical_signals(tech_data)

        # 合并所有风险
        all_risks = liquidity_risks + structure_risks + tech_risks
        all_warnings = liquidity_warnings + structure_warnings + tech_warnings

        # 获取市场情绪
        sentiment = self.get_market_sentiment()

        # 生成情景分析
        scenarios, risk_score = self.generate_scenario_analysis(all_risks)

        # 生成建议
        recommendations = self.generate_recommendations(risk_score, scenarios)

        # 打印报告
        print("\n" + "=" * 60)
        print("📋 风险指标概览")
        print("=" * 60)

        if all_risks:
            risk_df = pd.DataFrame(all_risks)
            print(risk_df.to_string(index=False))
        else:
            print("✅ 未发现显著风险信号")

        print("\n" + "=" * 60)
        print("⚠️ 风险警告")
        print("=" * 60)
        if all_warnings:
            for warning in set(all_warnings):
                print(warning)
        else:
            print("✅ 无紧急风险警告")

        print("\n" + "=" * 60)
        print("🎯 情景分析")
        print("=" * 60)
        for scenario in scenarios:
            print(f"情景: {scenario['情景']}")
            print(f"概率: {scenario['概率']}")
            print(f"触发条件: {scenario['条件']}")
            print(f"操作指引: {scenario['操作']}")
            print("-" * 40)

        print("\n" + "=" * 60)
        print("💡 操作建议")
        print("=" * 60)
        for rec in recommendations:
            print(rec)

        print("\n" + "=" * 60)
        print("📊 关键数据")
        print("=" * 60)
        print(f"📈 当日成交额: {market_data['total_turnover']:.2f}亿元")
        print(f"🌏 北向资金: {market_data['north_flow']:.2f}亿元")
        print(f"📊 上证指数: {market_data['sh_close']:.2f}")
        if tech_data:
            print(f"📉 相对20日线: {tech_data['ma20_position']:.2f}%")

        print("\n" + "=" * 60)
        print(f"🏁 综合风险评分: {risk_score}/20")
        risk_level = 'EXTREME' if risk_score >= 10 else 'HIGH' if risk_score >= 6 else 'MEDIUM' if risk_score >= 3 else 'LOW'
        print(f"📊 风险等级: {self.risk_levels[risk_level]}")
        print("=" * 60)

        # 保存报告
        self.save_report(all_risks, scenarios, recommendations, risk_score)

        return {
            'risk_score': risk_score,
            'risk_level': risk_level,
            'warnings': all_warnings,
            'scenarios': scenarios
        }

    def save_report(self, risks, scenarios, recommendations, risk_score):
        """保存报告到文件"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"position_risk_report_{timestamp}.txt"

        with open(filename, 'w', encoding='utf-8') as f:
            f.write(f"仓位风险监控报告\n")
            f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 60 + "\n\n")

            f.write("风险指标:\n")
            if risks:
                for risk in risks:
                    f.write(f"- {risk['指标']}: {risk['数值']} ({risk['风险']}风险)\n")
                    f.write(f"  说明: {risk['说明']}\n\n")

            f.write("\n情景分析:\n")
            for scenario in scenarios:
                f.write(f"- {scenario['情景']} (概率: {scenario['概率']})\n")
                f.write(f"  操作: {scenario['操作']}\n\n")

            f.write("\n操作建议:\n")
            for rec in recommendations:
                f.write(f"{rec}\n")

            f.write(f"\n综合风险评分: {risk_score}/20\n")

        print(f"\n📄 报告已保存至: {filename}")


def setup_daily_scheduler():
    """设置每日定时运行"""
    import schedule
    import time

    monitor = PositionRiskMonitor()

    # 每天收盘后运行（15:30）
    schedule.every().day.at("15:30").do(monitor.run_daily_check)

    print("⏰ 仓位风险监控系统已启动")
    print("⏰ 每天15:30自动运行")
    print("⏰ 按 Ctrl+C 退出")

    try:
        while True:
            schedule.run_pending()
            time.sleep(60)
    except KeyboardInterrupt:
        print("\n👋 系统已退出")


# 主程序
if __name__ == "__main__":
    monitor = PositionRiskMonitor()

    # 执行一次检查
    result = monitor.run_daily_check()

    # 如果要设置定时任务，取消下面这行的注释
    # setup_daily_scheduler()