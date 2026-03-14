#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
滴滴关键指标按周爬取跟踪脚本
功能：按周爬取核心指标、匹配阈值、记录完成情况、生成跟踪日志、适配打分表
数据来源：交通部公示、滴滴财报、官方公告（可修改爬取地址）
适配指标：打分表中所有月度/季度核心指标，支持自动判断达标、拐点触发
"""

import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
from datetime import datetime, timedelta
import os


# -------------------------- 1. 依赖库安装提示（首次运行可执行）--------------------------
def install_dependencies():
    """自动安装所需依赖库"""
    try:
        import requests
        import bs4
        import pandas
    except ImportError:
        print("正在安装所需依赖库（requests、beautifulsoup4、pandas）...")
        os.system("pip install requests beautifulsoup4 pandas -i https://pypi.tuna.tsinghua.edu.cn/simple")
        print("依赖库安装完成！")


# 首次运行执行依赖安装（注释后可跳过）
# install_dependencies()

# -------------------------- 2. 核心配置（可根据实际数据来源修改）--------------------------
# 爬取配置：按周爬取，每周一执行一次（可修改执行周期）
CRAWL_INTERVAL = 7  # 爬取周期（天），7天=1周
START_DATE = datetime.now()  # 开始爬取日期
LOG_PATH = "dididi_indicator_log"  # 日志/结果保存路径
if not os.path.exists(LOG_PATH):
    os.makedirs(LOG_PATH)

# 指标阈值配置（与打分表完全一致，可直接修改适配更新）
INDICATOR_THRESHOLD = {
    # 月度指标（核心合规+运营）
    "双合规订单率": {
        "2026Q1": 80, "2026Q2-Q4": 82,
        "风险阈值": 78, "拐点阈值": 82, "拐点条件": "连续2个月≥82%"
    },
    "车辆合规率": {
        "2026Q1": 75, "2026Q2-Q4": 80,
        "风险阈值": 72, "拐点阈值": 80, "拐点条件": "连续2个月≥80%"
    },
    "司机合规率": {
        "2026全年": 88, "2026Q4": 92,
        "风险阈值": 85, "拐点阈值": 90, "拐点条件": "连续2个月≥90%"
    },
    "合规司机订单增幅": {
        "2026Q2起": 20,
        "风险阈值": 15, "拐点阈值": 25, "拐点条件": "单月≥25%"
    },
    "司机空驶率": {
        "2026Q2起": 28,
        "风险阈值": 32, "拐点阈值": 28, "拐点条件": "连续2个月≤28%"
    },
    "万单投诉率（合规订单）": {
        "全年": 0.9,
        "风险阈值": 1.2, "拐点阈值": 0.8, "拐点条件": "连续2个月≤0.8"
    },
    "平均抽成率": {
        "全年": 16,
        "风险阈值": 17, "拐点阈值": 15, "拐点条件": "连续3个月≤15%"
    },
    # 季度指标（利润+Robotaxi）
    "国内GTV利润率": {
        "2026Q1": 4.0, "2026Q2": 5.5, "2026Q3": 8.0, "2026Q4": 10.0,
        "风险阈值": 7.0, "拐点阈值": 5.5, "拐点条件": "Q2≥5.5%"
    },
    "调整后EBITDA": {
        "2026Q2": 0, "2026Q3": 5, "2026Q4": 8,
        "风险阈值": 0, "拐点阈值": 0, "拐点条件": "Q2转正（≥0）"
    },
    "单均毛利": {
        "2026Q1": 4.0, "2026Q2": 4.5, "2026Q4": 5.5,
        "风险阈值": 5.0, "拐点阈值": 4.5, "拐点条件": "Q2≥4.5元"
    },
    "Robotaxi车队规模": {
        "2026Q2": [500, 1000], "2026Q4": [2000, 3000],
        "风险阈值": 1800, "拐点阈值": 800, "拐点条件": "Q2≥800辆"
    },
    # 其他季度指标可参考上述格式补充，与打分表完全对应
}

# 爬取地址配置（可根据实际数据来源修改，此处为示例地址）
CRAWL_URLS = {
    "交通部公示（合规类指标）": "https://xxxxx.mot.gov.cn/xxxxx",  # 示例：交通部网约车合规公示地址
    "滴滴官方公告（Robotaxi+财务）": "https://xxxxx.didiglobal.com/xxxxx",  # 示例：滴滴官方公告地址
    "行业监测数据（运营类指标）": "https://xxxxx.xxxx.com/xxxxx"  # 示例：第三方行业监测地址
}


# -------------------------- 3. 核心爬取函数（适配不同数据来源）--------------------------
def crawl_indicator_data(url, indicator_type):
    """
    爬取指标数据
    :param url: 爬取地址
    :param indicator_type: 指标类型（"合规类"、"财务类"、"Robotaxi类"、"运营类"）
    :return: 爬取到的指标字典（key=指标名，value=当前值）
    """
    # 模拟浏览器请求（避免被反爬）
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    }

    try:
        response = requests.get(url, headers=headers, timeout=15)
        response.encoding = "utf-8"
        soup = BeautifulSoup(response.text, "html.parser")

        # 初始化指标结果字典
        indicator_data = {}

        # 根据指标类型，解析页面（此处为示例解析逻辑，需根据实际页面结构修改）
        if indicator_type == "合规类":
            # 示例：解析交通部公示的合规类指标（双合规订单率、车辆合规率等）
            compliance_table = soup.find("table", id="compliance-indicator")  # 假设页面表格id
            if compliance_table:
                rows = compliance_table.find_all("tr")[1:]  # 跳过表头
                for row in rows:
                    cols = row.find_all("td")
                    if len(cols) >= 2:
                        indicator_name = cols[0].text.strip()
                        indicator_value = cols[1].text.strip()
                        # 处理数值格式（去除%、单位，转为浮点数/整数）
                        if "%" in indicator_value:
                            indicator_value = float(indicator_value.replace("%", ""))
                        elif indicator_value.isdigit():
                            indicator_value = int(indicator_value)
                        # 匹配打分表中的指标名，存入结果
                        if indicator_name in INDICATOR_THRESHOLD.keys():
                            indicator_data[indicator_name] = indicator_value

        elif indicator_type == "Robotaxi类":
            # 示例：解析滴滴官方公告的Robotaxi类指标（车队规模、覆盖城市等）
            robotaxi_div = soup.find("div", class_="robotaxi-announcement")  # 假设页面div类名
            if robotaxi_div:
                # 车队规模
                fleet_size = robotaxi_div.find("p", string=lambda x: "R2车队规模" in x)
                if fleet_size:
                    fleet_size_value = int(fleet_size.text.strip().split("：")[-1].replace("辆", ""))
                    indicator_data["Robotaxi车队规模"] = fleet_size_value
                # 覆盖城市
                city_count = robotaxi_div.find("p", string=lambda x: "覆盖城市" in x)
                if city_count:
                    city_count_value = int(city_count.text.strip().split("：")[-1].replace("城", ""))
                    indicator_data["Robotaxi覆盖城市"] = city_count_value

        elif indicator_type == "财务类":
            # 示例：解析滴滴财报的财务类指标（GTV利润率、EBITDA等）
            finance_table = soup.find("table", class_="finance-indicator")  # 假设页面表格类名
            if finance_table:
                rows = finance_table.find_all("tr")[1:]
                for row in rows:
                    cols = row.find_all("td")
                    if len(cols) >= 2:
                        indicator_name = cols[0].text.strip()
                        indicator_value = cols[1].text.strip()
                        if "%" in indicator_value:
                            indicator_value = float(indicator_value.replace("%", ""))
                        elif indicator_value.isdigit() or "." in indicator_value:
                            indicator_value = float(indicator_value)
                        if indicator_name in INDICATOR_THRESHOLD.keys():
                            indicator_data[indicator_name] = indicator_value

        elif indicator_type == "运营类":
            # 示例：解析行业监测的运营类指标（司机空驶率、万单投诉率等）
            operation_table = soup.find("table", id="operation-indicator")  # 假设页面表格id
            if operation_table:
                rows = operation_table.find_all("tr")[1:]
                for row in rows:
                    cols = row.find_all("td")
                    if len(cols) >= 2:
                        indicator_name = cols[0].text.strip()
                        indicator_value = cols[1].text.strip()
                        if "%" in indicator_value:
                            indicator_value = float(indicator_value.replace("%", ""))
                        elif indicator_value.isdigit() or "." in indicator_value:
                            indicator_value = float(indicator_value)
                        if indicator_name in INDICATOR_THRESHOLD.keys():
                            indicator_data[indicator_name] = indicator_value

        print(f"【{indicator_type}】爬取完成，获取指标数：{len(indicator_data)}")
        return indicator_data

    except Exception as e:
        print(f"爬取失败！错误信息：{str(e)}")
        return {}


# -------------------------- 4. 指标达标判断与拐点识别--------------------------
def judge_indicator(indicator_name, current_value, history_data=None):
    """
    判断指标达标情况、拐点信号触发状态
    :param indicator_name: 指标名（与打分表、阈值配置一致）
    :param current_value: 当前指标值
    :param history_data: 历史指标数据（用于判断连续月份/季度的拐点）
    :return: 达标状态（str）、拐点触发（bool）、风险触发（bool）、打分建议（int）
    """
    if indicator_name not in INDICATOR_THRESHOLD:
        return "指标未配置阈值", False, False, 0

    threshold = INDICATOR_THRESHOLD[indicator_name]
    history_data = history_data if history_data else []


达标状态 = "未达标"
拐点触发 = False
风险触发 = False
打分建议 = 0

# 根据当前季度，匹配对应阈值（核心逻辑：适配2026年Q1-Q4不同阈值）
current_quarter = f"2026Q{datetime.now().quarter}"

# 1. 处理区间阈值（如Robotaxi车队规模：500-1000辆）
if isinstance(threshold.get(current_quarter, None), list):
    min_thr, max_thr = threshold[current_quarter]
    if min_thr <= current_value <= max_thr:
        达标状态 = "达标"
        打分建议 = 9  # 达标（8-10分，取中间值）
    elif current_value >= threshold["拐点阈值"]:
        达标状态 = "达标（触发拐点）"
        打分建议 = 10
        拐点触发 = True
    elif current_value <= threshold["风险阈值"]:
        达标状态 = "未达标（触发风险）"
        打分建议 = 3  # 未达标（0-4分，取中间值）
        风险触发 = True
    else:
        达标状态 = "基本达标"
        打分建议 = 6  # 基本达标（5-7分，取中间值）

# 2. 处理单一阈值（如双合规订单率：≥80%）
else:
    # 匹配当前季度阈值
    if current_quarter in threshold:
        target_thr = threshold[current_quarter]
    elif "2026Q2-Q4" in threshold and datetime.now().quarter >= 2:
        target_thr = threshold["2026Q2-Q4"]
    elif "2026全年" in threshold:
        target_thr = threshold["2026全年"]
    else:
        target_thr = threshold[list(threshold.keys())[0]]

    # 判断达标情况
    if current_value >= target_thr:  # 正向指标（越高越好）
        达标状态 = "达标"
        打分建议 = 9
        # 判断拐点触发（需结合历史数据）
        if "连续" in threshold["拐点条件"]:
            # 示例：连续2个月≥82%（取历史2条数据判断）
            if "2个月" in threshold["拐点条件"] and len(history_data) >= 2:
                if all(h >= threshold["拐点阈值"] for h in history_data[-2:]):
                    拐点触发 = True
                    达标状态 = "达标（触发拐点）"
                    打分建议 = 10
            elif "3个月" in threshold["拐点条件"] and len(history_data) >= 3:
                if all(h >= threshold["拐点阈值"] for h in history_data[-3:]):
                    拐点触发 = True
                    达标状态 = "达标（触发拐点）"
                    打分建议 = 10
        else:
            if current_value >= threshold["拐点阈值"]:
                拐点触发 = True
                达标状态 = "达标（触发拐点）"
                打分建议 = 10

    elif current_value < threshold["风险阈值"]:  # 触发风险
        达标状态 = "未达标（触发风险）"
        打分建议 = 3
        风险触发 = True

    else:  # 基本达标
        达标状态 = "基本达标"
        打分建议 = 6

return 达标状态, 拐点触发, 风险触发, 打分建议


# -------------------------- 5. 日志与结果保存（适配打分表填写）--------------------------
def save_indicator_result(indicator_data, history_data):
    """
    保存指标爬取结果、判断结果，生成可填入打分表的日志
    :param indicator_data: 当前爬取的指标数据
    :param history_data: 历史指标数据（字典，key=指标名，value=历史值列表）
    """
    # 当前日期（爬取日期）
    current_date = datetime.now().strftime("%Y-%m-%d")
    current_week = f"第{datetime.now().isocalendar()[1]}周"

    # 生成结果字典（适配打分表）
    result_list = []
    for indicator_name, current_value in indicator_data.items():
        # 获取历史数据，判断拐点
        history = history_data.get(indicator_name, [])
        达标状态, 拐点触发, 风险触发, 打分建议 = judge_indicator(indicator_name, current_value, history)
        # 补充阈值信息
        threshold = INDICATOR_THRESHOLD[indicator_name]
        current_quarter = f"2026Q{datetime.now().quarter}"
        if current_quarter in threshold:
            target_thr = threshold[current_quarter]
        elif "2026Q2-Q4" in threshold and datetime.now().quarter >= 2:
            target_thr = threshold["2026Q2-Q4"]
        else:
            target_thr = threshold[list(threshold.keys())[0]]

        result_list.append({
            "爬取日期": current_date,
            "周次": current_week,
            "指标名称": indicator_name,
            "当前值": current_value,
            "当期阈值": target_thr,
            "达标状态": 达标状态,
            "拐点触发": "√" if 拐点触发 else "×",
            "风险触发": "√" if 风险触发 else "×",
            "打分建议（0-10）": 打分建议,
            "备注": threshold["拐点条件"] if 拐点触发 else ""
        })

    # 保存为Excel（可直接复制填入打分表）
    result_df = pd.DataFrame(result_list)
    excel_path = os.path.join(LOG_PATH, f"滴滴指标跟踪_第{datetime.now().isocalendar()[1]}周.xlsx")
    result_df.to_excel(excel_path, index=False, engine="openpyxl")

    # 保存日志文件
    log_path = os.path.join(LOG_PATH, "indicator_crawl_log.txt")
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"\n{'=' * 50}\n")
        f.write(f"爬取时间：{current_date}（{current_week}）\n")
        f.write(f"爬取指标数：{len(indicator_data)}\n")
        f.write(f"触发拐点指标数：{sum(1 for item in result_list if item['拐点触发'] == '√')}\n")
        f.write(f"触发风险指标数：{sum(1 for item in result_list if item['风险触发'] == '√')}\n")
        f.write(f"结果保存路径：{excel_path}\n")

    print(f"\n【结果保存完成】")
    print(f"Excel结果文件：{excel_path}")
    print(f"日志文件：{log_path}")
    print(f"可直接复制Excel中的【当前值、达标状态、打分建议】填入打分表")

    return result_df


# -------------------------- 6. 主函数（按周自动爬取+循环执行）--------------------------
def main():
    """主函数：按周爬取、判断、保存结果，循环执行"""
    print("=" * 60)
    print("          滴滴关键指标按周爬取跟踪脚本（适配打分表）          ")
    print("=" * 60)

    # 初始化历史数据（用于判断连续月份/季度拐点，持久化可改为保存到本地）
    history