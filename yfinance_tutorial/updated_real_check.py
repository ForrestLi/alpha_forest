"""
股票监控系统 - 批量监控并生成HTML报告（增强版）
安装依赖: pip install yfinance pandas numpy schedule requests beautifulsoup4 lxml
"""
import yfinance as yf
import pandas as pd
import numpy as np
import schedule
import time
from datetime import datetime, timedelta
import warnings
import os
import json
import requests
from bs4 import BeautifulSoup

warnings.filterwarnings('ignore')

# 配置部分
class Config:
    # 报告配置
    REPORT_DIR = "stock_reports"
    REPORT_NAME = "stock_monitor_report"

    # 更新的股票列表
    STOCK_LIST = [
        '0168.HK', '1579.HK', '9988.HK', '600459.SS', '600598.SS',
        '601611.SS', '002043.SZ', '000895.SZ', '6690.HK', '000937.SZ',
        '1811.HK', 'DIDIY', '600887.SS', '002415.SZ'
    ]

    # 股票详细配置
    STOCK_CONFIGS = {
        '0168.HK': {'name': '青岛啤酒股份', 'target_price': 75, 'check_news': True, 'check_dividend': True, 'industry': '食品饮料'},
        '1579.HK': {'name': '颐海国际', 'target_price': 15, 'check_news': True, 'check_dividend': True, 'industry': '食品'},
        '9988.HK': {'name': '阿里巴巴', 'target_price': 90, 'check_news': True, 'check_dividend': False, 'industry': '互联网'},
        '600459.SS': {'name': '贵研铂业', 'target_price': 18, 'check_news': True, 'check_dividend': True, 'industry': '有色金属'},
        '600598.SS': {'name': '北大荒', 'target_price': 15, 'check_news': True, 'check_dividend': True, 'industry': '农业'},
        '601611.SS': {'name': '中国核建', 'target_price': 8, 'check_news': True, 'check_dividend': True, 'industry': '建筑'},
        '002043.SZ': {'name': '兔宝宝', 'target_price': 12, 'check_news': True, 'check_dividend': True, 'industry': '建材'},
        '000895.SZ': {'name': '双汇发展', 'target_price': 28, 'check_news': True, 'check_dividend': True, 'industry': '食品加工'},
        '6690.HK': {'name': '海尔智家', 'target_price': 30, 'check_news': True, 'check_dividend': True, 'industry': '家电'},
        '000937.SZ': {'name': '冀中能源', 'target_price': 8, 'check_news': True, 'check_dividend': True, 'industry': '煤炭'},
        '1811.HK': {'name': '中广核电力', 'target_price': 2.5, 'check_news': True, 'check_dividend': True, 'industry': '电力'},
        'DIDIY': {'name': '滴滴', 'target_price': 4, 'check_news': True, 'check_dividend': False, 'industry': '互联网出行'},
        '600887.SS': {'name': '伊利股份', 'target_price': 30, 'check_news': True, 'check_dividend': True, 'industry': '乳制品'},
        '002415.SZ': {'name': '海康威视', 'target_price': 40, 'check_news': True, 'check_dividend': True, 'industry': '安防'},
    }

    # 行业特定的DCF参数（已更保守）
    INDUSTRY_PARAMS = {
        '互联网': {'growth_rate': 0.08, 'discount_rate': 0.14, 'terminal_growth': 0.03},
        '食品饮料': {'growth_rate': 0.05, 'discount_rate': 0.10, 'terminal_growth': 0.02},
        '食品': {'growth_rate': 0.04, 'discount_rate': 0.10, 'terminal_growth': 0.02},
        '食品加工': {'growth_rate': 0.03, 'discount_rate': 0.09, 'terminal_growth': 0.02},
        '乳制品': {'growth_rate': 0.04, 'discount_rate': 0.10, 'terminal_growth': 0.02},
        '有色金属': {'growth_rate': 0.03, 'discount_rate': 0.09, 'terminal_growth': 0.015},
        '农业': {'growth_rate': 0.025, 'discount_rate': 0.09, 'terminal_growth': 0.015},
        '建筑': {'growth_rate': 0.03, 'discount_rate': 0.09, 'terminal_growth': 0.015},
        '建材': {'growth_rate': 0.03, 'discount_rate': 0.09, 'terminal_growth': 0.015},
        '家电': {'growth_rate': 0.04, 'discount_rate': 0.10, 'terminal_growth': 0.02},
        '煤炭': {'growth_rate': 0.02, 'discount_rate': 0.08, 'terminal_growth': 0.01},
        '电力': {'growth_rate': 0.02, 'discount_rate': 0.08, 'terminal_growth': 0.01},
        '互联网出行': {'growth_rate': 0.07, 'discount_rate': 0.13, 'terminal_growth': 0.03},
        '安防': {'growth_rate': 0.05, 'discount_rate': 0.11, 'terminal_growth': 0.02},
        'default': {'growth_rate': 0.03, 'discount_rate': 0.09, 'terminal_growth': 0.015}
    }

    # 监控参数
    CHECK_INTERVAL_MINUTES = 60
    MA_PERIODS = [10, 20, 50]
    PRICE_CHANGE_THRESHOLD = 0.05
    BATCH_SIZE = 3  # 降低以避免请求限制
    MIN_PRICE = 0.01
    MAX_STOCKS_PER_TABLE = 20

    # 新闻关键词
    KEYWORDS = {
        'buyback': ['回购', 'share buyback', 'stock repurchase', 'buyback', 'repurchase'],
        'insider_buying': ['增持', '内部增持', '管理层增持', 'insider buying', 'management buying'],
        'dividend': ['分红', '派息', 'dividend', '股息'],
        'earnings': ['财报', '业绩', 'earnings', 'financial results'],
        'warning': ['预警', 'warning', '风险', '下滑'],
        'acquisition': ['收购', '并购', 'acquisition', 'merger'],
        'guidance': ['展望', 'guidance', '预期', 'forecast'],
        'management_change': ['高管变动', '管理层变动', 'management change'],
        'restructuring': ['重组', 'restructuring', '调整'],
        'new_product': ['新品', '新产品', 'new product'],
    }


# 内在价值计算器（增强保守性）
class AdvancedIntrinsicValueCalculator:
    @staticmethod
    def calculate_dcf_value(fcf, growth_rate, discount_rate, terminal_growth, years=5):
        if fcf <= 0 or growth_rate < 0 or discount_rate <= 0:
            return None
        try:
            present_values = []
            for i in range(1, years + 1):
                future_fcf = fcf * ((1 + growth_rate) ** i)
                pv = future_fcf / ((1 + discount_rate) ** i)
                present_values.append(pv)
            terminal_value = (fcf * ((1 + growth_rate) ** years) * (1 + terminal_growth)) / (
                        discount_rate - terminal_growth)
            pv_terminal = terminal_value / ((1 + discount_rate) ** years)
            intrinsic_value = sum(present_values) + pv_terminal
            return max(intrinsic_value, 0)
        except:
            return None

    @staticmethod
    def calculate_pe_value(current_eps, industry_pe):
        if current_eps and industry_pe:
            return current_eps * industry_pe
        return None

    @staticmethod
    def calculate_pb_value(book_value, industry_pb):
        if book_value and industry_pb:
            return book_value * industry_pb
        return None

    @staticmethod
    def calculate_ddm_value(dividend, growth_rate, discount_rate):
        if dividend and growth_rate < discount_rate:
            return dividend * (1 + growth_rate) / (discount_rate - growth_rate)
        return None

    @staticmethod
    def calculate_conservative_intrinsic_value(valuations, current_price=0):
        """取所有有效估值方法中的最小值，并限制极端值"""
        if not valuations:
            return None
        valid_values = [v['value'] for v in valuations if v.get('value', 0) > 0]
        if not valid_values:
            return None
        conservative_value = min(valid_values)
        if current_price > 0:
            conservative_value = max(conservative_value, current_price * 0.2)
            conservative_value = min(conservative_value, current_price * 3.0)
        values = [v['value'] for v in valuations]
        min_val = min(values)
        max_val = max(values)
        return {
            'value': conservative_value,
            'method': 'Conservative (Min)',
            'min_value': min_val,
            'max_value': max_val,
            'valuations': valuations,
            'confidence': 0.7 if len(valid_values) >= 2 else 0.5
        }


# 新闻分析器（保留原逻辑）
class NewsAnalyzer:
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })

    def get_company_news(self, symbol, company_name):
        news_items = []
        news_sources = [self._get_sina_news, self._get_eastmoney_news, self._get_yahoo_news]
        for source_func in news_sources:
            try:
                items = source_func(symbol, company_name)
                if items:
                    news_items.extend(items)
                    if len(news_items) >= 10:
                        break
            except Exception as e:
                continue
        return news_items[:10]

    def _get_yahoo_news(self, symbol, company_name):
        try:
            stock = yf.Ticker(symbol)
            yahoo_news = stock.news or []
            news_items = []
            for item in yahoo_news:
                title = item.get('title', '')
                summary = item.get('summary', '')
                content = f"{title} {summary}".lower()
                has_buyback = any(keyword in content for keyword in Config.KEYWORDS['buyback'])
                has_insider = any(keyword in content for keyword in Config.KEYWORDS['insider_buying'])
                if has_buyback or has_insider:
                    news_items.append({
                        'symbol': symbol,
                        'title': title,
                        'source': 'Yahoo Finance',
                        'date': datetime.fromtimestamp(item.get('providerPublishTime', time.time())).strftime('%Y-%m-%d'),
                        'content': summary,
                        'link': item.get('link', ''),
                        'has_buyback': has_buyback,
                        'has_insider_buying': has_insider
                    })
            return news_items
        except:
            return []

    def _get_sina_news(self, symbol, company_name):
        news_items = []
        try:
            if symbol.endswith('.SS') or symbol.endswith('.SZ'):
                stock_code = symbol.replace('.SS', '').replace('.SZ', '')
                url = f"http://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/Market_Center.getNews"
                params = {'page': 1, 'num': 10, 'sort': 'time', 'asc': 0, 'symbol': stock_code}
                response = self.session.get(url, params=params, timeout=10)
                if response.status_code == 200:
                    try:
                        data = response.json()
                        if isinstance(data, list):
                            for item in data:
                                title = item.get('title', '')
                                content = title.lower()
                                has_buyback = any(keyword in content for keyword in Config.KEYWORDS['buyback'])
                                has_insider = any(keyword in content for keyword in Config.KEYWORDS['insider_buying'])
                                if has_buyback or has_insider:
                                    news_items.append({
                                        'symbol': symbol,
                                        'title': title,
                                        'source': '新浪财经',
                                        'date': item.get('date', ''),
                                        'content': item.get('content', ''),
                                        'link': item.get('url', ''),
                                        'has_buyback': has_buyback,
                                        'has_insider_buying': has_insider
                                    })
                    except:
                        pass
        except:
            pass
        return news_items

    def _get_eastmoney_news(self, symbol, company_name):
        return []

    def analyze_news_for_keywords(self, news_items, symbol):
        alerts = []
        for news in news_items:
            content = f"{news['title']} {news.get('content', '')}".lower()
            news_id = f"{symbol}_{news['title'][:50]}_{news['date']}"
            for category, keywords in Config.KEYWORDS.items():
                for keyword in keywords:
                    if keyword.lower() in content:
                        alerts.append({
                            'symbol': symbol,
                            'category': category,
                            'keyword': keyword,
                            'title': news['title'][:100],
                            'date': news['date'],
                            'link': news.get('link', ''),
                            'source': news.get('source', '未知'),
                            'importance': 'high' if category in ['buyback', 'insider_buying'] else 'medium'
                        })
                        break
        return alerts


# 多市场股票数据获取器（支持日/周/月线）
class MultiMarketStockFetcher:
    def __init__(self, config):
        self.config = config
        self.value_calculator = AdvancedIntrinsicValueCalculator()

    def get_stock_config(self, symbol, info):
        base = Config.STOCK_CONFIGS.get(symbol, {})
        if not base:
            base = {'name': info.get('shortName', symbol), 'industry': 'Unknown'}
        return base

    def _calculate_rsi_from_hist(self, hist):
        if hist is None or len(hist) < 15:
            return 50
        delta = hist['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs.iloc[-1]))
        return round(rsi, 1) if not pd.isna(rsi) else 50

    def calculate_kdj(self, hist_data, symbol=""):
        if hist_data is None or len(hist_data) < 15 or 'High' not in hist_data.columns:
            return {}
        try:
            df = hist_data.copy()
            df['lowest_low'] = df['Low'].rolling(window=9).min()
            df['highest_high'] = df['High'].rolling(window=9).max()
            df['RSV'] = (df['Close'] - df['lowest_low']) / (df['highest_high'] - df['lowest_low']) * 100
            df['K'] = df['RSV'].ewm(com=2).mean()
            df['D'] = df['K'].ewm(com=2).mean()
            df['J'] = 3 * df['K'] - 2 * df['D']
            return {
                'K': round(df['K'].iloc[-1], 2),
                'D': round(df['D'].iloc[-1], 2),
                'J': round(df['J'].iloc[-1], 2)
            }
        except Exception as e:
            return {}

    def calculate_technical_indicators(self, hist, symbol=""):
        if hist is None or len(hist) < 50:
            return {'rsi': 50, 'ma10': None, 'ma20': None, 'ma50': None, 'volume_ratio': 1.0}
        close = hist['Close']
        volume = hist['Volume']
        rsi = self._calculate_rsi_from_hist(hist)
        ma10 = close.tail(10).mean()
        ma20 = close.tail(20).mean()
        ma50 = close.tail(50).mean()
        avg_vol_5d = volume.tail(5).mean()
        current_vol = volume.iloc[-1] if len(volume) > 0 else avg_vol_5d
        volume_ratio = current_vol / avg_vol_5d if avg_vol_5d > 0 else 1.0
        return {
            'rsi': rsi,
            'ma10': ma10,
            'ma20': ma20,
            'ma50': ma50,
            'volume_ratio': volume_ratio
        }

    def calculate_multi_period_indicators(self, symbol, daily_hist, weekly_hist, monthly_hist):
        indicators = {}
        daily_ind = self.calculate_technical_indicators(daily_hist, symbol)
        kdj = self.calculate_kdj(daily_hist, symbol)
        indicators.update({f"daily_{k}": v for k, v in daily_ind.items()})
        indicators.update({f"daily_{k}": v for k, v in kdj.items()})
        if weekly_hist is not None and len(weekly_hist) >= 14:
            indicators['weekly_RSI'] = self._calculate_rsi_from_hist(weekly_hist)
        if monthly_hist is not None and len(monthly_hist) >= 14:
            indicators['monthly_RSI'] = self._calculate_rsi_from_hist(monthly_hist)
        return indicators

    def check_intrinsic_value(self, symbol, stock_info, financials, stock_config, current_price):
        industry = stock_config.get('industry', 'default')
        params = Config.INDUSTRY_PARAMS.get(industry, Config.INDUSTRY_PARAMS['default'])
        valuations = []
        # DCF
        fcf = financials.get('Free Cash Flow', 0) if isinstance(financials, dict) else 0
        if fcf and fcf > 0:
            dcf_val = self.value_calculator.calculate_dcf_value(
                fcf=fcf,
                growth_rate=params['growth_rate'],
                discount_rate=params['discount_rate'],
                terminal_growth=params['terminal_growth']
            )
            if dcf_val:
                valuations.append({'method': 'DCF', 'value': dcf_val})
        # PE
        eps = stock_info.get('trailingEps')
        pe_est = stock_info.get('forwardPE') or 15
        if eps and eps > 0:
            pe_val = self.value_calculator.calculate_pe_value(eps, pe_est)
            if pe_val:
                valuations.append({'method': 'PE', 'value': pe_val})
        # PB
        bv = stock_info.get('bookValue')
        pb_est = stock_info.get('priceToBook') or 2.0
        if bv and bv > 0:
            pb_val = self.value_calculator.calculate_pb_value(bv, pb_est)
            if pb_val:
                valuations.append({'method': 'PB', 'value': pb_val})
        # DDM
        div_yield = stock_info.get('dividendYield')
        if div_yield and div_yield > 0 and stock_config.get('check_dividend', False):
            dividend = current_price * div_yield
            ddm_val = self.value_calculator.calculate_ddm_value(
                dividend, params['growth_rate'], params['discount_rate']
            )
            if ddm_val:
                valuations.append({'method': 'DDM', 'value': ddm_val})
        if not valuations:
            return None
        return self.value_calculator.calculate_conservative_intrinsic_value(valuations, current_price)

    def monitor_stocks(self):
        print(f"\n🚀 开始监控 {len(Config.STOCK_LIST)} 只股票... ({datetime.now().strftime('%Y-%m-%d %H:%M:%S')})")
        self.summary_data = []
        self.valuation_data = {}
        self.alerts = []
        self.news_alerts = []
        total_stocks = len(Config.STOCK_LIST)
        successful_analysis = 0
        valuation_success = 0

        news_analyzer = NewsAnalyzer()

        for i in range(0, len(Config.STOCK_LIST), Config.BATCH_SIZE):
            batch = Config.STOCK_LIST[i:i + Config.BATCH_SIZE]
            batch_data = {}
            print(f"  正在处理批次: {batch}")
            for symbol in batch:
                try:
                    ticker = yf.Ticker(symbol)
                    hist_daily = ticker.history(period="6mo", interval="1d")
                    hist_weekly = ticker.history(period="2y", interval="1wk")
                    hist_monthly = ticker.history(period="5y", interval="1mo")
                    info = ticker.info
                    financials = ticker.financials
                    if hist_daily.empty or 'Close' not in hist_daily.columns:
                        print(f"    ✗ {symbol} 日线数据缺失")
                        continue
                    current_price = hist_daily['Close'].iloc[-1]
                    if current_price < Config.MIN_PRICE:
                        continue
                    stock_config = self.get_stock_config(symbol, info)
                    # 技术指标（多周期）
                    multi_ind = self.calculate_multi_period_indicators(symbol, hist_daily, hist_weekly, hist_monthly)
                    # 财务指标
                    pe = info.get('trailingPE')
                    ps = info.get('priceToSalesTrailing12Months')
                    roe = info.get('returnOnEquity')
                    roe_pct = round(roe * 100, 2) if roe else None
                    # 汇总
                    batch_data[symbol] = {
                        'price': current_price,
                        'info': info,
                        'financials': financials,
                        'indicators': multi_ind,
                        'config': stock_config,
                        'pe': pe,
                        'ps': ps,
                        'roe': roe_pct
                    }
                    time.sleep(1)
                except Exception as e:
                    print(f"    ✗ {symbol} 获取失败: {e}")
                    continue

            # 分析每只股票
            for symbol, data in batch_data.items():
                try:
                    current_price = data['price']
                    info = data['info']
                    indicators = data['indicators']
                    stock_config = data['config']
                    pe = data['pe']
                    ps = data['ps']
                    roe = data['roe']

                    # 基础指标
                    rsi = indicators.get('daily_rsi', 50)
                    volume_ratio = indicators.get('daily_volume_ratio', 1.0)
                    market_cap = info.get('marketCap', 0)
                    change_pct = ((current_price - hist_daily['Close'].iloc[-2]) / hist_daily['Close'].iloc[-2] * 100) \
                        if len(hist_daily) >= 2 else 0

                    # 保存摘要
                    self.summary_data.append({
                        'symbol': symbol,
                        'name': stock_config['name'],
                        'industry': stock_config['industry'],
                        'price': current_price,
                        'change': change_pct,
                        'rsi': rsi,
                        'volume_ratio': volume_ratio,
                        'market_cap': market_cap,
                        'pe': pe,
                        'ps': ps,
                        'roe': roe,
                        'weekly_rsi': indicators.get('weekly_RSI', 50),
                        'monthly_rsi': indicators.get('monthly_RSI', 50),
                        'kdj_k': indicators.get('daily_K'),
                        'kdj_d': indicators.get('daily_D'),
                        'kdj_j': indicators.get('daily_J'),
                    })

                    # 估值
                    valuation_result = self.check_intrinsic_value(
                        symbol, info, data['financials'], stock_config, current_price
                    )
                    if valuation_result:
                        discount_pct = ((valuation_result['value'] - current_price) / valuation_result['value'] * 100)
                        self.valuation_data[symbol] = {
                            'current_price': current_price,
                            'intrinsic_value': valuation_result['value'],
                            'discount_pct': discount_pct,
                            'min_value': valuation_result['min_value'],
                            'max_value': valuation_result['max_value'],
                            'confidence': valuation_result['confidence']
                        }
                        valuation_success += 1

                    # 提醒（简化示例）
                    if abs(change_pct) > Config.PRICE_CHANGE_THRESHOLD * 100:
                        self.alerts.append({
                            'symbol': symbol,
                            'type': 'PRICE_CHANGE',
                            'current_price': current_price,
                            'change_pct': change_pct,
                            'importance': 'medium'
                        })

                    successful_analysis += 1

                    # 新闻分析
                    if stock_config.get('check_news', False):
                        news_items = news_analyzer.get_company_news(symbol, stock_config['name'])
                        alerts = news_analyzer.analyze_news_for_keywords(news_items, symbol)
                        self.news_alerts.extend(alerts)
                        self.alerts.extend(alerts)

                except Exception as e:
                    print(f"    ⚠ {symbol} 分析失败: {e}")

        self.analysis_stats = {
            'total_stocks': total_stocks,
            'successful_analysis': successful_analysis,
            'valuation_success': valuation_success
        }
        print(f"✅ 监控完成！成功分析 {successful_analysis}/{total_stocks} 只股票。")


# HTML报告生成器（增强版）
class HTMLReportGenerator:
    def __init__(self, config):
        self.config = config
        self.report_dir = config.REPORT_DIR
        self.ensure_report_dir()

    def ensure_report_dir(self):
        if not os.path.exists(self.report_dir):
            os.makedirs(self.report_dir)

    def format_number(self, num):
        try:
            num = float(num)
            if num >= 1e12:
                return f"{num / 1e12:.2f}T"
            elif num >= 1e9:
                return f"{num / 1e9:.2f}B"
            elif num >= 1e6:
                return f"{num / 1e6:.2f}M"
            elif num >= 1e3:
                return f"{num / 1e3:.2f}K"
            return f"{num:.2f}"
        except:
            return "N/A"

    def create_summary_table(self, summary_data):
        if not summary_data:
            return "<p>暂无数据</p>"
        sorted_data = sorted(summary_data, key=lambda x: abs(x['change']), reverse=True)
        table_html = """
        <div class="table-container">
        <h3>📊 股票表现摘要</h3>
        <div class="table-responsive">
        <table class="summary-table">
        <thead>
        <tr>
            <th>股票</th>
            <th>名称</th>
            <th>行业</th>
            <th class="text-right">价格</th>
            <th class="text-right">涨跌</th>
            <th class="text-right">RSI(日)</th>
            <th class="text-right">RSI(周)</th>
            <th class="text-right">RSI(月)</th>
            <th class="text-right">KDJ(K/D/J)</th>
            <th class="text-right">PE</th>
            <th class="text-right">PS</th>
            <th class="text-right">ROE</th>
            <th class="text-right">市值</th>
        </tr>
        </thead>
        <tbody>
        """
        max_stocks = min(self.config.MAX_STOCKS_PER_TABLE, len(sorted_data))
        for stock in sorted_data[:max_stocks]:
            change_color = "negative" if stock['change'] < 0 else "positive"
            change_sign = "+" if stock['change'] > 0 else ""
            rsi_text = f"{stock['rsi']:.1f}"
            weekly_rsi = f"{stock['weekly_rsi']:.1f}" if stock['weekly_rsi'] else "N/A"
            monthly_rsi = f"{stock['monthly_rsi']:.1f}" if stock['monthly_rsi'] else "N/A"
            kdj = f"{stock['kdj_k']}/{stock['kdj_d']}/{stock['kdj_j']}" if stock['kdj_k'] else "N/A"
            pe_text = f"{stock['pe']:.1f}x" if stock['pe'] else "N/A"
            ps_text = f"{stock['ps']:.1f}x" if stock['ps'] else "N/A"
            roe_text = f"{stock['roe']:.1f}%" if stock['roe'] else "N/A"

            table_html += f"""
            <tr>
                <td><strong>{stock['symbol']}</strong></td>
                <td>{stock['name'][:15]}{'...' if len(stock['name']) > 15 else ''}</td>
                <td>{stock['industry'][:10]}{'...' if len(stock['industry']) > 10 else ''}</td>
                <td class="text-right">${stock['price']:.2f}</td>
                <td class="text-right {change_color}">{change_sign}{stock['change']:.1f}%</td>
                <td class="text-right">{rsi_text}</td>
                <td class="text-right">{weekly_rsi}</td>
                <td class="text-right">{monthly_rsi}</td>
                <td class="text-right">{kdj}</td>
                <td class="text-right">{pe_text}</td>
                <td class="text-right">{ps_text}</td>
                <td class="text-right">{roe_text}</td>
                <td class="text-right">{self.format_number(stock['market_cap'])}</td>
            </tr>
            """
        table_html += """
        </tbody>
        </table>
        </div>
        <p class="table-note">
        显示主要技术与财务指标。
        </p>
        </div>
        """
        return table_html

    def create_valuation_table(self, valuation_data, stock_configs):
        if not valuation_data:
            return "<p>暂无估值数据</p>"
        sorted_data = sorted(
            [(k, v) for k, v in valuation_data.items() if v.get('intrinsic_value', 0) > 0],
            key=lambda x: x[1]['discount_pct'],
            reverse=True
        )
        table_html = """
        <div class="table-container">
        <h3>💎 保守估值分析</h3>
        <div class="table-responsive">
        <table class="valuation-table">
        <thead>
        <tr>
            <th>股票</th>
            <th>名称</th>
            <th>行业</th>
            <th class="text-right">当前价</th>
            <th class="text-right">内在价值</th>
            <th class="text-right">折扣率</th>
            <th class="text-center">安全边际</th>
            <th class="text-center">置信度</th>
        </tr>
        </thead>
        <tbody>
        """
        for symbol, data in sorted_data[:20]:
            discount_pct = data['discount_pct']
            current_price = data['current_price']
            intrinsic_value = data['intrinsic_value']
            confidence = data.get('confidence', 0.5)
            stock_config = stock_configs.get(symbol, {})
            stock_name = stock_config.get('name', symbol)
            industry = stock_config.get('industry', 'N/A')
            margin_of_safety = max(0, ((intrinsic_value - current_price) / intrinsic_value * 100)) if intrinsic_value > 0 else 0
            if discount_pct > 30:
                discount_class = "discount-high"
            elif discount_pct > 20:
                discount_class = "discount-medium"
            elif discount_pct > 10:
                discount_class = "discount-low"
            elif discount_pct > 0:
                discount_class = "discount-slight"
            elif discount_pct > -10:
                discount_class = ""
            elif discount_pct > -20:
                discount_class = "premium-medium"
            else:
                discount_class = "premium-high"
            if margin_of_safety > 40:
                margin_class = "margin-excellent"
                margin_text = "极好"
            elif margin_of_safety > 30:
                margin_class = "margin-good"
                margin_text = "很好"
            elif margin_of_safety > 20:
                margin_class = "margin-fair"
                margin_text = "好"
            elif margin_of_safety > 10:
                margin_class = "margin-ok"
                margin_text = "一般"
            else:
                margin_class = "margin-low"
                margin_text = "低"
            if confidence > 0.7:
                confidence_class = "confidence-high"
                confidence_text = "高"
            elif confidence > 0.5:
                confidence_class = "confidence-medium"
                confidence_text = "中"
            else:
                confidence_class = "confidence-low"
                confidence_text = "低"
            table_html += f"""
            <tr>
                <td><strong>{symbol}</strong></td>
                <td>{stock_name[:15]}{'...' if len(stock_name) > 15 else ''}</td>
                <td>{industry[:10]}{'...' if len(industry) > 10 else ''}</td>
                <td class="text-right">${current_price:.2f}</td>
                <td class="text-right">${intrinsic_value:.2f}</td>
                <td class="text-right {discount_class}">{discount_pct:+.1f}%</td>
                <td class="text-center">
                    <span class="badge {margin_class}">{margin_of_safety:.1f}% ({margin_text})</span>
                </td>
                <td class="text-center">
                    <span class="badge {confidence_class}">{confidence_text}</span>
                </td>
            </tr>
            """
        min_value = min([d.get('min_value', 0) for _, d in sorted_data[:20]] or [0])
        max_value = max([d.get('max_value', 0) for _, d in sorted_data[:20]] or [0])
        table_html += f"""
        </tbody>
        </table>
        </div>
        <p class="table-note">
        采用最保守估值（多模型最小值）。折扣率 = (内在价值 - 当前价) / 内在价值 × 100%。<br>
        估值范围: ${min_value:.2f} - ${max_value:.2f}。
        </p>
        </div>
        """
        return table_html

    def create_alerts_table(self, alerts, stock_configs):
        if not alerts:
            return """
            <div class="no-alerts">
            <div class="alert-icon">✓</div>
            <h3>一切正常</h3>
            <p>所有监控的股票均未发现异常情况。</p>
            </div>
            """
        importance_order = {'high': 3, 'medium': 2, 'low': 1}
        sorted_alerts = sorted(alerts, key=lambda x: (-importance_order.get(x.get('importance', 'medium'), 0), x.get('type', '')))
        alert_icons = {
            'UNDERVALUED': '💰', 'OVERVALUED': '⚠️', 'MA_BREAK_DOWN': '📉', 'MA_BREAK_UP': '📈',
            'RSI_OVERBOUGHT': '🔴', 'RSI_OVERSOLD': '🟢', 'HIGH_VOLUME': '📊', 'LOW_VOLUME': '📉',
            'PRICE_CHANGE': '💰', 'DIVIDEND_INFO': '💵', 'buyback': '🔄', 'insider_buying': '👥',
            'earnings': '📊', 'warning': '⚠️'
        }
        alert_names = {
            'UNDERVALUED': '价值低估', 'OVERVALUED': '价值高估', 'MA_BREAK_DOWN': '跌破均线', 'MA_BREAK_UP': '突破均线',
            'RSI_OVERBOUGHT': 'RSI超买', 'RSI_OVERSOLD': 'RSI超卖', 'HIGH_VOLUME': '成交量高', 'LOW_VOLUME': '成交量低',
            'PRICE_CHANGE': '价格异动', 'DIVIDEND_INFO': '分红信息', 'buyback': '股票回购', 'insider_buying': '内部增持',
            'earnings': '财报发布', 'warning': '风险预警'
        }
        table_html = """
        <div class="table-container">
        <h3>⚠️ 重要提醒</h3>
        <div class="table-responsive">
        <table class="alerts-table">
        <thead>
        <tr>
            <th>类型</th>
            <th>股票</th>
            <th>名称</th>
            <th>行业</th>
            <th class="text-right">当前价</th>
            <th>详情</th>
            <th class="text-center">重要性</th>
        </tr>
        </thead>
        <tbody>
        """
        for alert in sorted_alerts[:20]:
            symbol = alert['symbol']
            alert_type = alert.get('type', alert.get('category', ''))
            importance = alert.get('importance', 'medium')
            stock_config = stock_configs.get(symbol, {})
            stock_name = stock_config.get('name', symbol)
            industry = stock_config.get('industry', 'N/A')
            current_price = alert.get('current_price', 0)
            if importance == 'high':
                importance_class = "importance-high"
                importance_text = "高"
            elif importance == 'medium':
                importance_class = "importance-medium"
                importance_text = "中"
            else:
                importance_class = "importance-low"
                importance_text = "低"
            details = ""
            if alert_type == 'PRICE_CHANGE':
                details = f"变化: {alert.get('change_pct', 0):.1f}%"
            elif alert_type in ['buyback', 'insider_buying']:
                details = f"{alert.get('title', '')[:30]}..."
            table_html += f"""
            <tr class="alert-row {importance_class}">
                <td>{alert_icons.get(alert_type, '📝')} {alert_names.get(alert_type, alert_type)}</td>
                <td><strong>{symbol}</strong></td>
                <td>{stock_name[:15]}{'...' if len(stock_name) > 15 else ''}</td>
                <td>{industry[:10]}{'...' if len(industry) > 10 else ''}</td>
                <td class="text-right">${current_price:.2f}</td>
                <td>{details}</td>
                <td class="text-center">
                    <span class="badge {importance_class}">{importance_text}</span>
                </td>
            </tr>
            """
        table_html += f"""
        </tbody>
        </table>
        </div>
        <p class="table-note">
        显示前20个重要提醒，按重要性排序。总共发现 {len(alerts)} 个提醒。
        </p>
        </div>
        """
        return table_html

    def create_major_events_section(self, news_alerts, stock_configs):
        if not news_alerts:
            return "<p>近期未发现重大公司事件。</p>"
        sorted_alerts = sorted(news_alerts, key=lambda x: x['date'], reverse=True)[:15]
        html = """<div class="major-events"><h3>📢 重大公司事件</h3><ul class="events-list">"""
        for alert in sorted_alerts:
            symbol = alert['symbol']
            name = stock_configs.get(symbol, {}).get('name', symbol)
            html += f"""
            <li>
                <strong>{symbol} ({name})</strong> - 
                <span class="event-type">{alert['category'].upper()}</span>: 
                {alert['title']} 
                <a href="{alert['link']}" target="_blank" style="color:#3498db;">[来源]</a>
                <br><small>{alert['date']} | {alert['source']}</small>
            </li>"""
        html += "</ul></div>"
        return html

    def create_statistics_section(self, analysis_stats, alerts):
        total_stocks = analysis_stats['total_stocks']
        successful_analysis = analysis_stats['successful_analysis']
        valuation_success = analysis_stats['valuation_success']
        alert_count = len(alerts)
        success_rate = (successful_analysis / total_stocks * 100) if total_stocks > 0 else 0
        valuation_rate = (valuation_success / successful_analysis * 100) if successful_analysis > 0 else 0
        alert_by_importance = {'high': 0, 'medium': 0, 'low': 0}
        for alert in alerts:
            importance = alert.get('importance', 'medium')
            alert_by_importance[importance] = alert_by_importance.get(importance, 0) + 1
        buyback_count = len([a for a in alerts if a.get('category') == 'buyback'])
        insider_count = len([a for a in alerts if a.get('category') == 'insider_buying'])
        success_class = "success-high" if success_rate > 80 else "success-medium" if success_rate > 60 else "success-low"
        valuation_class = "success-high" if valuation_rate > 70 else "success-medium" if valuation_rate > 50 else "success-low"
        alert_class = "alert-high" if alert_count > 20 else "alert-medium" if alert_count > 10 else "alert-low"
        stats_html = f"""
        <div class="statistics-section">
        <h3>📈 监控统计</h3>
        <div class="stats-grid">
        <div class="stat-card">
            <div class="stat-number">{total_stocks}</div>
            <div class="stat-label">监控股票总数</div>
        </div>
        <div class="stat-card">
            <div class="stat-number {success_class}">{success_rate:.1f}%</div>
            <div class="stat-label">分析成功率</div>
            <div class="stat-subtext">({successful_analysis}/{total_stocks})</div>
        </div>
        <div class="stat-card">
            <div class="stat-number {valuation_class}">{valuation_rate:.1f}%</div>
            <div class="stat-label">估值成功率</div>
            <div class="stat-subtext">({valuation_success}/{successful_analysis})</div>
        </div>
        <div class="stat-card">
            <div class="stat-number {alert_class}">{alert_count}</div>
            <div class="stat-label">发现提醒总数</div>
        </div>
        </div>
        """
        stats_html += """
        <div class="importance-distribution">
        <h4>提醒重要性分布</h4>
        <div class="importance-bars">
        """
        for importance, count in alert_by_importance.items():
            if count > 0:
                percentage = (count / alert_count * 100) if alert_count > 0 else 0
                importance_class = f"importance-{importance}"
                stats_html += f"""
                <div class="importance-bar {importance_class}" style="width: {percentage:.1f}%">
                <span class="importance-label">{importance.upper()}: {count} ({percentage:.1f}%)</span>
                </div>
                """
        stats_html += """
        </div>
        </div>
        </div>
        """
        return stats_html

    def generate_html_report(self, summary_data, valuation_data, alerts, news_alerts, analysis_stats, stock_configs):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_filename = f"{self.config.REPORT_NAME}_{timestamp}.html"
        report_path = os.path.join(self.report_dir, report_filename)

        statistics_section = self.create_statistics_section(analysis_stats, alerts)
        alerts_section = self.create_alerts_table(alerts, stock_configs)
        major_events_section = self.create_major_events_section(news_alerts, stock_configs)
        valuation_section = self.create_valuation_table(valuation_data, stock_configs)
        summary_section = self.create_summary_table(summary_data)

        html_content = f"""
        <!DOCTYPE html>
        <html lang="zh-CN">
        <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>股票监控分析报告 - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</title>
        <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif; line-height: 1.6; color: #333; background-color: #f5f7fa; padding: 20px; }}
        .container {{ max-width: 1400px; margin: 0 auto; }}
        .header {{ background: linear-gradient(135deg, #3498db, #2c3e50); color: white; padding: 30px; border-radius: 10px; margin-bottom: 30px; box-shadow: 0 4px 6px rgba(0,0,0,0.1); }}
        .header h1 {{ margin-bottom: 10px; font-size: 28px; }}
        .section {{ background: white; border-radius: 8px; padding: 25px; margin-bottom: 30px; box-shadow: 0 2px 4px rgba(0,0,0,0.05); }}
        .section h2 {{ color: #2c3e50; border-bottom: 2px solid #3498db; padding-bottom: 10px; margin-bottom: 20px; font-size: 22px; }}
        .section h3 {{ color: #34495e; margin-bottom: 15px; font-size: 18px; }}
        .table-container, .major-events {{ margin-bottom: 30px; }}
        .table-responsive {{ overflow-x: auto; margin-bottom: 15px; }}
        table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
        th {{ background-color: #f8f9fa; padding: 12px; text-align: left; font-weight: 600; color: #495057; border-bottom: 2px solid #dee2e6; }}
        td {{ padding: 10px 12px; border-bottom: 1px solid #e9ecef; }}
        tr:hover {{ background-color: #f8f9fa; }}
        .text-right {{ text-align: right; }}
        .text-center {{ text-align: center; }}
        .positive {{ color: #28a745; font-weight: 600; }}
        .negative {{ color: #dc3545; font-weight: 600; }}
        .discount-high {{ color: #28a745; font-weight: 600; }}
        .discount-medium {{ color: #20c997; }}
        .premium-high {{ color: #dc3545; font-weight: 600; }}
        .badge {{ display: inline-block; padding: 4px 8px; border-radius: 4px; font-size: 12px; font-weight: 600; }}
        .margin-excellent {{ background-color: #d4edda; color: #155724; border: 1px solid #c3e6cb; }}
        .importance-high {{ background-color: #f8d7da !important; }}
        .importance-medium {{ background-color: #fff3cd !important; }}
        .no-alerts {{ text-align: center; padding: 40px; background-color: #f8f9fa; border-radius: 8px; border: 2px dashed #dee2e6; }}
        .alert-icon {{ font-size: 48px; color: #28a745; margin-bottom: 15px; }}
        .statistics-section {{ margin-bottom: 30px; }}
        .stats-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 20px; margin-bottom: 25px; }}
        .stat-card {{ background: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.05); text-align: center; border-top: 4px solid #3498db; }}
        .stat-number {{ font-size: 28px; font-weight: bold; margin-bottom: 5px; }}
        .major-events .events-list {{ list-style: none; }}
        .major-events li {{ padding: 12px; border-bottom: 1px solid #eee; margin-bottom: 8px; background: #f9f9f9; border-radius: 4px; }}
        .event-type {{ background: #e3f2fd; padding: 2px 6px; border-radius: 3px; font-size: 0.9em; }}
        .report-footer {{ text-align: center; color: #6c757d; font-size: 12px; margin-top: 40px; padding-top: 20px; border-top: 1px solid #dee2e6; }}
        @media (max-width: 768px) {{
            .stats-grid {{ grid-template-columns: repeat(2, 1fr); }}
            table {{ font-size: 12px; }}
        }}
        </style>
        </head>
        <body>
        <div class="container">
            <div class="header">
                <h1>股票监控分析报告</h1>
                <div class="header-info">
                    <div>📅 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</div>
                    <div>📊 监控股票: {len(Config.STOCK_LIST)} 只</div>
                </div>
            </div>

            <div class="section">
                <h2>📈 监控统计</h2>
                {statistics_section}
            </div>

            <div class="section">
                <h2>⚠️ 监控提醒</h2>
                {alerts_section}
            </div>

            <div class="section">
                <h2>📢 重大事件</h2>
                {major_events_section}
            </div>

            <div class="section">
                <h2>💎 保守估值分析</h2>
                {valuation_section}
            </div>

            <div class="section">
                <h2>📊 股票表现摘要</h2>
                {summary_section}
            </div>

            <div class="report-footer">
                <p>本报告由股票监控系统自动生成 | 采用保守估值模型 | 数据来源：Yahoo Finance, 新浪财经等</p>
            </div>
        </div>
        </body>
        </html>
        """

        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        print(f"📄 HTML报告已生成: {report_path}")
        return report_path


# 主执行流程
def main():
    fetcher = MultiMarketStockFetcher(Config)
    fetcher.monitor_stocks()
    generator = HTMLReportGenerator(Config)
    generator.generate_html_report(
        summary_data=fetcher.summary_data,
        valuation_data=fetcher.valuation_data,
        alerts=fetcher.alerts,
        news_alerts=fetcher.news_alerts,
        analysis_stats=fetcher.analysis_stats,
        stock_configs=Config.STOCK_CONFIGS
    )


if __name__ == "__main__":
    main()