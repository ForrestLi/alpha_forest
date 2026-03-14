import math
import yfinance as yf
import numpy as np


class Stock_Info:
    """
    In a 1987 letter to shareholders, Buffett said that a good investment must meet the following two conditions:
    one is that the average ROE for the past ten years is higher than 20%, and the other is that the ROE for no one year
    in the past ten years is less than 15%.
    Buffett attached great importance to the ROE indicator
    """

    def __init__(self, ticker):
        self._ticker = yf.Ticker(ticker)
        self.ticker_name = ticker

    def piotroski_score(self):
        """
        The Piotroski score is broken down into the following categories:
        Profitability （4 points):

        Net Income (1 point)
        Positive return on assets in the current year (1 point)
        Positive operating cash flow in the current year (1 point)
        Cash flow from operations being greater than net Income (quality of earnings) (1 point)

        Leverage, liquidity, and source of funds (3 points)

        Lower ratio of long term debt in the current period, compared to the previous year (decreased leverage) (1 point)
        Higher current ratio this year compared to the previous year (more liquidity) (1 point)
        No new shares were issued in the last year (lack of dilution) (1 point).


        Operating efficiency (2 points)
        A higher gross margin compared to the previous year (1 point)
        A higher asset turnover ratio compared to the previous year (1 point)
        If a company has a score of 8 or 9, it is considered a good value.
        If the score adds up to between 0-2 points, the stock is considered weak
        """

        return (
            self.get_p_profitability_score()
            + self.get_p_liquidity_score()
            + self.get_p_operating_efficiency()
        )

    def yearly_dividend(self, year):
        dividends = self._ticker.dividends.resample("YE").sum()
        return dividends.loc[year].values[year]

    def latest_net_income(self):
        income_statement = self._ticker.income_stmt
        net_income = income_statement.iloc[:, 0]["Net Income"]
        return net_income

    def latest_operating_cash_flow(self):
        cash_statement = self._ticker.cash_flow
        operating_cash_flow = cash_statement.iloc[:, 0]["Operating Cash Flow"]
        return operating_cash_flow

    def latest_return_on_asset(self):
        balance_sheet = self._ticker.balance_sheet
        total_asset = balance_sheet.iloc[:, 0]["Total Assets"]
        return self.latest_net_income() / total_asset

    def current_ratio_comparator(self):
        balance_sheet = self._ticker.balance_sheet
        latest_current_assets = balance_sheet.iloc[:, 0].get("Current Assets")
        latest_current_liabilities = balance_sheet.iloc[:, 0].get("Current Liabilities")
        prev_current_assets = balance_sheet.iloc[:, 1].get("Current Assets")
        prev_current_liabilities = balance_sheet.iloc[:, 1].get("Current Liabilities")
        if (
            latest_current_assets
            and latest_current_liabilities
            and prev_current_assets
            and prev_current_liabilities
        ):
            latest_one = latest_current_assets / latest_current_liabilities
            pre_one = prev_current_assets / prev_current_liabilities
            print(
                {
                    f"Ticker: {self.ticker_name} current ratio latest {latest_one} pre one {pre_one}"
                }
            )
            return latest_one > pre_one
        else:
            return False

    def get_p_profitability_score(self):
        s = 0
        if self.latest_net_income() > 1:
            s += 1
        if self.latest_operating_cash_flow() > 1:
            s += 1
        if self.latest_return_on_asset() > 1:
            s += 1
        if self.latest_operating_cash_flow() > self.latest_net_income():
            s += 1
        return s

    def shares_diluted_or_not(self):
        current_shares = self._ticker.get_shares_full("2023-09-01")
        try:
            if current_shares:
                shares_one_year_ago = current_shares.iloc[0]
                latest_share_num = current_shares.iloc[-1]
                if shares_one_year_ago and latest_share_num:
                    return latest_share_num < shares_one_year_ago
            else:
                return False
        except:
            return False

    def higher_gross_margin_or_not(self):
        income_statement = self._ticker.income_stmt
        c_sales = income_statement.iloc[:, 0]["Total Revenue"]
        c_cogs = income_statement.iloc[:, 0].get("Cost of Revenue")
        if c_cogs:
            c_gross_margin = (c_sales - c_cogs) / c_cogs
        else:
            return 0
        p_sales = income_statement.iloc[:, 1]["Total Revenue"]
        p_cogs = income_statement.iloc[:, 1]["Cost of Revenue"]
        p_gross_margin = (p_sales - p_cogs) / p_cogs
        print(
            f"current gross margin: {c_gross_margin} previous gross margin:{p_gross_margin}"
        )
        return c_gross_margin > p_gross_margin

    def higher_asset_turnover_ratio_or_not(self):
        income_statement = self._ticker.income_stmt
        c_sales = income_statement.iloc[:, 0]["Total Revenue"]
        p_sales = income_statement.iloc[:, 1]["Total Revenue"]
        balance_sheet = self._ticker.balance_sheet
        c_total_asset = balance_sheet.iloc[:, 0]["Total Assets"]
        p_total_asset = balance_sheet.iloc[:, 1]["Total Assets"]
        pp_total_asset = balance_sheet.iloc[:, 2]["Total Assets"]

        c_asset_turnover_ratio = 2 * c_sales / (c_total_asset + p_total_asset)
        p_asset_turnover_ratio = 2 * p_sales / (c_total_asset + p_total_asset)
        print(
            f"current asset_turnover_ratio: {c_asset_turnover_ratio} previous asset_turnover_ratio:{p_asset_turnover_ratio}"
        )
        return c_asset_turnover_ratio > p_asset_turnover_ratio

    def get_p_liquidity_score(self):
        s = 0
        balance_sheet = self._ticker.balance_sheet
        current_long_deb = balance_sheet.iloc[:, 0].get("Long Term Debt")
        pre_long_deb = balance_sheet.iloc[:, 1].get("Long Term Debt")
        if not current_long_deb or pre_long_deb:
            current_long_deb = balance_sheet.iloc[:, 0].get(
                "Long Term Debt And Capital Lease Obligation"
            )
            pre_long_deb = balance_sheet.iloc[:, 1].get(
                "Long Term Debt And Capital Lease Obligation"
            )
        if current_long_deb and pre_long_deb:
            if current_long_deb < pre_long_deb:
                s += 1
        if self.current_ratio_comparator():
            s += 1
        if self.shares_diluted_or_not():
            s += 1

        return s

    def get_p_operating_efficiency(self):
        s = 0
        if self.higher_gross_margin_or_not():
            s += 1
        if self.higher_asset_turnover_ratio_or_not():
            s += 1
        return s

    def roe_filter(self, average_roe_requriement, min_roe_requirement):
        income_statement = self._ticker.income_stmt
        balance_sheet = self._ticker.balance_sheet
        row_num = income_statement.shape[1]
        roe_sum = 0
        n = 0
        for i in range(row_num):
            net_income = income_statement.iloc[:, i]["Net Income"]
            if not math.isnan(net_income):
                common_stock_equity = balance_sheet.iloc[:, i]["Common Stock Equity"]
                roe = net_income / common_stock_equity
                if roe < min_roe_requirement:
                    print(
                        f"roe of {self.ticker_name} {roe} is less than {min_roe_requirement}"
                    )
                    return False, 0
                else:
                    roe_sum += roe
                    n += 1
        average_roe = roe_sum / n
        print(f"average roe of {self.ticker_name} is {average_roe}")
        # filter out companies with history less than 4 years
        if average_roe >= average_roe_requriement and n > 3:
            return True, average_roe
        else:
            print(f"{self.ticker_name} is less than 4 years, so will not be considered")
            return False, average_roe

    def analyze_dividend_history(self, min_years=5, min_growth_rate=0.02):
        """
        Analyzes dividend history for consistency and growth
        Returns: (has_consistent_dividends, avg_growth_rate, years_of_dividends)
        """
        try:
            dividends = self._ticker.dividends.resample("YE").sum()
            if len(dividends) < min_years:
                return False, 0, len(dividends)
            
            growth_rates = []
            for i in range(1, len(dividends)):
                if dividends.iloc[i-1] > 0:
                    growth_rate = (dividends.iloc[i] - dividends.iloc[i-1]) / dividends.iloc[i-1]
                    growth_rates.append(growth_rate)
            
            avg_growth_rate = np.mean(growth_rates) if growth_rates else 0
            consistent_growth = avg_growth_rate >= min_growth_rate
            
            return consistent_growth, avg_growth_rate, len(dividends)
        except:
            return False, 0, 0

    def get_debt_to_equity_ratio(self):
        """
        Calculates the debt-to-equity ratio
        Buffett typically prefers companies with D/E ratio < 0.5
        """
        try:
            balance_sheet = self._ticker.balance_sheet
            total_debt = balance_sheet.iloc[:, 0].get("Total Debt", 0)
            if not total_debt:
                total_debt = (
                    balance_sheet.iloc[:, 0].get("Long Term Debt", 0) +
                    balance_sheet.iloc[:, 0].get("Short Term Debt", 0)
                )
            equity = balance_sheet.iloc[:, 0]["Total Stockholder Equity"]
            return total_debt / equity if equity else float('inf')
        except:
            return float('inf')

    def get_interest_coverage_ratio(self):
        """
        Calculates interest coverage ratio (EBIT / Interest Expense)
        Buffett prefers companies with ratio > 3
        """
        try:
            income_stmt = self._ticker.income_stmt
            ebit = income_stmt.iloc[:, 0].get("EBIT", 0)
            if not ebit:
                ebit = income_stmt.iloc[:, 0]["Operating Income"]
            interest_expense = abs(income_stmt.iloc[:, 0].get("Interest Expense", 0))
            return ebit / interest_expense if interest_expense else float('inf')
        except:
            return 0

    def analyze_free_cash_flow(self, min_years=5):
        """
        Analyzes free cash flow trend
        Returns: (has_positive_fcf, avg_fcf_growth, years_of_data)
        """
        try:
            cash_flow = self._ticker.cash_flow
            fcf_list = []
            
            for i in range(min(min_years, len(cash_flow.columns))):
                operating_cash = cash_flow.iloc[:, i]["Operating Cash Flow"]
                capex = abs(cash_flow.iloc[:, i].get("Capital Expenditure", 0))
                fcf = operating_cash - capex
                fcf_list.append(fcf)
            
            if not fcf_list:
                return False, 0, 0
                
            avg_fcf = np.mean(fcf_list)
            fcf_growth = (fcf_list[0] - fcf_list[-1]) / abs(fcf_list[-1]) if len(fcf_list) > 1 else 0
            
            return avg_fcf > 0, fcf_growth, len(fcf_list)
        except:
            return False, 0, 0

    def analyze_earnings_stability(self, min_years=5):
        """
        Analyzes earnings stability
        Returns: (is_stable, coefficient_of_variation, years_of_data)
        """
        try:
            income_stmt = self._ticker.income_stmt
            earnings = []
            
            for i in range(min(min_years, len(income_stmt.columns))):
                net_income = income_stmt.iloc[:, i]["Net Income"]
                earnings.append(net_income)
            
            if not earnings:
                return False, float('inf'), 0
                
            earnings = np.array(earnings)
            cv = np.std(earnings) / np.mean(earnings) if np.mean(earnings) != 0 else float('inf')
            
            # Consider earnings stable if CV < 0.25 (industry standard)
            return cv < 0.25, cv, len(earnings)
        except:
            return False, float('inf'), 0

    def buffett_analysis(self):
        """
        Comprehensive Buffett-style analysis
        Returns a dict with analysis results and a total score (max 10 points)
        """
        score = 0
        analysis = {}
        
        # 1. ROE Analysis (0-2 points)
        roe_result = self.roe_filter(0.19, 0.10)
        analysis['roe'] = {'pass': roe_result[0], 'value': roe_result[1]}
        if roe_result[0]:
            score += 2
        
        # 2. Dividend Analysis (0-2 points)
        div_result = self.analyze_dividend_history()
        analysis['dividend'] = {
            'consistent': div_result[0],
            'growth_rate': div_result[1],
            'years': div_result[2]
        }
        if div_result[0]:
            score += 2
        
        # 3. Debt Analysis (0-2 points)
        de_ratio = self.get_debt_to_equity_ratio()
        interest_coverage = self.get_interest_coverage_ratio()
        analysis['debt'] = {
            'de_ratio': de_ratio,
            'interest_coverage': interest_coverage
        }
        if de_ratio < 0.5:
            score += 1
        if interest_coverage > 3:
            score += 1
        
        # 4. Free Cash Flow Analysis (0-2 points)
        fcf_result = self.analyze_free_cash_flow()
        analysis['fcf'] = {
            'positive': fcf_result[0],
            'growth': fcf_result[1],
            'years': fcf_result[2]
        }
        if fcf_result[0]:
            score += 1
        if fcf_result[1] > 0:
            score += 1
        
        # 5. Earnings Stability (0-2 points)
        earnings_result = self.analyze_earnings_stability()
        analysis['earnings_stability'] = {
            'stable': earnings_result[0],
            'variation': earnings_result[1],
            'years': earnings_result[2]
        }
        if earnings_result[0]:
            score += 2
        
        analysis['total_score'] = score
        return analysis
