import time
from asyncio.log import logger

import pandas as pd

from stock_info import Stock_Info
from utility import (
    vaid_hk_ticker_generator,
    vaid_shanghai_ticker_generator,
    vaid_shenzhen_ticker_generator,
    vaid_b_ticker_generator,
    vaid_techboard_ticker_generator,
    sp_500_generator,
)


def roe_filter():
    stock_watch_list = []

    for generator in [
        vaid_shenzhen_ticker_generator(),
        vaid_shanghai_ticker_generator(),
        vaid_hk_ticker_generator(),
        vaid_techboard_ticker_generator(),
        vaid_b_ticker_generator(),
        #sp_500_generator(),
    ]:
        for ticker in generator:
            try:
                stock = Stock_Info(ticker)
                roe = stock.roe_filter(0.20, 0.15)
                if roe[0]:
                    average_roe = roe[1]
                    stock_watch_list.append((ticker, average_roe))
                    print(
                        f"ticker {ticker} with roe = {average_roe} has been appended to stock watch list"
                    )
                    # pickle_file_path = "D:/alpha_forest/data"
                    # yt = stock._ticker3
                    # for attr in dir(yt):
                    #    if isinstance(getattr(ticker, attr), pd.DataFrame):
                    #        yt.__getattribute__(attr).to_pickle(
                    #            f"{pickle_file_path}/{ticker}{attr}.pkl"
                    #        )
                time.sleep(1)
            except Exception as e:
                print(" ... failed", e)
    return stock_watch_list


def piotroski_score_filter(r_list):
    stock_watch_list_pscore = []
    for ticker, _ in stock_watch_list:
        stock = Stock_Info(ticker)
        try:
            stock_watch_list_pscore.append((ticker, stock.piotroski_score()))
        except:
            stock_watch_list_pscore.append((ticker, 0))
    stock_watch_list_pscore.sort(key=lambda a: a[1])
    print(stock_watch_list_pscore)
    list_lenth = len(stock_watch_list_pscore)
    top_twenty_percent = int(list_lenth * 0.2)
    return stock_watch_list_pscore[-top_twenty_percent:]


def buffett_style_filter(min_score=7):
    """
    Applies Warren Buffett style filtering with comprehensive analysis
    Returns a list of stocks that meet Buffett's criteria with their scores and analysis
    """
    stock_watch_list = []

    for generator in [
        vaid_shenzhen_ticker_generator(),
        vaid_shanghai_ticker_generator(),
        vaid_hk_ticker_generator(),
        vaid_techboard_ticker_generator(),
        #sp_500_generator(),
    ]:
        for ticker in generator:
            try:
                stock = Stock_Info(ticker)
                analysis = stock.buffett_analysis()
                
                if analysis['total_score'] >= min_score:
                    stock_watch_list.append((ticker, analysis))
                    print(
                        f"Ticker {ticker} with Buffett score {analysis['total_score']} has been added to watch list"
                    )
                    print(f"Analysis details for {ticker}:")
                    print(f"ROE: {analysis['roe']}")
                    print(f"Dividend: {analysis['dividend']}")
                    print(f"Debt Metrics: {analysis['debt']}")
                    print(f"Free Cash Flow: {analysis['fcf']}")
                    print(f"Earnings Stability: {analysis['earnings_stability']}")
                    print("-" * 80)
                
                time.sleep(1)
            except Exception as e:
                print(f"Failed to analyze {ticker}: {str(e)}")
    
    return stock_watch_list


def save_results_to_csv(stock_list, filename="buffett_analysis_results.csv"):
    """
    Saves the analysis results to a CSV file
    """
    results = []
    for ticker, analysis in stock_list:
        result = {
            'Ticker': ticker,
            'Total Score': analysis['total_score'],
            'ROE Pass': analysis['roe']['pass'],
            'ROE Value': analysis['roe']['value'],
            'Dividend Consistent': analysis['dividend']['consistent'],
            'Dividend Growth Rate': analysis['dividend']['growth_rate'],
            'Debt to Equity Ratio': analysis['debt']['de_ratio'],
            'Interest Coverage': analysis['debt']['interest_coverage'],
            'Positive FCF': analysis['fcf']['positive'],
            'FCF Growth': analysis['fcf']['growth'],
            'Earnings Stable': analysis['earnings_stability']['stable'],
            'Earnings Variation': analysis['earnings_stability']['variation']
        }
        results.append(result)
    
    df = pd.DataFrame(results)
    df.to_csv(filename, index=False)
    print(f"Results saved to {filename}")


# step 1:
#stock_watch_list = roe_filter()
#stock_watch_list.sort(key=lambda a: a[1])
#logger.info(f"raw stock watch list: {stock_watch_list}")
#print(f"final target with score:: {piotroski_score_filter(stock_watch_list)}")

"""Rank from lowest score to highest score for further analysis: remove the ones less than score 5 
[ final target [(
'603082.SS', 5), ('IPG', 5), ('601225.SS', 5), ('APH', 5), ('002027.SZ', 5), ('0151.HK', 5), ('300979.SZ', 5), 
('600188.SS', 5), ('1171.HK', 5), ('TER', 5), ('MGM', 5), ('PHM', 5), ('0303.HK', 5), ('002605.SZ', 5), ('CDNS', 5), 
('META', 5), ('GOOGL', 5), ('GOOG', 5), ('DOV', 5), ('002677.SZ', 5), ('URI', 5), ('603444.SS', 5), ('TT', 5), 
('603325.SS', 5), ('NFLX', 5), ('1050.HK', 5), ('002555.SZ', 5), ('BR', 5), ('MMC', 5), ('600096.SS', 5), ('1585.HK', 
5), ('DG', 5), ('600519.SS', 5), ('2165.HK', 5), ('002032.SZ', 5), ('DFS', 5), ('PG', 5), ('HON', 5), ('FDS', 5), 
('001326.SZ', 5), ('EMR', 5), ('K', 5), ('3658.HK', 5), ('000933.SZ', 5), ('TPR', 5), ('2439.HK', 5), ('ROL', 5), 
('1922.HK', 5), ('TGT', 5), ('CTAS', 5), ('BX', 5), ('600779.SS', 5), ('OMC', 5), ('NKE', 5), ('CHRW', 5), ('TPL', 
5), ('AMT', 5), ('UNP', 5), ('PSA', 5), ('ZTS', 5), ('ALLE', 5), ('HSY', 5), ('PEP', 5), ('UPS', 5), ('600961.SS', 
5), ('1523.HK', 5), ('GWW', 5), ('AMP', 5), ('2373.HK', 5), ('SHW', 5), ('SPG', 5), ('000707.SZ', 5), ('2367.HK', 5), 
('IDXX', 5), ('WAT', 5), ('4332.HK', 5), ('AMGN', 5), ('AAPL', 5), ('0331.HK', 5), ('DVA', 5), ('VRSK', 5), ('CL', 
5), ('601058.SS', 6), ('603043.SS', 6), ('1283.HK', 6), ('EFX', 6), ('RSG', 6), ('000921.SZ', 6), ('0921.HK', 6), 
('1044.HK', 6), ('002266.SZ', 6), ('002959.SZ', 6), ('600729.SS', 6), ('1890.HK', 6), ('000807.SZ', 6), ('0382.HK', 
6), ('300638.SZ', 6), ('603119.SS', 6), ('600612.SS', 6), ('603283.SS', 6), ('001311.SZ', 6), ('0669.HK', 6), ('PH', 
6), ('601089.SS', 6), ('1579.HK', 6), ('KR', 6), ('601899.SS', 6), ('2899.HK', 6), ('MKTX', 6), ('1681.HK', 6), 
('PKG', 6), ('CPRT', 6), ('2276.HK', 6), ('0700.HK', 6), ('HUBB', 6), ('1969.HK', 6), ('603193.SS', 6), ('002043.SZ', 
6), ('601100.SS', 6), ('0990.HK', 6), ('001337.SZ', 6), ('2455.HK', 6), ('002847.SZ', 6), ('603173.SS', 6), 
('1161.HK', 6), ('AVY', 6), ('FAST', 6), ('2669.HK', 6), ('3306.HK', 6), ('VLTO', 6), ('CHTR', 6), ('PAYX', 6), 
('QCOM', 6), ('ADP', 6), ('IT', 6)]"""

if __name__ == "__main__":
    # Run the enhanced Buffett-style analysis
    print("Starting Warren Buffett style analysis...")
    stock_watch_list = buffett_style_filter(min_score=7)
    
    # Sort by total score
    stock_watch_list.sort(key=lambda x: x[1]['total_score'], reverse=True)
    
    # Print top performers
    print("\nTop performing stocks (sorted by Buffett score):")
    for ticker, analysis in stock_watch_list:
        print(f"{ticker}: Score {analysis['total_score']}")
    
    # Save detailed results to CSV
    save_results_to_csv(stock_watch_list)
