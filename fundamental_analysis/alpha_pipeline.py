from config import combined_list as raw_target_list
from utility import get_data, TOSQL, create_engine

target_list = []

for ticker, score in raw_target_list:
    target_list.append(ticker)

Combined = get_data(target_list)

CombinedEngine = create_engine("Combined_list")

TOSQL(Combined, CombinedEngine)
