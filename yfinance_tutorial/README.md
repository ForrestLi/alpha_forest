# 创建新的虚拟环境
python -m venv new_env

# 先安装核心包
pip install pandas==2.0.3
pip install yfinance==0.2.28
pip install numpy==1.24.3

# 再安装其他包
pip install schedule requests beautifulsoup4 lxml

# 对于pandas-ta，可能需要从源码安装
pip install git+https://github.com/twopirllc/pandas-ta.git