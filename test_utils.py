from utils import *

ticker = "AAPL"

df = load_stock_data(ticker)

df = add_moving_averages(df)

df = calculate_rsi(df)

print(df.tail())

print(company_info(ticker))

fig = stock_chart(df, ticker)

fig.show()