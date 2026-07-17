"""
====================================================
Utility Functions
====================================================
"""

import yfinance as yf
import pandas as pd
import plotly.graph_objects as go


# --------------------------------------------------
# Download Stock Data
# --------------------------------------------------

import pandas as pd
import yfinance as yf

def load_stock_data(ticker, period="2y"):

    df = yf.download(
        ticker,
        period=period,
        interval="1d",
        auto_adjust=True,
        progress=False,
    )

    if df.empty:
        raise Exception("Unable to download stock data.")

    # Flatten MultiIndex columns if present
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    return df


# --------------------------------------------------
# Moving Averages
# --------------------------------------------------

def add_moving_averages(df):

    df = df.copy()

    df["MA50"] = df["Close"].rolling(50).mean()

    df["MA200"] = df["Close"].rolling(200).mean()

    return df


# --------------------------------------------------
# RSI Indicator
# --------------------------------------------------

def calculate_rsi(df, period=14):

    delta = df["Close"].diff()

    gain = delta.clip(lower=0)

    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(period).mean()

    avg_loss = loss.rolling(period).mean()

    rs = avg_gain / avg_loss

    df["RSI"] = 100 - (100 / (1 + rs))

    return df


# --------------------------------------------------
# Company Information
# --------------------------------------------------

def company_info(ticker):

    stock = yf.Ticker(ticker)

    info = stock.info

    return {

        "Name": info.get("longName"),

        "Sector": info.get("sector"),

        "Industry": info.get("industry"),

        "Country": info.get("country"),

        "Website": info.get("website"),

        "Employees": info.get("fullTimeEmployees"),

        "Market Cap": info.get("marketCap"),

    }


# --------------------------------------------------
# Plotly Chart
# --------------------------------------------------

def stock_chart(df, ticker):

    fig = go.Figure()

    fig.add_trace(

        go.Scatter(

            x=df.index,

            y=df["Close"],

            name="Close Price"

        )

    )

    fig.add_trace(

        go.Scatter(

            x=df.index,

            y=df["MA50"],

            name="MA50"

        )

    )

    fig.add_trace(

        go.Scatter(

            x=df.index,

            y=df["MA200"],

            name="MA200"

        )

    )

    fig.update_layout(

        title=f"{ticker} Stock Price",

        xaxis_title="Date",

        yaxis_title="Price",

        template="plotly_dark",

        height=600

    )

    return fig