"""
==========================================================
AI REAL-TIME STOCK MARKET PREDICTOR
Main Streamlit Dashboard
==========================================================
"""

import streamlit as st
import pandas as pd

from predictor import predict_next_day, predict_next_7_days
from utils import (
    load_stock_data,
    add_moving_averages,
    calculate_rsi,
    company_info,
    stock_chart
)

# ----------------------------------------------------
# Page Configuration
# ----------------------------------------------------

st.set_page_config(
    page_title="AI Stock Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------------------------------------------
# Custom CSS
# ----------------------------------------------------

st.markdown("""
<style>

.main{
    background-color:#0E1117;
}

.block-container{
    padding-top:2rem;
}

.metric-card{
    background:#1B1F24;
    padding:15px;
    border-radius:15px;
}

</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------
# Title
# ----------------------------------------------------

st.title("📈 AI Real-Time Stock Market Predictor")

st.caption(
    "Powered by TensorFlow • LSTM • Streamlit • Yahoo Finance"
)

# ----------------------------------------------------
# Sidebar
# ----------------------------------------------------

st.sidebar.header("Dashboard Settings")

ticker = st.sidebar.selectbox(
    "Choose Stock",
    (
        "AAPL",
        "MSFT",
        "GOOGL",
        "AMZN",
        "META",
        "TSLA",
        "NVDA"
    )
)

period = st.sidebar.selectbox(
    "Historical Period",
    (
        "6mo",
        "1y",
        "2y",
        "5y"
    )
)

refresh = st.sidebar.button("🔄 Refresh Data")

if refresh:
    st.cache_data.clear()

# ----------------------------------------------------
# Download Data
# ----------------------------------------------------

with st.spinner("Downloading latest market data..."):

    df = load_stock_data(
        ticker=ticker,
        period=period
    )

df = add_moving_averages(df)

df = calculate_rsi(df)

# ----------------------------------------------------
# Current Values
# ----------------------------------------------------

latest_close = float(df["Close"].iloc[-1])

previous_close = float(df["Close"].iloc[-2])

latest_volume = int(df["Volume"].iloc[-1])

change = latest_close - previous_close

percent_change = (change / previous_close) * 100
# ----------------------------------------------------
# Top Metrics
# ----------------------------------------------------

col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        "Current Price",
        f"${latest_close:.2f}",
        f"{change:.2f}"
    )

with col2:

    st.metric(
        "Today's Change",
        f"{percent_change:.2f}%"
    )

with col3:

    st.metric(
        "Volume",
        f"{latest_volume:,}"
    )

st.divider()
# ==========================================================
# Historical Price Chart
# ==========================================================

st.subheader("📈 Historical Stock Price")

price_fig = stock_chart(df, ticker)

st.plotly_chart(
    price_fig,
    use_container_width=True
)

st.divider()

# ==========================================================
# Moving Averages
# ==========================================================

st.subheader("📊 Moving Averages")

ma_chart = df[["Close", "MA50", "MA200"]]

st.line_chart(
    ma_chart,
    use_container_width=True
)

st.divider()

# ==========================================================
# RSI Indicator
# ==========================================================

st.subheader("📉 Relative Strength Index (RSI)")

rsi_chart = df[["RSI"]]

st.line_chart(
    rsi_chart,
    use_container_width=True
)

latest_rsi = float(df["RSI"].dropna().iloc[-1])

if latest_rsi > 70:

    st.warning(
        f"RSI = {latest_rsi:.2f} (Overbought)"
    )

elif latest_rsi < 30:

    st.success(
        f"RSI = {latest_rsi:.2f} (Oversold)"
    )

else:

    st.info(
        f"RSI = {latest_rsi:.2f} (Neutral)"
    )

st.divider()
# ==========================================================
# AI Prediction
# ==========================================================

st.subheader("🤖 AI Price Prediction")

with st.spinner("Running AI model..."):

    tomorrow_price = predict_next_day(ticker)

    forecast = predict_next_7_days(ticker)

col1, col2 = st.columns(2)

with col1:

    st.metric(
        "Tomorrow Prediction",
        f"${tomorrow_price:.2f}"
    )

with col2:

    expected_change = tomorrow_price - latest_close

    expected_percent = (
        expected_change / latest_close
    ) * 100

    st.metric(
        "Expected Change",
        f"{expected_percent:.2f}%"
    )

st.divider()
# ==========================================================
# 7-Day Forecast
# ==========================================================

st.subheader("📅 AI Forecast (Next 7 Days)")

forecast_df = pd.DataFrame({

    "Day": [

        "Day 1",

        "Day 2",

        "Day 3",

        "Day 4",

        "Day 5",

        "Day 6",

        "Day 7"

    ],

    "Predicted Price ($)": [

        round(x,2)

        for x in forecast

    ]

})

st.dataframe(

    forecast_df,

    use_container_width=True,

    hide_index=True

)

st.line_chart(

    forecast_df.set_index("Day"),

    use_container_width=True

)

st.divider()
# ==========================================================
# Company Information
# ==========================================================

st.subheader("🏢 Company Information")

try:

    info = company_info(ticker)

    col1, col2 = st.columns(2)

    with col1:

        st.write("### General")

        st.write(f"**Company:** {info.get('Name', 'N/A')}")
        st.write(f"**Sector:** {info.get('Sector', 'N/A')}")
        st.write(f"**Industry:** {info.get('Industry', 'N/A')}")
        st.write(f"**Country:** {info.get('Country', 'N/A')}")

    with col2:

        st.write("### Business")

        market_cap = info.get("Market Cap")

        employees = info.get("Employees")

        st.write(
            f"**Market Cap:** "
            f"{market_cap:,}" if market_cap else "N/A"
        )

        st.write(
            f"**Employees:** "
            f"{employees:,}" if employees else "N/A"
        )

        website = info.get("Website")

        if website:
            st.markdown(f"🌐 {website}")

except Exception as e:

    st.warning("Company information unavailable.")

st.divider()
# ==========================================================
# Download Historical Data
# ==========================================================

st.subheader("📥 Download Historical Data")

csv = df.to_csv().encode("utf-8")

st.download_button(
    label="Download CSV",
    data=csv,
    file_name=f"{ticker}_historical_data.csv",
    mime="text/csv"
)

st.divider()
# ==========================================================
# Footer
# ==========================================================

st.markdown("---")

st.markdown(
    """
### 👨‍💻 Project Information

**AI Real-Time Stock Market Predictor**

Built with

- Python
- TensorFlow
- LSTM
- Streamlit
- Plotly
- Yahoo Finance

Developed for learning and educational purposes.
"""
)