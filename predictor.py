"""
=========================================================
Real-Time Stock Predictor
Prediction Engine
=========================================================
"""

import numpy as np
import yfinance as yf
import joblib

from tensorflow.keras.models import load_model


# --------------------------------------------------------
# Load trained model and scaler
# --------------------------------------------------------

MODEL_PATH = "models/lstm_stock_model.keras"
SCALER_PATH = "models/scaler.pkl"

model = load_model(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)


# --------------------------------------------------------
# Download latest stock data
# --------------------------------------------------------

def get_latest_data(ticker="AAPL", period="6mo"):

    df = yf.download(
        ticker,
        period=period,
        interval="1d",
        auto_adjust=True,
        progress=False,
    )

    if df.empty:
        raise Exception("Unable to download stock data.")

    return df


# --------------------------------------------------------
# Prepare last 60 closing prices
# --------------------------------------------------------

def prepare_input(df):

    close = df["Close"].values.reshape(-1, 1)

    scaled = scaler.transform(close)

    last_60 = scaled[-60:]

    X = np.array(last_60)

    X = X.reshape(1, 60, 1)

    return X


# --------------------------------------------------------
# Predict next day price
# --------------------------------------------------------

def predict_next_day(ticker="AAPL"):

    df = get_latest_data(ticker)

    X = prepare_input(df)

    prediction = model.predict(X, verbose=0)

    prediction = scaler.inverse_transform(prediction)

    return float(prediction[0][0])


# --------------------------------------------------------
# Predict next 7 days
# --------------------------------------------------------

def predict_next_7_days(ticker="AAPL"):

    df = get_latest_data(ticker)

    close = df["Close"].values.reshape(-1, 1)

    scaled = scaler.transform(close)

    # Convert to a simple list of floats
    last_60 = scaled[-60:].flatten().tolist()

    predictions = []

    for _ in range(7):

        X = np.array(last_60[-60:]).reshape(1, 60, 1)

        pred = model.predict(X, verbose=0)

        # Get the scalar value
        next_value = float(pred[0][0])

        predictions.append(next_value)

        # Append a float, not an array
        last_60.append(next_value)

    predictions = np.array(predictions).reshape(-1, 1)

    predictions = scaler.inverse_transform(predictions)

    return predictions.flatten().tolist()


# --------------------------------------------------------
# Test
# --------------------------------------------------------

if __name__ == "__main__":

    print("=" * 50)

    print("Next Day Prediction")

    print(predict_next_day())

    print("=" * 50)

    print("Next 7 Days")

    print(predict_next_7_days())

    print("=" * 50)