import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yfinance as yf

from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

import joblib
os.makedirs("models", exist_ok=True)
os.makedirs("data", exist_ok=True)
ticker = "AAPL"

print("Downloading stock data...")

ticker = "AAPL"

print("Downloading stock data...")

df = yf.download(
    ticker,
    period="10y",
    interval="1d",
    auto_adjust=True,
    progress=False
)

if df.empty:
    raise Exception("Stock data could not be downloaded. Please check your internet connection or try again later.")

print(df.head())

print(df.head())
df.to_csv("data/stock_data.csv")

print("Stock data saved.")
close_prices = df[['Close']]
scaler = MinMaxScaler(feature_range=(0,1))

scaled_data = scaler.fit_transform(close_prices)
joblib.dump(
    scaler,
    "models/scaler.pkl"
)
sequence_length = 60

X = []
y = []

for i in range(sequence_length, len(scaled_data)):
    X.append(scaled_data[i-sequence_length:i])
    y.append(scaled_data[i])

X = np.array(X)
y = np.array(y)
print("X shape:", X.shape)
print("y shape:", y.shape)
# Split data into training and testing sets

split = int(len(X) * 0.8)

X_train = X[:split]
X_test = X[split:]

y_train = y[:split]
y_test = y[split:]

print("Training Samples :", len(X_train))
print("Testing Samples  :", len(X_test))
print("\nBuilding LSTM Model...\n")

model = Sequential()

model.add(
    LSTM(
        units=100,
        return_sequences=True,
        input_shape=(X_train.shape[1], 1)
    )
)

model.add(Dropout(0.2))

model.add(
    LSTM(
        units=100,
        return_sequences=False
    )
)

model.add(Dropout(0.2))

model.add(Dense(50))

model.add(Dense(25))

model.add(Dense(1))
LSTM(
    units=100,
    return_sequences=True
)
Dropout(0.2)
model.compile(
    optimizer="adam",
    loss="mean_squared_error"
)
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)
print("\nTraining Started...\n")

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_test, y_test),
    epochs=30,
    batch_size=32,
    callbacks=[early_stop],
    verbose=1
)
model.save("models/lstm_stock_model.keras")

print("\nModel Saved Successfully!\n")
predictions = model.predict(X_test)

predictions = scaler.inverse_transform(predictions)

actual = scaler.inverse_transform(y_test)

print("\nPrediction Test Completed!")
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error
)

rmse = np.sqrt(mean_squared_error(actual, predictions))
mae = mean_absolute_error(actual, predictions)

print(f"RMSE : {rmse:.2f}")
print(f"MAE  : {mae:.2f}")
import matplotlib.pyplot as plt

plt.figure(figsize=(15,6))

plt.plot(actual, label="Actual Price")

plt.plot(predictions, label="Predicted Price")

plt.title("Actual vs Predicted Stock Prices")

plt.xlabel("Days")

plt.ylabel("Price (USD)")

plt.legend()

plt.show()
print("=" * 50)
print("LSTM MODEL TRAINED SUCCESSFULLY")
print("Model File : models/lstm_stock_model.keras")
print("Scaler File: models/scaler.pkl")
print("Dataset    : data/stock_data.csv")
print("=" * 50)