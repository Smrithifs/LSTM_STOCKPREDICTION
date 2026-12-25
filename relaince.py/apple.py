import os

import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

from common import PriceForecaster, download

# Define the stock ticker (change for other companies)
ticker = "AAPL"
forecast_days = 30

data = download(ticker, start="2020-01-01", end="2024-03-04")
forecaster = PriceForecaster(data)

# Reuse a saved model if there is one. Delete the file to retrain.
model_filename = f"{ticker}_returns.keras"
if os.path.exists(model_filename):
    print(f"Loading existing model from {model_filename}")
    forecaster.model = load_model(model_filename)
else:
    forecaster.train(optimizer="rmsprop", epochs=100)
    forecaster.model.save(model_filename)
    print(f"Model saved as {model_filename}")

actual_prices, predicted_prices = forecaster.evaluate()
forecaster.evaluate_forecast(forecast_days)
future_predictions = forecaster.forecast(forecast_days)

print(f"\nPredicted prices for the {forecast_days} trading days after {data.index[-1]:%Y-%m-%d}:")
for i, price in enumerate(future_predictions, 1):
    print(f"Day {i}: ${price:.2f}")

# Plot 1: actual vs predicted prices on the test data
plt.figure(figsize=(12, 6))
plt.plot(actual_prices, label="Actual Prices", color="blue")
plt.plot(predicted_prices, label="Predicted Prices", color="red", linestyle="dashed")
plt.title(f"{ticker} Next-Day Price Prediction (Test Data)")
plt.xlabel("Trading Days")
plt.ylabel("Stock Price")
plt.legend()
plt.grid()
plt.show()

# Plot 2: history and forecast
plt.figure(figsize=(12, 6))
plt.plot(range(len(data)), data["Close"], label="Historical Prices", color="blue")
plt.plot(range(len(data), len(data) + forecast_days), future_predictions,
         label=f"{forecast_days}-Day Forecast", color="green", linestyle="dashed")
plt.title(f"{forecast_days}-Day Stock Price Prediction for {ticker}")
plt.xlabel("Trading Days")
plt.ylabel("Stock Price")
plt.legend()
plt.grid()
plt.show()
