from datetime import datetime, timedelta

import matplotlib.pyplot as plt
import pandas as pd

from common import PriceForecaster, download, drop_unfinished_bar

# Download the last 30 days of 5-minute data for Reliance (NSE: RELIANCE)
ticker = "RELIANCE.NS"
start_date = (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d")
data = download(ticker, interval="5m", start=start_date)
data.index = data.index.tz_convert("Asia/Kolkata")
data = drop_unfinished_bar(data, minutes=5)

# NSE trades 9:15 to 15:30 IST, which is 75 five-minute bars. Forecast the rest
# of today's session, or a full session if today's has ended or not started.
last_bar = data.index[-1]
closing_bar = last_bar.normalize() + pd.Timedelta(hours=15, minutes=25)
steps = int((closing_bar - last_bar) / pd.Timedelta(minutes=5))
if steps <= 0 or last_bar.date() != pd.Timestamp.now(tz="Asia/Kolkata").date():
    steps = 75

forecaster = PriceForecaster(data, use_rsi=False)
forecaster.train(optimizer="adam", epochs=50)
forecaster.evaluate()
forecaster.evaluate_forecast(steps)
future_predictions = forecaster.forecast(steps)

print(f"\nPredicted prices for the {steps} five-minute bars after {last_bar:%Y-%m-%d %H:%M} IST:")
for i, price in enumerate(future_predictions, 1):
    print(f"Bar {i} (+{i * 5} trading minutes): ₹{price:.2f}")

plt.figure(figsize=(12, 6))
plt.plot(range(5, 5 * steps + 1, 5), future_predictions, color="red", linestyle="dashed", label="Predicted Prices")
plt.title("Reliance Industries (NSE: RELIANCE) 5-Minute Stock Price Prediction")
plt.xlabel("Trading Minutes Ahead")
plt.ylabel("Stock Price (₹)")
plt.legend()
plt.show()
