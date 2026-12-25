from datetime import datetime, timedelta

import matplotlib.pyplot as plt

from common import PriceForecaster, download, drop_unfinished_bar

# Yahoo only serves hourly data for the last 730 days, so use a recent period
start_date = (datetime.now() - timedelta(days=180)).strftime("%Y-%m-%d")
data = download("TSLA", interval="1h", start=start_date)
data = drop_unfinished_bar(data, minutes=60)

# A regular US session has 7 hourly bars (the last one is half an hour)
forecast_hours = 5 * 7

forecaster = PriceForecaster(data)
forecaster.train(optimizer="rmsprop", epochs=50)
forecaster.evaluate()
forecaster.evaluate_forecast(forecast_hours)
hourly_predictions = forecaster.forecast(forecast_hours)

print(f"\nPredicted prices for the {forecast_hours} trading hours after {data.index[-1]}:")
for i, price in enumerate(hourly_predictions, 1):
    print(f"Hour {i}: ${price:.2f}")

plt.figure(figsize=(12, 6))
plt.plot(range(1, forecast_hours + 1), hourly_predictions, color="red", linestyle="dashed", label="Predicted Prices")
plt.title("Tesla (TSLA) Hourly Stock Price Prediction for Next 5 Trading Days")
plt.xlabel("Future Trading Hours")
plt.ylabel("Predicted Stock Price")
plt.legend()
plt.show()
