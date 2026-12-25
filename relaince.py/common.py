"""Shared data preparation, model, evaluation and forecasting code."""
import numpy as np
import pandas as pd
import tensorflow as tf
import yfinance as yf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras import Input
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import LSTM, Bidirectional, Dense, Dropout
from tensorflow.keras.models import Sequential

SEQ_LENGTH = 50
SMA_LONG = 50
SEED = 42


def download(ticker, **kwargs):
    """Download prices and stop with a clear message if nothing comes back."""
    data = yf.download(ticker, multi_level_index=False, **kwargs)
    if data is None or data.empty:
        raise SystemExit(f"No data for {ticker}. Check the ticker, dates and connection.")
    return data[["Close", "Volume"]].dropna()


def drop_unfinished_bar(data, minutes):
    """Remove the last intraday bar if it is still forming."""
    bar_end = data.index[-1] + pd.Timedelta(minutes=minutes)
    return data.iloc[:-1] if bar_end > pd.Timestamp.now(tz=data.index.tz) else data


def _rolling_mean(values, window):
    return np.lib.stride_tricks.sliding_window_view(values, window, axis=1).mean(axis=-1)


def compute_features(close, volume, use_rsi=True):
    """Turn (batch, time) prices and volumes into (batch, time - 49, features).

    Each row uses only that bar and earlier ones. The first 49 bars are dropped
    because they have no complete 50-period average.
    """
    rows = close.shape[1] - SMA_LONG + 1
    change = np.diff(close, axis=1)
    features = [
        np.diff(np.log(close), axis=1)[:, -rows:],
        np.log1p(volume)[:, -rows:],
        close[:, -rows:] / _rolling_mean(close, 10)[:, -rows:] - 1,
        close[:, -rows:] / _rolling_mean(close, SMA_LONG) - 1,
    ]
    if use_rsi:
        gain = _rolling_mean(np.clip(change, 0, None), 14)[:, -rows:]
        loss = _rolling_mean(np.clip(-change, 0, None), 14)[:, -rows:]
        total = gain + loss
        features.append(np.divide(100 * gain, total, out=np.full_like(total, 50.0), where=total > 0))
    return np.stack(features, axis=-1)


def build_model(n_features):
    model = Sequential([
        Input(shape=(SEQ_LENGTH, n_features)),
        Bidirectional(LSTM(128, return_sequences=True)),
        Dropout(0.3),
        Bidirectional(LSTM(128, return_sequences=True)),
        Dropout(0.3),
        LSTM(100, return_sequences=True),
        Dropout(0.3),
        LSTM(100),
        Dropout(0.3),
        Dense(1),
    ])
    return model


class PriceForecaster:
    """Predicts the next log return, then converts it back to a price."""

    def __init__(self, data, use_rsi=True):
        self.close = data["Close"].to_numpy(dtype=float)
        self.volume = data["Volume"].to_numpy(dtype=float)
        self.use_rsi = use_rsi

        features = compute_features(self.close[None], self.volume[None], use_rsi)[0]
        # last_bar[i] is the final bar visible to sample i; its target is the next bar.
        self.last_bar = np.arange(SMA_LONG - 1 + SEQ_LENGTH - 1, len(self.close) - 1)
        n = len(self.last_bar)
        if n < 50:
            raise SystemExit("Not enough data to train and test a model.")
        self.train_end = int(n * 0.72)  # 72% train, 8% validation, 20% test
        self.test_start = int(n * 0.8)

        # Scaling is learned from the training rows only.
        train_rows = self.last_bar[self.train_end - 1] - (SMA_LONG - 1) + 1
        self.scaler = MinMaxScaler().fit(features[:train_rows])
        returns = np.log(self.close[self.last_bar + 1] / self.close[self.last_bar])
        self.return_scale = returns[:self.train_end].std()

        scaled = self.scaler.transform(features)
        self.X = np.stack([scaled[i:i + SEQ_LENGTH] for i in range(n)])
        self.y = returns / self.return_scale
        self.model = None

    def train(self, optimizer, epochs):
        tf.keras.utils.set_random_seed(SEED)
        a, b = self.train_end, self.test_start
        self.model = build_model(self.X.shape[2])
        self.model.compile(optimizer=optimizer, loss="mean_squared_error")
        self.model.fit(
            self.X[:a], self.y[:a], validation_data=(self.X[a:b], self.y[a:b]),
            epochs=epochs, batch_size=16, verbose=2,
            callbacks=[EarlyStopping(patience=10, restore_best_weights=True)],
        )

    def _predict_return(self, X):
        return self.model.predict(X, verbose=0)[:, 0] * self.return_scale

    def evaluate(self):
        """Score one-step predictions against repeating the last known price."""
        bars = self.last_bar[self.test_start:]
        actual, last = self.close[bars + 1], self.close[bars]
        predicted = last * np.exp(self._predict_return(self.X[self.test_start:]))
        print(f"\nOne-step test results ({len(actual)} points)")
        for name, values in (("LSTM", predicted), ("Last price", last)):
            print(
                f"{name:<11} R2 {r2_score(actual, values):.4f}  "
                f"MAE {mean_absolute_error(actual, values):.2f}  "
                f"RMSE {np.sqrt(mean_squared_error(actual, values)):.2f}  "
                f"MAPE {np.mean(np.abs((actual - values) / actual)) * 100:.2f}%"
            )
        return actual, predicted

    def _forecast_from(self, bars, steps):
        """Forecast `steps` bars after each bar in `bars`, without using later data."""
        history = np.arange(-(SMA_LONG + SEQ_LENGTH - 2), 1)
        close = self.close[bars[:, None] + history]
        volume = self.volume[bars[:, None] + history]
        for _ in range(steps):
            features = compute_features(close[:, -len(history):], volume[:, -len(history):], self.use_rsi)
            scaled = self.scaler.transform(features.reshape(-1, features.shape[2])).reshape(features.shape)
            next_close = close[:, -1] * np.exp(self._predict_return(scaled))
            close = np.column_stack([close, next_close])
            volume = np.column_stack([volume, volume[:, -1]])  # future volume is unknown
        return close[:, -steps:]

    def forecast(self, steps):
        return self._forecast_from(np.array([len(self.close) - 1]), steps)[0]

    def evaluate_forecast(self, steps):
        """Score multi-step forecasts started from each possible test bar."""
        bars = self.last_bar[self.test_start:]
        bars = bars[bars + steps < len(self.close)]
        if len(bars) == 0:
            print(f"\nTest period is too short to score {steps}-step forecasts.")
            return
        actual = self.close[bars[:, None] + np.arange(1, steps + 1)]
        predicted = self._forecast_from(bars, steps)
        last = np.repeat(self.close[bars][:, None], steps, axis=1)
        print(f"\n{steps}-step forecast test results ({len(bars)} overlapping forecasts)")
        for name, values in (("LSTM", predicted), ("Last price", last)):
            print(
                f"{name:<11} MAE {np.abs(actual - values).mean():.2f}  "
                f"MAPE {np.mean(np.abs((actual - values) / actual)) * 100:.2f}%"
            )
