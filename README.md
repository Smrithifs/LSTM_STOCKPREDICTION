# Stock Price Prediction with LSTMs

Python scripts that train stacked LSTM networks on Yahoo Finance data and forecast stock prices at three time scales:

| Stock | Script | Data interval | Forecast |
|---|---|---|---|
| Apple (`AAPL`) | [`apple.py`](relaince.py/apple.py) | Daily | Next 30 steps (days) |
| Tesla (`TSLA`) | [`30daytesla.py`](relaince.py/30daytesla.py) | Hourly | Next 120 steps (labelled as 5 days × 24 hours) |
| Reliance Industries (`RELIANCE.NS`) | [`relaince1.py`](relaince.py/relaince1.py) | 5-minute | One step per minute until 4 PM |

A fourth script, [`allgraphs.py`](relaince.py/allgraphs.py), draws exploratory charts for Tesla.

> **Educational project, not financial advice.** In the runs recorded below, both models did worse than simply repeating the last known price. Do not use the forecasts to trade.

## How it works

1. **Download** prices with `yfinance`. No dataset is stored in the repo, so an internet connection is needed.
2. **Add indicators**: 10- and 50-period simple moving averages (SMA), plus a 14-period RSI for Apple and Tesla. Gaps at the start of each series are back-filled.
3. **Scale** every feature to 0–1 with `MinMaxScaler`.
4. **Build windows**: 50 consecutive rows are used to predict the next closing price.
5. **Split by time**, first 80% for training and last 20% for testing.
6. **Train** the network, then feed its own predictions back in to forecast further ahead.

| | Apple | Tesla | Reliance |
|---|---|---|---|
| Date range | 2020-01-01 to 2024-03-04 | 2024-02-01 to 2024-03-04 | Last 30 days from the run date |
| Features | Close, Volume, SMA 10, SMA 50, RSI | Close, Volume, SMA 10, SMA 50, RSI | Close, Volume, SMA 10, SMA 50 |
| Optimizer | RMSprop | RMSprop | Adam |
| Epochs | 100 | 50 | 50 |
| Test metrics printed | R², MAE, MSE, RMSE, MAPE | None | R², MAE, RMSE |

All three use mean squared error loss and a batch size of 16.

### Model

The three scripts share the same architecture, with 30% dropout after every recurrent layer:

```text
Input (50 time steps × 4 or 5 features)
  → Bidirectional LSTM (128 units per direction)
  → Bidirectional LSTM (128 units per direction)
  → LSTM (100 units)
  → LSTM (100 units)
  → Dense (1): next scaled closing price
```

With five features this is 754,757 trainable parameters.

## Results

These come from one full run of each unmodified script on 25 December 2026, using the package versions under [Setup](#setup). The baseline predicts that the next close equals the current close. It is not part of the repo's code; it was computed separately on the same test points.

| Test set | Method | R² | MAE | RMSE | MAPE |
|---|---|---|---|---|---|
| Apple, 160 days (14 Jul 2023 to 1 Mar 2024) | LSTM | 0.714 | $3.49 | $4.11 | 1.90% |
| | Last-price baseline | **0.920** | **$1.67** | **$2.18** | **0.92%** |
| Reliance, 318 five-minute bars (18 to 24 Dec 2026) | LSTM | 0.620 | ₹4.35 | ₹4.69 | not printed |
| | Last-price baseline | **0.964** | **₹0.88** | **₹1.45** | **0.07%** |

- These are **one-step-ahead** scores, where each prediction sees 50 real past values. They say nothing about the accuracy of the longer forecasts.
- The longer Apple forecast is not realistic: it fell from $174.59 on day 1 to $47.35 on day 16. The [limitations](#known-limitations) explain why.
- No seed is set, so results change between runs. Reliance also uses new data each time.
- Tesla has no result because its data can no longer be downloaded, and the script does not compute test metrics.

The [project slides](stock%20prediction.pptx) quote higher R² values (0.85 Apple, 0.82 Tesla, 0.80 Reliance). No program output in the repo backs these up, and the runs above did not reproduce the Apple or Reliance figures.

## Project structure

```text
.
├── README.md
├── relaince.py/            # a folder, despite the .py in its name
│   ├── apple.py            # Apple: daily model, metrics and 30-day forecast
│   ├── 30daytesla.py       # Tesla: hourly model and forecast
│   ├── relaince1.py        # Reliance: 5-minute model, metrics and forecast
│   └── allgraphs.py        # Tesla: price, volume, moving-average and RSI charts
└── stock prediction.pptx   # project presentation
```

## Setup

Tested with Python 3.12 on macOS, with TensorFlow 2.22.1, Keras 3.16.0, pandas 2.3.3, NumPy 2.5.5, scikit-learn 1.10.0, yfinance 1.9.0, Matplotlib 3.11.2 and seaborn 0.13.2.

```bash
git clone https://github.com/Smrithifs/LSTM_STOCKPREDICTION.git
cd LSTM_STOCKPREDICTION
python3.12 -m venv .venv
source .venv/bin/activate
pip install tensorflow yfinance scikit-learn "pandas<3" matplotlib seaborn
```

On Windows, activate the environment with `.venv\Scripts\activate`.

**Keep pandas below version 3.** Every script except `relaince1.py` calls `fillna(method='bfill')`, which pandas 3 removed.

## Usage

```bash
python relaince.py/allgraphs.py    # charts only, no training
python relaince.py/apple.py
python relaince.py/relaince1.py    # run before 4 PM, see below
```

Charts open one at a time; close each window to continue. Apple and Reliance each took about 20 minutes to train on a Mac when run side by side.

- **`apple.py`** saves its model as `30days.h5` in the current folder and loads that file on later runs. Delete it to retrain, especially after changing `ticker`.
- **`relaince1.py`** forecasts up to 4 PM on your computer's clock. Run later, it prints the test metrics and then stops with `ValueError: negative dimensions are not allowed`.
- **`30daytesla.py`** currently fails because Yahoo only serves hourly data for the last 730 days. To run it, change `start` and `end` on line 12 to a recent period.

## Known limitations

- **Worse than a naive baseline.** The scripts do not compare against one, so their R² scores look better than they are. Prices change little from one step to the next, which makes a high R² easy to reach.
- **Multi-step forecasts use invalid inputs.** Only the closing price is updated at each step. `apple.py` sets the other features to zero (their scaled minimum), and the Tesla and Reliance scripts reuse old values from the start of the window.
- **Data leakage.** The scaler is fitted on the full dataset before the split, so the test period's minimum and maximum influence training. Back-filling also copies later indicator values into the first rows.
- **Time steps are mislabelled.** The Reliance model learns 5-minute steps but its forecasts are labelled as minutes. The Tesla forecast assumes 24 trading hours a day.
- **Limited evaluation.** There is one train/test split, no validation set, no early stopping and no fixed random seed. The multi-step forecasts are never scored against real prices.
- **Prices only.** The models see no news, earnings or wider market data.

## Contributors

Smrithi S and Vismaya Hiremath
