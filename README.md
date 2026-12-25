# Stock Price Prediction with LSTMs

Python scripts that train stacked LSTM networks on Yahoo Finance data and forecast stock prices at three time scales:

| Stock | Script | Data interval | Forecast |
|---|---|---|---|
| Apple (`AAPL`) | [`apple.py`](relaince.py/apple.py) | Daily | Next 30 trading days |
| Tesla (`TSLA`) | [`30daytesla.py`](relaince.py/30daytesla.py) | Hourly | Next 35 trading hours (5 sessions) |
| Reliance Industries (`RELIANCE.NS`) | [`relaince1.py`](relaince.py/relaince1.py) | 5-minute | Rest of today's session, or a full session (75 bars) when the market is closed |

A fourth script, [`allgraphs.py`](relaince.py/allgraphs.py), draws exploratory charts for Tesla.

> **Educational project, not financial advice.** In the runs recorded below, no model reliably beat simply repeating the last known price. Do not use the forecasts to trade.

## How it works

1. **Download** prices with `yfinance`. No dataset is stored in the repo, so an internet connection is needed.
2. **Build features** from each bar and the ones before it: log return, log volume, distance from the 10- and 50-period simple moving averages (SMA) and, for Apple and Tesla, a 14-period RSI. The first 49 bars are dropped because they have no 50-period average.
3. **Split by time**: 72% for training, 8% for validation and the last 20% for testing.
4. **Scale** each feature with a `MinMaxScaler` fitted on the training rows only.
5. **Train** on windows of 50 bars to predict the next log return, which is converted back to a price. Training stops early once validation loss has not improved for 10 epochs.
6. **Evaluate** one-step and multi-step predictions against a baseline that repeats the last known price.
7. **Forecast** further ahead by feeding predictions back in. All price features are recalculated at every step; future volume is unknown, so the last value is reused.

| | Apple | Tesla | Reliance |
|---|---|---|---|
| Date range | 2020-01-01 to 2024-03-04 | Last 180 days from the run date | Last 30 days from the run date |
| Optimizer | RMSprop | RMSprop | Adam |
| Maximum epochs | 100 | 50 | 50 |

All three use mean squared error loss, a batch size of 16 and a fixed random seed.

### Model

The three scripts share the same architecture, with 30% dropout after every recurrent layer:

```text
Input (50 time steps × 4 or 5 features)
  → Bidirectional LSTM (128 units per direction)
  → Bidirectional LSTM (128 units per direction)
  → LSTM (100 units)
  → LSTM (100 units)
  → Dense (1): next scaled log return
```

With five features this is 754,757 trainable parameters.

## Results

These come from one full run of each script on 25 December 2026, using the package versions under [Setup](#setup). The scripts print the same figures, including the baseline.

**One step ahead**, where each prediction sees 50 real past bars:

| Test set | Method | R² | MAE | RMSE | MAPE |
|---|---|---|---|---|---|
| Apple, 190 days (31 May 2023 to 1 Mar 2024) | LSTM | 0.9138 | $1.64 | $2.14 | 0.90% |
| | Last price | 0.9164 | $1.62 | $2.11 | 0.89% |
| Tesla, 155 hourly bars (20 Nov to 24 Dec 2026) | LSTM | 0.9236 | $3.07 | $6.66 | 0.81% |
| | Last price | 0.9241 | $3.04 | $6.64 | 0.80% |
| Reliance, 309 five-minute bars (18 to 24 Dec 2026) | LSTM | 0.9484 | ₹0.90 | ₹1.47 | 0.07% |
| | Last price | 0.9483 | ₹0.90 | ₹1.47 | 0.07% |

**Several steps ahead**, averaged over every forecast that fits in the test period:

| Forecast | LSTM MAE | Last-price MAE | LSTM MAPE | Last-price MAPE |
|---|---|---|---|---|
| Apple, 30 days | $7.95 | **$6.68** | 4.44% | **3.67%** |
| Tesla, 35 hours | $25.30 | **$23.53** | 6.60% | **6.19%** |
| Reliance, 75 bars | ₹5.91 | **₹4.60** | 0.48% | **0.37%** |

The R² values look high because prices change little from one step to the next, and the baseline scores just as well. One step ahead, the models are level with the baseline. Further ahead, they are worse than it.

Tesla and Reliance use recent data, so their figures change with the run date.

The [project slides](stock%20prediction.pptx) describe an earlier version of the scripts. No program output in the repo backs up the R² values they quote.

## Project structure

```text
.
├── README.md
├── relaince.py/            # a folder, despite the .py in its name
│   ├── common.py           # shared features, model, evaluation and forecasting
│   ├── apple.py            # Apple: daily model, metrics and forecast
│   ├── 30daytesla.py       # Tesla: hourly model, metrics and forecast
│   ├── relaince1.py        # Reliance: 5-minute model, metrics and forecast
│   └── allgraphs.py        # Tesla: price, volume, moving-average and RSI charts
└── stock prediction.pptx   # project presentation
```

## Setup

Tested with Python 3.12 on macOS, with TensorFlow 2.22.1, Keras 3.16.0, pandas 3.1.2, NumPy 2.5.5, scikit-learn 1.10.0, yfinance 1.9.0 and Matplotlib 3.11.2.

```bash
git clone https://github.com/Smrithifs/LSTM_STOCKPREDICTION.git
cd LSTM_STOCKPREDICTION
python3.12 -m venv .venv
source .venv/bin/activate
pip install tensorflow yfinance scikit-learn pandas matplotlib
```

On Windows, activate the environment with `.venv\Scripts\activate`.

## Usage

```bash
python relaince.py/allgraphs.py    # charts only, no training
python relaince.py/apple.py
python relaince.py/30daytesla.py
python relaince.py/relaince1.py
```

Charts open one at a time; close each window to continue. Training took between 4 and 8 minutes per script on a Mac with all three running at once.

`apple.py` saves its model as `AAPL_returns.keras` in the current folder and loads that file on later runs. Delete it to retrain, especially after changing the dates or the model.

## Known limitations

- **No advantage over a naive baseline.** The models add no useful accuracy over repeating the last price, and their longer forecasts are less accurate.
- **Forecasts drift.** Feeding predictions back in tends to produce a smooth trend, without the ups and downs of real prices.
- **Limited evaluation.** Each result comes from one time split and one random seed. The multi-step test forecasts also overlap, so they are not independent.
- **Little data for the model size.** Each script trains about 755,000 parameters on roughly 550 to 1,100 windows.
- **Prices and volume only.** The models see no news, earnings or wider market data.

## Contributors

Smrithi S and Vismaya Hiremath
