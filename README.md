# Stocks-Prediction-Project
Deep learning-based stock price prediction using Feedforward Neural Networks (FNN) and LSTM with comparative performance evaluation.

# Stock Price Prediction: FNN vs LSTM
### Which Neural Network Architecture Works Best for Predicting Stock Prices?

---

## What This Project Does

This project trains and compares two neural network architectures for
predicting the next-day closing price of Apple (AAPL) stock. The goal
is to find which architecture produces more accurate predictions and
understand why.

**Feedforward Network (FNN):** Takes today's market features and predicts
tomorrow's price directly. Simple, fast to train, strong baseline.

**Recurrent Network (RNN / LSTM):** Reads the last 30 trading days before
making a prediction, designed to capture market momentum and sequential
patterns in price history.

---

## Results

| Model | RMSE | MAE | MSE |
|-------|------|-----|-----|
| Feedforward Network (FNN) | $6.53 | $5.31 | 42.63 |
| Recurrent Network (RNN / LSTM) | $7.42 | $5.55 | 55.04 |

**Winner: FNN outperforms RNN by 1.14x on RMSE**

The FNN predicts Apple's next-day closing price with an average error of
$6.53. The RNN, despite having 30 days of sequential context, produces a
slightly higher average error of $7.42.

**Why FNN wins:** Stock prices behave like a near-random walk. Tomorrow's
price is primarily determined by today's price plus noise. The LSTM's
long-sequence memory becomes a liability because there are no reliable
long-range patterns to learn in a small dataset. The FNN's simplicity
is an advantage in this setting.

**Comparison with literature:** Newton (2020) applied the same two
architectures to aircraft flight dynamics and found the RNN outperformed
the FNN by 2.53x. Our opposite finding is attributed to the deterministic
structure of physics equations versus the stochastic nature of financial
markets.

---

## Sample Predictions vs Actual Prices

FNN predictions on Apple test set (June 2022 to December 2023):
Predicted       Actual      Error
$145.66         $142.76     +$2.90
$145.84         $145.68     +$0.15
$147.10         $147.35     -$0.25
$147.57         $144.31     +$3.26
$146.19         $148.16     -$1.97

RNN predictions on Apple test set (June 2022 to December 2023):
Predicted       Actual      Error
$161.84         $164.61     -$2.77
$163.14         $167.07     -$3.92
$166.36         $160.77     +$5.59
$160.21         $158.57     +$1.64
$159.91         $156.14     +$3.76

---

## Dataset

| Property | Detail |
|----------|--------|
| Source | Yahoo Finance via yfinance |
| Stocks | AAPL, MSFT, GOOGL, AMZN, TSLA |
| Period | January 2014 to December 2023 |
| Samples | 2,466 trading days per stock |
| Train / Val / Test | 70% / 15% / 15% (chronological) |
| Test period | June 2022 to December 2023 |

### Features Used

| Feature | Description |
|---------|-------------|
| Close Price | Daily closing price |
| Daily Return | Percentage change from previous close |
| MA10 | 10-day moving average |
| MA50 | 50-day moving average |
| RSI (14-day) | Relative Strength Index, momentum indicator |
| Volume | Daily shares traded |
| Day / Month / Year | Calendar features for seasonal patterns |

Target variable: Next day closing price in real dollar values.
Features are normalized using StandardScaler fitted on training data only.
Target is kept in raw dollars so all errors are directly interpretable.

---

## How to Run

Install dependencies:
pip install yfinance pandas numpy scikit-learn torch matplotlib

Run in this exact order:
py src/data_loader.py
py src/fnn_model.py
py src/rnn_model.py
py src/evaluate.py

=======================================================
FINAL EVALUATION: FNN vs RNN
Apple Stock Price Prediction (Test Set)
Metric                    FNN             RNN
MSE                     42.63           55.04
RMSE ($)                $6.53           $7.42
MAE ($)                 $5.31           $5.55
Result: FNN outperforms RNN by 1.14x on RMSE
Divergence from Newton (2020) - explained by domain differences
For reference: Newton (2020) RNN/FNN MSE ratio = 0.395
Our RNN/FNN MSE ratio = 1.291

---

## Output Files Generated

After running all four files the following outputs are produced:

| File | What it shows |
|------|---------------|
| results/fnn_training_history.png | FNN loss curve across training epochs |
| results/rnn_training_history.png | RNN loss curve across training epochs |
| results/FNNpred_vs_actual.png | FNN predicted vs real Apple prices |
| results/RNNpred_vs_actual.png | RNN predicted vs real Apple prices |
| results/comparison_pred_vs_actual.png | Both models plotted side by side |
| results/rmse_comparison.png | Bar chart comparing RMSE of both models |
| results/error_distribution.png | Histogram of prediction errors |
| models/fnn_best.pt | Saved FNN weights |
| models/rnn_best.pt | Saved RNN weights |

---

## File Structure
Stock-DL-Project/
├── README.md
├── src/
│   ├── data_loader.py
│   ├── fnn_model.py
│   ├── rnn_model.py
│   └── evaluate.py
├── data/
│   ├── stock_data.csv
│   └── prepared_data.pkl
├── models/
│   ├── fnn_best.pt
│   └── rnn_best.pt
├── results/
│   ├── fnn_training_history.png
│   ├── rnn_training_history.png
│   ├── FNNpred_vs_actual.png
│   ├── RNNpred_vs_actual.png
│   ├── comparison_pred_vs_actual.png
│   ├── rmse_comparison.png
│   └── error_distribution.png
└── pkl/
├── fnn_test_data.pkl
└── rnn_test_data.pkl
---

## Model Architectures

### FNN
Input: 9 features (current day)
BatchNorm1d
Linear(9 → 50) + ReLU + Dropout(0.2)
Linear(50 → 30) + ReLU + Dropout(0.2)
Linear(30 → 30) + ReLU + Dropout(0.1)
Linear(30 → 1)
Output: next day price in dollars
### RNN / LSTM
Input: 30 days x 9 features
LSTM Layer 1 (hidden=64) + Dropout(0.2)
LSTM Layer 2 (hidden=64)
Final hidden state
Linear(64 → 32) + ReLU
Linear(32 → 1)
Output: predicted daily return converted to dollar price

Both models use Adam optimizer, MSE loss, early stopping, and L2 regularization.

---

## Limitations and Future Work

- Next-day single-step prediction only. Multi-step closed-loop evaluation
  showing error accumulation over longer horizons is planned.
- Primary evaluation on AAPL only. All 5 stocks are preprocessed and
  ready for extension in prepared_data.pkl under the all_stocks key.
- Directional accuracy (up or down) may be more actionable than raw
  price RMSE for trading applications.
- No transaction costs or market impact modeled.

---

## References

Newton, L.J. (2020). Learning Neural Network Representations of Aircraft
Flight Dynamics. Stanford University CS230, Winter 2020.

Fischer, T. and Krauss, C. (2018). Deep learning with long short-term
memory networks for financial market predictions. European Journal of
Operational Research, 270(2), 654-669.

Hochreiter, S. and Schmidhuber, J. (1997). Long short-term memory.
Neural Computation, 9(8), 1735-1780.
