# Hull Tactical Market Prediction

Predicts whether the S&P 500 will drop, stay flat or rise the next day, using the Hull Tactical dataset from Kaggle. The predicted probability of a drop then drives a simple strategy: stay invested in the index, or move to cash when a drop looks likely.

![Wealth curves on the test period](docs/backtest.png)

## Results

The test set is the last 5% of the data (450 trading days). Hyperparameters and ensemble weights were tuned with time-series cross-validation on the training data only.

### Classification

Three classes, macro averages.

| Model | Accuracy | Macro F1 |
|---|---|---|
| CatBoost | 46.4% | 35.8% |
| Soft-voting ensemble | 45.6% | 35.1% |
| Gradient boosting | 45.3% | 39.1% |
| SVM | 40.4% | 32.8% |
| Ensemble with drop threshold 0.33 | 43.8% | 39.4% |

Always predicting "rise" gives 39.6% accuracy. The drop threshold raises the recall on drops from 1% to 19%.

### Backtest

Daily positions, no transaction costs.

| Strategy | Total return | Sharpe | Volatility | Max drawdown |
|---|---|---|---|---|
| Buy and hold | 44.0% | 1.16 | 14.5% | -18.0% |
| Threshold 0.32 | 44.7% | 1.55 | 10.7% | -9.4% |
| Threshold 0.33 | 46.2% | 1.50 | 11.5% | -11.0% |
| Threshold 0.34 | 54.6% | 1.67 | 12.3% | -11.9% |
| Threshold 0.35 | 74.7% | 2.12 | 13.0% | -10.0% |

The thresholds are compared on the same 450 days, so these numbers are optimistic.

## Run it

```bash
git clone https://github.com/YanisMtcr/Hull-Tactical-Market-Prediction.git
cd Hull-Tactical-Market-Prediction
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Download `train.csv` and `test.csv` from the [Hull Tactical - Market Prediction](https://www.kaggle.com/competitions/hull-tactical-market-prediction/data) competition on Kaggle and put them in a `Data/` folder at the root of the repository. Then open the notebook:

```bash
jupyter lab notebook/main.ipynb
```

Run it from top to bottom. The two Optuna searches (model hyperparameters, then ensemble weights) are slow and can be skipped: the cells that follow load the saved hyperparameters from `notebook/best_params_tuned.json` and set the ensemble weights.

## How it works

- Target: the next-day return in three classes. Below -0.3% is a drop, above +0.3% is a rise, and the band in between is neutral.
- Features: the dataset's anonymised feature families (D, E, I, M, P, S, V), a log transform on 15 skewed columns, and features built from past returns only: lags of 1, 2, 3, 5 and 21 days, 5- and 21-day volatility, z-score, skewness and momentum.
- Models: CatBoost, an RBF SVM and gradient boosting, each tuned with Optuna on a 3-fold `TimeSeriesSplit`, then combined in a soft-voting ensemble whose weights are tuned on 5 folds.
- Decision rule: predict a drop whenever its probability is above the threshold, otherwise take the more likely of neutral and rise. In the backtest, a drop signal moves the position to cash at the risk-free rate for that day.
- Explainability: permutation importance and SHAP values for CatBoost.

## Project layout

```
notebook/main.ipynb              full pipeline, from features to backtest and SHAP
notebook/best_params_tuned.json  tuned hyperparameters
kit/Data.py                      data loading
kit/prep.py                      log transform, features, target, scaler
kit/plot.py                      metrics, backtest, importance and SHAP plots
kit/profiling.py                 ydata-profiling report of the raw data
Data/                            train.csv and test.csv, downloaded from Kaggle (not tracked)
```

## License

MIT
