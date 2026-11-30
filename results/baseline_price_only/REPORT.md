# Backtest report: which model fits best?

**Question:** each day, can a model rank the S&P 500 stocks by tomorrow's return better than chance?
**Data:** `data/clean_daily.parquet`. 1.41M stock-days, 232 tickers, 2000-01-03 to 2026-08-31.
**Target:** next-day return minus that day's average stock return ("excess return").
**Features (12):** returns over 1 day, 1 week, 1 month and 3 months; 12-1 month momentum; 1- and 3-month volatility; price vs its 21- and 200-day averages; volume vs its average; intraday range; biggest daily return in the past month. Each feature is ranked across stocks each day.

## How the K-fold backtest works

| Idea from class | How it is used here |
|---|---|
| Split the data into K = 10 folds | All trading days are cut into 11 consecutive time blocks, giving 10 test folds of about 2.4 years each. |
| Train on the other folds, test on one, repeat, average | Fold k trains on **all earlier blocks only** and tests on block k. Every block from 2002 onward is tested exactly once, and the 10 results are averaged. |
| Leave-one-out | Not used. With 1.4M rows it would mean 1.4M model fits, and each test row would still be surrounded by its own future. |
| Pick tuning values (lambda) | Inside each training window: fit on the first 80%, validate on the last 20%, keep the best lambda / C / tree count, then refit on the whole window. |

**Why not ordinary shuffled K-fold?** It lets the model train on data from *after* the test period. The leakage demo at the bottom shows it overstates the signal by about 10%. A 5-day gap (embargo) is also left between each training window and its test block.

**Trading test:** each day, buy the 10% of stocks with the highest predictions and short the 10% with the lowest (equal weight, held one day). The cost is 5 bps per unit of turnover.

## Results (average of the 10 walk-forward test folds)

| Model | Mean IC | Folds with IC > 0 | AUC | Accuracy | Out-of-sample R² | Sharpe before costs | Sharpe after costs | Folds with Sharpe after costs > 0 | Daily turnover |
|---|---|---|---|---|---|---|---|---|---|
| **Logistic Regression** | **0.0235** | 10/10 | **0.512** | **51.2%** | n/a | 1.15 | -0.74 | 3/10 | 2.54 |
| **LightGBM (Gradient Boosting)** | 0.0161 | 10/10 | 0.508 | 50.8% | -0.0007 | **1.51** | -0.01 | 4/10 | 2.04 |
| **Random Forest** | 0.0148 | 10/10 | 0.507 | 50.8% | -0.0003 | 1.35 | **+0.18** | 5/10 | 1.72 |
| Rule: 1-week reversal | 0.0147 | 10/10 | 0.507 | 50.5% | n/a | 0.75 | -0.33 | 2/10 | 1.59 |
| Lasso (L1) | 0.0141 | 10/10 | 0.507 | 50.5% | -0.0001 | 1.17 | +0.05 | 6/10 | 1.70 |
| OLS Linear Regression | 0.0137 | 10/10 | 0.507 | 50.6% | -0.0003 | 1.23 | -0.08 | 5/10 | 1.90 |
| Ridge (L2) | 0.0137 | 10/10 | 0.507 | 50.6% | -0.0003 | 1.21 | -0.09 | 5/10 | 1.90 |
| Rule: 12-1 momentum | 0.0118 | 9/10 | 0.507 | 50.5% | n/a | 0.01 | -0.14 | 5/10 | 0.26 |
| Benchmark: buy all stocks equally | n/a | n/a | n/a | n/a | n/a | n/a | 1.11 | 10/10 | n/a |

Over the whole 2002–2026 test period, after costs:

| Model | Annual return | Sharpe | Max drawdown |
|---|---|---|---|
| Random Forest | +7.4% | 0.33 | -72% |
| Lasso | +4.7% | 0.20 | -76% |
| LightGBM | +2.9% | 0.14 | -76% |
| Logistic Regression | -10.3% | -0.50 | -97% |
| Equal-weight market (long only) | +17.8% | 0.91 | -50% |

Charts: `equity_curves.png` (growth of $1) and `model_comparison.png` (IC and Sharpe with fold-to-fold error bars).

**Glossary:**
- **IC (information coefficient):** the daily rank correlation between predicted and actual returns, averaged over days. In finance, an IC of 0.02 that stays steady is considered a real signal.
- **AUC:** how well the predictions separate winners from losers (0.5 = coin flip).
- **Accuracy:** how often the model calls the direction right (did the stock beat the market or not).
- **Out-of-sample R²:** how well the predicted *size* of the move matches reality on unseen data.
- **Sharpe:** annual return divided by annual volatility.

## Which fits best?

1. **Best predictor: Logistic Regression.** It has the highest IC in every fold (0.0235 ± 0.0034) and the highest AUC and accuracy. Predicting only *up vs down* ignores the huge outlier returns that throw off the squared-error regressions. That is why it ranks stocks best, even though it is the simplest classifier.
2. **Best before costs: LightGBM** (Sharpe 1.51; best in 5 of the 10 folds). Trees catch non-linear patterns the linear models miss.
3. **Best after costs: Random Forest** (Sharpe +0.18 on average, +0.33 over the whole period). Its predictions change least from day to day, so it trades the least of the ML models.
4. **Ridge and Lasso barely differ from plain OLS.** With 1.2M+ rows and only 12 features there is little overfitting for regularization to fix, so the tuned lambda was usually small. Lasso was slightly better (it drops weak features).
5. **Every R² is about 0 (slightly negative).** None of the models can predict the *size* of tomorrow's return. They can only rank stocks slightly better than chance.

**Bottom line:** every model finds a small but steady ranking signal (IC > 0 in all 10 folds). But a daily-rebalanced long-short strategy turns over about 170–250% per day, and 5 bps costs eat almost all of the profit. None of the strategies beats simply holding all stocks equally (Sharpe 0.91). For the project, report **Logistic Regression as the best-fitting model** and **Random Forest as the best trading model after costs**.

**Ideas to improve:**
- Predict 5- or 21-day returns, or rebalance weekly (less turnover).
- Rank-normalize the target.
- Add sector and market-cap features.
- Combine the models (ensemble).

## Leakage demo: walk-forward vs ordinary shuffled K-fold

| Model | IC with walk-forward K-fold (honest) | IC with shuffled K-fold (leaky) |
|---|---|---|
| Ridge | 0.0137 | 0.0152 (+11%) |
| LightGBM | 0.0161 | 0.0179 (+11%) |

Shuffled K-fold looks about 11% better only because the model trains on future days. The walk-forward numbers are the ones to trust.

**Caveats:**
- **Survivorship bias:** the 232 tickers are today's S&P 500 members, so stocks that failed or left the index are missing. This flatters every strategy, including the buy-all benchmark.
- **Multiple comparisons:** picking the best of 8 models on the same test data makes the winner look a little better than it really is.

## Files

| File | What it is |
|---|---|
| `clean_data.py` | Step 1: cleaning, producing `data/clean_daily.parquet` |
| `features.py` | Step 2: features + target, producing `data/features.parquet` |
| `backtest.py` | Step 3: walk-forward K-fold backtest of all the models |
| `models/*.joblib` | Each model as trained in fold 10 (data from 2000 to 2024-03-15). Load with `joblib.load()`. |
| `models/config.json` | K, embargo, decile, cost and feature list |
| `results/summary.csv` | The table above (all metrics) |
| `results/fold_metrics.csv` | Every metric for every model in every fold, plus the tuned lambda / C values |
| `results/daily_returns.csv` | Daily net long-short returns of every model |
| `results/leak_demo_shuffled_kfold.csv` | Leakage demo numbers |
| `results/backtest_log.txt` | Full run log |

To re-run everything: `python clean_data.py`, then `python features.py`, then `python backtest.py --leak-demo` (about 5 minutes).
