# CS675 Milestone Project: Predicting Daily S&P 500 Stock Rankings

Can a machine-learning model rank S&P 500 stocks by **tomorrow's return** better than
chance, and can that ranking make money after trading costs?

This project cleans 26 years of daily price data for 232 S&P 500 stocks, builds
price-based and **earnings-release** features (from SEC EDGAR 8-K filings), and compares
linear models, tree ensembles and simple trading rules with a **walk-forward K-fold
backtest** that never lets a model see the future. It also includes an event study of
how stocks move around their earnings releases, and **1-, 5- and 10-year price
projections** for 10 large stocks, checked against what actually happened.

**Dataset:** [S&P 500 US Stock Market Data 2026](https://www.kaggle.com/datasets/parsalatifi/s-and-p-500-us-stock-market-data) (Kaggle, parsalatifi)

**Part of the group project:** this repository is linked as the git submodule
`cs675_milestone_project/` in [ikoutis-course-projects/CS675-Project-Group3](https://github.com/ikoutis-course-projects/CS675-Project-Group3).

---

## Contents

- [Pipeline](#pipeline)
- [Setup](#setup)
- [Running the project](#running-the-project)
- [Features](#features)
- [How the backtest works](#how-the-backtest-works)
- [Results](#results)
- [Earnings event study](#earnings-event-study)
- [Price projections (1, 5 and 10 years)](#price-projections-1-5-and-10-years)
- [Market listener: upcoming earnings and news](#market-listener-upcoming-earnings-and-news)
- [Web app (FastAPI + Docker)](#web-app-fastapi--docker)
- [Project structure](#project-structure)
- [Caveats](#caveats)

---

## Pipeline

| Step | Script | Input | Output |
|---|---|---|---|
| 1. Clean the raw prices | `clean_data.py` | `data/master_stock_data.csv` | `data/clean_daily.parquet` |
| 2. Download earnings dates | `earnings.py` | SEC EDGAR | `data/earnings_dates.parquet`, `data/earnings_features.parquet` |
| 3. Build features and target | `features.py` | the files above | `data/features.parquet` |
| 4. Walk-forward backtest | `backtest.py` | `data/features.parquet` | `results/`, `models/` |
| 5. Earnings event study | `earnings_event_study.py` | clean prices + earnings dates | `results/earnings_event_study/` |
| 6. Earnings screens by quarter | `earnings_quarter_analysis.py` | clean prices + earnings dates | `results/earnings_event_study/quarter_*.csv` |
| 7. Price projections | `price_projection.py` | `data/clean_daily.parquet` | `results/price_projection/` |
| 8. Market listener | `market_listener.py` | `results/top30_symbols.csv` + live web sources | `data/market_listener.db`, `results/market_listener/` |
| 9. Top performers | `top_performers.py` | `data/clean_daily.parquet` | `results/top_performers/` |
| 10. Market direction | `direction_forecast.py` | `data/clean_daily.parquet` | `results/direction_forecast/` |
| 11. Reconstruction score | `reconstruction_volatility.py` | `data/clean_daily.parquet` | `results/reconstruction_volatility/` ([plain-language guide](results/reconstruction_volatility/STUDY_reconstruction_error_and_future_volatility.md)) |

**Cleaning rules** (`clean_data.py`): returns use **Adj Close** (split- and dividend-adjusted),
prices of 0 are treated as missing, a suspicious ticker (CICC) is removed, and only data
from 2000 onward is kept, dropping any day with fewer than 100 tickers. The result is
**1.41M stock-days, 232 tickers, 2000-01-03 to 2026-08-31**.

---

## Setup

Requires Python 3.12 or newer.

```bash
python -m venv .venv
```

```powershell
.venv\Scripts\Activate.ps1
```

```bash
python -m pip install pandas numpy pyarrow scipy scikit-learn lightgbm matplotlib joblib requests truststore
```

`truststore` is optional. It makes Python use the Windows certificate store, which fixes
`CERTIFICATE_VERIFY_FAILED` errors on networks that inspect HTTPS traffic.

### Data

The large data files are **not in this repository** (the raw CSV is 241 MB, over
GitHub's 100 MB limit). To rebuild them:

1. Download the dataset from
   [Kaggle](https://www.kaggle.com/datasets/parsalatifi/s-and-p-500-us-stock-market-data)
   and put `master_stock_data.csv` in the `data/` folder.
2. Run the pipeline below. `clean_daily.parquet`, `features.parquet` and the EDGAR cache
   (`data/edgar_cache/`) are recreated by the scripts.

The earnings files `data/earnings_dates.parquet` and `data/earnings_features.parquet` are
small and **are included**, so step 2 can be skipped.

---

## Running the project

```bash
python clean_data.py
```

Only needed to refresh the earnings dates. The SEC requires a User-Agent with your name
and email:

```bash
SEC_USER_AGENT="Your Name you@example.com" python earnings.py
```

```bash
python features.py
```

```bash
python backtest.py --leak-demo
```

`--leak-demo` also runs ordinary shuffled K-fold (for Ridge and LightGBM) to show how much it
overstates results.
Use `--quick` for a fast smoke test on 40 tickers. The full run takes about 5 minutes.

```bash
python earnings_event_study.py --tickers AAPL MSFT NVDA JPM XOM
```

```bash
python earnings_quarter_analysis.py --years 10
```

```bash
python price_projection.py
```

Projects AAPL, MSFT, NVDA, AMZN, GOOGL, JPM, XOM, JNJ, KO and BRK-B with both methods.
Choose other stocks or one method with `--tickers TSLA COST ...` and `--methods own` (or
`shrunk`).

---

## Features

**Target:** the stock's return from today's close to tomorrow's close, minus the average
return of all stocks that day (the **excess return**). In other words: which stocks will
beat the market tomorrow?

Every feature uses only information available at today's close, and each one is
converted to a **cross-sectional rank** (−0.5 to +0.5) every day, so outliers and price
levels don't matter.

| Group | Feature | Meaning |
|---|---|---|
| Price | `r1`, `r5`, `r21`, `r63` | return over 1 day, 1 week, 1 month, 3 months |
| | `mom_12_1` | 12-month momentum, skipping the latest month |
| | `vol21`, `vol63` | 1- and 3-month volatility |
| | `ma_gap21`, `ma_gap200` | price vs its 21- and 200-day averages |
| | `volu_ratio` | today's volume vs its 21-day average |
| | `hl_range` | intraday high-low range |
| | `max_ret21` | biggest daily return in the past month ("lottery" effect) |
| Earnings | `days_since_earn` | trading days since the last earnings release |
| | `ear3` | 3-day excess return around the last release (days −1, 0, +1), kept for 63 days |
| | `earn_window` | 1 on the first three trading days after a release |

**Earnings dates without look-ahead:** `earnings.py` reads every company's 8-K filings
with Item 2.02 ("Results of Operations"; Item 12 before August 2004) from the SEC EDGAR
API. A release filed at or after 4:00 pm Eastern counts from the **next** trading day.
This gives 21,207 releases for 232 tickers (2003–2026), including companies that changed
their SEC registration after a reorganization.

---

## How the backtest works

Ordinary K-fold shuffles rows, so a model could train on 2015 and be tested on 2008.
With stock data that leaks the future into training. Instead `backtest.py` uses
**walk-forward (time-ordered) K-fold**:

- All trading days are split into 11 consecutive blocks, giving **K = 10** test folds of
  about 2.4 years each.
- Fold *k* trains on **all earlier blocks only** and tests on block *k*.
- A **5-day embargo** separates each training window from its test block.
- Tuning values (λ for Ridge and Lasso, C for Logistic Regression, number of trees for
  LightGBM) are chosen inside each training window: fit on the first 80%, validate on
  the last 20%, then refit on the whole window.
- **Trading test:** each day, buy the top 10% of stocks by prediction and short the bottom
  10% (equal weight, held one day). Costs are 5 bps per unit of turnover.

Models compared: OLS Linear Regression, Ridge (L2), Lasso (L1), Logistic Regression,
Random Forest and LightGBM, plus two rules (1-week reversal, 12-1 momentum) and an
equal-weight buy-all-stocks benchmark.

---

## Results

Average over the 10 walk-forward test folds, with all 15 features (price + earnings):

| Model | Mean IC | AUC | Sharpe before costs | Sharpe after costs | Folds with Sharpe after costs > 0 | Annual return 2002–2026, after costs |
|---|---|---|---|---|---|---|
| **Logistic Regression** | **0.0241** | **0.512** | 1.23 | −0.66 | 3/10 | −8.8% |
| LightGBM | 0.0171 | 0.508 | **1.67** | +0.18 | 5/10 | +5.8% |
| **Random Forest** | 0.0164 | 0.508 | 1.61 | **+0.47** | **7/10** | **+12.1%** |
| Lasso (L1) | 0.0149 | 0.507 | 1.20 | +0.10 | 6/10 | +6.1% |
| OLS Linear Regression | 0.0148 | 0.507 | 1.24 | −0.04 | 5/10 | +3.7% |
| Ridge (L2) | 0.0147 | 0.507 | 1.24 | −0.03 | 5/10 | +4.0% |
| Rule: 1-week reversal | 0.0147 | 0.507 | 0.75 | −0.33 | 2/10 | −3.4% |
| Rule: 12-1 momentum | 0.0118 | 0.507 | 0.01 | −0.14 | 5/10 | −6.1% |
| Benchmark: buy all stocks equally | n/a | n/a | n/a | 1.11 | 10/10 | +17.8% |

*IC (information coefficient) is the daily rank correlation between predicted and actual
returns. An IC around 0.02 that stays positive is considered a real signal in finance.*

**Findings**

1. **Every model finds a small, steady signal:** IC is positive in all 10 folds for
   every ML model.
2. **Best predictor: Logistic Regression** (highest IC, AUC and accuracy). Predicting only
   up vs down ignores the extreme returns that throw off squared-error regression. But it
   trades too much, so costs wipe out its profit.
3. **Best trading model: Random Forest.** Its predictions are steadier from day to day
   than LightGBM's or Logistic Regression's, so it trades less, and it has the highest
   Sharpe after costs, positive in 7 of 10 folds.
4. **Earnings features help every model.** Compared with the price-only run
   (`results/baseline_price_only/`), IC rose for all models. Random Forest's Sharpe after
   costs went from 0.18 to 0.47 and its annual return from 7.4% to 12.1%; LightGBM went
   from −0.01 to +0.18.
5. **No model beats simply holding all stocks** (Sharpe 0.91 over the whole period),
   because daily rebalancing costs eat most of the profit.
6. **Leakage demo:** ordinary shuffled K-fold overstates IC by 7% for Ridge
   (0.0158 vs 0.0147) and 18% for LightGBM (0.0202 vs 0.0171), only because the models
   train on future days. The walk-forward numbers are the ones to trust.

Charts: `results/equity_curves.png` (growth of $1) and `results/model_comparison.png`
(IC and Sharpe with fold-to-fold error bars). `results/fold_metrics.csv` has every metric
for every fold, and `results/baseline_price_only/REPORT.md` explains the 12-feature run
in detail.

---

## Earnings event study

Day 0 is the first close after the release. "Beat" means the stock's day-0 return was
above the average stock's return that day; there is no analyst-estimate data, so this
measures the **market's reaction**, not an EPS beat. Full write-up:
[results/earnings_event_study/FINDINGS.md](results/earnings_event_study/FINDINGS.md).

- **5-stock event study** (AAPL, MSFT, NVDA, JPM, XOM): average moves around day 0, and
  three simple trades (hold through earnings, follow the reaction for 20 days, fade the
  reaction). See `car.png` and `reaction.png`.
- **80%+ beat rate, last 5 years:** only PH and BSX, about what luck alone would produce
  among 231 stocks.
- **More up than down reactions, last 10 years:** 22 stocks pass. BRK-B, KO, MPWR, TMUS,
  TJX, LYV, TMO, BSX, RTX and AEP pass in both halves, but across all stocks the beat
  rate in 2016–21 barely predicts 2021–26 (correlation 0.05).
- **Best quarter:** no reliable pattern. Q2 is slightly better for the shortlist, but
  nothing is statistically significant (chi-square p = 0.60 for the shortlist, 0.80 for
  all stocks).

---

## Price projections (1, 5 and 10 years)

> A statistical exercise for the course, not investment advice.

The daily models above can rank stocks for tomorrow, but they can't predict where a price
will be in years (their out-of-sample R² is about 0). So `price_projection.py` uses the
standard long-run model of stock prices, a random walk with drift (log-normal prices),
starting from the last price on 2026-08-31. Each projection has a **median** and
**50% and 80% ranges**, plus the **% change** from today's price. Prices are share prices
(split-adjusted Close) without dividends.

Two ways to set each stock's growth rate:

1. **Own past performance:** the stock's own average yearly growth since 2000, i.e.
   "what if it keeps doing what it did before?"
2. **Shrunk toward the average stock** (empirical Bayes): the stock's own history is
   weighted by how reliable it is. Past growth barely predicted future growth across the
   231 stocks (decade-to-decade slope −0.01 to +0.08), so every stock ends up at the
   average **9.2% a year**, and only the width of the range differs.

Median projections (change from today's price):

| Stock | Now | Own past: 1 / 5 / 10 years | Shrunk: 1 / 5 / 10 years |
|---|---|---|---|
| AAPL | $317 | $393 (+24%) / $935 (+195%) / $2,761 (+772%) | $346 (+9%) / $493 (+56%) / $767 (+142%) |
| MSFT | $507 | $550 (+8%) / $762 (+50%) / $1,144 (+126%) | $554 (+9%) / $789 (+56%) / $1,227 (+142%) |
| NVDA | $221 | $295 (+34%) / $943 (+327%) / $4,029 (+1,725%) | $241 (+9%) / $343 (+56%) / $534 (+142%) |
| AMZN | $260 | $303 (+17%) / $558 (+115%) / $1,197 (+361%) | $284 (+9%) / $404 (+56%) / $629 (+142%) |
| GOOGL | $339 | $424 (+25%) / $1,036 (+205%) / $3,160 (+831%) | $371 (+9%) / $528 (+56%) / $821 (+142%) |
| JPM | $356 | $384 (+8%) / $518 (+45%) / $753 (+111%) | $389 (+9%) / $554 (+56%) / $861 (+142%) |
| XOM | $161 | $170 (+5%) / $210 (+30%) / $274 (+70%) | $176 (+9%) / $250 (+56%) / $389 (+142%) |
| JNJ | $266 | $284 (+7%) / $370 (+39%) / $514 (+93%) | $290 (+9%) / $413 (+56%) / $643 (+142%) |
| KO | $89 | $93 (+4%) / $110 (+24%) / $136 (+54%) | $97 (+9%) / $138 (+56%) / $214 (+142%) |
| BRK-B | $504 | $557 (+11%) / $831 (+65%) / $1,369 (+172%) | $551 (+9%) / $784 (+56%) / $1,219 (+142%) |

The ranges are wide: for example NVDA's 10-year 80% range is $305–$53,179 with its own past
growth and $63–$4,507 with the shrunk growth.

**Checked against the past:** both methods were refitted with data only up to 1, 5 and 10
years before 2026-08-31 and compared with the actual 2026 prices of all ~220 stocks.

| Horizon | Inside the 80% range: own past / shrunk | Typical miss of the median: own past / shrunk |
|---|---|---|
| 1 year | 87% / 86% | ×1.19 / ×1.17 |
| 5 years | 90% / 88% | ×1.56 / ×1.40 |
| 10 years | 91% / 85% | ×1.83 / ×1.57 |

- Both methods' ranges are honest: the actual price landed inside the 80% range 85–91% of
  the time.
- The shrunk median was more accurate over 5 and 10 years. For the 10 stocks above, own past
  performance did better over 10 years, mostly because they were picked today as big
  winners (survivorship bias).

Full tables, both 80% and 50% ranges, and the stock-by-stock check:
[results/price_projection/PROJECTIONS.md](results/price_projection/PROJECTIONS.md).
The charts `projection_fan_own_history.png` and `projection_fan.png` show 10 years of
history, the current price, and the projected median and ranges for each stock.

---

## Market listener: upcoming earnings and news

`market_listener.py` watches a list of stocks for **upcoming earnings dates** and **new
market news**, using free sources only. It needs only `requests`, which the project
already uses.

**Watchlist:** [results/top30_symbols.csv](results/top30_symbols.csv) holds the 30 most-traded
stocks in the data, ranked by average daily dollar volume (close × volume) over the last
year (2025-09 to 2026-08-31): NVDA TSLA MU MSFT AAPL AMD AMZN META GOOGL AVGO INTC PLTR
ORCL NFLX LLY AMAT JPM UNH WMT LRCX CRM XOM V QCOM BRK-B COST NOW CAT CSCO BAC.
Use `--tickers` to watch other stocks.

| Source | What it gives | Key needed |
|---|---|---|
| Nasdaq earnings calendar | report date, before open / after close, EPS consensus | none |
| Finnhub | earnings calendar and company news | free key in `FINNHUB_API_KEY` |
| Estimate from SEC history | last 8-K Item 2.02 release + the stock's usual gap between releases, for stocks no calendar lists yet | none |
| Yahoo Finance RSS | headlines for each stock | none |
| SEC EDGAR | new 8-K, 10-Q and 10-K filings; an 8-K with Item 2.02 is flagged as the official earnings release | `SEC_USER_AGENT` (name and email) |

Sources without a key are skipped, and a source that fails is reported and skipped, so
the others keep running. The Nasdaq and Yahoo endpoints are unofficial and can change
without notice.

Run one pass:

```bash
python market_listener.py --once
```

Keep it running. News is checked every 5 minutes and the earnings calendar every 8 hours.
News older than 14 days (`NEWS_KEEP_DAYS`) is deleted from the database after each pass.
Stop it with Ctrl+C. `--quiet-first` stores the existing headlines without printing them,
so only new items are shown:

```bash
python market_listener.py --quiet-first
```

Turn on the optional sources first (PowerShell):

```powershell
$env:SEC_USER_AGENT = "Your Name you@example.com"; $env:FINNHUB_API_KEY = "your_key"
```

Each headline is stored once in `data/market_listener.db` (SQLite, not in git), and every
pass writes two snapshots:

- `results/market_listener/upcoming_earnings.csv`: the next report date for each stock,
  with `days_until` and its source.
- `results/market_listener/latest_news.csv`: headlines and filings from the last 14 days.

Dates from `nasdaq` and `finnhub` are announced. Dates from `estimate` are a guess (they
are usually within a few days). Companies confirm their dates about 2 to 4 weeks ahead,
so estimated dates are replaced by announced ones as the date gets closer.

---

## Web app (FastAPI + Docker)

`webapp/` is a FastAPI site that shows every result in this repository and, for every
stock the project analyzed (88), the **next earnings date with the chance of beating the
market** on that day. Full documentation of the app (pages, API, model, settings, code
layout, tests, Docker Hub publishing, hosting) is in [webapp/README.md](webapp/README.md).

| Page | What it shows |
|---|---|
| `/` | Overview cards, earnings in the next 45 days, latest news |
| `/upcoming` | Next earnings date for all 88 analyzed stocks, filterable by group (watchlist, top performers, worst on earnings …) |
| `/stock/{ticker}` | Next earnings, chance to beat, per-quarter record, yearly returns, projections, news |
| `/backtest`, `/earnings`, `/worst`, `/probability`, `/top-performers`, `/projections`, `/volatility` | The tables and charts from `results/` |
| `/news`, `/doc/findings` | Headlines and filings; FINDINGS.md, PROJECTIONS.md, REPORT.md and the volatility study's findings and guide rendered |
| `/docs` | JSON API: `/api/upcoming`, `/api/stock/{ticker}`, `/api/news`, `/api/results/{name}`, `/api/status`, `POST /api/refresh` |

**Chance to beat the market:** the probability that the stock's day-0 return beats the
average stock's (`webapp/probability.py`). It's a two-level empirical-Bayes estimate from
9,529 releases (2016–2026). Each stock's beat rate is shrunk toward the market-wide 50.9%,
then its rate in the quarter of the coming release is shrunk toward the stock's own estimate.
Stocks really differ by only about ±2.5 points, so every estimate lands between 48.6% and
53.5%. The page also shows the past beat rate, the evidence and the typical size of the
move, which is much more predictable than its direction. This is the price reaction; there
is no analyst EPS data.

**Data refresh:** a background thread runs `market_listener.py` for all analyzed stocks.
It refreshes the earnings calendar every 8 hours and the news every 30 minutes, and the
**Refresh data** button refreshes on demand. Dates come from Nasdaq when announced;
otherwise they are estimated from the stock's past release dates.

Run locally (Python 3.12+):

```bash
python -m venv .venv
```

```powershell
.venv\Scripts\Activate.ps1
```

```bash
python -m pip install -r requirements-web.txt
```

```bash
uvicorn webapp.main:app --reload
```

Then open http://localhost:8000.

Run with Docker. The image holds only `results/`, `data/earnings_dates.parquet`,
`market_listener.py` and `webapp/`, about 8 MB of project files. The listener database
lives on the `state` volume:

```bash
docker compose up --build
```

Without Compose:

```bash
docker build -t cs675-web .
```

```bash
docker run -p 8000:8000 -v cs675-state:/app/state cs675-web
```

**Settings** (environment variables, all optional):

| Variable | Default | Meaning |
|---|---|---|
| `SEC_USER_AGENT` | off | `"Your Name you@example.com"`: adds SEC filings and flags official earnings releases |
| `FINNHUB_API_KEY` | off | adds Finnhub's calendar and news |
| `CALENDAR_HOURS` / `NEWS_MINUTES` | 8 / 30 | refresh intervals |
| `NEWS_KEEP_DAYS` | 14 | news older than this is deleted (`0` keeps everything) |
| `DAYS_AHEAD` | 120 | how far ahead to look for earnings dates |
| `AUTO_REFRESH` | 1 | set to 0 to refresh only through the button or the API |
| `PORT` | 8000 | port to listen on (cloud hosts set this) |

**Build fails with `CERTIFICATE_VERIFY_FAILED`?** Antivirus or a company proxy that inspects
HTTPS (Norton, Avast, Zscaler and others) re-signs traffic with its own root certificate,
which the container doesn't know. Export that root as a `.crt` file into `certs/` (steps in
`certs/README.txt`) and build again. The image trusts every `certs/*.crt`, for pip and for the
app's own requests. Those files are git-ignored.

**Cloud hosting:** [Render_Setup.md](Render_Setup.md) has the steps for Render. The same Dockerfile works on any host that builds from a Dockerfile and
sets `PORT`, such as Render, Railway, Fly.io, Google Cloud Run or Azure Container Apps. Point
it at this repository. Add a persistent disk mounted at `/app/state` to keep the news
history; without one, the app rebuilds the calendar and news within a few minutes of starting.

**Tests:** `tests/` covers the web app: the probability model, table formatting, every page
and API endpoint, escaping of user input and the refresh logic, with no network access.

```bash
python -m pip install -r requirements-dev.txt
```

```bash
python -m pytest
```

**Docker Hub:** `.github/workflows/docker-publish.yml` runs the tests, builds and smoke-tests
the image, then pushes it to `docker.io/<DOCKERHUB_USERNAME>/cs675-web` on pushes to `main`
and `Fast-Api-Web`, version tags and manual runs (never on pull requests). It needs
`DOCKERHUB_USERNAME` (repository variable or secret) and the secret `DOCKERHUB_TOKEN` (a Docker Hub access
token); setup steps are in [webapp/README.md](webapp/README.md#docker-and-docker-hub).

---

## Project structure

```
.
├── clean_data.py                # Step 1: clean the Kaggle prices
├── earnings.py                  # Step 2: SEC EDGAR 8-K earnings dates and features
├── features.py                  # Step 3: features and target
├── backtest.py                  # Step 4: walk-forward K-fold backtest
├── earnings_event_study.py      # Event study around earnings releases
├── earnings_quarter_analysis.py # Earnings beat rates by quarter
├── price_projection.py          # 1-, 5- and 10-year price projections and their check
├── market_listener.py           # upcoming earnings dates and live news for a watchlist
├── top_performers.py            # top 30 stocks by 10-year growth, with each year's return
├── direction_forecast.py       # 5- and 10-day market direction vs always-up, overlap checks
├── reconstruction_volatility.py # autoencoder reconstruction score vs next-week volatility
├── webapp/                      # FastAPI site: results, upcoming earnings + beat chances, news
├── Dockerfile, docker-compose.yml, requirements-web.txt   # web app deployment
├── tests/, requirements-dev.txt, pytest.ini                # web app tests (pytest)
├── .github/workflows/docker-publish.yml                    # test, build, push to Docker Hub
├── data/
│   ├── earnings_dates.parquet       # one row per earnings release (included)
│   ├── earnings_features.parquet    # ranked earnings features (included)
│   └── (master_stock_data.csv, clean_daily.parquet, features.parquet, edgar_cache/: not in git)
├── models/                      # each model as trained in fold 10, plus config.json
└── results/
    ├── summary.csv              # results table above
    ├── fold_metrics.csv         # every metric, every fold
    ├── daily_returns.csv        # daily net long-short returns per model
    ├── equity_curves.png, model_comparison.png
    ├── leak_demo_shuffled_kfold.csv
    ├── baseline_price_only/     # the same backtest with the 12 price features only
    ├── earnings_event_study/    # event study, screens, quarter analysis, FINDINGS.md
    ├── price_projection/        # projections (CSV), charts, past-forecast check, PROJECTIONS.md
    ├── top30_symbols.csv        # watchlist: 30 most-traded stocks by dollar volume
    ├── market_listener/         # upcoming_earnings.csv, latest_news.csv (rewritten each pass)
    └── top_performers/          # top30_last10y.csv and .png: 10-year growth and yearly returns
```

Load a saved model with `joblib.load("models/random_forest.joblib")`. It was trained on
data from 2000 to 2024-03-15 (fold 10), and `models/config.json` lists its features.

---

## Caveats

- **Survivorship bias:** the 232 tickers are today's S&P 500 members, so companies that
  failed or left the index are missing. This flatters every strategy, including the
  benchmark.
- **Multiple comparisons:** choosing the best of 8 models, or the best stocks from 231,
  on the same data makes the winners look better than they really are.
- **Earnings data:** some companies file extra 8-K Item 2.02 updates mid-quarter (for
  example XOM), which adds a few releases that aren't quarterly results.
- **Price projections** use price history only (no earnings, valuation or economic data),
  assume normally distributed log returns (real markets have more extreme moves), and
  leave out dividends, which would add about 2–3% a year for KO, XOM and JNJ.
- `results/REPORT.md` describes the earlier 12-feature run; the table above is the
  current 15-feature run.
