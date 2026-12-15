# Web app

A FastAPI dashboard for the CS675 project. It shows every result the project produced,
the upcoming earnings dates of the 88 stocks the project analyzed with each one's chance of
beating the market on the day after the release, and the latest news and SEC filings.

It reads the files in `results/` and keeps the earnings calendar and news fresh in the
background with `market_listener.py`. Statistics for coursework, not investment advice.

## Contents

- [Run it](#run-it)
- [Pages](#pages)
- [JSON API](#json-api)
- [Chance to beat the market](#chance-to-beat-the-market)
- [Background refresh](#background-refresh)
- [Settings](#settings)
- [Code layout](#code-layout)
- [Tests](#tests)
- [Docker and Docker Hub](#docker-and-docker-hub)
- [Hosting online](#hosting-online)

## Run it

From the project folder (one level up from this one):

```powershell
python -m venv .venv
```

```powershell
.venv\Scripts\python -m pip install -r requirements-web.txt
```

```powershell
.venv\Scripts\python -m uvicorn webapp.main:app --reload
```

Then open http://localhost:8000. On macOS or Linux use `.venv/bin/python` instead.

With Docker:

```powershell
docker compose up --build
```

## Pages

| Page | What it shows |
|---|---|
| `/` | Headline numbers, earnings in the next 45 days, latest news |
| `/upcoming` | Next earnings date for every analyzed stock, with the chance to beat the market, past beat rates, typical move size and an evidence label. Filter by group (`?group=`) or window (`?days=`) |
| `/stock/{ticker}` | One stock: next earnings, its record by quarter, yearly returns if it is a top performer, price projections and news. The ticker box in the header jumps here |
| `/backtest` | Walk-forward backtest of the stock-ranking models, with equity curves |
| `/earnings` | Earnings event study, quarter effects and the steady-winner shortlist |
| `/worst` | Worst stocks on earnings day by quarter, 5 and 10 years |
| `/probability` | How likely the worst stock-quarters are to lag again |
| `/top-performers` | Top 30 stocks by 10-year growth, with each year's return |
| `/projections` | 1-, 5- and 10-year price projections and how well past forecasts did |
| `/volatility` | Volatility study: does today's autoencoder reconstruction error help forecast next week's market volatility? Answer cards, score-group chart, tests by year, regime and model |
| `/news` | Latest headlines and filings (`?ticker=` to filter) |
| `/doc/findings`, `/doc/projections`, `/doc/report`, `/doc/volatility-findings`, `/doc/volatility-guide` | The project's markdown write-ups (links between them work in the app) |
| `/docs` | Interactive API documentation |

Each tab has its own color, which the page's titles, section edges and cards share.
Every table sorts when you click a column header. The **Refresh data** button fetches the
calendar and news at once.

## JSON API

| Endpoint | Returns |
|---|---|
| `GET /api/upcoming?days=120` | Upcoming releases with their probabilities |
| `GET /api/stock/{ticker}` | A stock's groups and its record in each quarter |
| `GET /api/news?ticker=&limit=100` | Latest news and filings |
| `GET /api/results` | Names of the result tables |
| `GET /api/results/{name}` | One result table as JSON rows |
| `POST /api/refresh?calendar=true&news=true` | Start a refresh in the background |
| `GET /api/status` | When the calendar and news were last updated, and whether a refresh is running |
| `GET /health` | `{"ok": true}`, for health checks |

## Chance to beat the market

"Beat" means the stock's return on the first trading day after the release was above the
average S&P 500 stock's return that day. That is the price reaction, not an EPS beat: the
project has no analyst-estimate data.

`probability.py` estimates it from 9,529 releases of 231 stocks over 10 years with a
two-level empirical Bayes (beta-binomial) model:

1. Each stock's beat rate is pulled toward the market-wide rate (about 51%), by how much
   stocks really differ (about ±2.5 points).
2. Its rate in the quarter of the coming release is pulled toward that stock-level estimate,
   by how much quarters differ within a stock (about ±1.5 points).

So every estimate lands between about 49% and 53%. Past earnings-day records barely predict
the next one (correlation 0.05 between 2016–21 and 2021–26), and the page says so. The size
of the move is far more predictable (correlation 0.76), so the typical move is shown too.

The **evidence** label describes that quarter's own record: *Leans beat/lag* when it is
unlikely by chance (p < 0.05) and held in both halves of the decade, *Weak lean* when only one
of the two holds, otherwise *No clear edge*.

Quarters are calendar reporting seasons: releases in Jan–Mar are Q4, Apr–Jun Q1, Jul–Sep Q2,
Oct–Dec Q3.

## Background refresh

`refresh.py` runs a daemon thread that wakes every minute and refreshes what is due:

- **Earnings calendar** every `CALENDAR_HOURS` (default 8): the Nasdaq calendar for the next
  `DAYS_AHEAD` days, Finnhub if a key is set, and an estimate from each company's past release
  dates when no date is announced yet.
- **News** every `NEWS_MINUTES` (default 30): Yahoo Finance RSS, plus SEC filings and Finnhub
  news when configured. After each news refresh, items older than `NEWS_KEEP_DAYS` (default 14)
  are deleted, so the database and the item count stay small.

Everything goes into the listener's SQLite database (`LISTENER_DB`). The pages read it on every
request, so a refresh shows up at once. After a restart the app checks the database's newest
timestamps and refreshes only what is out of date. Only one refresh runs at a time.

## Settings

All optional, as environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `SEC_USER_AGENT` | off | `"Your Name you@example.com"`: adds SEC filings and flags official earnings releases (SEC requires a contact) |
| `FINNHUB_API_KEY` | off | adds Finnhub's calendar and news |
| `CALENDAR_HOURS` | 8 | hours between calendar refreshes |
| `NEWS_MINUTES` | 30 | minutes between news refreshes |
| `NEWS_KEEP_DAYS` | 14 | news older than this is deleted (`0` keeps everything) |
| `DAYS_AHEAD` | 120 | how far ahead to look for earnings dates |
| `AUTO_REFRESH` | 1 | `0` turns the background thread off (the button and API still work) |
| `LISTENER_DB` | `data/market_listener.db` | where the calendar and news are stored |
| `APP_ROOT` | project folder | where `results/` and `data/` are found |
| `PORT` | 8000 | port, in Docker and on cloud hosts |

## Code layout

| File | Role |
|---|---|
| `main.py` | FastAPI app: pages, JSON API, static files, startup of the refresh thread |
| `data.py` | Loads result CSVs (cached until a file changes), joins the calendar with the probabilities, renders sortable HTML tables |
| `probability.py` | The beat-probability model, cached until its input file changes |
| `refresh.py` | Background refresh using `market_listener.py` |
| `paths.py` | File locations, overridable with environment variables |
| `templates/page.html` | The one page layout: navigation, sections, footer |
| `static/style.css`, `static/app.js` | Styling (light and dark), table sorting, the refresh button |

To add a page: write a function in `main.py` that builds a list of
`{"title": ..., "html": ...}` sections (usually with `data.table()`), return
`page(request, title, sections)`, and add it to `NAV`.

## Tests

The tests live in `tests/` at the project root and cover the probability model, table
formatting, the calendar join, every page and API endpoint, escaping of user input, and the
refresh logic. They use a throwaway database and never touch the network.

```powershell
.venv\Scripts\python -m pip install -r requirements-dev.txt
```

```powershell
.venv\Scripts\python -m pytest
```

## Docker and Docker Hub

The `Dockerfile` at the project root builds an image with only what the app reads
(`results/`, `data/earnings_dates.parquet`, `market_listener.py` and this folder). It runs as
a non-root user, keeps the database on the `/app/state` volume, and has a health check.

If the build fails with `CERTIFICATE_VERIFY_FAILED`, antivirus or a company proxy is
inspecting HTTPS: put its root certificate in `certs/` (see `certs/README.txt`).

The GitHub Actions workflow `.github/workflows/docker-publish.yml` runs on every push and pull
request:

1. runs the tests,
2. builds the image and smoke-tests the running container,
3. on pushes to `main` or `Fast-Api-Web`, version tags (`v1.2.3`) and manual runs, pushes it to
   `docker.io/<DOCKERHUB_USERNAME>/cs675-web`. Pull requests never push.

Image tags: the branch name, the short commit SHA, `latest` for `main`, and `1.2.3` / `1.2`
for version tags.

One-time setup:

1. On Docker Hub: **Account settings → Personal access tokens → Generate new token**, with
   Read & Write access.
2. On GitHub, in the repository: **Settings → Secrets and variables → Actions**.
   - `DOCKERHUB_USERNAME` = your Docker Hub user name, on the **Variables** or **Secrets** tab.
   - `DOCKERHUB_TOKEN` = the token from step 1, on the **Secrets** tab.
   - Use **Repository** secrets/variables, not **Environment** ones: the workflow names no
     environment, so it can't see environment secrets.
3. Push to `Fast-Api-Web` or `main`, or run the workflow from the **Actions** tab.

Run the published image anywhere:

```powershell
docker run -p 8000:8000 -v cs675-state:/app/state <your-docker-hub-user>/cs675-web:latest
```

## Hosting online

Any host that runs a Docker image or builds from a Dockerfile works. It must set `PORT` or
expose 8000, and ideally give the app a persistent disk at `/app/state`.

- **Render**: New Web Service → this repository → runtime Docker → health check `/health`;
  add a disk at `/app/state` on paid plans.
- **Railway**: deploy from the GitHub repository and add a volume at `/app/state`; set
  `RAILWAY_RUN_UID=0` so the app can write to the volume.
- **Fly.io**: `fly launch`, then `fly volumes create state` mounted at `/app/state`.
- **Google Cloud Run**: `gcloud run deploy --source . --port 8000`. It shuts down when idle,
  so the refresh only runs while the site is in use.
- **Any server with Docker**: `docker compose up -d --build`, or `docker run` the image from
  Docker Hub.

The app has no login: anyone with the link can view the pages and press **Refresh data**.
