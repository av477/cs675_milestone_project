"""CS675 S&P 500 project: web app for the results, upcoming earnings and news.

Run locally:  uvicorn webapp.main:app --reload        (from the project folder)
Docker:       docker compose up --build                 (see Dockerfile)
"""
import html
import logging
import posixpath
import re
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import quote

import markdown
import pandas as pd
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from . import data, probability, refresh
from .data import EES, csv, table
from .paths import RESULTS

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
HERE = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=HERE / "templates")

RV = "reconstruction_volatility"
DOCS = {  # markdown reports that can be opened at /doc/<name>
    "findings": f"{EES}/FINDINGS.md",
    "projections": "price_projection/PROJECTIONS.md",
    "report": "REPORT.md",
    "volatility-findings": f"{RV}/FINDINGS.md",
    "volatility-guide": f"{RV}/STUDY_reconstruction_error_and_future_volatility.md",
}
# (path, label, theme): each tab has its own color (theme-* classes in style.css), which
# also colors the titles, section edges and cards of its page
NAV = [("/", "Overview", "overview"), ("/upcoming", "Upcoming earnings", "upcoming"),
       ("/backtest", "Model backtest", "backtest"), ("/earnings", "Earnings study", "earnings"),
       ("/worst", "Worst on earnings", "worst"), ("/probability", "Lag probability", "probability"),
       ("/top-performers", "Top performers", "top"), ("/projections", "Price projections", "projections"),
       ("/volatility", "Volatility study", "volatility"), ("/news", "News", "news"),
       ("/doc/findings", "Findings", "findings")]
DOC_THEME = {"report": "backtest", "projections": "projections", "findings": "findings",
             "volatility-findings": "volatility", "volatility-guide": "volatility"}


def theme_for(path):
    """The color theme of the page at `path`: its tab's, or a related tab's."""
    for href, _, theme in NAV:
        if path == href:
            return theme
    if path.startswith("/doc/"):
        return DOC_THEME.get(path[5:], "findings")
    return "overview"   # stock pages and anything else


@asynccontextmanager
async def lifespan(app):
    refresh.start_background(lambda: data.universe().keys())
    yield


app = FastAPI(title="CS675 S&P 500 earnings & performance", lifespan=lifespan)
app.mount("/files", StaticFiles(directory=RESULTS), name="files")
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")


def page(request, title, sections, intro=None, wide=False):
    return templates.TemplateResponse(request, "page.html", {
        "title": title, "intro": intro, "sections": sections, "nav": NAV,
        "path": request.url.path, "theme": theme_for(request.url.path),
        "status": refresh.status, "wide": wide})


def img(rel, alt):
    return f'<a href="/files/{rel}" target="_blank"><img src="/files/{rel}" alt="{alt}" loading="lazy"></a>'


# ---------------------------------------------------------------- formats

UPCOMING_FMT = {"report_date": "text", "days_until": "num", "Ticker": "text", "time": "text",
                "date_source": "text", "quarter": "text", "prob_beat": "pct",
                "beat_rate_quarter": "pct", "releases_quarter": "num", "beat_rate_all": "pct",
                "avg_excess_quarter": "spct", "typical_move_all": "pct", "evidence": "text",
                "eps_forecast": "text", "groups": "text"}
UPCOMING_LABELS = {"report_date": "Date", "days_until": "Days", "time": "Time",
                   "date_source": "Date is", "quarter": "Quarter",
                   "prob_beat": "Chance to beat market", "beat_rate_quarter": "Past beat rate (quarter)",
                   "releases_quarter": "Releases", "beat_rate_all": "Past beat rate (all)",
                   "avg_excess_quarter": "Avg vs market (quarter)",
                   "typical_move_all": "Typical move (±)", "evidence": "Evidence",
                   "eps_forecast": "EPS forecast", "groups": "Analyzed in"}

PROB_NOTE = (
    "<p><b>Chance to beat market</b> is the estimated probability that the stock's return on "
    "the first trading day after the release beats the average S&amp;P 500 stock that day. "
    "It comes from {releases:,} releases of {stocks} stocks ({start} to {end}), shrunk toward the "
    "market-wide rate ({rate:.1%}) by how much stocks really differ. Stocks differ by only "
    "about ±{s1:.1f} points overall and ±{s2:.1f} points between quarters, so every estimate is "
    "close to 50%: a 90% past beat rate from 10 releases is mostly luck. <b>Typical move</b> is "
    "the median size of the earnings-day move; unlike the direction, it is quite predictable.</p>"
    "<p><b>Evidence</b>: <i>Leans beat/lag</i> = the past record is unlikely by chance (p &lt; 0.05) "
    "and held in both 2016–21 and 2021–26; <i>Weak lean</i> = one of the two; otherwise "
    "<i>No clear edge</i>. Evidence describes that quarter's own record; the chance also uses the "
    "stock's record in all quarters, so the two can point different ways. There is no analyst-estimate data, so this is the price reaction, not "
    "an EPS beat. Not investment advice.</p>")


def prob_note():
    _, _, m = probability.model()
    return PROB_NOTE.format(releases=m["releases"], stocks=m["stocks"], start=m["start"],
                            end=m["end"], rate=m["market_rate"], s1=m["spread_stock"] * 100,
                            s2=m["spread_quarter"] * 100)


def _when(ts):
    if not ts:
        return "never"
    t = pd.Timestamp(ts)
    t = t.tz_localize("UTC") if t.tzinfo is None else t
    return t.tz_convert("America/New_York").strftime("%b %d, %H:%M ET")


def status_note():
    s = data.calendar_status()
    run = refresh.status
    msg = (f"Calendar updated {_when(s['calendar_updated'])} · news updated "
           f"{_when(s['news_updated'])} ({s['news_items']:,} items)")
    if run["running"]:
        msg += f" · refreshing now: {run['message']}"
    elif run["message"] not in ("idle", None):
        msg += f" · {run['message']}"
    return msg


# ---------------------------------------------------------------- pages

@app.get("/", response_class=HTMLResponse)
def overview(request: Request):
    up = data.upcoming(days=45)
    s = csv("summary.csv")
    top = csv("top_performers/top30_last10y.csv")
    worst = csv(f"{EES}/worst10_overall_last10y.csv")
    groups = data.universe()
    cards = [
        ("Stocks analyzed", f"{len(groups)}", "across watchlist, performers, earnings screens"),
        ("Next earnings", up.iloc[0].Ticker + " · " + up.iloc[0].report_date if len(up) else "–",
         "from the live calendar"),
        ("Best 10-yr performer", f"{top.iloc[0].Ticker} {top.iloc[0].multiple:.0f}×" if len(top) else "–",
         f"{top.iloc[0].cagr_pct:.1f}% a year" if len(top) else ""),
        ("Worst on earnings day", f"{worst.iloc[0].Ticker} {worst.iloc[0].avg_excess_pct:+.1f}%"
         if len(worst) else "–", "average vs market, 10 years"),
    ]
    models = s[~s.model.str.startswith(("Benchmark", "Rule"))] if len(s) else s
    if len(models):
        b = models.loc[models.net_sharpe.idxmax()]
        cards.append(("Best model (net Sharpe)", f"{b.net_sharpe:.2f}", b.model))
    card_html = '<div class="cards">' + "".join(
        f'<div class="card"><div class="label">{a}</div><div class="value">{b}</div>'
        f'<div class="muted">{c}</div></div>' for a, b, c in cards) + "</div>"
    sections = [
        {"title": "At a glance", "html": card_html},
        {"title": "Earnings in the next 45 days",
         "html": table(up, UPCOMING_FMT, UPCOMING_LABELS) + '<p><a href="/upcoming">All upcoming '
                 'earnings →</a></p>' + prob_note()},
        {"title": "Latest news", "html": table(data.news(limit=12),
                                               {"published": "text", "ticker": "text",
                                                "source": "text", "title": "text", "url": "text"},
                                               ticker_col="ticker")
                                         + '<p><a href="/news">All news →</a></p>'},
    ]
    return page(request, "S&P 500 earnings & performance dashboard", sections,
                intro="Results of the CS675 milestone project, the live earnings calendar and "
                      "news for every stock analyzed.")


@app.get("/upcoming", response_class=HTMLResponse)
def upcoming_page(request: Request, group: str = "", days: int = 120):
    up = data.upcoming(days=days)
    if group and len(up):
        up = up[up.groups.str.contains(group, regex=False)]
    choices = [("", "All analyzed")] + [(g, g) for g in data.GROUPS]
    opts = "".join(
        f'<a class="chip{" on" if g == group else ""}" '
        f'href="/upcoming{"?group=" + quote(g) if g else ""}">{label}</a>' for g, label in choices)
    sections = [{"title": f"{len(up)} releases in the next {days} days",
                 "html": f'<div class="chips">{opts}</div>' + table(up, UPCOMING_FMT, UPCOMING_LABELS)},
                {"title": "How to read this", "html": prob_note()}]
    return page(request, "Upcoming earnings", sections, intro=status_note(), wide=True)


@app.get("/stock/{ticker}", response_class=HTMLResponse)
def stock_page(request: Request, ticker: str):
    ticker = ticker.upper()
    if ticker not in probability.known_tickers():
        raise HTTPException(404, f"{ticker} is not in the data")
    groups = data.universe().get(ticker, [])
    up = data.upcoming()
    nxt = up[up.Ticker == ticker] if len(up) else up
    sections = []
    if len(nxt):
        n = nxt.iloc[0]
        sections.append({"title": "Next earnings", "html": (
            f'<div class="cards"><div class="card"><div class="label">Date ({n.date_source})</div>'
            f'<div class="value">{n.report_date}</div><div class="muted">{n.time} · in {n.days_until} days'
            f' · {probability.SEASON_LABEL[n.quarter]}</div></div>'
            f'<div class="card"><div class="label">Chance to beat market</div><div class="value">'
            f'{n.prob_beat:.1%}</div><div class="muted">80% range {n.prob_low:.1%}–{n.prob_high:.1%}'
            f'</div></div><div class="card"><div class="label">Past beat rate, {n.quarter}</div>'
            f'<div class="value">{n.beat_rate_quarter:.0%}</div><div class="muted">'
            f'{n.releases_quarter} releases · {n.evidence}</div></div>'
            f'<div class="card"><div class="label">Typical move (±)</div><div class="value">'
            f'{n.typical_move_quarter:.1%}</div><div class="muted">median size on earnings day</div>'
            f'</div></div>')})
    qt = probability.stock_table(ticker)
    if len(qt):
        qt["Q"] = qt.Q.map(probability.SEASON_LABEL)
        sections.append({"title": "Earnings day by quarter, last 10 years", "html": table(qt, {
            "Q": "text", "n": "num", "beat_rate": "pct", "prob_beat": "pct", "avg_excess": "spct",
            "excess_2016_21": "spct", "excess_2021_26": "spct", "typical_move": "pct", "up": "pct",
            "evidence": "text"}, {"Q": "Quarter", "n": "Releases", "beat_rate": "Past beat rate",
            "prob_beat": "Chance to beat next", "avg_excess": "Avg vs market",
            "excess_2016_21": "2016–21", "excess_2021_26": "2021–26",
            "typical_move": "Typical move", "up": "Rose on the day", "evidence": "Evidence"}, ticker_col="-")
            + prob_note()})
    top = csv("top_performers/top30_last10y.csv")
    if ticker in set(top.get("Ticker", [])):
        row = top[top.Ticker == ticker]
        ycols = [c for c in top.columns if c.endswith("_pct") and c[0].isalpha() and "-" in c]
        yr = row[ycols].T.reset_index()
        yr.columns = ["period", "return"]
        yr["period"] = yr.period.str.replace("_pct", "")
        sections.append({"title": f"Top performer #{int(row['rank'].iloc[0])}: "
                                  f"{row.cagr_pct.iloc[0]:.1f}% a year, {row.multiple.iloc[0]:.1f}× in 10 years",
                         "html": table(yr, {"period": "text", "return": "spct100"},
                                       {"return": "Return"}, ticker_col="-")})
    pr = pd.concat([csv("price_projection/projections_own_history.csv"),
                    csv("price_projection/projections.csv")])
    if ticker in set(pr.get("Ticker", [])):
        sections.append({"title": "Price projections", "html": table(pr[pr.Ticker == ticker], {
            "method": "text", "horizon_years": "num", "price_now": "num", "p10": "num",
            "median": "num", "p90": "num", "median_change_pct": "spct100"},
            {"horizon_years": "Years", "p10": "Low (10%)", "p90": "High (90%)",
             "median_change_pct": "Median change"}, ticker_col="-")
            + '<p class="muted">own = the stock\'s own history; shrunk = pulled toward the market '
              'average. See <a href="/projections">Price projections</a>.</p>'})
    sections.append({"title": "Latest news", "html": table(data.news(ticker, 25), {
        "published": "text", "source": "text", "kind": "text", "title": "text", "url": "text"},
        ticker_col="-")})
    intro = "Analyzed in: " + (", ".join(groups) if groups else "the full 231-stock data only")
    return page(request, ticker, sections, intro=intro)


@app.get("/backtest", response_class=HTMLResponse)
def backtest_page(request: Request):
    fmt = {"model": "text", "ic_mean": "num", "auc": "num", "gross_sharpe": "num",
           "net_sharpe": "num", "net_ann_return": "spct", "turnover": "num",
           "full_oos_max_drawdown": "spct", "folds_net_sharpe_positive": "num"}
    lab = {"ic_mean": "IC (mean)", "auc": "AUC", "gross_sharpe": "Sharpe before costs",
           "net_sharpe": "Sharpe after costs", "net_ann_return": "Yearly return after costs",
           "full_oos_max_drawdown": "Max drawdown", "folds_net_sharpe_positive": "Folds positive (of 10)"}
    sections = [
        {"title": "All 15 features (price + earnings)", "html": table(csv("summary.csv"), fmt, lab,
                                                                       ticker_col="-")},
        {"title": "Equity curves and model comparison",
         "html": '<div class="imgs">' + img("equity_curves.png", "Equity curves")
                 + img("model_comparison.png", "Model comparison") + "</div>"},
        {"title": "Baseline: 12 price features only",
         "html": table(csv("baseline_price_only/summary.csv"), fmt, lab, ticker_col="-")},
    ]
    return page(request, "Walk-forward backtest: ranking stocks for tomorrow", sections,
                intro="Each model ranks S&P 500 stocks by tomorrow's excess return; the strategy "
                      "buys the top and sells the bottom. Walk-forward K-fold, never seeing the future. "
                      '<a href="/doc/report">Full report</a>.')


@app.get("/earnings", response_class=HTMLResponse)
def earnings_page(request: Request):
    pooled = csv(f"{EES}/quarter_pooled.csv")
    sl = csv(f"{EES}/quarter_shortlist.csv")
    b5 = csv(f"{EES}/beat_rate_last5y.csv").sort_values("beat_pct", ascending=False)
    sections = [
        {"title": "Event study: AAPL, MSFT, NVDA, JPM, XOM (all releases since 2003)",
         "html": table(csv(f"{EES}/summary.csv"), {
             "Ticker": "text", "releases": "num", "avg_day0_return_%": "spct100",
             "avg_abs_day0_move_%": "pct100", "move_vs_normal_day_x": "x",
             "day0_beat_market_%": "pct100", "best_day0_%": "spct100", "worst_day0_%": "spct100"},
             {"avg_day0_return_%": "Avg day-0 return", "avg_abs_day0_move_%": "Avg move size",
              "move_vs_normal_day_x": "vs normal day", "day0_beat_market_%": "Beat market",
              "best_day0_%": "Best", "worst_day0_%": "Worst"})
         + '<div class="imgs">' + img(f"{EES}/car.png", "Cumulative abnormal return")
         + img(f"{EES}/reaction.png", "Day-0 reactions") + "</div>"},
        {"title": "Is there a best quarter? (10 years)", "html": table(pooled, {
            "group": "text", "Q": "text", "releases": "num", "beat_pct": "pct100",
            "avg_excess_pct": "spct100", "avg_abs_move_pct": "pct100",
            "p_value_quarter_effect": "num"}, {"beat_pct": "Beat market",
            "avg_excess_pct": "Avg vs market", "avg_abs_move_pct": "Avg move size",
            "p_value_quarter_effect": "p (quarter effect)"}, ticker_col="-")},
        {"title": "Shortlist: steady earnings-day winners", "html": table(sl, {
            "Ticker": "text", "Q1_beat_pct": "pct100", "Q2_beat_pct": "pct100",
            "Q3_beat_pct": "pct100", "Q4_beat_pct": "pct100", "beat_pct_all": "pct100",
            "best_quarter": "text", "worst_quarter": "text", "p_value_quarter_effect": "num"},
            {"beat_pct_all": "All quarters", "p_value_quarter_effect": "p (quarter effect)"})},
        {"title": "Beat rate on earnings day, last 5 years (all stocks)", "html": table(b5, {
            "Ticker": "text", "n": "num", "beat_pct": "pct100", "up_pct": "pct100",
            "avg_x": "spct", "worst": "spct", "drift": "spct", "p_luck": "num"},
            {"n": "Releases", "beat_pct": "Beat market", "up_pct": "Rose", "avg_x": "Avg vs market",
             "worst": "Worst day", "drift": "Next 20 days vs market", "p_luck": "p (luck)"})},
    ]
    return page(request, "Earnings event study", sections,
                intro='How stocks move around their earnings releases. <a href="/doc/findings">'
                      'Written findings</a>.')


def _pivot(w):
    w = w.copy()
    w["cell"] = w.Ticker + " " + w.avg_excess_pct.map(lambda v: f"{v:+.1f}%")
    p = w.pivot(index="rank", columns="Q", values="cell").reset_index()
    return p


@app.get("/worst", response_class=HTMLResponse)
def worst_page(request: Request):
    qfmt = {"rank": "num", "Q1": "text", "Q2": "text", "Q3": "text", "Q4": "text"}
    qlab = {"Q1": "Q1 (Apr–Jun)", "Q2": "Q2 (Jul–Sep)", "Q3": "Q3 (Oct–Dec)", "Q4": "Q4 (Jan–Mar)"}
    ofmt = {"rank": "num", "Ticker": "text", "releases": "num", "avg_excess_pct": "spct100",
            "beat_pct": "pct100", "quarters_lagging": "num", "avg_excess_first_half_pct": "spct100",
            "avg_excess_second_half_pct": "spct100", "worst_day_pct": "spct100", "p_chance": "num"}
    olab = {"avg_excess_pct": "Avg vs market", "beat_pct": "Beat market",
            "quarters_lagging": "Quarters lagging", "avg_excess_first_half_pct": "First half",
            "avg_excess_second_half_pct": "Second half", "worst_day_pct": "Worst day"}
    byq = csv(f"{EES}/worst10_overall_last10y_by_quarter.csv")
    sections = []
    for y in (10, 5):
        sections.append({"title": f"Worst 10 in each quarter, last {y} years",
                         "html": table(_pivot(csv(f"{EES}/worst10_by_quarter_last{y}y.csv")), qfmt,
                                       qlab, ticker_col="-")
                         + img(f"{EES}/worst10_by_quarter_last{y}y.png", f"Worst by quarter {y}y")})
        sections.append({"title": f"Worst 10 across all quarters, last {y} years",
                         "html": table(csv(f"{EES}/worst10_overall_last{y}y.csv"), ofmt, olab)})
        if y == 10 and len(byq):
            sections.append({"title": "The 10-year worst 10, by quarter", "html": table(byq, {
                "Ticker": "text", "Q": "text", "releases": "num", "beat_pct": "pct100",
                "avg_excess_pct": "spct100", "worst_day_pct": "spct100"},
                {"beat_pct": "Beat market", "avg_excess_pct": "Avg vs market",
                 "worst_day_pct": "Worst day"})})
    return page(request, "Worst stocks on earnings day", sections,
                intro="Ranked by average day-0 return minus the average stock's that day. Each "
                      "quarter is the calendar season of the release.")


@app.get("/probability", response_class=HTMLResponse)
def probability_page(request: Request):
    t = csv(f"{EES}/worst_probability.csv")
    sections = [
        {"title": "Rating of the worst stock-quarters", "html": table(t, {
            "Ticker": "text", "Q": "text", "rating": "text", "prob_lag_next": "pct100",
            "lag_rate": "pct100", "releases": "num", "avg_excess": "spct100",
            "avg_excess_2016_21": "spct100", "avg_excess_2021_26": "spct100",
            "p_chance": "num", "q_value": "num", "rank_5y": "num", "rank_10y": "num"},
            {"prob_lag_next": "Chance to lag next", "lag_rate": "Past lag rate",
             "avg_excess": "Avg vs market", "avg_excess_2016_21": "2016–21",
             "avg_excess_2021_26": "2021–26", "p_chance": "p (chance)", "q_value": "q (all tested)"})},
        {"title": "Past lag rate vs estimated chance of lagging again",
         "html": img(f"{EES}/worst_probability.png", "Lag probability")},
    ]
    return page(request, "How likely are the worst stocks to lag again?", sections,
                intro="Stronger = lagged in both halves of the decade and p &lt; 0.05; moderate = one "
                      "of the two; weak = neither. The estimated chance stays near 50% because "
                      "past earnings-day records barely predict the next one.")


@app.get("/top-performers", response_class=HTMLResponse)
def top_page(request: Request):
    t = csv("top_performers/top30_last10y.csv")
    ycols = [c for c in t.columns if c[0].isalpha() and "-" in c and c.endswith("_pct")]
    fmt = {"rank": "num", "Ticker": "text", "cagr_pct": "pct100", "multiple": "x",
           **{c: "spct100" for c in ycols}, "losing_years": "num", "years_beating_median": "num"}
    lab = {"cagr_pct": "Avg per year", "multiple": "10-yr growth",
           **{c: c.replace("_pct", "") for c in ycols}, "losing_years": "Losing years",
           "years_beating_median": "Years beating median"}
    sections = [{"title": "Top 30 by 10-year growth (total return incl. dividends)",
                 "html": table(t, fmt, lab)},
                {"title": "Chart", "html": img("top_performers/top30_last10y.png", "Top 30")}]
    return page(request, "Top performers, last 10 years", sections, wide=True,
                intro="Survivorship bias: only today's S&P 500 members are in the data. Past "
                      "growth doesn't predict future growth.")


@app.get("/projections", response_class=HTMLResponse)
def projections_page(request: Request):
    fmt = {"Ticker": "text", "horizon_years": "num", "target_date": "text", "price_now": "num",
           "p10": "num", "p25": "num", "median": "num", "p75": "num", "p90": "num",
           "median_cagr_pct": "pct100", "volatility_pct": "pct100"}
    lab = {"horizon_years": "Years", "target_date": "Target date", "p10": "10%", "p25": "25%",
           "p75": "75%", "p90": "90%", "median_cagr_pct": "Median per year",
           "volatility_pct": "Volatility"}
    sections = [
        {"title": "Own history (each stock's past growth)",
         "html": table(csv("price_projection/projections_own_history.csv"), fmt, lab)
         + img("price_projection/projection_fan_own_history.png", "Own-history fan")},
        {"title": "Shrunk toward the market average",
         "html": table(csv("price_projection/projections.csv"), fmt, lab)
         + img("price_projection/projection_fan.png", "Shrunk fan")},
        {"title": "How well did past forecasts do?",
         "html": table(csv("price_projection/validation_summary.csv"), ticker_col="-")},
    ]
    return page(request, "Price projections: 1, 5 and 10 years", sections,
                intro='A statistical exercise, not investment advice. <a href="/doc/projections">'
                      'Full write-up</a>.')


CMP_FMT = {"comparison": "text", "year": "num", "regime": "text", "offset": "num", "n": "num",
           "mae_1": "pct3", "mae_2": "pct3", "gain_pct": "sgain", "t_hac": "num", "p_hac": "num"}
CMP_LAB = {"comparison": "Comparison", "regime": "Regime", "offset": "Starting day", "n": "Test weeks", "mae_1": "Error without score", "mae_2": "Error with score",
           "gain_pct": "Improvement", "t_hac": "t (HAC)", "p_hac": "p"}


@app.get("/volatility", response_class=HTMLResponse)
def volatility_page(request: Request):
    s = csv(f"{RV}/summary.csv")
    grp = csv(f"{RV}/groups.csv")
    strat = csv(f"{RV}/groups_by_volatility.csv")
    yr, ref = csv(f"{RV}/by_year.csv"), csv(f"{RV}/refit_by_year.csv")
    reg, off = csv(f"{RV}/by_regime.csv"), csv(f"{RV}/offsets.csv")
    rob, coef = csv(f"{RV}/robustness.csv"), csv(f"{RV}/coefficients.csv")
    sections = []
    if len(s):
        m = s.iloc[0]
        corr = rob.loc[rob.k == 8, "corr_score_sd5"].iloc[0] if len(rob) else float("nan")
        won = f"{(yr.gain_pct > 0).sum()} of {len(yr)}" if len(yr) else "–"
        cards = [
            ("Typical error, baseline", f"{m.mae_1 * 100:.3f}%", "recent volatility only"),
            ("Typical error, with score", f"{m.mae_2 * 100:.3f}%", "plus the low/high flags"),
            ("Improvement", f"{m.gain_pct:+.2f}%", f"p = {m.p_hac:.2f}: not significant"
             if m.p_hac >= 0.05 else f"p = {m.p_hac:.3f}"),
            ("Years the score helped", won, "a real signal would help in most"),
            ("Score vs recent volatility", f"{corr:+.2f}", "correlation: the score mirrors it"),
        ]
        sections.append({"title": "The answer", "html": (
            '<div class="cards">' + "".join(
                f'<div class="card"><div class="label">{a}</div><div class="value">{b}</div>'
                f'<div class="muted">{c}</div></div>' for a, b, c in cards) + "</div>"
            "<p><b>No.</b> Knowing how unusual today's pattern of stock returns was does not "
            "improve the forecast of next week's market volatility once the last 5 and 20 days' "
            "volatility are known. The score looks informative on its own only because it "
            "reflects how volatile the market already is.</p>"
            '<p><a href="/doc/volatility-guide">Plain-language guide</a> · '
            '<a href="/doc/volatility-findings">Full findings</a></p>')})
    sections.append({"title": "Next week's volatility by score group", "html": (
        img(f"{RV}/score_groups.png", "Next-week volatility and baseline error by score group")
        + table(grp, {"group": "text", "n": "num", "sd5": "pct3", "target": "pct3", "resid": "pct3"},
                {"group": "Score group", "n": "Test weeks", "sd5": "Volatility, past 5 days",
                 "target": "Volatility, next week", "resid": "Baseline's average error"},
                ticker_col="-")
        + '<p class="muted">Low-score days (broad moves that the common patterns explain well) '
          "are followed by rougher weeks, but they are already rough. The baseline's average "
          "error is close to zero in every group, so the score has little left to add.</p>")})
    if len(strat):
        strat = strat.rename(columns={strat.columns[0]: "tercile"})
        sections.append({"title": "Same comparison at similar recent volatility", "html": table(
            strat, {"tercile": "text", "low": "pct3", "middle": "pct3", "high": "pct3",
                    "low_n": "num", "middle_n": "num", "high_n": "num"},
            {"tercile": "Past-20-day volatility", "low": "Low score", "middle": "Middle",
             "high": "High score", "low_n": "n low", "middle_n": "n middle", "high_n": "n high"},
            ticker_col="-") + '<p class="muted">Average next-week volatility. Within each '
                              "volatility level the score groups are much closer together.</p>"})
    sections.append({"title": "Forecast comparison (535 test weeks, 2016–2026)",
                     "html": table(s, CMP_FMT, CMP_LAB, ticker_col="-")
                     + '<p class="muted">Error = mean absolute forecast error of next week\'s '
                       "volatility. Improvement = how much the score reduces it (negative = "
                       "worse).</p>"})
    yr_both = yr[["year", "n", "gain_pct"]].merge(
        ref[["year", "gain_pct"]].rename(columns={"gain_pct": "refit"}), on="year", how="left") \
        if len(yr) and len(ref) else yr
    if len(yr_both):
        yr_both["year"] = yr_both.year.astype(int).astype(str)   # not "2016.0"
    sections.append({"title": "Does it hold across market periods?", "html": (
        "<h3>By year</h3>" + table(yr_both, {"year": "text", "n": "num", "gain_pct": "sgain",
                                            "refit": "sgain"},
                                   {"year": "Year", "n": "Test weeks",
                                    "gain_pct": "Improvement (fit once)",
                                    "refit": "Improvement (refit yearly)"}, ticker_col="-")
        + "<h3>By volatility regime</h3>" + table(reg, CMP_FMT, CMP_LAB, ticker_col="-")
        + "<h3>By starting day of the 5-day spacing</h3>" + table(off, CMP_FMT, CMP_LAB,
                                                                  ticker_col="-"))})
    if len(rob):
        sections.append({"title": "Other reconstruction models", "html": table(rob, {
            "reconstruction": "text", "k": "num", "corr_score_sd5": "num", "mae_1": "pct3",
            "mae_2": "pct3", "gain_pct": "sgain", "p_hac": "num"},
            {"reconstruction": "Model", "k": "Size", "corr_score_sd5": "Corr. with volatility",
             **CMP_LAB}, ticker_col="-")})
    if len(coef):
        coef = coef.rename(columns={coef.columns[0]: "term"})
        sections.append({"title": "Regression coefficients (fit on 2010–2015)", "html": table(
            coef, {"term": "text", "base_coef": "num", "base_t": "num", "score_coef": "num",
                   "score_t": "num"},
            {"term": "Term", "base_coef": "Baseline", "base_t": "t", "score_coef": "With score",
             "score_t": "t"}, ticker_col="-")
            + '<p class="muted">sd5, sd20 = volatility over the past 5 and 20 days; low, high = '
              "the score flags. The flags' t-values are far from ±2.</p>"})
    return page(request, "Reconstruction error and next week's volatility", sections,
                intro="Does the pattern of today's stock returns tell us anything about next "
                      "week's volatility beyond what recent volatility already tells us? An "
                      "autoencoder learns the usual patterns from 2000–2009; each later day is "
                      "scored by the share of its moves the patterns can't explain.")


@app.get("/news", response_class=HTMLResponse)
def news_page(request: Request, ticker: str = ""):
    n = data.news(ticker.upper() or None, 300)
    sections = [{"title": f"{len(n)} latest items" + (f" for {ticker.upper()}" if ticker else ""),
                 "html": '<form class="filter" method="get"><input name="ticker" placeholder="Ticker" '
                         f'value="{html.escape(ticker)}"><button>Filter</button></form>'
                         + table(n, {"published": "text", "ticker": "text", "source": "text",
                                     "kind": "text", "title": "text", "url": "text"},
                                 ticker_col="ticker")}]
    return page(request, "Market news", sections, intro=status_note())


def _doc_link(folder, href, text):
    """A relative link in a report: another report opens at /doc/, a results file at /files/;
    anything outside results/ (e.g. a script) is shown as plain text."""
    target = posixpath.normpath(posixpath.join("" if folder == "." else folder, href))
    for name, rel in DOCS.items():
        if rel == target:
            return f'<a href="/doc/{name}">{text}</a>'
    if not target.startswith("..") and (RESULTS / target).is_file():
        return f'<a href="/files/{target}" target="_blank">{text}</a>'
    return text


@app.get("/doc/{name}", response_class=HTMLResponse)
def doc_page(request: Request, name: str):
    if name not in DOCS or not (RESULTS / DOCS[name]).exists():
        raise HTTPException(404)
    rel = DOCS[name]
    folder = str(Path(rel).parent).replace("\\", "/")
    text = (RESULTS / rel).read_text(encoding="utf-8")
    body = markdown.markdown(text, extensions=["tables", "fenced_code"])
    prefix = "/files/" + ("" if folder == "." else folder + "/")
    body = re.sub(r'src="(?!/|https?:)([^"]+)"', lambda m: f'src="{prefix}{m.group(1)}"', body)
    body = re.sub(r'<a href="(?!/|https?:|#|mailto:)([^"]+)">(.*?)</a>',
                  lambda m: _doc_link(folder, m.group(1), m.group(2)), body)
    return page(request, Path(rel).name, [{"title": None, "html": f'<div class="md">{body}</div>'}])


# ---------------------------------------------------------------- JSON API

CSV_API = {  # name -> results file
    "backtest": "summary.csv", "watchlist": "top30_symbols.csv",
    "top_performers": "top_performers/top30_last10y.csv",
    "worst_by_quarter_5y": f"{EES}/worst10_by_quarter_last5y.csv",
    "worst_by_quarter_10y": f"{EES}/worst10_by_quarter_last10y.csv",
    "worst_overall_10y": f"{EES}/worst10_overall_last10y.csv",
    "worst_overall_5y": f"{EES}/worst10_overall_last5y.csv",
    "worst_probability": f"{EES}/worst_probability.csv",
    "event_study": f"{EES}/summary.csv", "quarter_pooled": f"{EES}/quarter_pooled.csv",
    "projections": "price_projection/projections.csv",
    "projections_own_history": "price_projection/projections_own_history.csv",
    "volatility_summary": f"{RV}/summary.csv", "volatility_by_year": f"{RV}/by_year.csv",
    "volatility_groups": f"{RV}/groups.csv",
}


def _json(df):
    return JSONResponse(df.replace({float("nan"): None}).to_dict(orient="records"))


@app.get("/api/upcoming", tags=["api"])
def api_upcoming(days: int = 120):
    """Upcoming earnings for analyzed stocks, with the chance of beating the market."""
    return _json(data.upcoming(days=days))


@app.get("/api/stock/{ticker}", tags=["api"])
def api_stock(ticker: str):
    ticker = ticker.upper()
    if ticker not in probability.known_tickers():
        raise HTTPException(404)
    t = probability.stock_table(ticker).replace({float("nan"): None})
    return {"ticker": ticker, "groups": data.universe().get(ticker, []),
            "quarters": t.to_dict(orient="records")}


@app.get("/api/news", tags=["api"])
def api_news(ticker: str = "", limit: int = 100):
    return _json(data.news(ticker.upper() or None, limit))


@app.get("/api/results", tags=["api"])
def api_results_list():
    return sorted(CSV_API)


@app.get("/api/results/{name}", tags=["api"])
def api_results(name: str):
    if name not in CSV_API:
        raise HTTPException(404, f"choose one of {sorted(CSV_API)}")
    return _json(csv(CSV_API[name]))


@app.post("/api/refresh", tags=["api"])
def api_refresh(background: BackgroundTasks, calendar: bool = True, news: bool = True):
    """Fetch the earnings calendar and news now (runs in the background)."""
    if refresh.status["running"]:
        return {"started": False, "status": refresh.status}
    background.add_task(refresh.run, sorted(data.universe()), calendar, news)
    return {"started": True}


@app.get("/api/status", tags=["api"])
def api_status():
    return {**data.calendar_status(), "refresh": refresh.status,
            "stocks_analyzed": len(data.universe())}


@app.get("/health", include_in_schema=False)
def health():
    return {"ok": True}
