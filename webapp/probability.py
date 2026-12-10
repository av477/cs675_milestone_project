"""Chance that a stock beats the market on its next earnings day.

Data: results/earnings_event_study/quarter_releases.csv, one row per earnings release
over the last 10 years (Sep 2016 - Aug 2026) for 231 stocks. "Beat" = the stock's
return on the reaction day (day 0) was above the average stock's return that day.
There is no analyst-estimate data, so this is the stock's price reaction, not an
EPS beat.

Model: two-level empirical Bayes (beta-binomial).
  1. Each stock's beat rate over all its releases is shrunk toward the market-wide
     rate, by how much stocks really differ (estimated from all 231 stocks).
  2. Its beat rate in the quarter of the coming release is then shrunk toward
     that stock-level estimate, by how much quarters really differ within stocks.
Both spreads are small (about 2.5 and 1.5 points), so the probabilities stay close
to 50%. That is the honest answer: across stocks, the beat rate in 2016-21 barely
predicted 2021-26 (correlation 0.05).

The size of the earnings-day move is much more predictable (correlation 0.76
between the two halves), so it is reported too.
"""
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy import stats

from .paths import RESULTS

RELEASES = RESULTS / "earnings_event_study" / "quarter_releases.csv"
SPLIT = pd.Timestamp("2021-08-31")
QS = ["Q1", "Q2", "Q3", "Q4"]
# calendar reporting season of a release date (see earnings_quarter_analysis.py)
SEASON = {1: "Q4", 2: "Q4", 3: "Q4", 4: "Q1", 5: "Q1", 6: "Q1",
          7: "Q2", 8: "Q2", 9: "Q2", 10: "Q3", 11: "Q3", 12: "Q3"}
SEASON_LABEL = {"Q1": "Q1 (Apr–Jun releases)", "Q2": "Q2 (Jul–Sep releases)",
                "Q3": "Q3 (Oct–Dec releases)", "Q4": "Q4 (Jan–Mar releases)"}


def season_of(date):
    return SEASON[pd.Timestamp(date).month]


def _prior_strength(k, n):
    """Beta prior strength from the real spread of rates (method of moments)."""
    m = k.sum() / n.sum()
    p = k / n
    tau2 = max(p.var() - (m * (1 - m) / n).mean(), 1e-6)
    return m, m * (1 - m) / tau2 - 1, np.sqrt(tau2)


@lru_cache(maxsize=1)
def _model(mtime):
    r = pd.read_csv(RELEASES, parse_dates=["day0"])
    r["abs_move"] = r.day0_return.abs()
    r["half"] = np.where(r.day0 <= SPLIT, "first", "second")

    stock = r.groupby("Ticker").agg(k=("beat", "sum"), n=("beat", "size"),
                                    up=("day0_return", lambda x: (x > 0).mean()),
                                    avg_excess=("day0_excess", "mean"),
                                    typical_move=("abs_move", "median"))
    m, s_stock, tau_stock = _prior_strength(stock.k, stock.n)
    stock["p_stock"] = (stock.k + m * s_stock) / (stock.n + s_stock)

    cell = r.groupby(["Ticker", "Q"]).agg(k=("beat", "sum"), n=("beat", "size"),
                                          avg_excess=("day0_excess", "mean"),
                                          typical_move=("abs_move", "median"),
                                          up=("day0_return", lambda x: (x > 0).mean()))
    _, s_cell, tau_cell = _prior_strength(cell.k, cell.n)
    p0 = cell.index.get_level_values("Ticker").map(stock.p_stock).values
    a = cell.k + p0 * s_cell
    b = cell.n - cell.k + (1 - p0) * s_cell
    cell["prob_beat"] = a / (a + b)
    cell["prob_low"] = stats.beta.ppf(0.10, a, b)
    cell["prob_high"] = stats.beta.ppf(0.90, a, b)

    # evidence: is the raw record unusual, and did it hold in both halves of the decade?
    base = r.groupby("Q").beat.mean()
    qs = cell.index.get_level_values("Q")
    cell["p_chance"] = [stats.binomtest(int(k), int(n), base[q]).pvalue
                        for k, n, q in zip(cell.k, cell.n, qs)]
    halves = r.groupby(["Ticker", "Q", "half"]).day0_excess.mean().unstack()
    cell = cell.join(halves.rename(columns={"first": "excess_2016_21",
                                            "second": "excess_2021_26"}))
    same_sign = np.sign(cell.excess_2016_21) == np.sign(cell.excess_2021_26)
    unusual = cell.p_chance < 0.05
    direction = np.where(cell.k / cell.n >= base.reindex(qs).values, "beat", "lag")
    cell["evidence"] = np.select(
        [unusual & same_sign, unusual | same_sign],
        [np.char.add("Leans ", direction.astype(str)),
         np.char.add("Weak lean ", direction.astype(str))],
        "No clear edge")
    cell["beat_rate"] = cell.k / cell.n
    meta = {"market_rate": m, "spread_stock": tau_stock, "spread_quarter": tau_cell,
            "releases": len(r), "stocks": r.Ticker.nunique(),
            "start": r.day0.min().date(), "end": r.day0.max().date(),
            "base_by_quarter": base.to_dict()}
    return stock, cell, meta


def model():
    return _model(RELEASES.stat().st_mtime)


def known_tickers():
    stock, _, _ = model()
    return set(stock.index)


def for_release(ticker, date):
    """Probability row for a stock's release on `date` (None if not analyzed)."""
    stock, cell, _ = model()
    q = season_of(date)
    if (ticker, q) not in cell.index:
        return None
    c = cell.loc[(ticker, q)]
    s = stock.loc[ticker]
    return {
        "quarter": q,
        "prob_beat": float(c.prob_beat), "prob_low": float(c.prob_low),
        "prob_high": float(c.prob_high),
        "beat_rate_quarter": float(c.beat_rate), "releases_quarter": int(c.n),
        "beat_rate_all": float(s.k / s.n), "releases_all": int(s.n),
        "avg_excess_quarter": float(c.avg_excess),
        "typical_move_quarter": float(c.typical_move), "typical_move_all": float(s.typical_move),
        "up_rate_quarter": float(c.up),
        "evidence": c.evidence, "p_chance": float(c.p_chance),
    }


def stock_table(ticker):
    """Per-quarter stats for one stock."""
    _, cell, _ = model()
    if ticker not in cell.index.get_level_values("Ticker"):
        return pd.DataFrame()
    t = cell.loc[ticker].reindex(QS).reset_index()
    return t
