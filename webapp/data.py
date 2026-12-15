"""Loads the project's result files and the listener database for the web pages."""
import html
import sqlite3
from contextlib import closing
from datetime import date
from functools import lru_cache

import numpy as np
import pandas as pd

from . import probability
from .paths import LISTENER_DB, RESULTS

EES = "earnings_event_study"
SOURCE_RANK = {"nasdaq": 0, "finnhub": 1, "estimate": 2}

# which result files put a stock in the "analyzed" set, and the tag each gives it
GROUPS = {
    "Most traded (watchlist)": ("top30_symbols.csv", "Ticker"),
    "Top 30 performers": ("top_performers/top30_last10y.csv", "Ticker"),
    "Worst on earnings": (f"{EES}/worst_probability.csv", "Ticker"),
    "Worst overall": (f"{EES}/worst10_overall_last10y.csv", "Ticker"),
    "Earnings shortlist": (f"{EES}/quarter_shortlist.csv", "Ticker"),
    "Price projections": ("price_projection/projections.csv", "Ticker"),
    "Event study": (f"{EES}/summary.csv", "Ticker"),
}


@lru_cache(maxsize=64)
def _read(path, mtime):
    return pd.read_csv(path)


def csv(rel):
    """A results CSV (cached until the file changes); empty if missing."""
    p = RESULTS / rel
    if not p.exists():
        return pd.DataFrame()
    return _read(p, p.stat().st_mtime).copy()


def universe():
    """{ticker: [groups]} for every stock the project analyzed."""
    known = probability.known_tickers()
    out = {}
    for group, (rel, col) in GROUPS.items():
        df = csv(rel)
        if col in df:
            for t in df[col].dropna().unique():
                if t in known:
                    out.setdefault(t, []).append(group)
    return out


def _query(sql, params=()):
    if not LISTENER_DB.exists():
        return pd.DataFrame()
    try:
        with closing(sqlite3.connect(LISTENER_DB)) as con:
            return pd.read_sql(sql, con, params=params)
    except (sqlite3.Error, pd.errors.DatabaseError):
        return pd.DataFrame()


def upcoming(days=None):
    """Next earnings date per analyzed stock, with its beat probability."""
    cal = _query("SELECT * FROM earnings_calendar")
    groups = universe()
    if cal.empty:
        return pd.DataFrame()
    cal = cal[cal.ticker.isin(groups)]
    cal["rank"] = cal.source.map(SOURCE_RANK)
    cal = cal.sort_values(["ticker", "rank"]).drop_duplicates("ticker")
    cal["report_date"] = pd.to_datetime(cal.report_date)
    cal["days_until"] = (cal.report_date - pd.Timestamp(date.today())).dt.days
    cal = cal[cal.days_until >= 0]
    if days is not None:
        cal = cal[cal.days_until <= days]
    rows = []
    for _, c in cal.iterrows():
        p = probability.for_release(c.ticker, c.report_date)
        if p is None:
            continue
        rows.append({"Ticker": c.ticker, "report_date": c.report_date.date().isoformat(),
                     "days_until": int(c.days_until), "time": c.time,
                     "date_source": "announced" if c.source != "estimate" else "estimated",
                     "eps_forecast": c.eps_forecast, **p,
                     "groups": ", ".join(groups.get(c.ticker, []))})
    return pd.DataFrame(rows).sort_values(["report_date", "Ticker"]) if rows else pd.DataFrame()


def news(ticker=None, limit=200):
    sql = "SELECT ticker, published, source, kind, title, url FROM news"
    params = ()
    if ticker:
        sql += " WHERE ticker = ?"
        params = (ticker,)
    sql += " ORDER BY published DESC LIMIT ?"
    return _query(sql, params + (limit,))


def calendar_status():
    c = _query("SELECT MAX(fetched_at) AS t, COUNT(*) AS n FROM earnings_calendar")
    n = _query("SELECT MAX(fetched_at) AS t, COUNT(*) AS n FROM news")
    return {"calendar_updated": None if c.empty else c.t.iloc[0],
            "news_updated": None if n.empty else n.t.iloc[0],
            "news_items": 0 if n.empty else int(n.n.iloc[0])}


# ---------------------------------------------------------------- HTML tables

def _fmt(v, kind):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "", ""
    cls = ""
    if kind in ("pct3", "sgain"):   # small volatilities (fraction) / forecast gains (already %)
        try:
            x = float(v)
        except (TypeError, ValueError):
            return html.escape(str(v)), ""
        if kind == "pct3":
            return f"{x * 100:.3f}%", ""
        x = round(x, 2) + 0.0   # -0.002 shows as 0.00%, not -0.00%
        return (f"{x:+.2f}%" if x else "0.00%"), ("neg" if x < 0 else ("pos" if x > 0 else ""))
    if kind in ("pct", "pct100", "spct", "spct100", "num", "x"):
        try:
            x = float(v)
        except (TypeError, ValueError):
            return html.escape(str(v)), ""
        if kind in ("pct", "spct"):
            x *= 100
        if kind in ("spct", "spct100"):   # color only signed returns, not counts
            cls = "neg" if x < 0 else ("pos" if x > 0 else "")
        if kind in ("pct", "pct100"):
            return f"{x:.1f}%", cls
        if kind in ("spct", "spct100"):
            return f"{x:+.1f}%", cls
        if kind == "x":
            return f"{x:.1f}×", cls
        if float(x).is_integer() or abs(x) >= 1000:
            return f"{x:,.0f}", cls
        return (f"{x:.3g}" if abs(x) < 1 else f"{x:,.2f}"), cls
    return html.escape(str(v)), cls


def table(df, formats=None, labels=None, ticker_col="Ticker", max_rows=None, cls=""):
    """Render a DataFrame as a sortable HTML table.

    formats: {column: pct (0-1) | pct100 (already %) | spct/spct100 (signed) | num | x | text
              | pct3 (0-1, three decimals) | sgain (already %, signed, two decimals)}
    """
    if df is None or df.empty:
        return '<p class="muted">No data yet.</p>'
    formats = formats or {}
    labels = labels or {}
    cols = list(formats) if formats else list(df.columns)
    cols = [c for c in cols if c in df.columns]
    if max_rows:
        df = df.head(max_rows)
    head = "".join(f"<th>{html.escape(labels.get(c, c.replace('_', ' ')))}</th>" for c in cols)
    body = []
    for _, r in df.iterrows():
        tds = []
        for c in cols:
            kind = formats.get(c, "num" if pd.api.types.is_number(r[c]) else "text")
            text, k = _fmt(r[c], kind)
            if c == ticker_col and isinstance(r[c], str):
                text = f'<a href="/stock/{html.escape(r[c])}">{text}</a>'
            if c == "url" and isinstance(r[c], str):
                text = f'<a href="{html.escape(r[c])}" target="_blank" rel="noopener">open</a>'
            raw = r[c]
            sort = "" if not isinstance(raw, (int, float, np.number)) or pd.isna(raw) else \
                f' data-sort="{float(raw)}"'
            tds.append(f'<td class="{k}"{sort}>{text}</td>')
        body.append("<tr>" + "".join(tds) + "</tr>")
    return (f'<div class="table-wrap"><table class="sortable {cls}"><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')
