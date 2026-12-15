"""Step 8: listen for upcoming earnings dates and market news for a watchlist.

Watchlist: results/top30_symbols.csv (the 30 most-traded stocks by dollar volume),
or --tickers.

Upcoming earnings dates, merged from (best source wins):
  nasdaq    Nasdaq's public earnings calendar, one request per weekday (no key).
            Gives the date, before/after market, and the EPS consensus.
  finnhub   Finnhub's earnings calendar, if FINNHUB_API_KEY is set (free key).
  estimate  last earnings release (SEC 8-K Item 2.02) + the stock's usual gap
            between releases. Used only when no calendar lists the stock.

News (each item is stored once, new ones are printed as they arrive):
  yahoo     Yahoo Finance RSS headlines per ticker (no key).
  sec       the company's new SEC filings (8-K, 10-Q, 10-K ...), if SEC_USER_AGENT is
            set. An 8-K with Item 2.02 is the official earnings release.
  finnhub   Finnhub company news, if FINNHUB_API_KEY is set.

The Nasdaq and Yahoo endpoints are unofficial and can change without notice; a source
that fails is reported and skipped, the others still run.

Everything goes into a small SQLite database, data/market_listener.db, and two
snapshots are written each cycle:
  results/market_listener/upcoming_earnings.csv
  results/market_listener/latest_news.csv

Run once:      python market_listener.py --once
Keep running:  python market_listener.py              (news every 5 min, calendar every 8 h)
Options:       --tickers AAPL MSFT  --interval 300  --calendar-hours 8  --days-ahead 90
"""
import argparse
import hashlib
import os
import re
import sqlite3
import sys
import time
import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import pandas as pd
import requests

try:  # use the operating system's certificates (see earnings.py)
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DB = DATA / "market_listener.db"
WATCHLIST = ROOT / "results" / "top30_symbols.csv"
OUT = ROOT / "results" / "market_listener"
PAST_EARNINGS = DATA / "earnings_dates.parquet"

BROWSER_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko)"
NASDAQ_URL = "https://api.nasdaq.com/api/calendar/earnings?date={day}"
YAHOO_RSS = "https://feeds.finance.yahoo.com/rss/2.0/headline?s={tk}&region=US&lang=en-US"
SEC_TICKERS = "https://www.sec.gov/files/company_tickers.json"
SEC_SUBMISSIONS = "https://data.sec.gov/submissions/CIK{cik}.json"
SEC_DOC = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{doc}"
FINNHUB = "https://finnhub.io/api/v1"

SEC_FORMS = {"8-K", "8-K/A", "10-Q", "10-K", "6-K", "S-1", "SC 13D", "SC 13G"}
SEC_LOOKBACK_DAYS = 30      # filings older than this are not "news"
NEWS_KEEP_DAYS = int(os.environ.get("NEWS_KEEP_DAYS", 14))   # older news is deleted (0 = keep all)
ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
SOURCE_RANK = {"nasdaq": 0, "finnhub": 1, "estimate": 2}
TIME_LABEL = {"time-pre-market": "before open", "time-after-hours": "after close",
              "bmo": "before open", "amc": "after close"}


def norm(tk):
    """BRK-B, BRK.B and BRK/B are all the same ticker."""
    return re.sub(r"[^A-Z0-9]", "", tk.upper())


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


# ---------------------------------------------------------------- storage

def open_db():
    DATA.mkdir(exist_ok=True)
    con = sqlite3.connect(DB)
    con.executescript("""
    CREATE TABLE IF NOT EXISTS earnings_calendar (
        ticker TEXT, report_date TEXT, time TEXT, eps_forecast TEXT,
        fiscal_quarter TEXT, source TEXT, fetched_at TEXT,
        PRIMARY KEY (ticker, source));
    CREATE TABLE IF NOT EXISTS news (
        id TEXT PRIMARY KEY, ticker TEXT, published TEXT, source TEXT, kind TEXT,
        title TEXT, url TEXT, fetched_at TEXT);
    """)
    return con


def save_calendar(con, rows):
    """One row per (ticker, source): the next report date that source knows of."""
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    con.executemany(
        "INSERT OR REPLACE INTO earnings_calendar VALUES (?,?,?,?,?,?,?)",
        [(r["ticker"], r["report_date"], r.get("time", ""), r.get("eps_forecast", ""),
          r.get("fiscal_quarter", ""), r["source"], now) for r in rows])
    con.commit()


def news_cutoff(days=None):
    """UTC timestamp 'YYYY-MM-DDTHH:MM:SS' before which news counts as old (None = keep all)."""
    days = NEWS_KEEP_DAYS if days is None else days
    if days <= 0:
        return None
    return (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%S")


def is_old(published, cutoff):
    """True if an ISO-dated item is older than cutoff; items with no readable date are kept."""
    return bool(cutoff and published and ISO_DATE.match(published) and published[:19] < cutoff)


def prune_news(con, days=None):
    """Delete news older than `days` (default NEWS_KEEP_DAYS). Returns the number deleted.

    Items are aged by their published date; an item whose date isn't ISO is aged by when
    it was fetched instead.
    """
    cutoff = news_cutoff(days)
    if cutoff is None:
        return 0
    iso = "published GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]*'"
    cur = con.execute(f"DELETE FROM news WHERE ({iso} AND substr(published, 1, 19) < ?) "
                      f"OR (NOT ({iso}) AND substr(fetched_at, 1, 19) < ?)", (cutoff, cutoff))
    con.commit()
    return cur.rowcount


def save_news(con, items):
    """Insert items not seen before and not older than NEWS_KEEP_DAYS; return the new ones."""
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    cutoff = news_cutoff()
    new = []
    for it in items:
        if is_old(it["published"], cutoff):
            continue   # e.g. SEC filings look back 30 days; don't store what pruning deletes
        key = hashlib.sha1(f"{it['ticker']}|{it['url'] or it['title']}".encode()).hexdigest()
        cur = con.execute("INSERT OR IGNORE INTO news VALUES (?,?,?,?,?,?,?,?)",
                          (key, it["ticker"], it["published"], it["source"], it["kind"],
                           it["title"], it["url"], now))
        if cur.rowcount:
            new.append(it)
    con.commit()
    return new


# ---------------------------------------------------------------- earnings dates

def nasdaq_calendar(session, tickers, days_ahead):
    want = {norm(t): t for t in tickers}
    found, errors = {}, 0
    day = date.today()
    for _ in range(days_ahead + 1):
        if day.weekday() < 5:
            try:
                r = session.get(NASDAQ_URL.format(day=day.isoformat()), timeout=20,
                                headers={"User-Agent": BROWSER_UA, "Accept": "application/json"})
                r.raise_for_status()
                rows = ((r.json().get("data") or {}).get("rows")) or []
            except (requests.RequestException, ValueError):
                errors += 1
                if errors >= 5:
                    log("nasdaq: too many errors, stopping the calendar scan")
                    break
                rows = []
            for row in rows:
                tk = want.get(norm(row.get("symbol", "")))
                if tk and tk not in found:
                    found[tk] = {"ticker": tk, "report_date": day.isoformat(),
                                 "time": TIME_LABEL.get(row.get("time"), "not given"),
                                 "eps_forecast": row.get("epsForecast", ""),
                                 "fiscal_quarter": row.get("fiscalQuarterEnding", ""),
                                 "source": "nasdaq"}
            if len(found) == len(want):
                break
            time.sleep(0.3)
        day += timedelta(days=1)
    return list(found.values())


def finnhub_calendar(session, tickers, days_ahead, key):
    start, end = date.today(), date.today() + timedelta(days=days_ahead)
    r = session.get(f"{FINNHUB}/calendar/earnings",
                    params={"from": start, "to": end, "token": key}, timeout=30)
    r.raise_for_status()
    want = {norm(t): t for t in tickers}
    found = {}
    for row in sorted(r.json().get("earningsCalendar", []), key=lambda x: x["date"]):
        tk = want.get(norm(row.get("symbol", "")))
        if tk and tk not in found:
            q = f"Q{row['quarter']} {row['year']}" if row.get("quarter") else ""
            found[tk] = {"ticker": tk, "report_date": row["date"],
                         "time": TIME_LABEL.get(row.get("hour"), "not given"),
                         "eps_forecast": "" if row.get("epsEstimate") is None else row["epsEstimate"],
                         "fiscal_quarter": q, "source": "finnhub"}
    return list(found.values())


def estimated_calendar(tickers, sec_releases):
    """Next date = last release + median gap of the last 4 gaps (about a quarter)."""
    past = pd.DataFrame(columns=["Ticker", "event_date"])
    if PAST_EARNINGS.exists():
        past = pd.read_parquet(PAST_EARNINGS, columns=["Ticker", "event_date"])
    if sec_releases:
        past = pd.concat([past, pd.DataFrame(sec_releases, columns=["Ticker", "event_date"])])
    past["event_date"] = pd.to_datetime(past.event_date)
    rows, today = [], pd.Timestamp(date.today())
    for tk in tickers:
        d = past[past.Ticker == tk].event_date.drop_duplicates().sort_values()
        d = d[d.diff().isna() | (d.diff() > pd.Timedelta(days=20))]   # one date per release
        if len(d) < 3:
            continue
        gap = d.diff().dropna().tail(4).median()
        nxt = d.iloc[-1] + gap
        while nxt < today:   # the data ends before today: step forward whole quarters
            nxt += gap
        rows.append({"ticker": tk, "report_date": nxt.date().isoformat(), "time": "estimate",
                     "source": "estimate",
                     "fiscal_quarter": f"last release {d.iloc[-1].date()}"})
    return rows


def refresh_calendar(con, session, tickers, args, sec_releases):
    # dates move: replace this watchlist's rows, keep other tickers' rows
    con.executemany("DELETE FROM earnings_calendar WHERE ticker = ?", [(t,) for t in tickers])
    got = set()
    try:
        rows = nasdaq_calendar(session, tickers, args.days_ahead)
        save_calendar(con, rows)
        got |= {r["ticker"] for r in rows}
        log(f"nasdaq calendar: {len(rows)} of {len(tickers)} tickers report in the next "
            f"{args.days_ahead} days")
    except Exception as e:  # noqa: BLE001 - one source failing must not stop the others
        log(f"nasdaq calendar failed: {e}")
    if args.finnhub_key:
        try:
            rows = finnhub_calendar(session, tickers, args.days_ahead, args.finnhub_key)
            save_calendar(con, rows)
            got |= {r["ticker"] for r in rows}
            log(f"finnhub calendar: {len(rows)} tickers")
        except Exception as e:  # noqa: BLE001
            log(f"finnhub calendar failed: {e}")
    rows = estimated_calendar([t for t in tickers if t not in got], sec_releases)
    save_calendar(con, rows)
    if rows:
        log(f"estimated dates (no calendar listing) for {len(rows)} tickers")


# ---------------------------------------------------------------- news

def yahoo_news(session, tk):
    r = session.get(YAHOO_RSS.format(tk=tk), timeout=20, headers={"User-Agent": BROWSER_UA})
    r.raise_for_status()
    items = []
    for it in ET.fromstring(r.content).iter("item"):
        pub = it.findtext("pubDate") or ""
        try:
            pub = parsedate_to_datetime(pub).astimezone(timezone.utc).isoformat(timespec="seconds")
        except (TypeError, ValueError):
            pass
        items.append({"ticker": tk, "published": pub, "source": "yahoo", "kind": "headline",
                      "title": (it.findtext("title") or "").strip(),
                      "url": (it.findtext("link") or "").strip()})
    return items


class Sec:
    """New filings per company from data.sec.gov (the SEC asks for <= 10 requests/s)."""

    def __init__(self, session, user_agent):
        self.s = session
        self.headers = {"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"}
        data = self.s.get(SEC_TICKERS, headers=self.headers, timeout=30).json()
        self.cik = {norm(v["ticker"]): int(v["cik_str"]) for v in data.values()}

    def filings(self, tk):
        """Return (news items from recent filings, dates of all earnings releases)."""
        cik = self.cik.get(norm(tk))
        if cik is None:
            return [], []
        time.sleep(0.15)
        r = self.s.get(SEC_SUBMISSIONS.format(cik=f"{cik:010d}"), headers=self.headers, timeout=30)
        r.raise_for_status()
        rec = pd.DataFrame(r.json()["filings"]["recent"])
        if rec.empty:
            return [], []
        is_earn = (rec.form == "8-K") & rec["items"].fillna("").str.contains(r"\b2\.02\b")
        releases = [(tk, d) for d in rec.loc[is_earn, "filingDate"]]
        cutoff = (date.today() - timedelta(days=SEC_LOOKBACK_DAYS)).isoformat()
        rec = rec[(rec.filingDate >= cutoff) & rec.form.isin(SEC_FORMS)]
        items = []
        for _, f in rec.iterrows():
            earn = f.form == "8-K" and re.search(r"\b2\.02\b", f["items"] or "")
            title = f"{f.form} filed" + (f" (items {f['items']})" if f["items"] else "")
            items.append({
                "ticker": tk, "published": f.acceptanceDateTime or f.filingDate, "source": "sec",
                "kind": "earnings_release" if earn else "filing",
                "title": ("EARNINGS RELEASE - " if earn else "") + title,
                "url": SEC_DOC.format(cik=cik, acc=f.accessionNumber.replace("-", ""),
                                      doc=f.primaryDocument)})
        return items, releases


def finnhub_news(session, tk, key):
    start = date.today() - timedelta(days=3)
    r = session.get(f"{FINNHUB}/company-news", timeout=20,
                    params={"symbol": tk.replace("-", "."), "from": start, "to": date.today(),
                            "token": key})
    r.raise_for_status()
    return [{"ticker": tk, "source": "finnhub", "kind": "headline",
             "published": datetime.fromtimestamp(n["datetime"], timezone.utc).isoformat(),
             "title": n.get("headline", ""), "url": n.get("url", "")} for n in r.json()]


def poll_news(con, session, tickers, args, sec):
    """One pass over every ticker and source. Returns earnings-release dates seen on SEC."""
    new_all, releases, failed = [], [], {}
    for tk in tickers:
        jobs = [("yahoo", lambda t=tk: (yahoo_news(session, t), []))]
        if sec:
            jobs.append(("sec", lambda t=tk: sec.filings(t)))
        if args.finnhub_key:
            jobs.append(("finnhub", lambda t=tk: (finnhub_news(session, t, args.finnhub_key), [])))
        for name, job in jobs:
            try:
                items, rel = job()
            except Exception:  # noqa: BLE001
                failed[name] = failed.get(name, 0) + 1
                continue
            releases += rel
            new_all += save_news(con, items)
        time.sleep(0.2)
    for name, n in failed.items():
        log(f"{name}: {n} of {len(tickers)} tickers failed this pass")
    if args.quiet_first and args.first_pass:
        log(f"news: {len(new_all)} items stored (first pass, not printed)")
    else:
        for it in sorted(new_all, key=lambda x: x["published"]):
            flag = "**" if it["kind"] == "earnings_release" else "  "
            print(f" {flag} {it['published'][:16]:16}  {it['ticker']:6} {it['source']:7} "
                  f"{it['title'][:110]}")
        log(f"news: {len(new_all)} new items")
    removed = prune_news(con)
    if removed:
        log(f"news: deleted {removed} items older than {NEWS_KEEP_DAYS} days")
    return releases


# ---------------------------------------------------------------- snapshots

def write_snapshots(con):
    OUT.mkdir(parents=True, exist_ok=True)
    cal = pd.read_sql("SELECT * FROM earnings_calendar", con)
    if len(cal):
        cal["rank"] = cal.source.map(SOURCE_RANK)
        cal = (cal.sort_values(["ticker", "rank"]).drop_duplicates("ticker")
               .drop(columns="rank").sort_values(["report_date", "ticker"]))
        cal["days_until"] = (pd.to_datetime(cal.report_date) - pd.Timestamp(date.today())).dt.days
    cal.to_csv(OUT / "upcoming_earnings.csv", index=False)

    cutoff = (datetime.now(timezone.utc) - timedelta(days=NEWS_KEEP_DAYS)).isoformat()
    news = pd.read_sql("SELECT ticker, published, source, kind, title, url FROM news "
                       "WHERE published >= ? ORDER BY published DESC", con, params=(cutoff,))
    news.to_csv(OUT / "latest_news.csv", index=False)
    return cal, news


def print_calendar(cal, limit=30):
    if cal.empty:
        log("no upcoming earnings dates found")
        return
    print("\nUpcoming earnings")
    print(cal[["report_date", "days_until", "ticker", "time", "eps_forecast", "source"]]
          .head(limit).to_string(index=False))
    print()


# ---------------------------------------------------------------- main

def load_watchlist(args):
    if args.tickers:
        return [t.upper() for t in args.tickers]
    if not WATCHLIST.exists():
        sys.exit(f"{WATCHLIST} not found: pass --tickers or create the watchlist first")
    return pd.read_csv(WATCHLIST).Ticker.tolist()


def main(args):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # headlines hold curly quotes etc.
    tickers = load_watchlist(args)
    args.finnhub_key = os.environ.get("FINNHUB_API_KEY")
    ua = args.user_agent or os.environ.get("SEC_USER_AGENT")
    session = requests.Session()
    sec = None
    if ua and "@" in ua:
        try:
            sec = Sec(session, ua)
        except Exception as e:  # noqa: BLE001
            log(f"SEC disabled: could not load the ticker list ({e})")
    else:
        log('SEC filings off: set SEC_USER_AGENT="Your Name you@example.com" to turn them on')
    if not args.finnhub_key:
        log("Finnhub off: set FINNHUB_API_KEY (free key at finnhub.io) to add it")
    log(f"watching {len(tickers)} tickers: {' '.join(tickers)}")

    con = open_db()
    next_calendar = 0.0
    args.first_pass = True
    while True:
        releases = poll_news(con, session, tickers, args, sec)
        args.first_pass = False
        if time.time() >= next_calendar:
            refresh_calendar(con, session, tickers, args, releases)
            next_calendar = time.time() + args.calendar_hours * 3600
            cal, _ = write_snapshots(con)
            print_calendar(cal)
        else:
            write_snapshots(con)
        if args.once:
            break
        log(f"sleeping {args.interval} s (Ctrl+C to stop)")
        try:
            time.sleep(args.interval)
        except KeyboardInterrupt:
            break
    con.close()
    log(f"saved {DB.relative_to(ROOT)} and {OUT.relative_to(ROOT)}/")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--tickers", nargs="+", help="watch these instead of results/top30_symbols.csv")
    p.add_argument("--once", action="store_true", help="one pass, then exit")
    p.add_argument("--interval", type=int, default=300, help="seconds between news passes")
    p.add_argument("--calendar-hours", type=float, default=8,
                   help="hours between earnings-calendar refreshes")
    p.add_argument("--days-ahead", type=int, default=90, help="how far ahead to look for earnings")
    p.add_argument("--user-agent", help='SEC contact, e.g. "Jane Doe jane@example.com"')
    p.add_argument("--quiet-first", action="store_true",
                   help="don't print the backlog on the first pass, only later new items")
    try:
        main(p.parse_args())
    except KeyboardInterrupt:
        pass
