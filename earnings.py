"""Step 2b: earnings announcement dates from SEC EDGAR, turned into features.

Source: each company's filing history from the SEC (free, no API key).
An earnings release is an 8-K filing with
  - Item 2.02 "Results of Operations"  (Aug 2004 onward), or
  - Item 12   (the same thing, Mar 2003 - Aug 2004).
Before March 2003 the 8-K item codes do not identify earnings releases, so
those years have no events (the features are left neutral, like a new stock).

When does the market know? The 8-K's acceptance time is used (read as US Eastern):
  - accepted before 16:00 on a trading day -> first known at that day's close
  - accepted at/after 16:00 -> the next trading day's close
  - accepted on a weekend/holiday -> the next trading day's close
Every feature only uses events known by the close of day t, like features.py.

Features (ranked across stocks each day, -0.5 .. +0.5; missing -> 0):
  days_since_earn  trading days since the last earnings release
  ear3             excess return over the 3 days around the last release
                   (day before .. day after). Usable from the day after the
                   release, kept for 63 trading days: post-earnings drift.
  earn_window      1 on the release day and the 2 days after, else 0

The SEC asks every script to identify itself with a name and email:
  set SEC_USER_AGENT="Your Name your_email@example.com"   (Windows: setx / $env:)
or pass --user-agent. Downloads are cached in data/edgar_cache/, so reruns are fast.

Input : data/clean_daily.parquet
Output: data/earnings_dates.parquet     (one row per earnings release)
        data/earnings_features.parquet  (Date, Ticker + the features above)
Run   : python earnings.py [--user-agent "Name email"] [--tickers AAPL MSFT]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

try:  # verify HTTPS with the operating system's certificates (fixes CERTIFICATE_VERIFY_FAILED
    import truststore  # behind antivirus / campus TLS inspection); optional: pip install truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

DATA = Path(__file__).resolve().parent / "data"
IN = DATA / "clean_daily.parquet"
CACHE = DATA / "edgar_cache"
OUT_EVENTS = DATA / "earnings_dates.parquet"
OUT_FEATURES = DATA / "earnings_features.parquet"

TICKER_MAP_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/{name}"

EARN_FEATURES = ["days_since_earn", "ear3", "earn_window"]
EARNINGS_ITEMS = {"2.02", "12"}
MARKET_CLOSE_HOUR = 16
EAR_HOLD_DAYS = 63          # keep the earnings-reaction signal for ~3 months
DEDUP_DAYS = 5              # several 2.02 filings within a week = one release
REQUEST_PAUSE = 0.15        # SEC limit is 10 requests/second

# Tickers whose SEC ticker differs from the one in our data: {"OURS": "SEC"}.
TICKER_ALIASES = {}
# Extra CIKs to merge in: {"TICKER": [(cik, last_date or None)]}. Mostly predecessor
# companies whose filings sit under an older CIK after a holding-company
# reorganization or redomicile; last_date drops that CIK's later filings when the
# old entity kept filing as something else. Each was checked by name on EDGAR.
EXTRA_CIKS = {
    "EA":    [("0000712515", None)],          # Electronic Arts (no longer in SEC ticker list)
    "WBD":   [("0001437107", None)],          # Warner Bros. Discovery (no longer in SEC ticker list)
    "XOM":   [("0000034088", None)],          # Exxon Mobil Corp, before ExxonMobil Holdings (2026)
    "BLK":   [("0001364742", None)],          # BlackRock (now BlackRock Finance), before 2024 holdco
    "APA":   [("0000006769", None)],          # Apache Corp, before APA Corp (2021)
    "LIN":   [("0000884905", None)],          # Praxair (now Linde Inc), before Linde plc (2018)
    "DIS":   [("0001001039", None)],          # old Walt Disney (TWDC Enterprises 18), before 2019
    "CI":    [("0000701221", None)],          # old Cigna Corp (Cigna Holding Co), before 2018
    "STE":   [("0000815065", None),           # STERIS Corp, before 2015
              ("0001624899", None)],          # STERIS Ltd (UK plc), 2015-2019
    "DD":    [("0000030554", "2017-08-31")],  # E.I. du Pont (EIDP) until the DowDuPont merger
    "BKR":   [("0000808362", "2017-07-03")],  # Baker Hughes Inc (now Holdings LLC), before 2017
    "GOOGL": [("0001288776", None)],          # Google Inc, before Alphabet (2015)
    "AVGO":  [("0001441634", None),           # Avago Technologies, 2009-2016
              ("0001649338", None)],          # Broadcom Ltd (now Broadcom Pte), 2016-2018
    "ETN":   [("0000031277", None)],          # Eaton Corp, before Eaton plc (2012)
    "ICE":   [("0001174746", None)],          # IntercontinentalExchange Inc, before 2013 holdco
    "ACN":   [("0001134538", None)],          # Accenture Ltd, before Accenture plc (2009)
    "DUK":   [("0000030371", "2006-04-02")],  # old Duke Energy Corp, before the 2006 holdco
    "ORCL":  [("0000777676", None)],          # old Oracle Corp (Oracle Systems), before 2006
}


# ---------------------------------------------------------------- download

class Edgar:
    def __init__(self, user_agent):
        self.s = requests.Session()
        self.s.headers.update({"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"})
        CACHE.mkdir(parents=True, exist_ok=True)

    def get_json(self, url, cache_name, refresh=False):
        path = CACHE / cache_name
        if path.exists() and not refresh:
            return json.loads(path.read_text())
        for attempt in range(4):
            time.sleep(REQUEST_PAUSE * (1 + 4 * attempt))
            r = self.s.get(url, timeout=30)
            if r.status_code == 200:
                path.write_text(r.text)
                return r.json()
            if r.status_code == 404:
                return None
        r.raise_for_status()

    def ticker_to_cik(self):
        data = self.get_json(TICKER_MAP_URL, "company_tickers.json", refresh=True)
        return {v["ticker"].upper(): f"{int(v['cik_str']):010d}" for v in data.values()}

    def filings(self, cik):
        """All filings for one CIK as a DataFrame (recent + older pages)."""
        first = self.get_json(SUBMISSIONS_URL.format(name=f"CIK{cik}.json"), f"CIK{cik}.json")
        if first is None:
            return pd.DataFrame()
        pages = [first["filings"]["recent"]]
        for f in first["filings"].get("files", []):
            page = self.get_json(SUBMISSIONS_URL.format(name=f["name"]), f["name"])
            if page:
                pages.append(page)
        cols = ["form", "filingDate", "acceptanceDateTime", "items", "accessionNumber"]
        return pd.concat([pd.DataFrame({c: p.get(c, []) for c in cols}) for p in pages],
                         ignore_index=True)


def earnings_events(filings):
    """Keep 8-K filings that report earnings (Item 2.02 or Item 12)."""
    if filings.empty:
        return filings
    f = filings[filings.form == "8-K"].copy()
    has_item = f["items"].fillna("").map(
        lambda s: bool(EARNINGS_ITEMS & {i.strip() for i in s.split(",")})).astype(bool)
    f = f[has_item]   # (astype: an empty object mask would select columns, not rows)
    f["filing_date"] = pd.to_datetime(f.filingDate)
    # acceptanceDateTime looks like "2024-08-01T16:30:42.000Z"; the clock time is
    # read as US Eastern. If it were UTC instead, this only marks more releases
    # "after close", which delays them - never leaks them early.
    # (A filing accepted in the evening gets the next day as its filingDate, so the
    # acceptance time is the better event time; fall back to filingDate if missing.)
    t = pd.to_datetime(f.acceptanceDateTime.str[:19], errors="coerce")
    f["event_date"] = t.dt.normalize().fillna(f.filing_date)
    f["after_close"] = (t.dt.hour >= MARKET_CLOSE_HOUR) | t.isna()
    return f[["filing_date", "event_date", "after_close", "items", "accessionNumber"]]


def download(tickers, user_agent):
    edgar = Edgar(user_agent)
    cik_map = edgar.ticker_to_cik()
    rows, missing = [], []
    for i, tk in enumerate(tickers, 1):
        sec_tk = TICKER_ALIASES.get(tk, tk).upper()
        ciks = [(c, None) for c in [cik_map.get(sec_tk), cik_map.get(sec_tk.replace("-", "."))] if c][:1]
        ciks += [c for c in EXTRA_CIKS.get(tk, []) if c[0] not in {x[0] for x in ciks}]
        if not ciks:
            missing.append(tk)
            continue
        for cik, last_date in ciks:
            ev = earnings_events(edgar.filings(cik))
            if last_date and len(ev):
                ev = ev[ev.filing_date <= last_date]
            if len(ev):
                rows.append(ev.assign(Ticker=tk, cik=cik))
        if i % 20 == 0 or i == len(tickers):
            print(f"  {i}/{len(tickers)} tickers downloaded")
    if missing:
        print(f"no SEC CIK found for {len(missing)} tickers (add to TICKER_ALIASES): {missing}")
    if not rows:
        return pd.DataFrame(columns=["Ticker", "cik", "filing_date", "event_date", "after_close",
                                     "items", "accessionNumber"])
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------- features

def align_to_calendar(events, dates):
    """known_idx = index of the first trading-day close that knows the release."""
    cal = dates.values
    ed = events.event_date.values
    # before the close -> that day if it is a trading day, else the next one;
    # after the close -> strictly the next trading day
    known = np.where(events.after_close.values,
                     np.searchsorted(cal, ed, side="right"),
                     np.searchsorted(cal, ed, side="left"))
    events = events.assign(known_idx=known)
    events = events[events.known_idx < len(cal)]
    events["known_date"] = cal[events.known_idx.values]
    # several earnings 8-Ks within a few days (e.g. a correction) = one release
    events = events.sort_values(["Ticker", "known_idx"])
    gap = events.groupby("Ticker").known_idx.diff()
    return events[gap.isna() | (gap > DEDUP_DAYS)].reset_index(drop=True)


def build_features(daily, events):
    dates = pd.Series(np.sort(daily.Date.unique()))
    day_idx = pd.Series(np.arange(len(dates)), index=dates)

    d = daily[["Date", "Ticker", "ret"]].copy()
    d["idx"] = d.Date.map(day_idx).astype(int)
    d["xret"] = d.ret - d.groupby("Date").ret.transform("mean")

    ev = align_to_calendar(events, dates)

    # excess return on the day before, the day of, and the day after each release
    xret = d.set_index(["Ticker", "idx"]).xret
    ear = np.zeros(len(ev))
    for k in (-1, 0, 1):
        key = pd.MultiIndex.from_arrays([ev.Ticker, ev.known_idx + k])
        ear += xret.reindex(key).fillna(0.0).values
    ev["ear3"] = ear
    ev["avail_idx"] = ev.known_idx + 1     # the 3-day window ends the day after

    d = d.sort_values("idx")
    out = pd.merge_asof(d, ev[["Ticker", "known_idx"]].sort_values("known_idx"),
                        left_on="idx", right_on="known_idx", by="Ticker", direction="backward")
    out = pd.merge_asof(out.sort_values("idx"),
                        ev[["Ticker", "avail_idx", "ear3"]].sort_values("avail_idx"),
                        left_on="idx", right_on="avail_idx", by="Ticker", direction="backward")

    since = out.idx - out.known_idx
    out["days_since_earn"] = since
    out["earn_window"] = (since <= 2).astype("float32").where(since.notna(), 0.0)
    out.loc[(out.idx - out.avail_idx) > EAR_HOLD_DAYS, "ear3"] = np.nan

    raw = out[["Date", "Ticker"] + EARN_FEATURES].copy()
    ranks = raw.groupby("Date")[["days_since_earn", "ear3"]].rank(pct=True) - 0.5
    raw[["days_since_earn", "ear3"]] = ranks.fillna(0.0)
    raw["earn_window"] = raw.earn_window - 0.5      # same -0.5 .. +0.5 scale
    raw[EARN_FEATURES] = raw[EARN_FEATURES].astype("float32")
    return raw.sort_values(["Date", "Ticker"]).reset_index(drop=True), ev


def main(args):
    user_agent = args.user_agent or os.environ.get("SEC_USER_AGENT")
    if not user_agent or "@" not in user_agent:
        sys.exit('The SEC requires a contact: set SEC_USER_AGENT="Your Name your_email@example.com" '
                 'or pass --user-agent.')

    daily = pd.read_parquet(IN, columns=["Date", "Ticker", "ret"])
    tickers = args.tickers or sorted(daily.Ticker.unique())
    daily = daily[daily.Ticker.isin(tickers)]
    print(f"downloading EDGAR filings for {len(tickers)} tickers ...")

    events = download(tickers, user_agent)
    feats, ev = build_features(daily, events)

    ev.drop(columns=["avail_idx", "known_idx"]).to_parquet(OUT_EVENTS, index=False)
    feats.to_parquet(OUT_FEATURES, index=False)

    per = ev.groupby("Ticker").known_date.agg(["count", "min", "max"])
    print(f"\nearnings releases: {len(ev):,} across {per.shape[0]} tickers "
          f"({ev.known_date.min().date()} -> {ev.known_date.max().date()})")
    print(f"releases per ticker: median {int(per['count'].median())}, "
          f"min {per['count'].min()} ({per['count'].idxmin()})")
    no_events = sorted(set(tickers) - set(per.index))
    if no_events:
        print(f"tickers with no earnings 8-Ks: {no_events}")
    late = per[per["min"] > pd.Timestamp("2006-01-01")]
    if len(late):
        print(f"{len(late)} tickers whose first release is after 2005 (new listing, or a "
              f"predecessor CIK to add to EXTRA_CIKS): {sorted(late.index)}")
    print(f"saved {OUT_EVENTS.name} and {OUT_FEATURES.name} ({len(feats):,} rows)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--user-agent", help='e.g. "Jane Doe jane@example.com" (or set SEC_USER_AGENT)')
    p.add_argument("--tickers", nargs="+", help="only these tickers (for a quick test)")
    main(p.parse_args())
