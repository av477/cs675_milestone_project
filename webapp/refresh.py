"""Keeps upcoming earnings dates and news fresh, using market_listener.py.

A background thread refreshes the earnings calendar every CALENDAR_HOURS and the
news every NEWS_MINUTES for every stock the project has analyzed. The data goes into
the listener's SQLite database (LISTENER_DB), which the web pages read.
"""
import logging
import os
import sqlite3
import sys
import threading
from contextlib import closing
import time
from datetime import datetime, timezone
from types import SimpleNamespace

import pandas as pd
import requests

from .paths import LISTENER_DB, ROOT

sys.path.insert(0, str(ROOT))
import market_listener as ml  # noqa: E402

ml.DB = LISTENER_DB          # write where the app reads (a volume in Docker)
log = logging.getLogger("refresh")

CALENDAR_HOURS = float(os.environ.get("CALENDAR_HOURS", 8))
NEWS_MINUTES = float(os.environ.get("NEWS_MINUTES", 30))
DAYS_AHEAD = int(os.environ.get("DAYS_AHEAD", 120))
AUTO_REFRESH = os.environ.get("AUTO_REFRESH", "1") == "1"

status = {"running": False, "last_calendar": None, "last_news": None, "message": "idle"}
_lock = threading.Lock()


def _last(table, col):
    if not LISTENER_DB.exists():
        return None
    try:
        with closing(sqlite3.connect(LISTENER_DB)) as con:
            v = con.execute(f"SELECT MAX({col}) FROM {table}").fetchone()[0]
        return pd.Timestamp(v) if v else None
    except sqlite3.Error:
        return None


def _age_hours(ts):
    if ts is None:
        return float("inf")
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return (pd.Timestamp.now(tz="UTC") - ts).total_seconds() / 3600


def run(tickers, calendar=True, news=True):
    """One refresh. Returns False if another refresh is already running."""
    if not _lock.acquire(blocking=False):
        return False
    status["running"] = True
    con = None
    try:
        args = SimpleNamespace(days_ahead=DAYS_AHEAD, finnhub_key=os.environ.get("FINNHUB_API_KEY"),
                               quiet_first=True, first_pass=True)
        session = requests.Session()
        sec = None
        ua = os.environ.get("SEC_USER_AGENT")
        if ua and "@" in ua:
            try:
                sec = ml.Sec(session, ua)
            except Exception as e:  # noqa: BLE001
                log.warning("SEC disabled: %s", e)
        con = ml.open_db()
        releases = []
        if news:
            status["message"] = f"fetching news for {len(tickers)} stocks"
            releases = ml.poll_news(con, session, tickers, args, sec)
            status["last_news"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        if calendar:
            status["message"] = "scanning the earnings calendar"
            ml.refresh_calendar(con, session, tickers, args, releases)
            status["last_calendar"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        status["message"] = "idle"
    except Exception as e:  # noqa: BLE001
        status["message"] = f"last refresh failed: {e}"
        log.exception("refresh failed")
    finally:
        if con is not None:
            con.close()
        status["running"] = False
        _lock.release()
    return True


def start_background(tickers_fn):
    """Refresh on a schedule in a daemon thread (skipped if AUTO_REFRESH=0)."""
    if not AUTO_REFRESH:
        return

    def loop():
        while True:
            # this process's last run wins; the database covers restarts
            cal_last = status["last_calendar"] or _last("earnings_calendar", "fetched_at")
            news_last = status["last_news"] or _last("news", "fetched_at")
            cal_due = _age_hours(pd.Timestamp(cal_last) if cal_last else None) >= CALENDAR_HOURS
            news_due = _age_hours(pd.Timestamp(news_last) if news_last else None) >= NEWS_MINUTES / 60
            if cal_due or news_due:
                run(sorted(tickers_fn()), calendar=cal_due, news=news_due)
            time.sleep(60)

    threading.Thread(target=loop, daemon=True, name="refresh").start()
