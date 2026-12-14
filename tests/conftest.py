"""Shared test setup for the web app.

The app reads LISTENER_DB and AUTO_REFRESH when it is imported, so both are set here,
before any test imports webapp: every test uses a throwaway SQLite file and the
background refresh never starts (no network calls during tests).
"""
import os
import sqlite3
import sys
import tempfile
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
_TMP = Path(tempfile.mkdtemp(prefix="cs675-tests-"))
os.environ["LISTENER_DB"] = str(_TMP / "listener.db")
os.environ["AUTO_REFRESH"] = "0"
os.environ.pop("APP_ROOT", None)
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from webapp import refresh  # noqa: E402  (also points market_listener at the test DB)
from webapp.main import app  # noqa: E402
from webapp.paths import LISTENER_DB  # noqa: E402

TODAY = date.today()


def day(offset):
    return (TODAY + timedelta(days=offset)).isoformat()


# Calendar rows for the seeded database. AAPL, MSFT, KO and NVDA are analyzed stocks;
# WMB is in the earnings data but in none of the analyzed groups; ZZZZ is unknown.
CALENDAR = [
    # ticker, report_date, time, eps_forecast, fiscal_quarter, source
    ("AAPL", day(3), "after close", "$2.10", "Dec/2026", "nasdaq"),
    ("AAPL", day(9), "estimate", "", "", "estimate"),       # nasdaq should win
    ("MSFT", day(10), "estimate", "", "", "estimate"),
    ("KO", day(60), "before open", "$0.70", "Dec/2026", "nasdaq"),
    ("NVDA", day(-5), "after close", "", "", "nasdaq"),      # already reported: dropped
    ("WMB", day(4), "after close", "", "", "nasdaq"),        # not analyzed: dropped
    ("ZZZZ", day(2), "after close", "", "", "nasdaq"),       # unknown: dropped
]
NEWS = [
    # id, ticker, published, source, kind, title, url
    ("n1", "AAPL", "2026-12-01T14:00:00+00:00", "yahoo", "news", "Apple ships a thing",
     "https://example.com/a"),
    ("n2", "AAPL", "2026-12-02T14:00:00+00:00", "sec", "8-K", "Apple 8-K Item 2.02",
     "https://example.com/b"),
    ("n3", "MSFT", "2026-12-03T14:00:00+00:00", "yahoo", "news",
     "<script>alert('x')</script> Microsoft & partners", "https://example.com/c"),
]
FETCHED = "2026-12-05T12:00:00+00:00"


def _reset_db():
    if LISTENER_DB.exists():
        LISTENER_DB.unlink()


@pytest.fixture(autouse=True)
def clean_state():
    """Each test starts with no listener database and an idle refresh status."""
    _reset_db()
    refresh.status.update(running=False, last_calendar=None, last_news=None, message="idle")
    yield
    _reset_db()


@pytest.fixture
def seeded_db():
    """A listener database with a few calendar rows and news items."""
    con = refresh.ml.open_db()
    con.executemany("INSERT INTO earnings_calendar VALUES (?,?,?,?,?,?,?)",
                    [r + (FETCHED,) for r in CALENDAR])
    con.executemany("INSERT INTO news VALUES (?,?,?,?,?,?,?,?)",
                    [r + (FETCHED,) for r in NEWS])
    con.commit()
    con.close()
    return LISTENER_DB


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def rows(sql):
    with closing(sqlite3.connect(LISTENER_DB)) as con:
        return con.execute(sql).fetchall()
