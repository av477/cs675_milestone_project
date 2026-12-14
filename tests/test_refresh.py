"""Background refresh of the calendar and news (webapp/refresh.py), without network."""
import threading

import pandas as pd
import pytest

from webapp import refresh
from conftest import rows


@pytest.fixture
def fake_listener(monkeypatch):
    """Replace the network-facing listener calls with recorders."""
    calls = {"news": [], "calendar": []}

    def poll_news(con, session, tickers, args, sec):
        calls["news"].append(list(tickers))
        return []

    def refresh_calendar(con, session, tickers, args, releases):
        calls["calendar"].append(list(tickers))
        refresh.ml.save_calendar(con, [{"ticker": "AAPL", "report_date": "2099-01-01",
                                        "source": "nasdaq"}])

    monkeypatch.setattr(refresh.ml, "poll_news", poll_news)
    monkeypatch.setattr(refresh.ml, "refresh_calendar", refresh_calendar)
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    return calls


def test_age_hours():
    assert refresh._age_hours(None) == float("inf")
    two_hours_ago = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=2)
    assert 1.99 < refresh._age_hours(two_hours_ago) < 2.01
    naive = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=1)).tz_localize(None)
    assert 0.99 < refresh._age_hours(naive) < 1.01            # naive = UTC


def test_last_without_database():
    assert refresh._last("news", "fetched_at") is None


def test_run_fetches_news_then_calendar(fake_listener):
    assert refresh.run(["AAPL", "MSFT"]) is True
    assert fake_listener["news"] == [["AAPL", "MSFT"]]
    assert fake_listener["calendar"] == [["AAPL", "MSFT"]]
    assert refresh.status["running"] is False and refresh.status["message"] == "idle"
    assert refresh.status["last_news"] and refresh.status["last_calendar"]
    assert rows("SELECT ticker, report_date FROM earnings_calendar") == [("AAPL", "2099-01-01")]
    assert refresh._last("earnings_calendar", "fetched_at") is not None


def test_run_can_skip_parts(fake_listener):
    refresh.run(["AAPL"], calendar=False)
    assert fake_listener["calendar"] == [] and len(fake_listener["news"]) == 1
    assert refresh.status["last_calendar"] is None


def test_run_reports_failure(fake_listener, monkeypatch):
    def boom(*a):
        raise RuntimeError("network down")
    monkeypatch.setattr(refresh.ml, "poll_news", boom)
    assert refresh.run(["AAPL"]) is True
    assert refresh.status["message"] == "last refresh failed: network down"
    assert refresh.status["running"] is False
    assert refresh._lock.acquire(blocking=False)               # lock was released
    refresh._lock.release()


def test_run_refuses_while_another_runs(fake_listener):
    refresh._lock.acquire()
    try:
        assert refresh.run(["AAPL"]) is False
    finally:
        refresh._lock.release()
    assert fake_listener["news"] == []


def test_listener_writes_to_the_app_database():
    assert refresh.ml.DB == refresh.LISTENER_DB


def test_background_disabled_by_auto_refresh(monkeypatch):
    monkeypatch.setattr(refresh, "AUTO_REFRESH", False)
    before = threading.active_count()
    refresh.start_background(lambda: ["AAPL"])
    assert threading.active_count() == before


def test_background_thread_starts_when_enabled(monkeypatch, fake_listener):
    done = threading.Event()
    monkeypatch.setattr(refresh, "AUTO_REFRESH", True)
    monkeypatch.setattr(refresh, "run", lambda tickers, calendar, news: done.set())
    refresh.start_background(lambda: ["AAPL"])
    assert done.wait(5), "a refresh is due at once when the database is empty"
