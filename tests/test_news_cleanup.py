"""Old news is deleted and not stored again (market_listener NEWS_KEEP_DAYS)."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from webapp import refresh

from conftest import rows

ml = refresh.ml


def ago(days):
    return (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="seconds")


def item(tk, published, url):
    return {"ticker": tk, "published": published, "source": "yahoo", "kind": "headline",
            "title": f"title {url}", "url": url}


@pytest.fixture
def con():
    c = ml.open_db()
    yield c
    c.close()


def insert(con, id_, published, fetched):
    con.execute("INSERT INTO news VALUES (?,?,?,?,?,?,?,?)",
                (id_, "AAPL", published, "yahoo", "headline", id_, f"https://x/{id_}", fetched))
    con.commit()


def test_cutoff_is_days_back():
    cut = datetime.strptime(ml.news_cutoff(14), "%Y-%m-%dT%H:%M:%S")
    expected = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=14)
    assert abs((cut - expected).total_seconds()) < 5


@pytest.mark.parametrize("days", [0, -1])
def test_zero_days_keeps_everything(days, con):
    assert ml.news_cutoff(days) is None
    insert(con, "old", ago(400), ago(400))
    assert ml.prune_news(con, days) == 0
    assert rows("SELECT COUNT(*) FROM news")[0][0] == 1


@pytest.mark.parametrize("published, old", [
    (ago(20), True),
    (ago(1), False),
    ("2001-01-01", True),                    # SEC filing date only
    ("2001-01-01T10:00:00.000Z", True),      # SEC acceptance time
    ("Mon, 01 Jan 2001 10:00:00 GMT", False),  # unparsed date: kept
    ("", False),
    (None, False),
])
def test_is_old(published, old):
    assert ml.is_old(published, ml.news_cutoff(14)) is old


def test_prune_deletes_by_published_date(con):
    insert(con, "old", ago(20), ago(1))
    insert(con, "new", ago(2), ago(20))       # fetched long ago but published recently: kept
    insert(con, "sec_old", "2001-01-01", ago(1))
    assert ml.prune_news(con, 14) == 2
    assert rows("SELECT id FROM news") == [("new",)]


def test_prune_uses_fetch_time_when_date_unreadable(con):
    insert(con, "odd_old", "yesterday-ish", ago(20))
    insert(con, "odd_new", "yesterday-ish", ago(1))
    assert ml.prune_news(con, 14) == 1
    assert rows("SELECT id FROM news") == [("odd_new",)]


def test_save_news_skips_old_items(con):
    new = ml.save_news(con, [item("AAPL", ago(30), "https://x/old"),
                             item("AAPL", ago(1), "https://x/new")])
    assert [n["url"] for n in new] == ["https://x/new"]
    assert rows("SELECT url FROM news") == [("https://x/new",)]


def test_poll_news_prunes_after_saving(con, monkeypatch):
    insert(con, "stale", ago(40), ago(40))
    monkeypatch.setattr(ml, "yahoo_news", lambda s, tk: [item(tk, ago(1), f"https://x/{tk}")])
    monkeypatch.setattr(ml.time, "sleep", lambda s: None)
    args = SimpleNamespace(finnhub_key=None, quiet_first=True, first_pass=True)
    ml.poll_news(con, None, ["AAPL", "MSFT"], args, None)
    assert sorted(r[0] for r in rows("SELECT ticker FROM news")) == ["AAPL", "MSFT"]
