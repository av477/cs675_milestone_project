"""Result loading, the upcoming-earnings join and HTML table rendering (webapp/data.py)."""
import math

import pandas as pd
import pytest

from webapp import data, probability
from conftest import TODAY, day


# ---------------------------------------------------------------- _fmt

@pytest.mark.parametrize("value, kind, text, cls", [
    (0.1234, "pct", "12.3%", ""),
    (12.34, "pct100", "12.3%", ""),
    (-0.05, "pct", "-5.0%", ""),            # unsigned kinds are never colored
    (0.021, "spct", "+2.1%", "pos"),
    (-0.021, "spct", "-2.1%", "neg"),
    (0.0, "spct", "+0.0%", ""),
    (-3.2, "spct100", "-3.2%", "neg"),
    (147.0, "x", "147.0×", ""),
    (0.0034704, "pct3", "0.347%", ""),       # small volatilities
    (-0.3157, "sgain", "-0.32%", "neg"),     # forecast gains, already in %
    (1.7229, "sgain", "+1.72%", "pos"),
    (-0.0021, "sgain", "0.00%", ""),         # never "-0.00%"
    (10.0, "num", "10", ""),                # integers without decimals
    (12345.678, "num", "12,346", ""),
    (0.04712, "num", "0.0471", ""),
    (3.14159, "num", "3.14", ""),
    ("after close", "text", "after close", ""),
    ("a < b & c", "text", "a &lt; b &amp; c", ""),
])
def test_fmt(value, kind, text, cls):
    assert data._fmt(value, kind) == (text, cls)


@pytest.mark.parametrize("value", [None, float("nan")])
def test_fmt_missing_is_blank(value):
    assert data._fmt(value, "pct") == ("", "")


def test_fmt_non_number_in_number_column_is_escaped_text():
    assert data._fmt("<b>n/a</b>", "num") == ("&lt;b&gt;n/a&lt;/b&gt;", "")


# ---------------------------------------------------------------- table

def test_table_empty():
    assert "No data yet" in data.table(pd.DataFrame())
    assert "No data yet" in data.table(None)


def test_table_renders_links_sorting_and_labels():
    df = pd.DataFrame({"Ticker": ["AAPL", "<X>"], "ret": [0.05, -0.02],
                       "url": ["https://example.com/?a=1&b=2", None], "extra": [1, 2]})
    html = data.table(df, {"Ticker": "text", "ret": "spct", "url": "text"}, {"ret": "Return"})
    assert '<a href="/stock/AAPL">AAPL</a>' in html
    assert "&lt;X&gt;" in html and "<X>" not in html.replace("&lt;X&gt;", "")
    assert '<th>Return</th>' in html
    assert 'data-sort="0.05"' in html and 'class="pos"' in html and 'class="neg"' in html
    assert 'href="https://example.com/?a=1&amp;b=2" target="_blank" rel="noopener"' in html
    assert "extra" not in html                      # only the listed columns
    assert 'class="sortable' in html


def test_table_default_columns_and_max_rows():
    df = pd.DataFrame({"a_b": range(5), "c": list("vwxyz")})
    html = data.table(df, max_rows=2)
    assert "<th>a b</th>" in html                   # underscores become spaces
    assert html.count("<tr>") == 3                  # header + 2 rows


def test_table_ticker_col_can_be_turned_off():
    df = pd.DataFrame({"Ticker": ["AAPL"]})
    assert "/stock/" not in data.table(df, ticker_col="-")


# ---------------------------------------------------------------- results files

def test_csv_missing_file_is_empty():
    assert data.csv("does/not/exist.csv").empty


def test_csv_returns_a_copy():
    a = data.csv("top30_symbols.csv")
    a["Ticker"] = "changed"
    assert (data.csv("top30_symbols.csv").Ticker != "changed").all()


@pytest.mark.parametrize("group", list(data.GROUPS))
def test_every_group_file_exists(group):
    rel, col = data.GROUPS[group]
    df = data.csv(rel)
    assert not df.empty and col in df


def test_universe_only_has_known_tickers():
    u = data.universe()
    assert len(u) >= 50
    assert set(u) <= probability.known_tickers()
    assert "Most traded (watchlist)" in u["AAPL"]
    assert "WMB" not in u
    assert all(set(g) <= set(data.GROUPS) for g in u.values())


# ---------------------------------------------------------------- listener database

def test_upcoming_without_database_is_empty():
    assert data.upcoming().empty
    assert data.news().empty
    assert data.calendar_status() == {"calendar_updated": None, "news_updated": None,
                                      "news_items": 0}


def test_upcoming_joins_calendar_and_probability(seeded_db):
    up = data.upcoming()
    assert list(up.Ticker) == ["AAPL", "MSFT", "KO"]          # sorted by date
    aapl = up.iloc[0]
    assert aapl.report_date == day(3) and aapl.days_until == 3
    assert aapl.date_source == "announced"                   # nasdaq beats the estimate
    assert aapl.eps_forecast == "$2.10"
    assert aapl.quarter == probability.season_of(day(3))
    assert 0.4 < aapl.prob_beat < 0.6
    assert "Most traded (watchlist)" in aapl.groups
    assert up.set_index("Ticker").loc["MSFT", "date_source"] == "estimated"


def test_upcoming_drops_past_unknown_and_unanalyzed(seeded_db):
    tickers = set(data.upcoming().Ticker)
    assert not tickers & {"NVDA", "WMB", "ZZZZ"}


def test_upcoming_days_window(seeded_db):
    assert list(data.upcoming(days=30).Ticker) == ["AAPL", "MSFT"]
    assert data.upcoming(days=1).empty


def test_news_order_filter_and_limit(seeded_db):
    n = data.news()
    assert list(n.published) == sorted(n.published, reverse=True)
    assert set(data.news("AAPL").ticker) == {"AAPL"}
    assert len(data.news(limit=1)) == 1


def test_calendar_status(seeded_db):
    s = data.calendar_status()
    assert s["calendar_updated"].startswith("2026-12-05")
    assert s["news_items"] == 3


def test_corrupt_database_is_treated_as_empty():
    data.LISTENER_DB.write_text("not a database")
    assert data.upcoming().empty and data.news().empty


def test_today_is_used_for_days_until(seeded_db):
    up = data.upcoming()
    expected = (pd.Timestamp(up.iloc[-1].report_date) - pd.Timestamp(TODAY)).days
    assert up.iloc[-1].days_until == expected
    assert not math.isnan(up.prob_beat.sum())
