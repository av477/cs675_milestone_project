"""JSON API (webapp/main.py)."""
import pytest

from webapp import main, refresh


def test_upcoming_empty_without_data(client):
    assert client.get("/api/upcoming").json() == []


def test_upcoming(client, seeded_db):
    r = client.get("/api/upcoming").json()
    assert [x["Ticker"] for x in r] == ["AAPL", "MSFT", "KO"]
    first = r[0]
    for key in ("report_date", "days_until", "date_source", "quarter", "prob_beat", "prob_low",
                "prob_high", "beat_rate_quarter", "typical_move_all", "evidence", "groups"):
        assert key in first
    assert client.get("/api/upcoming?days=30").json()[-1]["Ticker"] == "MSFT"


def test_upcoming_days_must_be_a_number(client):
    assert client.get("/api/upcoming?days=soon").status_code == 422


def test_stock(client):
    r = client.get("/api/stock/msft").json()
    assert r["ticker"] == "MSFT"
    assert [q["Q"] for q in r["quarters"]] == ["Q1", "Q2", "Q3", "Q4"]
    assert "Most traded (watchlist)" in r["groups"]


def test_stock_unknown_is_404(client):
    assert client.get("/api/stock/ZZZZ").status_code == 404


def test_news(client, seeded_db):
    assert len(client.get("/api/news").json()) == 3
    aapl = client.get("/api/news?ticker=aapl").json()
    assert {n["ticker"] for n in aapl} == {"AAPL"}
    assert len(client.get("/api/news?limit=1").json()) == 1


def test_results_list(client):
    assert client.get("/api/results").json() == sorted(main.CSV_API)


@pytest.mark.parametrize("name", sorted(main.CSV_API))
def test_every_result_file(client, name):
    r = client.get(f"/api/results/{name}")
    assert r.status_code == 200
    body = r.json()
    assert isinstance(body, list) and len(body) > 0


def test_unknown_result_is_404(client):
    r = client.get("/api/results/../../etc/passwd")
    assert r.status_code == 404
    assert client.get("/api/results/nope").status_code == 404


def test_status(client, seeded_db):
    s = client.get("/api/status").json()
    assert s["news_items"] == 3
    assert s["stocks_analyzed"] >= 50
    assert set(s["refresh"]) == {"running", "last_calendar", "last_news", "message"}


def test_refresh_starts_a_background_run(client, monkeypatch):
    calls = []
    monkeypatch.setattr(refresh, "run", lambda tickers, cal, news: calls.append(
        (len(tickers), cal, news)))
    r = client.post("/api/refresh?news=false").json()
    assert r == {"started": True}
    assert calls and calls[0][1:] == (True, False) and calls[0][0] >= 50


def test_refresh_is_not_started_twice(client, monkeypatch):
    monkeypatch.setattr(refresh, "run", lambda *a: pytest.fail("should not run"))
    refresh.status["running"] = True
    r = client.post("/api/refresh").json()
    assert r["started"] is False and r["status"]["running"] is True


def test_refresh_needs_post(client):
    assert client.get("/api/refresh").status_code == 405


def test_openapi_lists_api_routes(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/api/upcoming", "/api/stock/{ticker}", "/api/news", "/api/results",
            "/api/refresh", "/api/status"} <= set(paths)
    assert "/health" not in paths
    assert client.get("/docs").status_code == 200
