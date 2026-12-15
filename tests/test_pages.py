"""HTML pages, static files and security of user input (webapp/main.py)."""
import pytest

import re

from webapp.main import DOCS, NAV, theme_for

PAGES = [href for href, _, _ in NAV] + ["/doc/projections", "/doc/report", "/doc/volatility-guide",
                                        "/stock/AAPL"]


@pytest.mark.parametrize("path", PAGES)
def test_page_renders_without_listener_data(client, path):
    r = client.get(path)
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "CS675 · S&amp;P 500" in r.text
    assert 'href="/upcoming"' in r.text                  # navigation present


@pytest.mark.parametrize("path", PAGES)
def test_page_renders_with_listener_data(client, seeded_db, path):
    assert client.get(path).status_code == 200


def test_current_page_is_highlighted_in_nav(client):
    t = client.get("/backtest").text
    assert '<a href="/backtest" class="theme-backtest on">' in t
    assert '<a href="/news" class="theme-news">' in t


def test_every_tab_has_its_own_color(client):
    css = client.get("/static/style.css").text
    themes = [theme for _, _, theme in NAV]
    assert len(set(themes)) == len(themes)
    light = css.split("@media (prefers-color-scheme: dark) {\n  .theme-")[0]
    colors = {n: c for n, c in re.findall(r"\.theme-([\w-]+)\s*\{ --tab: (#\w{6}); \}", light)}
    assert set(themes) <= set(colors)
    assert len({colors[t] for t in themes}) == len(themes)          # all different
    for t in themes:                                                  # light and dark value
        assert len(re.findall(rf"\.theme-{t}\s*\{{", css)) == 2


@pytest.mark.parametrize("path, theme", [
    ("/", "overview"), ("/volatility", "volatility"), ("/stock/AAPL", "overview"),
    ("/doc/report", "backtest"), ("/doc/volatility-guide", "volatility"),
    ("/doc/findings", "findings"), ("/unknown", "overview")])
def test_page_theme(client, path, theme):
    assert theme_for(path) == theme
    if path != "/unknown":
        assert f'<body class="theme-{theme}">' in client.get(path).text


def test_volatility_page(client):
    t = client.get("/volatility").text
    assert "Reconstruction error and next week" in t
    assert "Typical error, baseline" in t and "0.347" in t
    assert "Next week&#39;s volatility by score group" in t or "Next week's volatility by score group" in t
    assert "/files/reconstruction_volatility/score_groups.png" in t
    for heading in ("Does it hold across market periods?", "By year", "By volatility regime",
                    "Other reconstruction models", "Regression coefficients"):
        assert heading in t
    assert 'href="/doc/volatility-guide"' in t and 'href="/doc/volatility-findings"' in t


def test_volatility_guide_links_are_rewritten(client):
    t = client.get("/doc/volatility-guide").text
    assert 'href="/doc/volatility-findings"' in t                    # FINDINGS.md
    assert 'href="/files/reconstruction_volatility/score_groups.png"' in t
    assert "../../reconstruction_volatility.py" not in t             # outside results: text only


def test_overview_cards(client, seeded_db):
    t = client.get("/").text
    assert "Stocks analyzed" in t
    assert "AAPL · " in t                                # next earnings from the calendar
    assert "Best model (net Sharpe)" in t
    assert "Benchmark" not in t.split("Best model (net Sharpe)")[1].split("</div></div>")[0]


def test_upcoming_lists_seeded_releases(client, seeded_db):
    t = client.get("/upcoming").text
    assert "3 releases in the next 120 days" in t
    assert "Chance to beat market" in t
    assert ">ZZZZ<" not in t and ">WMB<" not in t


def test_upcoming_group_filter(client, seeded_db):
    t = client.get("/upcoming", params={"group": "Most traded (watchlist)"}).text
    assert '<a href="/stock/AAPL">' in t
    assert 'class="chip on"' in t


def test_upcoming_days_filter(client, seeded_db):
    assert "2 releases in the next 30 days" in client.get("/upcoming?days=30").text


def test_stock_page_is_case_insensitive(client, seeded_db):
    t = client.get("/stock/aapl").text
    assert "<h1>AAPL</h1>" in t
    assert "Next earnings" in t and "Earnings day by quarter" in t


def test_stock_page_sections_for_top_performer(client):
    t = client.get("/stock/NVDA").text
    assert "Top performer #" in t


def test_unknown_stock_is_404(client):
    assert client.get("/stock/ZZZZ").status_code == 404


@pytest.mark.parametrize("name", list(DOCS))
def test_docs_render_markdown_with_image_paths_rewritten(client, name):
    t = client.get(f"/doc/{name}").text
    assert '<div class="md">' in t
    assert 'src="' not in t.replace('src="/', "").replace('src="http', "")


def test_unknown_doc_is_404(client):
    assert client.get("/doc/secrets").status_code == 404


def test_news_filter(client, seeded_db):
    t = client.get("/news", params={"ticker": "msft"}).text
    assert "1 latest items for MSFT" in t


def test_news_titles_are_escaped(client, seeded_db):
    t = client.get("/news").text
    assert "<script>alert" not in t
    assert "&lt;script&gt;alert" in t


def test_news_ticker_parameter_is_escaped(client):
    payload = '"><script>alert(1)</script>'
    t = client.get("/news", params={"ticker": payload}).text
    assert "<script>alert(1)</script>" not in t


def test_static_files(client):
    assert client.get("/static/style.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200


def test_result_images_are_served(client):
    r = client.get("/files/top_performers/top30_last10y.png")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"


@pytest.mark.parametrize("path", ["/files/../webapp/main.py", "/files/%2e%2e/webapp/main.py",
                                  "/static/../main.py"])
def test_no_path_traversal(client, path):
    r = client.get(path)
    assert r.status_code == 404 or "import" not in r.text


def test_health(client):
    assert client.get("/health").json() == {"ok": True}
