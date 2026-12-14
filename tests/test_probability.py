"""The beat-probability model (webapp/probability.py)."""
import pandas as pd
import pytest

from webapp import probability


@pytest.mark.parametrize("month, season", [
    (1, "Q4"), (2, "Q4"), (3, "Q4"), (4, "Q1"), (5, "Q1"), (6, "Q1"),
    (7, "Q2"), (8, "Q2"), (9, "Q2"), (10, "Q3"), (11, "Q3"), (12, "Q3")])
def test_season_of_maps_release_month_to_reporting_season(month, season):
    assert probability.season_of(f"2026-{month:02d}-15") == season
    assert probability.season_of(pd.Timestamp(2025, month, 1)) == season


def test_model_metadata_is_sane():
    _, _, meta = probability.model()
    assert meta["releases"] > 5000
    assert meta["stocks"] > 200
    assert 0.45 < meta["market_rate"] < 0.55
    # stocks and quarters differ only a little, which is why estimates stay near 50%
    assert 0 < meta["spread_stock"] < 0.10
    assert 0 < meta["spread_quarter"] < 0.10
    assert set(meta["base_by_quarter"]) == set(probability.QS)


def test_model_is_cached():
    assert probability.model() is probability.model()


def test_every_cell_probability_is_shrunk_toward_half():
    _, cell, _ = probability.model()
    assert cell.prob_beat.between(0.40, 0.60).all()
    assert (cell.prob_low <= cell.prob_beat).all()
    assert (cell.prob_beat <= cell.prob_high).all()
    assert cell.evidence.isin(["Leans beat", "Leans lag", "Weak lean beat", "Weak lean lag",
                               "No clear edge"]).all()


def test_known_tickers():
    known = probability.known_tickers()
    assert {"AAPL", "MSFT", "NVDA", "KO"} <= known
    assert "ZZZZ" not in known


def test_for_release_returns_the_quarter_of_the_date():
    r = probability.for_release("AAPL", "2027-01-29")
    assert r["quarter"] == "Q4"
    assert 0 <= r["prob_low"] <= r["prob_beat"] <= r["prob_high"] <= 1
    assert 0 <= r["beat_rate_quarter"] <= 1 and 0 <= r["beat_rate_all"] <= 1
    assert r["releases_all"] >= r["releases_quarter"] > 0
    assert r["typical_move_quarter"] > 0 and r["typical_move_all"] > 0
    assert isinstance(r["evidence"], str)


def test_for_release_unknown_ticker_is_none():
    assert probability.for_release("ZZZZ", "2027-01-29") is None


def test_stock_table_has_four_quarters():
    t = probability.stock_table("MSFT")
    assert list(t.Q) == probability.QS
    assert {"n", "beat_rate", "prob_beat", "evidence", "typical_move"} <= set(t.columns)


def test_stock_table_unknown_ticker_is_empty():
    assert probability.stock_table("ZZZZ").empty
