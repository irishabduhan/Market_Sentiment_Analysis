from unittest.mock import MagicMock
import pandas as pd
import pytest
from src.analytics.correlation_analyzer import CorrelationAnalyzer
from src.storage.db_manager import DatabaseManager

# Helper to build minimal article dicts compatible with SentimentAggregator


def _article(pub_date: str, score: float, url: str = "http://x") -> dict:
    return {
        "link": url,
        "published_at": pub_date,
        "title": "Company reports quarterly earnings",
        "source": "Test",
        "sentiment": {
            "score": score,
            "positive": max(0.0, score),
            "negative": max(0.0, -score),
            "neutral": 0.0,
        },
    }


@pytest.fixture
def mock_db_manager():
    return MagicMock(spec=DatabaseManager)


def test_compute_correlation_success(mock_db_manager):
    # Set up dummy price data for 6 days (needed for T+5 return shift)
    # T+5 return of Day 1: Close[Day 6] vs Close[Day 1]
    prices = pd.DataFrame(
        [
            {
                "date": "2024-01-01",
                "close": 100.0,
                "open": 100.0,
                "high": 100.0,
                "low": 100.0,
                "volume": 1000,
            },
            {
                "date": "2024-01-02",
                "close": 110.0,
                "open": 100.0,
                "high": 100.0,
                "low": 100.0,
                "volume": 1000,
            },
            {
                "date": "2024-01-03",
                "close": 100.0,
                "open": 100.0,
                "high": 100.0,
                "low": 100.0,
                "volume": 1000,
            },
            {
                "date": "2024-01-04",
                "close": 105.0,
                "open": 100.0,
                "high": 100.0,
                "low": 100.0,
                "volume": 1000,
            },
            {
                "date": "2024-01-05",
                "close": 110.0,
                "open": 100.0,
                "high": 100.0,
                "low": 100.0,
                "volume": 1000,
            },
            {
                "date": "2024-01-06",
                "close": 120.0,
                "open": 100.0,
                "high": 100.0,
                "low": 100.0,
                "volume": 1000,
            },
        ]
    )
    mock_db_manager.get_prices.return_value = prices

    # News: positive sentiment on Day 1, negative sentiment on Day 2
    news = [
        _article("2024-01-01T08:00:00", 0.8, "http://1"),
        _article("2024-01-01T12:00:00", 0.4, "http://2"),  # Mean Day 1: 0.6
        _article("2024-01-02T09:00:00", -0.6, "http://3"),  # Mean Day 2: -0.6
    ]
    mock_db_manager.get_news_sentiment.return_value = news

    analyzer = CorrelationAnalyzer(mock_db_manager)
    results = analyzer.compute_correlation("AAPL", "2024-01-01", "2024-01-06")

    # Assert correct execution
    assert results["ticker"] == "AAPL"
    assert results["total_data_days"] == 6
    assert results["merged_news_days"] == 2  # Only 2 days have news

    # Plain mean Pearson — Day 1 mean=0.6 → T+1 return=+10 %;
    # Day 2 mean=-0.6 → T+1 return=-9.09 %  ⇒ positive correlation ≈ 1.0
    assert results["pearson_t_plus_1"] == pytest.approx(1.0)

    # T+5: only 1 valid data point (Day 2's T+5 close doesn't exist)
    assert results["pearson_t_plus_5"] == pytest.approx(0.0)

    # Enriched weighted keys must be present
    assert "pearson_weighted_t_plus_1" in results
    assert "pearson_weighted_t_plus_5" in results
    assert isinstance(results["pearson_weighted_t_plus_1"], float)

    # EMA keys must be present
    assert "pearson_ema3_t_plus_1" in results
    assert "pearson_ema7_t_plus_1" in results
    assert isinstance(results["pearson_ema3_t_plus_1"], float)

    # daily_sentiment list must be present and represent the full price timeline
    assert "daily_sentiment" in results
    assert len(results["daily_sentiment"]) == 6
    # Each record should carry enriched and EMA columns
    record = results["daily_sentiment"][0]
    assert "weighted_score" in record
    assert "weighted_ema_3" in record
    assert "weighted_ema_7" in record
    assert "dispersion" in record
    assert "dominant_topic" in record


def test_compute_correlation_no_prices(mock_db_manager):
    mock_db_manager.get_prices.return_value = pd.DataFrame()
    mock_db_manager.get_news_sentiment.return_value = [
        _article("2024-01-01T08:00:00", 0.5)
    ]

    analyzer = CorrelationAnalyzer(mock_db_manager)
    results = analyzer.compute_correlation("AAPL", "2024-01-01", "2024-01-06")

    assert results["merged_news_days"] == 0
    assert results["pearson_t_plus_1"] == 0.0
    assert results["pearson_weighted_t_plus_1"] == 0.0
    assert results["pearson_ema3_t_plus_1"] == 0.0


def test_compute_correlation_no_news(mock_db_manager):
    prices = pd.DataFrame([{"date": "2024-01-01", "close": 100.0}])
    mock_db_manager.get_prices.return_value = prices
    mock_db_manager.get_news_sentiment.return_value = []

    analyzer = CorrelationAnalyzer(mock_db_manager)
    results = analyzer.compute_correlation("AAPL", "2024-01-01", "2024-01-06")

    assert results["merged_news_days"] == 0
    assert results["pearson_t_plus_1"] == 0.0
