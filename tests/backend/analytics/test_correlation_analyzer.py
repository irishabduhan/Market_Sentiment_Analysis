from unittest.mock import MagicMock
import pandas as pd
import pytest
from src.backend.analytics.correlation_analyzer import CorrelationAnalyzer
from src.backend.database.db_manager import DatabaseManager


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
        {
            "link": "http://1",
            "published_at": "2024-01-01T08:00:00",
            "sentiment": {"score": 0.8},
        },
        {
            "link": "http://2",
            "published_at": "2024-01-01T12:00:00",
            "sentiment": {"score": 0.4},  # Mean score Day 1: 0.6
        },
        {
            "link": "http://3",
            "published_at": "2024-01-02T09:00:00",
            "sentiment": {"score": -0.6},  # Mean score Day 2: -0.6
        },
    ]
    mock_db_manager.get_news_sentiment.return_value = news

    analyzer = CorrelationAnalyzer(mock_db_manager)
    results = analyzer.compute_correlation("AAPL", "2024-01-01", "2024-01-06")

    # Assert correct execution
    assert results["ticker"] == "AAPL"
    assert results["total_data_days"] == 6
    assert results["merged_news_days"] == 2  # Only Day 1 and Day 2 have news

    # Verify return computation:
    # Day 1 close: 100.0, Day 2 close: 110.0 =>
    # T+1 return = (110 - 100) / 100 = 0.1 (10%)
    # Day 2 close: 110.0, Day 3 close: 100.0 =>
    # T+1 return = (100 - 110) / 110 = -0.0909 (-9.09%)
    # Day 1 mean sentiment: 0.6 (positive) -> T+1 return: 0.1
    # Day 2 mean sentiment: -0.6 (negative) -> T+1 return: -0.0909
    # This should be a strong positive correlation (+1.0)
    assert results["pearson_t_plus_1"] == pytest.approx(1.0)

    # T+5 return:
    # Day 1 close: 100.0, Day 6 close: 120.0 => T+5 return = (120 - 100)/100 = 0.2
    # Day 2 close: 110.0, Day 7 close: None (Day 7 prices don't exist)
    # Since only 1 data point (Day 1) has a valid T+5 return,
    # Pearson corr will be NaN/0.0
    assert results["pearson_t_plus_5"] == pytest.approx(0.0)


def test_compute_correlation_no_prices(mock_db_manager):
    mock_db_manager.get_prices.return_value = pd.DataFrame()
    mock_db_manager.get_news_sentiment.return_value = [{"sentiment": {"score": 0.5}}]

    analyzer = CorrelationAnalyzer(mock_db_manager)
    results = analyzer.compute_correlation("AAPL", "2024-01-01", "2024-01-06")

    assert results["merged_news_days"] == 0
    assert results["pearson_t_plus_1"] == 0.0


def test_compute_correlation_no_news(mock_db_manager):
    prices = pd.DataFrame([{"date": "2024-01-01", "close": 100.0}])
    mock_db_manager.get_prices.return_value = prices
    mock_db_manager.get_news_sentiment.return_value = []

    analyzer = CorrelationAnalyzer(mock_db_manager)
    results = analyzer.compute_correlation("AAPL", "2024-01-01", "2024-01-06")

    assert results["merged_news_days"] == 0
    assert results["pearson_t_plus_1"] == 0.0
