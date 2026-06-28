import pandas as pd
import pytest
from src.backend.database.db_manager import DatabaseManager


@pytest.fixture
def db_manager():
    # Use in-memory SQLite DB for testing
    return DatabaseManager(db_path=":memory:")


def test_db_initialization(db_manager):
    # Verify tables exist
    with db_manager._get_connection() as conn:
        cursor = conn.cursor()

        # Check prices table
        cursor.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='prices'"
        )
        assert cursor.fetchone() is not None

        # Check news_sentiment table
        cursor.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type='table' AND name='news_sentiment'"
        )
        assert cursor.fetchone() is not None


def test_save_and_get_prices(db_manager):
    df = pd.DataFrame(
        [
            {
                "date": "2024-01-01",
                "open": 100.0,
                "high": 105.0,
                "low": 98.0,
                "close": 102.0,
                "volume": 10000,
            },
            {
                "date": "2024-01-02 00:00:00",  # Test datetime string normalization
                "open": 102.0,
                "high": 103.0,
                "low": 101.0,
                "close": 102.5,
                "volume": 8000,
            },
        ]
    )

    db_manager.save_prices("AAPL", df)

    # Retrieve
    retrieved = db_manager.get_prices("AAPL", "2024-01-01", "2024-01-03")

    assert len(retrieved) == 2
    assert retrieved.iloc[0]["date"] == "2024-01-01"
    assert retrieved.iloc[1]["date"] == "2024-01-02"  # Normalization works
    assert retrieved.iloc[0]["close"] == 102.0
    assert retrieved.iloc[1]["volume"] == 8000


def test_save_prices_upsert(db_manager):
    df_initial = pd.DataFrame(
        [
            {
                "date": "2024-01-01",
                "open": 100.0,
                "high": 105.0,
                "low": 98.0,
                "close": 102.0,
                "volume": 10000,
            }
        ]
    )

    df_updated = pd.DataFrame(
        [
            {
                "date": "2024-01-01",
                "open": 100.0,
                "high": 106.0,  # updated high
                "low": 97.0,  # updated low
                "close": 104.0,  # updated close
                "volume": 12000,  # updated volume
            }
        ]
    )

    db_manager.save_prices("AAPL", df_initial)
    db_manager.save_prices("AAPL", df_updated)

    retrieved = db_manager.get_prices("AAPL", "2024-01-01", "2024-01-01")
    assert len(retrieved) == 1
    assert retrieved.iloc[0]["close"] == 104.0
    assert retrieved.iloc[0]["high"] == 106.0
    assert retrieved.iloc[0]["volume"] == 12000


def test_save_and_get_news_sentiment(db_manager):
    articles = [
        {
            "link": "https://example.com/art1",
            "published_at": "2024-01-01T10:00:00",
            "title": "Good News",
            "source": "Reuters",
            "sentiment": {
                "score": 0.5,
                "positive": 0.6,
                "negative": 0.1,
                "neutral": 0.3,
            },
        },
        {
            "link": "https://example.com/art2",
            "published_at": "2024-01-02T12:00:00",
            "title": "Bad News",
            "source": "Bloomberg",
            "sentiment": {
                "score": -0.8,
                "positive": 0.0,
                "negative": 0.8,
                "neutral": 0.2,
            },
        },
    ]

    db_manager.save_news_sentiment("MSFT", articles)

    retrieved = db_manager.get_news_sentiment("MSFT", "2024-01-01", "2024-01-03")

    assert len(retrieved) == 2
    assert retrieved[0]["link"] == "https://example.com/art1"
    assert retrieved[1]["sentiment"]["score"] == -0.8
    assert retrieved[0]["sentiment"]["positive"] == 0.6


def test_save_news_sentiment_upsert(db_manager):
    articles_initial = [
        {
            "link": "https://example.com/art1",
            "published_at": "2024-01-01T10:00:00",
            "title": "Good News",
            "source": "Reuters",
            "sentiment": {
                "score": 0.5,
                "positive": 0.6,
                "negative": 0.1,
                "neutral": 0.3,
            },
        }
    ]

    articles_updated = [
        {
            "link": "https://example.com/art1",
            "published_at": "2024-01-01T10:00:00",
            "title": "Good News",
            "source": "Reuters",
            "sentiment": {
                "score": 0.8,  # updated score
                "positive": 0.9,  # updated pos
                "negative": 0.1,
                "neutral": 0.0,
            },
        }
    ]

    db_manager.save_news_sentiment("MSFT", articles_initial)
    db_manager.save_news_sentiment("MSFT", articles_updated)

    retrieved = db_manager.get_news_sentiment("MSFT", "2024-01-01", "2024-01-02")
    assert len(retrieved) == 1
    assert retrieved[0]["sentiment"]["score"] == 0.8
    assert retrieved[0]["sentiment"]["neutral"] == 0.0
