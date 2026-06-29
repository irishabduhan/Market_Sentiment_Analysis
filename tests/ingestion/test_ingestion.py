"""Unit tests for the Data Ingestion Module."""

from unittest.mock import MagicMock, patch
import pytest
from src.ingestion.news_aggregator import NewsAggregator
from src.ingestion.stock_downloader import StockDownloader

# Mock XML content for RSS testing
MOCK_RSS_XML = """<?xml version="1.0" encoding="utf-8"?>
<rss version="2.0">
  <channel>
    <title>Google News Search</title>
    <item>
      <title>Microsoft beats quarterly forecasts - Reuters</title>
      <link>https://example.com/msft-news</link>
      <pubDate>Mon, 23 Jun 2025 15:30:00 GMT</pubDate>
      <source url="https://reuters.com">Reuters</source>
    </item>
    <item>
      <title>Tech sector sees sudden correction</title>
      <link>https://example.com/tech-correction</link>
      <pubDate>Tue, 24 Jun 2025 10:15:00 GMT</pubDate>
      <source url="https://bloomberg.com">Bloomberg</source>
    </item>
  </channel>
</rss>
"""


def test_stock_downloader_success() -> None:
    """Verifies successful historical price fetching and data structuring."""
    downloader = StockDownloader()
    # Fetch AAPL stock (exclusive end date, returns 2 days of data)
    df = downloader.fetch_history("AAPL", "2024-01-02", "2024-01-04")

    assert not df.empty
    assert list(df.columns) == [
        "date",
        "open",
        "high",
        "low",
        "close",
        "volume",
    ]
    assert len(df) == 2


def test_stock_downloader_invalid_ticker() -> None:
    """Verifies that download of an invalid ticker symbol throws ValueError."""
    downloader = StockDownloader()
    with pytest.raises(ValueError):
        downloader.fetch_history(
            "INVALID_TICKER_SYMBOL_12345", "2024-01-02", "2024-01-04"
        )


@patch("requests.get")
def test_fetch_ticker_news(mock_get: MagicMock) -> None:
    """Tests RSS parsing logic and source clean-up using mocked requests response."""
    # Set up mock response
    mock_resp = MagicMock()
    mock_resp.content = MOCK_RSS_XML.encode("utf-8")
    mock_resp.raise_for_status = MagicMock()
    mock_get.return_value = mock_resp

    aggregator = NewsAggregator()
    articles = aggregator.fetch_ticker_news("MSFT", limit=5)

    assert len(articles) == 2

    # First article checks (cleaning of source suffix "- Reuters")
    assert articles[0]["title"] == "Microsoft beats quarterly forecasts"
    assert articles[0]["source"] == "Reuters"
    assert articles[0]["link"] == "https://example.com/msft-news"
    assert articles[0]["published_at"] == "2025-06-23T15:30:00"

    # Second article checks (no suffix matching source name)
    assert articles[1]["title"] == "Tech sector sees sudden correction"
    assert articles[1]["source"] == "Bloomberg"
    assert articles[1]["link"] == "https://example.com/tech-correction"
    assert articles[1]["published_at"] == "2025-06-24T10:15:00"


@patch("requests.get")
def test_fetch_ticker_news_date_range(mock_get: MagicMock) -> None:
    """Verifies that start_date and end_date are correctly appended to search query."""
    mock_resp = MagicMock()
    mock_resp.content = MOCK_RSS_XML.encode("utf-8")
    mock_resp.raise_for_status = MagicMock()
    mock_get.return_value = mock_resp

    aggregator = NewsAggregator()
    aggregator.fetch_ticker_news(
        "AAPL", limit=5, start_date="2024-01-01", end_date="2024-01-02"
    )

    # Verify requests.get was called with the correct formatted query url
    args, kwargs = mock_get.call_args
    called_url = args[0]
    # AAPL+news+after%3A2024-01-01+before%3A2024-01-02
    assert "after%3A2024-01-01" in called_url
    assert "before%3A2024-01-02" in called_url


def test_resolve_search_term() -> None:
    """Verifies that ticker symbols resolve to correct keywords."""
    aggregator = NewsAggregator()
    # Commodity futures mapping
    assert aggregator._resolve_search_term("GC=F") == "gold price"
    assert aggregator._resolve_search_term("CL=F") == "crude oil price"
    # Indices mapping
    assert aggregator._resolve_search_term("^NSEI") == "Nifty 50"
    # Stocks fallback (remove suffixes)
    assert aggregator._resolve_search_term("RELIANCE.NS") == "RELIANCE"
    assert aggregator._resolve_search_term("AAPL") == "AAPL"
