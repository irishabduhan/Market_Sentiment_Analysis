"""Module for aggregating financial news from RSS feeds."""

import email.utils
import logging
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime
from typing import Any, Dict, List, Optional
import requests

# Configure logger
logger = logging.getLogger(__name__)


class NewsAggregator:
    """A service module to aggregate financial news articles via RSS feeds."""

    def __init__(self) -> None:
        """Initializes the NewsAggregator."""
        self.headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/114.0.0.0 Safari/537.36"
            )
        }

    def _resolve_search_term(self, ticker: str) -> str:
        """Resolves a Yahoo Finance ticker to an optimized news search term."""
        ticker_upper = ticker.upper()
        mapping = {
            "GC=F": "gold price",
            "SI=F": "silver price",
            "CL=F": "crude oil price",
            "BZ=F": "brent crude price",
            "NG=F": "natural gas price",
            "HG=F": "copper price",
            "PL=F": "platinum price",
            "^NSEI": "Nifty 50",
            "^BSESN": "Sensex",
            "^GSPC": "S&P 500",
            "^DJI": "Dow Jones",
            "^IXIC": "Nasdaq",
        }
        if ticker_upper in mapping:
            return mapping[ticker_upper]

        # Strip exchange suffix for cleaner stock searches
        if ticker_upper.endswith(".NS") or ticker_upper.endswith(".BO"):
            return ticker_upper.split(".")[0]
        return ticker_upper

    def fetch_ticker_news(
        self,
        ticker: str,
        limit: int = 20,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Fetches financial news articles for a ticker symbol from Google News RSS.

        Args:
            ticker: The ticker symbol (e.g., 'AAPL', 'RELIANCE.NS', 'GC=F').
            limit: Maximum number of articles to return.
            start_date: Optional start date in 'YYYY-MM-DD' format.
            end_date: Optional end date in 'YYYY-MM-DD' format.

        Returns:
            A list of news articles.
        """
        logger.info(
            f"Aggregating news for ticker: '{ticker}' (limit={limit}, "
            f"start={start_date}, end={end_date})"
        )
        # Build search query using resolved search term
        search_term = self._resolve_search_term(ticker)
        query_str = f"{search_term} news"
        if start_date and end_date:
            query_str += f" after:{start_date} before:{end_date}"

        query = urllib.parse.quote(query_str)
        url = f"https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"

        try:
            response = requests.get(url, headers=self.headers, timeout=15)
            response.raise_for_status()

            # Parse XML feed
            root = ET.fromstring(response.content)
            items = root.findall(".//item")

            articles: List[Dict[str, Any]] = []
            for item in items[:limit]:
                title_elem = item.find("title")
                link_elem = item.find("link")
                pub_date_elem = item.find("pubDate")
                source_elem = item.find("source")

                title = (title_elem.text or "") if title_elem is not None else ""
                link = (link_elem.text or "") if link_elem is not None else ""
                pub_date_raw = (
                    (pub_date_elem.text or "") if pub_date_elem is not None else ""
                )
                source = (
                    (source_elem.text or "Unknown")
                    if source_elem is not None
                    else "Unknown"
                )

                # Format date to ISO format
                published_at = self._format_date(pub_date_raw)

                # Clean title if it contains the source name at the end
                cleaned_title = self._clean_title(title, source)

                articles.append(
                    {
                        "title": cleaned_title,
                        "link": link,
                        "published_at": published_at,
                        "source": source,
                    }
                )

            return articles

        except Exception as e:
            logger.error(
                f"Failed to fetch news for {ticker}: {str(e)}",
                exc_info=True,
            )
            # Return empty list on failure rather than crashing whole pipeline
            return []

    def _format_date(self, raw_date: str) -> str:
        """Converts RFC 2822 date from RSS to ISO 8601 string."""
        if not raw_date:
            return datetime.now().replace(microsecond=0).isoformat()
        try:
            dt = email.utils.parsedate_to_datetime(raw_date)
            return dt.replace(tzinfo=None).replace(microsecond=0).isoformat()
        except Exception:
            return datetime.now().replace(microsecond=0).isoformat()

    def _clean_title(self, title: str, source: str) -> str:
        """Cleans source suffix from the news title (e.g.

        'AAPL beats earnings - Reuters' -> 'AAPL beats earnings').
        """
        if not title:
            return ""
        suffix = f" - {source}"
        if title.endswith(suffix):
            return title[: -len(suffix)].strip()
        # Fallback for case-insensitive or slight variations
        last_dash_idx = title.rfind(" - ")
        if last_dash_idx != -1 and len(title) - last_dash_idx < len(source) + 10:
            return title[:last_dash_idx].strip()
        return title
