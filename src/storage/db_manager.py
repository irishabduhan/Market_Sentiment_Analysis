import logging
import sqlite3
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

logger = logging.getLogger(__name__)


class DatabaseManager:
    """
    Manages SQLite connections and table operations for storing market prices
    and sentiment analysis scores.
    """

    def __init__(self, db_path: str = "data/market_sentiment.db") -> None:
        """
        Initializes the DatabaseManager and creates the schema if it doesn't exist.

        Args:
            db_path (str): File path to the SQLite database.
                           Use ':memory:' for in-memory DB during testing.
        """
        self.db_path = db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        # Enable returning dict-like row factories for select queries
        self._conn.row_factory = sqlite3.Row
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        """Returns the persisted sqlite3 connection."""
        return self._conn

    def close(self) -> None:
        """Closes the database connection."""
        self._conn.close()

    def _init_db(self) -> None:
        """Creates tables if they do not exist."""
        logger.info(f"Initializing database at: {self.db_path}")
        with self._get_connection() as conn:
            # Table: prices
            conn.execute("""
                CREATE TABLE IF NOT EXISTS prices (
                    ticker TEXT NOT NULL,
                    date TEXT NOT NULL,
                    open REAL,
                    high REAL,
                    low REAL,
                    close REAL,
                    volume INTEGER,
                    PRIMARY KEY (ticker, date)
                )
                """)

            # Table: news_sentiment
            conn.execute("""
                CREATE TABLE IF NOT EXISTS news_sentiment (
                    url TEXT NOT NULL PRIMARY KEY,
                    ticker TEXT NOT NULL,
                    published_at TEXT NOT NULL,
                    title TEXT NOT NULL,
                    source TEXT,
                    score REAL,
                    positive REAL,
                    negative REAL,
                    neutral REAL
                )
                """)
            conn.commit()

    def save_prices(self, ticker: str, df: pd.DataFrame) -> None:
        """
        Bulk inserts or updates stock price records.

        Args:
            ticker (str): The stock ticker symbol.
            df (pd.DataFrame): DataFrame containing columns:
                                ['date', 'open', 'high', 'low', 'close', 'volume']
        """
        if df.empty:
            logger.warning(f"No price records provided to save for {ticker}.")
            return

        logger.info(f"Saving {len(df)} price records for {ticker}...")
        records = []
        for _, row in df.iterrows():
            # Convert date to string format if it is a Timestamp/Datetime
            date_val = str(row["date"])
            if len(date_val) > 10:  # e.g., '2024-01-01 00:00:00' -> '2024-01-01'
                date_val = date_val[:10]

            records.append(
                (
                    ticker,
                    date_val,
                    float(row["open"]),
                    float(row["high"]),
                    float(row["low"]),
                    float(row["close"]),
                    int(row["volume"]),
                )
            )

        with self._get_connection() as conn:
            conn.executemany(
                """
                INSERT INTO prices (ticker, date, open, high, low, close, volume)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(ticker, date) DO UPDATE SET
                    open=excluded.open,
                    high=excluded.high,
                    low=excluded.low,
                    close=excluded.close,
                    volume=excluded.volume
                """,
                records,
            )
            conn.commit()

    def save_news_sentiment(self, ticker: str, articles: List[Dict[str, Any]]) -> None:
        """
        Bulk inserts or updates news articles along with calculated sentiments.

        Args:
            ticker (str): The stock ticker symbol.
            articles (List[Dict[str, Any]]): List of news dicts. Must contain:
                                             ['link', 'published_at', 'title',
                                              'source', 'sentiment'] keys.
        """
        if not articles:
            logger.warning(f"No news articles provided to save for {ticker}.")
            return

        logger.info(f"Saving {len(articles)} news sentiment records for {ticker}...")
        records = []
        for article in articles:
            url = article.get("link", "")
            if not url:
                continue

            s = article.get(
                "sentiment",
                {"score": 0.0, "positive": 0.0, "negative": 0.0, "neutral": 1.0},
            )
            records.append(
                (
                    url,
                    ticker,
                    article.get("published_at", ""),
                    article.get("title", ""),
                    article.get("source", ""),
                    float(s.get("score", 0.0)),
                    float(s.get("positive", 0.0)),
                    float(s.get("negative", 0.0)),
                    float(s.get("neutral", 0.0)),
                )
            )

        with self._get_connection() as conn:
            conn.executemany(
                """
                INSERT INTO news_sentiment (
                    url, ticker, published_at, title, source,
                    score, positive, negative, neutral
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(url) DO UPDATE SET
                    score=excluded.score,
                    positive=excluded.positive,
                    negative=excluded.negative,
                    neutral=excluded.neutral
                """,
                records,
            )
            conn.commit()

    def get_prices(self, ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
        """
        Retrieves historical price records for a ticker within a date range.

        Args:
            ticker (str): The stock ticker symbol.
            start_date (str): 'YYYY-MM-DD'
            end_date (str): 'YYYY-MM-DD'

        Returns:
            pd.DataFrame: DataFrame containing prices.
        """
        query = """
            SELECT date, open, high, low, close, volume
            FROM prices
            WHERE ticker = ? AND date >= ? AND date <= ?
            ORDER BY date ASC
        """
        with self._get_connection() as conn:
            df = pd.read_sql_query(query, conn, params=(ticker, start_date, end_date))
        return df

    def get_news_sentiment(
        self, ticker: str, start_date: str, end_date: str
    ) -> List[Dict[str, Any]]:
        """
        Retrieves historical news sentiments within a date range.

        Args:
            ticker (str): The stock ticker symbol.
            start_date (str): ISO timestamp or date prefix e.g., '2024-01-01'
            end_date (str): ISO timestamp or date prefix e.g., '2024-01-31'

        Returns:
            List[Dict[str, Any]]: List of dictionary records.
        """
        query = """
            SELECT url as link, published_at, title, source,
                   score, positive, negative, neutral
            FROM news_sentiment
            WHERE ticker = ? AND published_at >= ? AND published_at <= ?
            ORDER BY published_at ASC
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, (ticker, start_date, end_date))
            rows = cursor.fetchall()

        results = []
        for r in rows:
            results.append(
                {
                    "link": r["link"],
                    "published_at": r["published_at"],
                    "title": r["title"],
                    "source": r["source"],
                    "sentiment": {
                        "score": r["score"],
                        "positive": r["positive"],
                        "negative": r["negative"],
                        "neutral": r["neutral"],
                    },
                }
            )
        return results
