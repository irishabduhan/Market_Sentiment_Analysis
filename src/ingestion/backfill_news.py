"""Script to backfill news articles and sentiments for past trading days."""

import argparse
import logging
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

# Ensure root is in system path for imports
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.storage.db_manager import DatabaseManager  # noqa: E402
from src.ingestion.news_aggregator import NewsAggregator  # noqa: E402
from src.processing.sentiment_scorer import FinBERTSentimentScorer  # noqa: E402

# Configure logger
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def backfill(ticker: str, days_to_backfill: int, db_path: str) -> None:
    """
    Backfills news articles for the given ticker for past trading days.

    Args:
        ticker (str): Ticker symbol.
        days_to_backfill (int): Number of historical days to backfill.
        db_path (str): SQLite database path.
    """
    config = load_config()
    news_limit = config.get("news_limit_per_day", 5)

    logger.info(
        f"Starting news backfill for {ticker} "
        f"(Last {days_to_backfill} days) in {db_path}..."
    )

    db_manager = DatabaseManager(db_path=db_path)
    aggregator = NewsAggregator()
    scorer = FinBERTSentimentScorer()

    # Get trading days from prices table
    with db_manager._get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT DISTINCT date FROM prices
            WHERE ticker = ?
            ORDER BY date DESC
            LIMIT ?
            """,
            (ticker, days_to_backfill),
        )
        rows = cursor.fetchall()
        trading_dates = [row[0] for row in rows]

    if not trading_dates:
        logger.error(
            f"No price records found for {ticker} in the database. "
            "Please run verification pipeline to download stock prices first."
        )
        db_manager.close()
        return

    logger.info(f"Found {len(trading_dates)} trading dates to evaluate.")

    # Find already evaluated dates to avoid duplicate API hits
    with db_manager._get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT DISTINCT substr(published_at, 1, 10) as date
            FROM news_sentiment
            WHERE ticker = ?
            """,
            (ticker,),
        )
        rows = cursor.fetchall()
        existing_dates = {row[0] for row in rows}

    logger.info(f"Already have sentiment records for {len(existing_dates)} days.")

    backfilled_count = 0
    # Process dates (oldest first)
    for date_str in reversed(trading_dates):
        if date_str in existing_dates:
            logger.info(f"Skipping {date_str} (already exists in DB).")
            continue

        # Calculate range
        start_dt = datetime.strptime(date_str, "%Y-%m-%d")
        end_dt = start_dt + timedelta(days=1)
        end_date_str = end_dt.strftime("%Y-%m-%d")

        logger.info(
            f"Fetching news for {date_str} (Range: {date_str} to {end_date_str})..."
        )
        # Limit articles per day to avoid API bloat/model latency
        news = aggregator.fetch_ticker_news(
            ticker, limit=news_limit, start_date=date_str, end_date=end_date_str
        )

        if news:
            logger.info(f"Scoring {len(news)} articles for {date_str}...")
            news_with_sentiment = scorer.analyze_news(news)
            db_manager.save_news_sentiment(ticker, news_with_sentiment)
            backfilled_count += 1
        else:
            logger.warning(f"No news articles found for {date_str}.")

        # Politely sleep to avoid rate limiting
        time.sleep(0.5)

    logger.info(
        f"Completed news backfill. Backfilled news for {backfilled_count} new days."
    )
    db_manager.close()


def main() -> None:
    config = load_config()

    parser = argparse.ArgumentParser(
        description="Backfill historical news and sentiments."
    )
    parser.add_argument(
        "--ticker",
        type=str,
        default=config.get("ticker", "AAPL"),
        help=f"Stock ticker (default: {config.get('ticker', 'AAPL')})",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=30,
        help="Number of days to backfill (default: 30)",
    )
    parser.add_argument(
        "--db",
        type=str,
        default=config.get("db_path", "data/verify_sentiment.db"),
        help=(
            "SQLite database file "
            f"(default: {config.get('db_path', 'data/verify_sentiment.db')})"
        ),
    )

    args = parser.parse_args()
    backfill(args.ticker, args.days, args.db)


if __name__ == "__main__":
    main()
