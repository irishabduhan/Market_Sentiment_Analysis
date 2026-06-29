"""Manual verification script for testing data ingestion pipelines."""

import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.ingestion.news_aggregator import NewsAggregator  # noqa: E402
from src.ingestion.stock_downloader import StockDownloader  # noqa: E402
from src.processing.sentiment_scorer import FinBERTSentimentScorer  # noqa: E402
from src.storage.db_manager import DatabaseManager  # noqa: E402
from src.analytics.correlation_analyzer import CorrelationAnalyzer  # noqa: E402

# Setup simple console logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def main() -> None:
    """Runs manual download validation for stocks and news."""
    logger.info("=== Starting Data Ingestion Verification ===")

    # Load centralized configuration
    config = load_config()
    db_path = config.get("db_path", "data/verify_sentiment.db")
    tickers = config.get("tickers", ["AAPL", "^NSEI"])
    start_date = config.get("start_date", "2026-01-01")
    end_date = config.get("end_date", "2026-06-28")
    news_limit = config.get("news_limit_per_day", 5)

    nifty_ticker = tickers[1] if len(tickers) > 1 else "^NSEI"
    global_ticker = tickers[0] if len(tickers) > 0 else "AAPL"

    downloader = StockDownloader()
    aggregator = NewsAggregator()
    db_manager = DatabaseManager(db_path)

    # 1. Verify Stock Price Downloading and DB Persistence
    try:
        logger.info(f"Downloading prices for Nifty 50 ({nifty_ticker})...")
        nifty_df = downloader.fetch_history(nifty_ticker, start_date, end_date)

        logger.info("Saving Nifty 50 prices to database...")
        db_manager.save_prices(nifty_ticker, nifty_df)

        logger.info(f"Downloading prices for Apple ({global_ticker})...")
        aapl_df = downloader.fetch_history(global_ticker, start_date, end_date)

        logger.info("Saving Apple prices to database...")
        db_manager.save_prices(global_ticker, aapl_df)

        logger.info("Retrieving Nifty 50 prices from database to verify...")
        stored_df = db_manager.get_prices(nifty_ticker, start_date, end_date)

        print(f"\n--- {nifty_ticker} Stored Price DataFrame (Head) ---")
        print(stored_df.head(10).to_string(index=False))
        print("------------------------------------------\n")
    except Exception as e:
        logger.error(f"Stock price download or DB save failed: {str(e)}")

    # 2. Verify News Aggregation, Sentiment Scoring, and DB Persistence
    try:
        logger.info(f"Aggregating headlines for {global_ticker}...")
        news = aggregator.fetch_ticker_news(global_ticker, limit=news_limit)

        logger.info("Initializing Sentiment Scorer (this may take a moment)...")
        scorer = FinBERTSentimentScorer()

        logger.info("Analyzing sentiments...")
        news_with_sentiment = scorer.analyze_news(news)

        logger.info("Saving AAPL sentiments to database...")
        db_manager.save_news_sentiment(global_ticker, news_with_sentiment)

        logger.info("Retrieving AAPL sentiments from database to verify...")
        stored_news = db_manager.get_news_sentiment(global_ticker, start_date, end_date)

        print(f"\n--- {global_ticker} Stored News Headlines with Sentiment ---")
        for idx, article in enumerate(stored_news, 1):
            s = article["sentiment"]
            print(f"{idx}. [{article['published_at']}] {article['title']}")
            print(
                f"   Sentiment Score: {s['score']:.2f} "
                f"(Pos: {s['positive']:.2f}, "
                f"Neg: {s['negative']:.2f}, "
                f"Neu: {s['neutral']:.2f})"
            )
            print(f"   URL: {article['link']}\n")
        print("----------------------------------------\n")
    except Exception as e:
        logger.error(f"News aggregation, scoring, or DB save failed: {str(e)}")

    # 3. Verify Correlation Analysis
    try:
        logger.info(f"Running correlation analysis for {global_ticker}...")
        analyzer = CorrelationAnalyzer(db_manager)
        metrics = analyzer.compute_correlation(global_ticker, start_date, end_date)

        print(f"\n--- {global_ticker} Correlation Metrics ---")
        print(f"Total Trading Days: {metrics['total_data_days']}")
        print(f"Days with News Sentiment: {metrics['merged_news_days']}")
        print(
            f"Pearson Correlation (T+1 day Return): {metrics['pearson_t_plus_1']:.4f}"
        )
        print(
            f"Pearson Correlation (T+5 day Return): {metrics['pearson_t_plus_5']:.4f}"
        )
        print("----------------------------------------\n")
    except Exception as e:
        logger.error(f"Correlation analysis failed: {str(e)}")

    # Clean up DB connection
    db_manager.close()
    logger.info(
        "=== Ingestion, Processing, DB, and Analytics Verification Completed ==="
    )


if __name__ == "__main__":
    main()
