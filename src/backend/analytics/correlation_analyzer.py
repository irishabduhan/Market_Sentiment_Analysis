import logging
from typing import Any, Dict

import numpy as np
import pandas as pd

from src.backend.database.db_manager import DatabaseManager

logger = logging.getLogger(__name__)


class CorrelationAnalyzer:
    """
    Analyzes and calculates correlation metrics between historical news sentiment
    and future stock returns.
    """

    def __init__(self, db_manager: DatabaseManager) -> None:
        """
        Initializes the CorrelationAnalyzer.

        Args:
            db_manager (DatabaseManager): Persisted DatabaseManager instance.
        """
        self.db_manager = db_manager

    def compute_correlation(
        self, ticker: str, start_date: str, end_date: str
    ) -> Dict[str, Any]:
        """
        Calculates correlation between daily aggregated news sentiment and stock
        returns over T+1 and T+5 days.

        Args:
            ticker (str): The stock ticker symbol.
            start_date (str): 'YYYY-MM-DD'
            end_date (str): 'YYYY-MM-DD'

        Returns:
            Dict[str, Any]: Correlation summary metrics.
        """
        logger.info(f"Loading data for correlation analysis ({ticker})...")

        # 1. Load Prices
        price_df = self.db_manager.get_prices(ticker, start_date, end_date)
        if price_df.empty:
            logger.warning(f"No price records found for {ticker}.")
            return self._empty_result(ticker, start_date, end_date)

        # 2. Load News Sentiment
        news_list = self.db_manager.get_news_sentiment(ticker, start_date, end_date)
        if not news_list:
            logger.warning(f"No news sentiment records found for {ticker}.")
            return self._empty_result(ticker, start_date, end_date)

        # 3. Aggregate news sentiments by date
        sentiment_records = []
        for article in news_list:
            pub_date = article["published_at"]
            if len(pub_date) > 10:
                pub_date = pub_date[:10]  # Get 'YYYY-MM-DD'
            sentiment_records.append(
                {"date": pub_date, "score": article["sentiment"]["score"]}
            )

        news_df = pd.DataFrame(sentiment_records)
        # Calculate daily average sentiment
        daily_sentiment = (
            news_df.groupby("date")["score"]
            .agg(mean_score="mean", article_count="count")
            .reset_index()
        )

        # 4. Compute future returns on full price DataFrame
        # T+1 return: Close of next day vs Close of today
        # shift(-1) shifts the close price column upwards (into the past)
        # so Close[T+1] is aligned with row T.
        price_df["close_t_plus_1"] = price_df["close"].shift(-1)
        price_df["t_plus_1_return"] = (
            price_df["close_t_plus_1"] - price_df["close"]
        ) / price_df["close"]

        # T+5 return: Close of 5 days later vs Close of today
        price_df["close_t_plus_5"] = price_df["close"].shift(-5)
        price_df["t_plus_5_return"] = (
            price_df["close_t_plus_5"] - price_df["close"]
        ) / price_df["close"]

        # 5. Merge prices (with returns) and sentiment DataFrames
        # Ensure date columns are strings
        price_df["date"] = price_df["date"].astype(str)
        daily_sentiment["date"] = daily_sentiment["date"].astype(str)

        merged_df = pd.merge(price_df, daily_sentiment, on="date", how="left")

        # Fill missing sentiments with 0 (neutral) or drop them
        # We ignore days with no news to ensure clean correlation
        merged_df = merged_df.dropna(subset=["mean_score"])

        if len(merged_df) < 2:
            logger.warning(
                f"Insufficient data points ({len(merged_df)}) after merging."
            )
            return self._empty_result(ticker, start_date, end_date)

        # Drop the last rows where returns are NaN (due to shift at the end of prices)
        df_t1 = merged_df.dropna(subset=["t_plus_1_return"])
        df_t5 = merged_df.dropna(subset=["t_plus_5_return"])

        # 6. Calculate Pearson correlation coefficients
        corr_t1 = 0.0
        if len(df_t1) >= 2:
            corr_t1 = float(
                df_t1["mean_score"].corr(df_t1["t_plus_1_return"], method="pearson")
            )

        corr_t5 = 0.0
        if len(df_t5) >= 2:
            corr_t5 = float(
                df_t5["mean_score"].corr(df_t5["t_plus_5_return"], method="pearson")
            )

        # Handle NaN correlation coefficients (e.g. if sentiment score variance is 0)
        if np.isnan(corr_t1):
            corr_t1 = 0.0
        if np.isnan(corr_t5):
            corr_t5 = 0.0

        logger.info(
            f"Correlation computed successfully for {ticker}. "
            f"Data points: {len(merged_df)}, "
            f"T+1 Corr: {corr_t1:.4f}, T+5 Corr: {corr_t5:.4f}"
        )

        return {
            "ticker": ticker,
            "start_date": start_date,
            "end_date": end_date,
            "total_data_days": len(price_df),
            "merged_news_days": len(merged_df),
            "pearson_t_plus_1": corr_t1,
            "pearson_t_plus_5": corr_t5,
        }

    def _empty_result(
        self, ticker: str, start_date: str, end_date: str
    ) -> Dict[str, Any]:
        """Returns an empty result structure."""
        return {
            "ticker": ticker,
            "start_date": start_date,
            "end_date": end_date,
            "total_data_days": 0,
            "merged_news_days": 0,
            "pearson_t_plus_1": 0.0,
            "pearson_t_plus_5": 0.0,
        }
