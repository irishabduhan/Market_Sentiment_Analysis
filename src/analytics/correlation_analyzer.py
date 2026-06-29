import logging
from typing import Any, Dict

import numpy as np
import pandas as pd

from src.storage.db_manager import DatabaseManager
from src.analytics.sentiment_aggregator import SentimentAggregator

logger = logging.getLogger(__name__)


class CorrelationAnalyzer:
    """
    Analyzes and calculates correlation metrics between enriched daily news
    sentiment features and future stock returns.

    Uses ``SentimentAggregator`` to produce topic-weighted, asymmetric-bias-
    adjusted, volume-weighted sentiment scores and dispersion figures instead
    of a plain arithmetic mean.
    """

    def __init__(self, db_manager: DatabaseManager) -> None:
        """
        Initializes the CorrelationAnalyzer.

        Args:
            db_manager (DatabaseManager): Persisted DatabaseManager instance.
        """
        self.db_manager = db_manager
        self.aggregator = SentimentAggregator()

    def compute_correlation(
        self, ticker: str, start_date: str, end_date: str
    ) -> Dict[str, Any]:
        """
        Calculates correlation between enriched daily sentiment scores and
        stock returns over T+1 and T+5 days.

        Pearson correlation is computed for both the plain mean score
        (``pearson_t_plus_1`` / ``pearson_t_plus_5``) and the enriched
        weighted score (``pearson_weighted_t_plus_1`` /
        ``pearson_weighted_t_plus_5``) so that callers can compare the
        improvement from the advanced features.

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

        # 3. Aggregate via SentimentAggregator (enriched daily features)
        daily_sentiment = self.aggregator.aggregate_daily(news_list)

        if daily_sentiment.empty:
            return self._empty_result(ticker, start_date, end_date)

        # 4. Compute future returns on full price DataFrame
        price_df["close_t_plus_1"] = price_df["close"].shift(-1)
        price_df["t_plus_1_return"] = (
            price_df["close_t_plus_1"] - price_df["close"]
        ) / price_df["close"]

        price_df["close_t_plus_5"] = price_df["close"].shift(-5)
        price_df["t_plus_5_return"] = (
            price_df["close_t_plus_5"] - price_df["close"]
        ) / price_df["close"]

        # 5. Merge prices (with returns) and enriched daily sentiment
        price_df["date"] = price_df["date"].astype(str)
        daily_sentiment["date"] = daily_sentiment["date"].astype(str)

        # Merge onto the full trading timeline so we can compute continuous EMAs
        merged_df = pd.merge(price_df, daily_sentiment, on="date", how="left")

        # Fill missing values on days with no news with 0.0 (neutral sentiment)
        # to ensure the exponential moving average doesn't decay incorrectly.
        merged_df["mean_score"] = merged_df["mean_score"].fillna(0.0)
        merged_df["weighted_score"] = merged_df["weighted_score"].fillna(0.0)
        merged_df["dispersion"] = merged_df["dispersion"].fillna(0.0)
        merged_df["article_count"] = merged_df["article_count"].fillna(0).astype(int)
        merged_df["volume_weight"] = merged_df["volume_weight"].fillna(0.0)
        merged_df["dominant_topic"] = merged_df["dominant_topic"].fillna(
            "General/Marketing"
        )

        # Calculate 3-day and 7-day EMAs on the daily weighted sentiment scores
        merged_df["weighted_ema_3"] = (
            merged_df["weighted_score"].ewm(span=3, adjust=False).mean()
        )
        merged_df["weighted_ema_7"] = (
            merged_df["weighted_score"].ewm(span=7, adjust=False).mean()
        )

        # Drop rows where we had absolutely no news to get clean correlation metrics
        # (This matches the behavior where correlation is computed only on days
        # with news)
        # Note: we use the original news count to drop no-news days.
        corr_df = merged_df[merged_df["article_count"] > 0]

        if len(corr_df) < 2:
            logger.warning(f"Insufficient data points ({len(corr_df)}) after merging.")
            return self._empty_result(ticker, start_date, end_date)

        df_t1 = corr_df.dropna(subset=["t_plus_1_return"])
        df_t5 = corr_df.dropna(subset=["t_plus_5_return"])

        # 6. Pearson correlations — plain mean score (backwards-compatible)
        corr_t1 = self._safe_corr(df_t1, "mean_score", "t_plus_1_return")
        corr_t5 = self._safe_corr(df_t5, "mean_score", "t_plus_5_return")

        # 7. Pearson correlations — enriched weighted score
        w_corr_t1 = self._safe_corr(df_t1, "weighted_score", "t_plus_1_return")
        w_corr_t5 = self._safe_corr(df_t5, "weighted_score", "t_plus_5_return")

        # 8. Pearson correlations — 3-day and 7-day Sentiment EMAs
        ema3_corr_t1 = self._safe_corr(df_t1, "weighted_ema_3", "t_plus_1_return")
        ema3_corr_t5 = self._safe_corr(df_t5, "weighted_ema_3", "t_plus_5_return")
        ema7_corr_t1 = self._safe_corr(df_t1, "weighted_ema_7", "t_plus_1_return")
        ema7_corr_t5 = self._safe_corr(df_t5, "weighted_ema_7", "t_plus_5_return")

        logger.info(
            f"Correlation computed for {ticker}. "
            f"Data points: {len(corr_df)}, "
            f"T+1 Corr(weighted): {w_corr_t1:.4f}, "
            f"T+1 Corr(EMA3): {ema3_corr_t1:.4f}, "
            f"T+1 Corr(EMA7): {ema7_corr_t1:.4f}"
        )

        return {
            "ticker": ticker,
            "start_date": start_date,
            "end_date": end_date,
            "total_data_days": len(price_df),
            "merged_news_days": len(corr_df),
            # Plain mean correlations
            "pearson_t_plus_1": corr_t1,
            "pearson_t_plus_5": corr_t5,
            # Enriched weighted correlations
            "pearson_weighted_t_plus_1": w_corr_t1,
            "pearson_weighted_t_plus_5": w_corr_t5,
            # EMA correlations
            "pearson_ema3_t_plus_1": ema3_corr_t1,
            "pearson_ema3_t_plus_5": ema3_corr_t5,
            "pearson_ema7_t_plus_1": ema7_corr_t1,
            "pearson_ema7_t_plus_5": ema7_corr_t5,
            # Enriched daily DataFrame for downstream charting
            "daily_sentiment": merged_df[
                [
                    "date",
                    "mean_score",
                    "weighted_score",
                    "weighted_ema_3",
                    "weighted_ema_7",
                    "dispersion",
                    "article_count",
                    "volume_weight",
                    "dominant_topic",
                ]
            ].to_dict(orient="records"),
        }

    # ------------------------------------------------------------------
    def _safe_corr(self, df: pd.DataFrame, col_a: str, col_b: str) -> float:
        """
        Calculates Pearson correlation between two DataFrame columns,
        returning 0.0 for insufficient or constant data.

        Args:
            df: Merged DataFrame slice.
            col_a: First column name.
            col_b: Second column name.

        Returns:
            Pearson correlation coefficient, or 0.0 on failure.
        """
        if len(df) < 2 or col_a not in df.columns or col_b not in df.columns:
            return 0.0
        corr = df[col_a].corr(df[col_b], method="pearson")
        return 0.0 if np.isnan(corr) else float(corr)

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
            "pearson_weighted_t_plus_1": 0.0,
            "pearson_weighted_t_plus_5": 0.0,
            "pearson_ema3_t_plus_1": 0.0,
            "pearson_ema3_t_plus_5": 0.0,
            "pearson_ema7_t_plus_1": 0.0,
            "pearson_ema7_t_plus_5": 0.0,
            "daily_sentiment": [],
        }
