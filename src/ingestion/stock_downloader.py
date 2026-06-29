"""Module for downloading historical stock market data using yfinance."""

import logging
import pandas as pd
import yfinance as yf

# Configure logger
logger = logging.getLogger(__name__)


class StockDownloader:
    """A service module to fetch historical stock market data from Yahoo Finance."""

    def __init__(self) -> None:
        """Initializes the StockDownloader service."""
        pass

    def fetch_history(
        self, ticker: str, start_date: str, end_date: str
    ) -> pd.DataFrame:
        """Fetches historical price data for a ticker from yfinance.

        Args:
            ticker: The ticker symbol (e.g., 'AAPL', 'RELIANCE.NS').
            start_date: The start date for historical prices (inclusive,
              YYYY-MM-DD).
            end_date: The end date for historical prices (exclusive,
              YYYY-MM-DD).

        Returns:
            pd.DataFrame: A DataFrame containing columns: ['date', 'open',
            'high', 'low', 'close', 'volume']

        Raises:
            ValueError: If the ticker is invalid or returns no data.
        """
        logger.info(
            f"Fetching historical data for {ticker} from {start_date} to {end_date}"
        )
        try:
            yf_ticker = yf.Ticker(ticker)
            df = yf_ticker.history(start=start_date, end=end_date)

            if df.empty:
                raise ValueError(
                    f"No data returned for ticker '{ticker}' "
                    f"in date range {start_date} to {end_date}."
                )

            # Reset index to make 'Date' a column
            df = df.reset_index()

            # Normalize column names to lowercase and drop unnecessary columns
            df.columns = [col.lower() for col in df.columns]

            # Standardize 'Date' column name and formatting
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"]).dt.date
            else:
                raise ValueError("Expected 'date' index/column in yfinance output.")

            # Filter for required columns
            required_cols = ["date", "open", "high", "low", "close", "volume"]
            df = df[required_cols]

            logger.info(f"Successfully downloaded data for '{ticker}'.")
            return df

        except Exception as e:
            if "No data" in str(e):
                logger.error(f"Failed to fetch stock data for {ticker}: {str(e)}")
                raise
            else:
                logger.error(f"Error downloading data for ticker '{ticker}': {str(e)}")
                raise ValueError(
                    f"Error downloading data for ticker '{ticker}': {str(e)}"
                )
