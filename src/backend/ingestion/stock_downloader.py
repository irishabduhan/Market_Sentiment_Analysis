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
            start_date: Start date in 'YYYY-MM-DD' format.
            end_date: End date in 'YYYY-MM-DD' format.

        Returns:
            A pandas DataFrame containing standardized daily stock data.
            Columns: ['date', 'open', 'high', 'low', 'close', 'volume']

        Raises:
            ValueError: If the ticker is invalid or returns no data.
            RuntimeError: If connection/download fails.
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
                    f"within the date range {start_date} to {end_date}."
                )

            # Standardize DataFrame columns and index
            df = df.reset_index()
            if "Date" in df.columns:
                df = df.rename(columns={"Date": "date"})
            elif "Datetime" in df.columns:
                df = df.rename(columns={"Datetime": "date"})

            # Convert column names to lowercase for standard backend access
            df.columns = [col.lower() for col in df.columns]

            # Keep only standard columns
            required_cols = ["date", "open", "high", "low", "close", "volume"]
            for col in required_cols:
                if col not in df.columns:
                    raise ValueError(
                        f"Required column '{col}' is missing from "
                        f"downloaded data for '{ticker}'."
                    )

            # Keep only required columns and return
            df = df[required_cols]

            # Ensure date column is formatted as timezone-naive datetime
            df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)

            return df

        except Exception as e:
            logger.error(
                f"Failed to fetch stock data for {ticker}: {str(e)}",
                exc_info=True,
            )
            if isinstance(e, ValueError):
                raise e
            raise RuntimeError(
                f"Error downloading data for ticker '{ticker}': {str(e)}"
            ) from e
