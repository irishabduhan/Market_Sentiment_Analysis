from abc import ABC, abstractmethod
from typing import Any, Dict, List
import logging

logger = logging.getLogger(__name__)


class BaseSentimentScorer(ABC):
    """Abstract base class for all financial news sentiment scorers."""

    @abstractmethod
    def __init__(self) -> None:
        """Initializes the sentiment scorer by loading the model weights."""
        self.model_name = ""

    @abstractmethod
    def analyze_headline(self, headline: str) -> Dict[str, Any]:
        """
        Analyzes a single headline to extract sentiment probabilities.

        Args:
            headline (str): The news headline to analyze.

        Returns:
            Dict[str, Any]: A dictionary containing positive, negative,
                            and neutral probabilities, and a unified score.
        """
        pass

    def analyze_news(self, news_articles: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Bulk processes a list of news articles, appending sentiment scores.

        Args:
            news_articles (List[Dict[str, Any]]): List of news dicts.
                                                  Each must contain a 'title'.

        Returns:
            List[Dict[str, Any]]: The original list with 'sentiment' key.
        """
        logger.info(f"Analyzing sentiment for {len(news_articles)} articles...")
        for article in news_articles:
            title = article.get("title", "")
            sentiment = self.analyze_headline(title)
            article["sentiment"] = sentiment
        return news_articles
