import logging
from typing import Any, Dict, List, Optional

from src.config import load_config
from src.processing.models.base_scorer import BaseSentimentScorer
from src.processing.models.distilroberta_scorer import (
    DistilRoBERTaSentimentScorer,
)
from src.processing.models.finbert_scorer import (
    FinBERTSentimentScorer as ActualFinBERTSentimentScorer,
)

logger = logging.getLogger(__name__)


class SentimentScorerFactory:
    """Factory to instantiate the sentiment scorer based on configuration."""

    @staticmethod
    def get_scorer(model_type: Optional[str] = None) -> BaseSentimentScorer:
        """
        Instantiates a sentiment scorer model based on selection.

        Args:
            model_type (str, optional): The model key. If None, loads from config.

        Returns:
            BaseSentimentScorer: An instance of the chosen sentiment scorer.
        """
        if not model_type:
            config = load_config()
            model_type = config.get("sentiment_model", "distilroberta")

        model_type = model_type.lower()
        if model_type == "finbert":
            return ActualFinBERTSentimentScorer()
        elif model_type == "distilroberta":
            return DistilRoBERTaSentimentScorer()
        else:
            logger.warning(
                f"Unknown sentiment model '{model_type}'. Defaulting to DistilRoBERTa."
            )
            return DistilRoBERTaSentimentScorer()


class SentimentScorer:
    """
    A unified Sentiment Scorer wrapper that delegates to the configured
    sentiment scorer model (e.g., FinBERT or DistilRoBERTa).
    """

    def __init__(self, model_type: Optional[str] = None) -> None:
        """
        Initializes the scorer by choosing and loading the configured model.

        Args:
            model_type (str, optional): The model key to override configuration.
        """
        self.delegate = SentimentScorerFactory.get_scorer(model_type)
        self.model_name = self.delegate.model_name

    def analyze_headline(self, headline: str) -> Dict[str, Any]:
        """
        Analyzes a single headline to extract sentiment probabilities.

        Args:
            headline (str): The news headline to analyze.

        Returns:
            Dict[str, Any]: Sentiment scores and unified score.
        """
        return self.delegate.analyze_headline(headline)

    def analyze_news(self, news_articles: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Bulk processes a list of news articles, appending sentiment scores.

        Args:
            news_articles (List[Dict[str, Any]]): List of news dicts.

        Returns:
            List[Dict[str, Any]]: List with sentiment keys added.
        """
        return self.delegate.analyze_news(news_articles)


# Maintain backward compatibility for existing imports and tests
FinBERTSentimentScorer = SentimentScorer  # type: ignore
