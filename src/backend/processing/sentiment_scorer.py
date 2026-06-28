import logging
from typing import Dict, List, Any

from transformers import pipeline

logger = logging.getLogger(__name__)


class FinBERTSentimentScorer:
    """
    A class that wraps the ProsusAI/finbert model to calculate
    sentiment scores for financial headlines.
    """

    def __init__(self) -> None:
        """
        Initializes the sentiment scorer by loading the FinBERT model pipeline.
        This might take a moment if the model weights need to be downloaded.
        """
        self.model_name = "ProsusAI/finbert"
        logger.info(f"Loading FinBERT model: {self.model_name}...")
        try:
            # Load pipeline for text classification. Use CPU for compatibility.
            self.nlp = pipeline(
                "sentiment-analysis",
                model=self.model_name,
                tokenizer=self.model_name,
                device=-1,  # type: ignore
            )
            logger.info("FinBERT model loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load FinBERT model: {e}")
            raise

    def analyze_headline(self, headline: str) -> Dict[str, Any]:
        """
        Analyzes a single headline to extract sentiment probabilities.

        Args:
            headline (str): The news headline to analyze.

        Returns:
            Dict[str, Any]: A dictionary containing probabilities for
                            positive, negative, and neutral sentiment,
                            as well as a unified score between -1 and 1.
        """
        if not headline or not headline.strip():
            return {
                "positive": 0.0,
                "negative": 0.0,
                "neutral": 1.0,
                "score": 0.0,
            }

        try:
            # top_k=None ensures we get probabilities for all classes
            results = self.nlp(headline, top_k=None)

            # Since headline is a string, results is a list of dicts:
            # [{'label': '...', 'score': ...}, ...]
            # We handle it safely in case it returns a list of lists
            # (if a list of strings was passed)
            if isinstance(results[0], list):
                results = results[0]

            scores = {item["label"]: item["score"] for item in results}

            # Unified score: positive prob - negative prob
            unified_score = scores.get("positive", 0.0) - scores.get("negative", 0.0)

            return {
                "positive": scores.get("positive", 0.0),
                "negative": scores.get("negative", 0.0),
                "neutral": scores.get("neutral", 0.0),
                "score": unified_score,
            }
        except Exception as e:
            logger.error(f"Error analyzing headline '{headline}': {e}")
            return {
                "positive": 0.0,
                "negative": 0.0,
                "neutral": 1.0,
                "score": 0.0,
            }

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
