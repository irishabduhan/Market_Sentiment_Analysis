import logging
from typing import Any, Dict

from transformers import pipeline

from src.processing.models.base_scorer import BaseSentimentScorer

logger = logging.getLogger(__name__)


class DistilRoBERTaSentimentScorer(BaseSentimentScorer):
    """
    A class that wraps the distilroberta-finetuned-financial-news model to
    calculate sentiment scores for financial headlines.
    """

    def __init__(self) -> None:
        """
        Initializes the sentiment scorer by loading the DistilRoBERTa model pipeline.
        """
        self.model_name = (
            "mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis"
        )
        logger.info(f"Loading DistilRoBERTa model: {self.model_name}...")
        try:
            # Load pipeline for text classification. Use CPU for compatibility.
            self.nlp = pipeline(
                "sentiment-analysis",
                model=self.model_name,
                tokenizer=self.model_name,
                device=-1,  # type: ignore
            )
            logger.info("DistilRoBERTa model loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load DistilRoBERTa model: {e}")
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

            # Handle potential nested lists safely
            if isinstance(results[0], list):
                results = results[0]

            scores = {item["label"]: item["score"] for item in results}

            # DistilRoBERTa labels: 'negative', 'neutral', 'positive' (lowercase)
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
