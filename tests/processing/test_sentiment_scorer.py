from unittest.mock import MagicMock, patch

import pytest

from src.processing.models.distilroberta_scorer import (
    DistilRoBERTaSentimentScorer,
)
from src.processing.models.finbert_scorer import FinBERTSentimentScorer
from src.processing.sentiment_scorer import (
    SentimentScorer,
    SentimentScorerFactory,
)


@pytest.fixture
def mock_finbert_pipeline():
    with patch("src.processing.models.finbert_scorer.pipeline") as mock_pipe:
        mock_instance = MagicMock()
        mock_pipe.return_value = mock_instance
        yield mock_instance


@pytest.fixture
def mock_distilroberta_pipeline():
    with patch("src.processing.models.distilroberta_scorer.pipeline") as mock_pipe:
        mock_instance = MagicMock()
        mock_pipe.return_value = mock_instance
        yield mock_instance


@patch("src.processing.models.finbert_scorer.pipeline")
def test_finbert_scorer_initialization(mock_pipe):
    mock_pipe.return_value = MagicMock()
    scorer = FinBERTSentimentScorer()
    assert scorer.model_name == "ProsusAI/finbert"
    mock_pipe.assert_called_once_with(
        "sentiment-analysis",
        model="ProsusAI/finbert",
        tokenizer="ProsusAI/finbert",
        device=-1,
    )


@patch("src.processing.models.distilroberta_scorer.pipeline")
def test_distilroberta_scorer_initialization(mock_pipe):
    mock_pipe.return_value = MagicMock()
    scorer = DistilRoBERTaSentimentScorer()
    assert (
        scorer.model_name
        == "mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis"
    )
    mock_pipe.assert_called_once_with(
        "sentiment-analysis",
        model="mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis",
        tokenizer="mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis",
        device=-1,
    )


def test_factory_resolves_correct_models(
    mock_finbert_pipeline, mock_distilroberta_pipeline
):
    finbert_scorer = SentimentScorerFactory.get_scorer("finbert")
    assert isinstance(finbert_scorer, FinBERTSentimentScorer)

    distilroberta_scorer = SentimentScorerFactory.get_scorer("distilroberta")
    assert isinstance(distilroberta_scorer, DistilRoBERTaSentimentScorer)


def test_sentiment_scorer_delegation(mock_distilroberta_pipeline):
    mock_distilroberta_pipeline.return_value = [
        {"label": "positive", "score": 0.85},
        {"label": "negative", "score": 0.05},
        {"label": "neutral", "score": 0.10},
    ]

    scorer = SentimentScorer(model_type="distilroberta")
    result = scorer.analyze_headline("Markets rise to record highs")

    assert result["positive"] == 0.85
    assert result["negative"] == 0.05
    assert result["neutral"] == 0.10
    assert result["score"] == pytest.approx(0.80)


def test_analyze_headline_empty(mock_distilroberta_pipeline):
    scorer = SentimentScorer(model_type="distilroberta")
    result = scorer.analyze_headline("")

    assert result["positive"] == 0.0
    assert result["negative"] == 0.0
    assert result["neutral"] == 1.0
    assert result["score"] == 0.0


def test_backward_compatibility_alias(mock_distilroberta_pipeline):
    from src.processing.sentiment_scorer import (
        FinBERTSentimentScorer as AliasedScorer,
    )

    with patch("src.processing.sentiment_scorer.load_config") as mock_load:
        mock_load.return_value = {"sentiment_model": "distilroberta"}
        scorer = AliasedScorer()
        assert isinstance(scorer.delegate, DistilRoBERTaSentimentScorer)
