import pytest
from unittest.mock import patch, MagicMock
from src.backend.processing.sentiment_scorer import FinBERTSentimentScorer


@pytest.fixture
def mock_pipeline():
    with patch("src.backend.processing.sentiment_scorer.pipeline") as mock_pipe:
        # Create a mock instance to return from pipeline()
        mock_instance = MagicMock()
        mock_pipe.return_value = mock_instance
        yield mock_instance


@patch("src.backend.processing.sentiment_scorer.pipeline")
def test_sentiment_scorer_initialization(mock_pipe):
    mock_pipe.return_value = MagicMock()
    scorer = FinBERTSentimentScorer()
    assert scorer.model_name == "ProsusAI/finbert"
    # Ensure pipeline was called with correct arguments
    mock_pipe.assert_called_once_with(
        "sentiment-analysis",
        model="ProsusAI/finbert",
        tokenizer="ProsusAI/finbert",
        device=-1,
    )


def test_analyze_headline_positive(mock_pipeline):
    mock_pipeline.return_value = [
        {"label": "positive", "score": 0.8},
        {"label": "negative", "score": 0.1},
        {"label": "neutral", "score": 0.1},
    ]

    scorer = FinBERTSentimentScorer()
    result = scorer.analyze_headline("Profits surge 20% in Q3")

    assert result["positive"] == 0.8
    assert result["negative"] == 0.1
    assert result["neutral"] == 0.1
    assert result["score"] == pytest.approx(0.7)  # 0.8 - 0.1


def test_analyze_headline_negative(mock_pipeline):
    mock_pipeline.return_value = [
        {"label": "positive", "score": 0.05},
        {"label": "negative", "score": 0.75},
        {"label": "neutral", "score": 0.2},
    ]

    scorer = FinBERTSentimentScorer()
    result = scorer.analyze_headline("Stock plummets amid scandal")

    assert result["positive"] == 0.05
    assert result["negative"] == 0.75
    assert result["neutral"] == 0.2
    assert result["score"] == pytest.approx(-0.70)  # 0.05 - 0.75


def test_analyze_headline_empty(mock_pipeline):
    scorer = FinBERTSentimentScorer()
    result = scorer.analyze_headline("")

    assert result["positive"] == 0.0
    assert result["negative"] == 0.0
    assert result["neutral"] == 1.0
    assert result["score"] == 0.0


def test_analyze_news(mock_pipeline):
    mock_pipeline.return_value = [
        {"label": "positive", "score": 0.6},
        {"label": "negative", "score": 0.2},
        {"label": "neutral", "score": 0.2},
    ]

    scorer = FinBERTSentimentScorer()

    articles = [{"title": "Good news"}, {"title": "Another news"}]

    results = scorer.analyze_news(articles)

    assert len(results) == 2
    for item in results:
        assert "sentiment" in item
        assert item["sentiment"]["score"] == pytest.approx(0.4)  # 0.6 - 0.2
