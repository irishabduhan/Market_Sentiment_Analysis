"""Unit tests for SentimentAggregator."""

import pytest
from src.analytics.sentiment_aggregator import (
    SentimentAggregator,
    classify_topic,
    apply_asymmetric_bias,
    NEGATIVE_BIAS_MULTIPLIER,
)

# ---------------------------------------------------------------------------
# classify_topic
# ---------------------------------------------------------------------------


def test_classify_topic_earnings():
    result = classify_topic("Reliance Industries beats Q3 earnings estimate")
    assert result["category"] == "Earnings/Revenue"
    assert result["weight"] == 1.5


def test_classify_topic_legal():
    result = classify_topic("SEBI launches probe against brokerage firm")
    assert result["category"] == "Legal/Regulatory"
    assert result["weight"] == 1.4


def test_classify_topic_macro():
    result = classify_topic("RBI rate cut boosts market sentiment")
    assert result["category"] == "Macro/Rates"
    assert result["weight"] == 1.2


def test_classify_topic_ma():
    result = classify_topic("TCS announces major acquisition of UK firm")
    assert result["category"] == "M&A"
    assert result["weight"] == 1.3


def test_classify_topic_leadership():
    result = classify_topic("Infosys CEO steps down after board meeting")
    assert result["category"] == "Leadership"
    assert result["weight"] == 0.7


def test_classify_topic_general_fallback():
    result = classify_topic("Markets open on a mixed note today")
    assert result["category"] == "General/Marketing"
    assert result["weight"] == 0.2


# ---------------------------------------------------------------------------
# apply_asymmetric_bias
# ---------------------------------------------------------------------------


def test_bias_positive_score_unchanged():
    score = 0.5
    result = apply_asymmetric_bias(score)
    assert result == pytest.approx(0.5)


def test_bias_zero_unchanged():
    assert apply_asymmetric_bias(0.0) == pytest.approx(0.0)


def test_bias_negative_score_amplified():
    score = -0.5
    result = apply_asymmetric_bias(score, multiplier=NEGATIVE_BIAS_MULTIPLIER)
    assert result == pytest.approx(-0.5 * NEGATIVE_BIAS_MULTIPLIER)


def test_bias_custom_multiplier():
    assert apply_asymmetric_bias(-0.4, multiplier=2.0) == pytest.approx(-0.8)


# ---------------------------------------------------------------------------
# SentimentAggregator.enrich_articles
# ---------------------------------------------------------------------------


def _make_article(title: str, score: float) -> dict:
    return {
        "title": title,
        "published_at": "2024-01-01T10:00:00",
        "sentiment": {
            "score": score,
            "positive": max(0.0, score),
            "negative": max(0.0, -score),
            "neutral": 0.0,
        },
        "link": "http://example.com",
        "source": "Test",
    }


def test_enrich_articles_adds_topic_and_weighted_score():
    agg = SentimentAggregator()
    articles = [_make_article("Company beats quarterly earnings", 0.6)]
    enriched = agg.enrich_articles(articles)

    assert enriched[0]["topic"] == "Earnings/Revenue"
    assert enriched[0]["topic_weight"] == 1.5
    # positive score not biased, multiplied by weight 1.5
    assert enriched[0]["weighted_score"] == pytest.approx(0.6 * 1.5)


def test_enrich_articles_negative_bias_applied():
    agg = SentimentAggregator()
    articles = [_make_article("SEC launches fraud investigation", -0.4)]
    enriched = agg.enrich_articles(articles)

    # Legal weight = 1.4; negative bias = 1.3
    expected = (-0.4 * NEGATIVE_BIAS_MULTIPLIER) * 1.4
    assert enriched[0]["weighted_score"] == pytest.approx(expected)


# ---------------------------------------------------------------------------
# SentimentAggregator.aggregate_daily
# ---------------------------------------------------------------------------


def test_aggregate_daily_empty_returns_empty_df():
    agg = SentimentAggregator()
    result = agg.aggregate_daily([])
    assert result.empty


def test_aggregate_daily_single_day_single_article():
    agg = SentimentAggregator()
    articles = [_make_article("Company reports strong revenue", 0.8)]
    daily = agg.aggregate_daily(articles)

    assert len(daily) == 1
    assert daily.iloc[0]["article_count"] == 1
    assert daily.iloc[0]["dispersion"] == pytest.approx(0.0)
    assert daily.iloc[0]["mean_score"] == pytest.approx(0.8)
    assert daily.iloc[0]["dominant_topic"] == "Earnings/Revenue"


def test_aggregate_daily_volume_weight_multiple_articles():
    import math

    agg = SentimentAggregator()
    articles = [
        _make_article("Strong quarterly earnings beat", 0.6),
        _make_article("Revenue guidance raised for next year", 0.4),
        _make_article("Company posts record net income", 0.5),
    ]
    daily = agg.aggregate_daily(articles)

    assert daily.iloc[0]["article_count"] == 3
    assert daily.iloc[0]["volume_weight"] == pytest.approx(math.log1p(3))


def test_aggregate_daily_dispersion_multi_article():
    agg = SentimentAggregator()
    articles = [
        _make_article("Markets open on a mixed note today", 0.8),
        _make_article("Stocks fall amid global uncertainty", -0.6),
    ]
    daily = agg.aggregate_daily(articles)

    raw_scores = [0.8, -0.6]
    import numpy as np

    expected_std = float(np.std(raw_scores))
    assert daily.iloc[0]["dispersion"] == pytest.approx(expected_std)


def test_aggregate_daily_multi_day_grouping():
    agg = SentimentAggregator()
    articles = [
        {
            "title": "Strong Q2 earnings beat",
            "published_at": "2024-01-01T10:00:00",
            "sentiment": {"score": 0.7},
            "link": "http://a.com",
            "source": "X",
        },
        {
            "title": "Lawsuit filed against company",
            "published_at": "2024-01-02T09:00:00",
            "sentiment": {"score": -0.5},
            "link": "http://b.com",
            "source": "Y",
        },
    ]
    daily = agg.aggregate_daily(articles)

    assert len(daily) == 2
    assert daily.iloc[0]["date"] == "2024-01-01"
    assert daily.iloc[1]["date"] == "2024-01-02"
    assert daily.iloc[0]["dominant_topic"] == "Earnings/Revenue"
    assert daily.iloc[1]["dominant_topic"] == "Legal/Regulatory"


def test_aggregate_daily_dominant_topic_breakdown():
    agg = SentimentAggregator()
    articles = [
        _make_article("Earnings beat expectations", 0.5),
        _make_article("Quarterly revenue growth strong", 0.6),
        _make_article("SEBI probe launched", -0.3),
    ]
    daily = agg.aggregate_daily(articles)

    breakdown = daily.iloc[0]["topic_breakdown"]
    assert breakdown.get("Earnings/Revenue", 0) == 2
    assert breakdown.get("Legal/Regulatory", 0) == 1
    assert daily.iloc[0]["dominant_topic"] == "Earnings/Revenue"
