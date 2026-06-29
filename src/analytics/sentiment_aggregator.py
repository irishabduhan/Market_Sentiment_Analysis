"""
Enriched sentiment aggregation module.

Implements four research-backed signal improvements over plain daily mean:

1. Topic Filtering — Zero-shot classification tags each article with a topic
   category; each category carries a predefined impact weight so that e.g.
   an earnings headline counts more than a general marketing blurb.

2. Asymmetric Negative Bias — Markets over-react to bad news.  Negative
   raw scores are amplified by a configurable coefficient before the
   weighted sum is computed.

3. Volume-Weighted Sentiment — A large consensus shift on *high* article
   volume is a stronger signal than the same score from a single article.
   Each day's weighted score is scaled by log(article_count + 1) so that
   single-article days contribute proportionally less.

4. Sentiment Dispersion — The standard deviation of raw scores within a day
   is a proxy for analyst disagreement and often precedes high volatility.
   It is returned as a separate column rather than folded into the score.
"""

import logging
import re
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Topic taxonomy and impact weights
# ---------------------------------------------------------------------------
# Ordered by priority — the first pattern that matches wins.
# Patterns are compiled from simple keyword lists and applied to the
# lower-cased headline.  This avoids loading a full zero-shot transformer
# in environments where a GPU is not available, while still delivering
# meaningful category discrimination.
TOPIC_CATEGORIES: List[Dict[str, Any]] = [
    {
        "category": "Earnings/Revenue",
        "weight": 1.5,
        "keywords": [
            "earnings",
            "revenue",
            "profit",
            "loss",
            "eps",
            "quarterly",
            "annual result",
            "net income",
            "operating income",
            "guidance",
            "forecast",
            "beat estimate",
            "missed estimate",
            "q1 result",
            "q2 result",
            "q3 result",
            "q4 result",
            "fiscal year result",
        ],
    },
    {
        "category": "Legal/Regulatory",
        "weight": 1.4,
        "keywords": [
            "sebi",
            "sec",
            "regulatory",
            "lawsuit",
            "investigation",
            "fine",
            "penalty",
            "probe",
            "compliance",
            "ban",
            "sanction",
            "court",
            "judgment",
            "fraud",
            "insider trading",
        ],
    },
    {
        "category": "M&A",
        "weight": 1.3,
        "keywords": [
            "acquisition",
            "merger",
            "takeover",
            "buyout",
            "stake",
            "deal",
            "agreement",
            "joint venture",
            "partnership",
            "divest",
            "spin-off",
        ],
    },
    {
        "category": "Macro/Rates",
        "weight": 1.2,
        "keywords": [
            "fed",
            "rbi rate",
            "interest rate",
            "inflation",
            "gdp",
            "recession",
            "monetary policy",
            "repo rate",
            "yield",
            "bond",
            "crude oil",
            "gold",
            "rupee",
            "dollar",
            "forex",
        ],
    },
    {
        "category": "Product Launch",
        "weight": 1.0,
        "keywords": [
            "launch",
            "unveil",
            "announce",
            "new product",
            "release",
            "innovation",
            "upgrade",
            "platform",
        ],
    },
    {
        "category": "Leadership",
        "weight": 0.7,
        "keywords": [
            "ceo",
            "cfo",
            "cto",
            "coo",
            "board",
            "director",
            "appointed",
            "resign",
            "succession",
            "management change",
        ],
    },
    {
        "category": "General/Marketing",
        "weight": 0.2,
        "keywords": [],  # Default — matches everything that didn't match above
    },
]

# Pre-compile patterns once at import time for efficiency
_COMPILED_PATTERNS: List[Dict[str, Any]] = [
    {
        "category": cat["category"],
        "weight": cat["weight"],
        "pattern": (
            re.compile(
                "|".join(r"\b" + re.escape(kw) + r"\b" for kw in cat["keywords"]),
                re.IGNORECASE,
            )
            if cat["keywords"]
            else None
        ),
    }
    for cat in TOPIC_CATEGORIES
]

# ---------------------------------------------------------------------------
# Asymmetric negative bias coefficient
# ---------------------------------------------------------------------------
NEGATIVE_BIAS_MULTIPLIER: float = 1.3
"""
Multiplier applied to the raw score when it is negative.
A value of 1.3 means negative news is weighted 30 % heavier than positive
news of the same absolute magnitude, consistent with the loss-aversion
literature (Kahneman & Tversky, 1979).
"""


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------


def classify_topic(headline: str) -> Dict[str, Any]:
    """
    Classifies a news headline into one of the predefined topic categories
    using keyword pattern matching.

    Args:
        headline: Raw news headline text.

    Returns:
        Dict with keys ``category`` (str) and ``weight`` (float).
    """
    lower = headline.lower()
    for entry in _COMPILED_PATTERNS:
        if entry["pattern"] is None:
            # Default / General category — always matches
            return {"category": entry["category"], "weight": entry["weight"]}
        if entry["pattern"].search(lower):
            return {"category": entry["category"], "weight": entry["weight"]}
    return {"category": "General/Marketing", "weight": 0.2}


def apply_asymmetric_bias(
    raw_score: float, multiplier: float = NEGATIVE_BIAS_MULTIPLIER
) -> float:
    """
    Applies an asymmetric negative-bias weight to a raw sentiment score.

    Positive scores are left unchanged; negative scores are amplified by
    ``multiplier``.

    Args:
        raw_score:  Raw sentiment score in [-1, +1].
        multiplier: Coefficient for negative scores (default 1.3).

    Returns:
        Bias-adjusted score.
    """
    if raw_score < 0:
        return raw_score * multiplier
    return raw_score


class SentimentAggregator:
    """
    Aggregates per-article sentiment records into enriched daily features.

    Given a flat list of article dicts (as returned by
    ``DatabaseManager.get_news_sentiment``), this class produces a
    ``pd.DataFrame`` with one row per calendar day containing:

    - ``weighted_score``  : Topic-weighted, asymmetric-bias-adjusted,
                            volume-normalised composite score.
    - ``mean_score``      : Plain arithmetic mean of raw scores (kept for
                            backwards compatibility with the dashboard charts).
    - ``article_count``   : Number of articles published on that day.
    - ``dispersion``      : Standard deviation of raw scores — a volatility
                            precursor signal.
    - ``volume_weight``   : log(article_count + 1) scaling factor.
    - ``dominant_topic``  : Most frequently occurring topic category.
    - ``topic_breakdown`` : JSON-serialisable dict mapping category → count.
    """

    def __init__(
        self,
        negative_bias_multiplier: float = NEGATIVE_BIAS_MULTIPLIER,
        topic_weights: Optional[Dict[str, float]] = None,
    ) -> None:
        """
        Initialises the SentimentAggregator.

        Args:
            negative_bias_multiplier: Coefficient for negative score
                amplification (default 1.3).
            topic_weights: Optional override for topic impact weights.
                Keys must match ``TOPIC_CATEGORIES`` category names.
        """
        self.negative_bias_multiplier = negative_bias_multiplier
        self._topic_weights: Dict[str, float] = {
            cat["category"]: cat["weight"] for cat in TOPIC_CATEGORIES
        }
        if topic_weights:
            self._topic_weights.update(topic_weights)

    # ------------------------------------------------------------------
    def enrich_articles(self, articles: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Adds ``topic`` and ``weighted_score`` keys to each article dict
        *in-place* and returns the list.

        Args:
            articles: List of article dicts from ``DatabaseManager``.

        Returns:
            The same list, each element augmented with:
            - ``topic``          (str)   — matched category name.
            - ``topic_weight``   (float) — category impact weight.
            - ``weighted_score`` (float) — bias-adjusted, topic-weighted score.
        """
        for article in articles:
            headline = article.get("title", "")
            raw_score = article.get("sentiment", {}).get("score", 0.0)

            topic_info = classify_topic(headline)
            biased_score = apply_asymmetric_bias(
                raw_score, self.negative_bias_multiplier
            )
            weighted_score = biased_score * topic_info["weight"]

            article["topic"] = topic_info["category"]
            article["topic_weight"] = topic_info["weight"]
            article["weighted_score"] = weighted_score

        return articles

    # ------------------------------------------------------------------
    def aggregate_daily(self, articles: List[Dict[str, Any]]) -> pd.DataFrame:
        """
        Produces an enriched daily sentiment DataFrame from a flat article
        list.  Calls ``enrich_articles`` internally.

        The returned DataFrame has the following columns:

        - ``date``            (str)   — YYYY-MM-DD.
        - ``mean_score``      (float) — plain daily mean of raw scores.
        - ``weighted_score``  (float) — volume-weighted composite score.
        - ``dispersion``      (float) — std-dev of raw scores (0 if single
                                        article).
        - ``article_count``   (int)   — articles published that day.
        - ``volume_weight``   (float) — log(article_count + 1).
        - ``dominant_topic``  (str)   — most frequent topic of the day.
        - ``topic_breakdown`` (dict)  — {category: count} per day.

        Args:
            articles: List of article dicts from ``DatabaseManager``.

        Returns:
            ``pd.DataFrame`` — one row per day that has at least one article.
            Returns an empty DataFrame if ``articles`` is empty.
        """
        if not articles:
            return pd.DataFrame(
                columns=[
                    "date",
                    "mean_score",
                    "weighted_score",
                    "dispersion",
                    "article_count",
                    "volume_weight",
                    "dominant_topic",
                    "topic_breakdown",
                ]
            )

        enriched = self.enrich_articles(articles)

        rows = []
        for article in enriched:
            pub_date = article.get("published_at", "")[:10]
            rows.append(
                {
                    "date": pub_date,
                    "raw_score": article.get("sentiment", {}).get("score", 0.0),
                    "weighted_score_raw": article.get("weighted_score", 0.0),
                    "topic": article.get("topic", "General/Marketing"),
                }
            )

        flat_df = pd.DataFrame(rows)

        # Group by date
        result_rows = []
        for date_val, group in flat_df.groupby("date"):
            raw_scores = group["raw_score"].tolist()
            weighted_scores = group["weighted_score_raw"].tolist()
            n = len(raw_scores)

            mean_score = float(np.mean(raw_scores))
            volume_weight = float(np.log1p(n))

            # Volume-weighted composite: sum(weighted_scores) / log(n+1)
            # This rewards days with many aligned articles but prevents
            # a single high-impact article from dominating a busy day.
            composite = float(np.sum(weighted_scores)) / volume_weight

            dispersion = float(np.std(raw_scores)) if n > 1 else 0.0

            topic_counts: Dict[str, int] = {}
            for t in group["topic"].tolist():
                topic_counts[t] = topic_counts.get(t, 0) + 1
            dominant_topic = max(topic_counts, key=lambda k: topic_counts[k])

            result_rows.append(
                {
                    "date": str(date_val),
                    "mean_score": mean_score,
                    "weighted_score": composite,
                    "dispersion": dispersion,
                    "article_count": n,
                    "volume_weight": volume_weight,
                    "dominant_topic": dominant_topic,
                    "topic_breakdown": topic_counts,
                }
            )

        daily_df = pd.DataFrame(result_rows).sort_values("date").reset_index(drop=True)
        logger.info(
            "SentimentAggregator: produced %d daily rows from %d articles.",
            len(daily_df),
            len(articles),
        )
        return daily_df
