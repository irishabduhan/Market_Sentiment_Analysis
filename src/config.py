import json
import logging
from pathlib import Path
from typing import Any, Dict

logger = logging.getLogger(__name__)

# Find the workspace root directory relative to this file (now under src/)
ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT_DIR / "config.json"

DEFAULT_CONFIG: Dict[str, Any] = {
    "ticker": "^NSEI",
    "tickers": ["AAPL", "^NSEI"],
    "start_date": "2026-01-01",
    "end_date": "2026-06-28",
    "db_path": "data/verify_sentiment.db",
    "sentiment_model": "distilroberta",
    "models": {
        "finbert": "ProsusAI/finbert",
        "distilroberta": (
            "mrm8488/distilroberta-finetuned-" "financial-news-sentiment-analysis"
        ),
    },
    "news_limit_per_day": 20,
}


def load_config() -> Dict[str, Any]:
    """
    Loads config.json from root, creating it with defaults if it doesn't exist.

    Returns:
        Dict[str, Any]: Configuration dictionary.
    """
    if not CONFIG_PATH.exists():
        logger.info(
            f"Configuration file not found. Creating default config at {CONFIG_PATH}"
        )
        try:
            with open(CONFIG_PATH, "w") as f:
                json.dump(DEFAULT_CONFIG, f, indent=4)
        except Exception as e:
            logger.error(f"Failed to create default configuration file: {e}")
            return DEFAULT_CONFIG

    try:
        with open(CONFIG_PATH, "r") as f:
            config = json.load(f)
            # Merge with defaults to ensure all keys are present
            merged = DEFAULT_CONFIG.copy()
            merged.update(config)
            return merged
    except Exception as e:
        logger.error(
            f"Error loading configuration file from {CONFIG_PATH}: {e}. "
            "Using defaults."
        )
        return DEFAULT_CONFIG


def update_config(updates: Dict[str, Any]) -> None:
    """
    Updates config.json with key-value pairs.

    Args:
        updates (Dict[str, Any]): Dictionary of updates.
    """
    config = load_config()
    config.update(updates)
    try:
        with open(CONFIG_PATH, "w") as f:
            json.dump(config, f, indent=4)
    except Exception as e:
        logger.error(f"Failed to update configuration file: {e}")
