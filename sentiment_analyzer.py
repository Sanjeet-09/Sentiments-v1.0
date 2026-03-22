"""
Sentiment Analysis Module
Classifies text as Bullish/Bearish/Neutral using VADER + financial keyword boosting.
Extracts predicted market direction from text patterns.
"""

import re
import logging

import pandas as pd
import numpy as np

import config

logger = logging.getLogger(__name__)


def get_vader_analyzer():
    """Initialize and return VADER sentiment analyzer with financial lexicon updates."""
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    analyzer = SentimentIntensityAnalyzer()

    financial_lexicon = {
        "bullish": 2.5, "bearish": -2.5,
        "buy": 1.5, "sell": -1.5,
        "long": 1.0, "short": -1.5,
        "breakout": 2.0, "breakdown": -2.0,
        "rally": 2.0, "crash": -3.0,
        "moon": 2.5, "dump": -2.5,
        "accumulate": 1.5, "avoid": -1.5,
        "undervalued": 1.5, "overvalued": -1.5,
        "upside": 1.5, "downside": -1.5,
        "support": 1.0, "resistance": -0.5,
        "multibagger": 3.0, "bubble": -2.0,
        "target": 0.5, "stop loss": -1.0,
        "green": 1.0, "red": -1.0,
        "profit": 1.5, "loss": -1.5,
        "blood bath": -3.0, "all time high": 2.0,
        "golden cross": 2.5, "death cross": -2.5,
        "rocket": 2.0, "tank": -2.0,
        "surge": 2.0, "plunge": -2.5,
        "recovery": 1.5, "decline": -1.5,
        "bounce": 1.0, "trap": -1.5,
        "demand zone": 1.5, "supply zone": -1.5,
        "ascending": 1.0, "descending": -1.0,
        "reversal": 0.5, "correction": -1.0,
        "dip": -0.3, "pump": 1.5,
        "growth": 1.5, "panic": -2.5,
        "strong buy": 3.0, "strong sell": -3.0,
        "outperform": 2.0, "underperform": -2.0,
    }

    analyzer.lexicon.update(financial_lexicon)
    return analyzer


def compute_vader_sentiment(text, analyzer):
    """
    Compute VADER sentiment score for text.
    Returns compound score (-1 to +1).
    """
    if not text or not isinstance(text, str):
        return 0.0
    scores = analyzer.polarity_scores(text)
    return scores["compound"]


def compute_keyword_sentiment(text):
    """
    Compute sentiment based on financial keyword matching.
    Returns a score between -1 and +1.
    """
    if not text:
        return 0.0

    text_lower = text.lower()
    bullish_count = sum(1 for kw in config.BULLISH_KEYWORDS if kw in text_lower)
    bearish_count = sum(1 for kw in config.BEARISH_KEYWORDS if kw in text_lower)

    total = bullish_count + bearish_count
    if total == 0:
        return 0.0

    return (bullish_count - bearish_count) / total


def extract_direction(text):
    """
    Extract predicted market direction from text patterns.
    Returns: 'Up', 'Down', or 'None'
    """
    if not text or not isinstance(text, str):
        return "None"

    text_lower = text.lower()

    up_score = 0
    for pattern in config.DIRECTION_UP_PATTERNS:
        if re.search(pattern, text_lower):
            up_score += 1

    down_score = 0
    for pattern in config.DIRECTION_DOWN_PATTERNS:
        if re.search(pattern, text_lower):
            down_score += 1

    if up_score > down_score and up_score > 0:
        return "Up"
    elif down_score > up_score and down_score > 0:
        return "Down"
    return "None"


def classify_sentiment(score):
    """
    Classify sentiment score into category.
    Returns: 'Bullish', 'Bearish', or 'Neutral'
    """
    if score >= 0.15:
        return "Bullish"
    elif score <= -0.15:
        return "Bearish"
    return "Neutral"


def analyze_sentiment(df):
    """
    Run full sentiment analysis on the cleaned dataset.
    Adds columns: sentiment_score, keyword_score, combined_score,
                  sentiment_label, predicted_direction
    """
    logger.info(f"Running sentiment analysis on {len(df)} entries...")

    analyzer = get_vader_analyzer()

    text_col = "cleaned_text" if "cleaned_text" in df.columns else "text"

    df["vader_score"] = df[text_col].apply(lambda x: compute_vader_sentiment(x, analyzer))

    df["keyword_score"] = df[text_col].apply(compute_keyword_sentiment)

    df["sentiment_score"] = (
        0.6 * df["vader_score"] + 0.4 * df["keyword_score"]
    ).clip(-1, 1)

    df["sentiment_label"] = df["sentiment_score"].apply(classify_sentiment)

    df["predicted_direction"] = df[text_col].apply(extract_direction)

    no_direction = df["predicted_direction"] == "None"
    df.loc[no_direction & (df["sentiment_score"] >= 0.3), "predicted_direction"] = "Up"
    df.loc[no_direction & (df["sentiment_score"] <= -0.3), "predicted_direction"] = "Down"

    if "stock_mentions_raw" in df.columns:
        df["primary_stock"] = df["stock_mentions_raw"].apply(
            lambda x: x[0] if isinstance(x, list) and len(x) > 0 else "GENERAL"
        )
    else:
        df["primary_stock"] = "GENERAL"

    bullish_pct = (df["sentiment_label"] == "Bullish").mean() * 100
    bearish_pct = (df["sentiment_label"] == "Bearish").mean() * 100
    neutral_pct = (df["sentiment_label"] == "Neutral").mean() * 100

    up_pct = (df["predicted_direction"] == "Up").mean() * 100
    down_pct = (df["predicted_direction"] == "Down").mean() * 100

    logger.info("Sentiment Analysis Results:")
    logger.info(f"  Bullish: {bullish_pct:.1f}% | Bearish: {bearish_pct:.1f}% | Neutral: {neutral_pct:.1f}%")
    logger.info(f"  Direction - Up: {up_pct:.1f}% | Down: {down_pct:.1f}% | None: {100-up_pct-down_pct:.1f}%")
    logger.info(f"  Mean sentiment score: {df['sentiment_score'].mean():.3f}")

    df.to_csv(config.CLEANED_DIR / "sentiment_analyzed.csv", index=False)

    return df


if __name__ == "__main__":
    cleaned_path = config.CLEANED_DIR / "cleaned_dataset.csv"
    if cleaned_path.exists():
        df = pd.read_csv(cleaned_path)
        df["created_utc"] = pd.to_datetime(df["created_utc"])
        if "stock_mentions_raw" in df.columns:
            import ast
            df["stock_mentions_raw"] = df["stock_mentions_raw"].apply(
                lambda x: ast.literal_eval(x) if isinstance(x, str) else []
            )
        result = analyze_sentiment(df)
        print(f"\nAnalysis complete: {len(result)} entries processed")
        print(result[["cleaned_text", "sentiment_score", "sentiment_label", "predicted_direction"]].head(10))
    else:
        print("No cleaned data found. Run cleaner.py first.")
