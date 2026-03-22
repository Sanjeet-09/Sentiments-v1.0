"""
Data Cleaning Module
Removes noise, normalizes text, and preserves financial keywords.
Extracts stock ticker mentions from text.
"""

import re
import logging
from collections import Counter

import pandas as pd

import config

logger = logging.getLogger(__name__)


def remove_urls(text):
    """Remove all URLs from text."""
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"www\.\S+", "", text)
    return text


def remove_emojis(text):
    """Remove emojis while preserving text content."""
    emoji_pattern = re.compile(
        "["
        "\U0001F600-\U0001F64F"
        "\U0001F300-\U0001F5FF"
        "\U0001F680-\U0001F6FF"
        "\U0001F1E0-\U0001F1FF"
        "\U00002702-\U000027B0"
        "\U000024C2-\U0001F251"
        "\U0001F900-\U0001F9FF"
        "\U0001FA00-\U0001FA6F"
        "\U0001FA70-\U0001FAFF"
        "\U00002600-\U000026FF"
        "]+",
        flags=re.UNICODE,
    )
    return emoji_pattern.sub("", text)


def remove_special_characters(text):
    """Remove special characters but preserve financial symbols like %, ₹, $."""
    text = re.sub(r"[^\w\s%₹$.,!?&@#+-]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def remove_reddit_formatting(text):
    """Remove Reddit-specific markdown formatting."""
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"\*(.+?)\*", r"\1", text)
    text = re.sub(r"~~(.+?)~~", r"\1", text)
    text = re.sub(r"&gt;", "", text)
    text = re.sub(r"&amp;", "&", text)
    text = re.sub(r"&lt;", "<", text)
    text = re.sub(r"\[(.+?)\]\(.+?\)", r"\1", text)
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"\n+", " ", text)
    return text


def normalize_text(text):
    """Normalize text to lowercase while preserving stock tickers temporarily."""
    return text.lower().strip()


def extract_stock_mentions(text):
    """
    Extract stock/entity names from text using pattern matching.
    Returns list of standardized stock ticker symbols.
    """
    text_upper = text.upper()
    mentions = []

    sorted_stocks = sorted(config.POPULAR_STOCKS.keys(), key=len, reverse=True)

    for stock_name in sorted_stocks:
        pattern = r"\b" + re.escape(stock_name) + r"\b"
        if re.search(pattern, text_upper):
            ticker = config.POPULAR_STOCKS[stock_name]
            canonical_name = stock_name
            for name, t in config.POPULAR_STOCKS.items():
                if t == ticker and len(name) < len(canonical_name):
                    pass
            if canonical_name not in mentions and ticker is not None:
                mentions.append(canonical_name)

    nse_pattern = r"\b([A-Z]{2,15})\.NS\b"
    for match in re.finditer(nse_pattern, text_upper):
        ticker = match.group(1)
        if ticker not in mentions:
            mentions.append(ticker)

    return mentions


def extract_price_targets(text):
    """Extract mentioned price targets from text."""
    targets = []
    patterns = [
        r"target\s*(?:price\s*)?(?:of\s*)?(?:₹|rs\.?\s*)?(\d+(?:,\d+)*(?:\.\d+)?)",
        r"(?:₹|rs\.?\s*)(\d+(?:,\d+)*(?:\.\d+)?)\s*target",
        r"will\s+(?:reach|touch|hit)\s*(?:₹|rs\.?\s*)?(\d+(?:,\d+)*(?:\.\d+)?)",
        r"heading\s+(?:to|towards)\s*(?:₹|rs\.?\s*)?(\d+(?:,\d+)*(?:\.\d+)?)",
    ]
    for pattern in patterns:
        for match in re.finditer(pattern, text.lower()):
            try:
                price = float(match.group(1).replace(",", ""))
                if 10 <= price <= 100000:
                    targets.append(price)
            except (ValueError, IndexError):
                continue
    return targets


def clean_single_text(text):
    """Apply full cleaning pipeline to a single text entry."""
    if not isinstance(text, str) or not text.strip():
        return ""

    text = remove_reddit_formatting(text)
    text = remove_urls(text)
    text = remove_emojis(text)
    text = remove_special_characters(text)
    text = normalize_text(text)

    return text


def clean_dataset(df):
    """
    Apply full cleaning pipeline to the unified dataset.
    Adds cleaned_text, stock_mentions, and price_targets columns.
    """
    logger.info(f"Cleaning dataset with {len(df)} entries...")

    initial_count = len(df)
    df = df.dropna(subset=["text"])
    df = df[df["text"].str.strip().astype(bool)].copy()

    df["stock_mentions_raw"] = df["text"].apply(extract_stock_mentions)

    df["cleaned_text"] = df["text"].apply(clean_single_text)

    df["price_targets"] = df["text"].apply(extract_price_targets)

    df = df[df["cleaned_text"].str.len() >= 10].copy()

    df = df.drop_duplicates(subset=["cleaned_text"], keep="first")

    final_count = len(df)
    removed = initial_count - final_count

    all_mentions = []
    for mentions in df["stock_mentions_raw"]:
        all_mentions.extend(mentions)
    mention_counts = Counter(all_mentions)

    logger.info(f"Cleaning complete:")
    logger.info(f"  Original entries: {initial_count}")
    logger.info(f"  After cleaning: {final_count} (removed {removed})")
    logger.info(f"  Entries with stock mentions: {df['stock_mentions_raw'].apply(len).gt(0).sum()}")
    logger.info(f"  Top mentioned stocks: {mention_counts.most_common(10)}")

    df.to_csv(config.CLEANED_DIR / "cleaned_dataset.csv", index=False)

    return df, mention_counts


if __name__ == "__main__":
    raw_path = config.RAW_DIR / "unified_raw.csv"
    if raw_path.exists():
        df = pd.read_csv(raw_path)
        df["created_utc"] = pd.to_datetime(df["created_utc"])
        cleaned_df, mentions = clean_dataset(df)
        print(f"\nCleaned dataset: {len(cleaned_df)} entries")
        print(f"Top stocks: {mentions.most_common(10)}")
    else:
        print("No raw data found. Run scraper.py first.")
