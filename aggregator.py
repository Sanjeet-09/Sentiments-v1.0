"""
Time-Based Aggregation Module
Groups sentiment data by daily/weekly periods and tracks stock mention trends.
"""

import logging
from collections import Counter

import pandas as pd
import numpy as np

import config

logger = logging.getLogger(__name__)


def aggregate_daily(df):
    """
    Aggregate sentiment data on a daily basis.

    Returns DataFrame with columns:
    - date, total_posts, bullish_count, bearish_count, neutral_count
    - bullish_pct, bearish_pct, neutral_pct
    - avg_sentiment, median_sentiment
    - up_predictions, down_predictions
    - top_stocks
    """
    df["date"] = pd.to_datetime(df["date"])

    daily = df.groupby("date").agg(
        total_entries=("sentiment_label", "count"),
        bullish_count=("sentiment_label", lambda x: (x == "Bullish").sum()),
        bearish_count=("sentiment_label", lambda x: (x == "Bearish").sum()),
        neutral_count=("sentiment_label", lambda x: (x == "Neutral").sum()),
        avg_sentiment=("sentiment_score", "mean"),
        median_sentiment=("sentiment_score", "median"),
        std_sentiment=("sentiment_score", "std"),
        up_predictions=("predicted_direction", lambda x: (x == "Up").sum()),
        down_predictions=("predicted_direction", lambda x: (x == "Down").sum()),
        avg_score=("score", "mean"),
    ).reset_index()

    daily["bullish_pct"] = (daily["bullish_count"] / daily["total_entries"] * 100).round(1)
    daily["bearish_pct"] = (daily["bearish_count"] / daily["total_entries"] * 100).round(1)
    daily["neutral_pct"] = (daily["neutral_count"] / daily["total_entries"] * 100).round(1)

    daily["sentiment_ratio"] = (
        daily["bullish_count"] / daily["bearish_count"].replace(0, 1)
    ).round(2)

    daily["net_sentiment"] = daily["bullish_count"] - daily["bearish_count"]

    if "stock_mentions_raw" in df.columns:
        daily_stocks = df.groupby("date")["stock_mentions_raw"].apply(
            lambda x: _get_top_stocks(x)
        ).reset_index()
        daily_stocks.columns = ["date", "top_stocks"]
        daily = daily.merge(daily_stocks, on="date", how="left")
    else:
        daily["top_stocks"] = ""

    daily = daily.sort_values("date").reset_index(drop=True)

    daily["sentiment_ma7"] = daily["avg_sentiment"].rolling(window=7, min_periods=1).mean()
    daily["volume_ma7"] = daily["total_entries"].rolling(window=7, min_periods=1).mean()

    return daily


def aggregate_weekly(df):
    """
    Aggregate sentiment data on a weekly basis.
    """
    if "year_week" not in df.columns:
        df["year_week"] = (
            df["created_utc"].dt.isocalendar().year.astype(str) + "-W" +
            df["created_utc"].dt.isocalendar().week.astype(str).str.zfill(2)
        )

    weekly = df.groupby("year_week").agg(
        total_entries=("sentiment_label", "count"),
        bullish_count=("sentiment_label", lambda x: (x == "Bullish").sum()),
        bearish_count=("sentiment_label", lambda x: (x == "Bearish").sum()),
        neutral_count=("sentiment_label", lambda x: (x == "Neutral").sum()),
        avg_sentiment=("sentiment_score", "mean"),
        median_sentiment=("sentiment_score", "median"),
        up_predictions=("predicted_direction", lambda x: (x == "Up").sum()),
        down_predictions=("predicted_direction", lambda x: (x == "Down").sum()),
        start_date=("date", "min"),
        end_date=("date", "max"),
    ).reset_index()

    weekly["bullish_pct"] = (weekly["bullish_count"] / weekly["total_entries"] * 100).round(1)
    weekly["bearish_pct"] = (weekly["bearish_count"] / weekly["total_entries"] * 100).round(1)
    weekly["neutral_pct"] = (weekly["neutral_count"] / weekly["total_entries"] * 100).round(1)

    weekly["net_sentiment"] = weekly["bullish_count"] - weekly["bearish_count"]

    return weekly.sort_values("year_week").reset_index(drop=True)


def aggregate_by_stock(df):
    """
    Aggregate sentiment data per stock ticker.
    Only includes stocks with sufficient mention count.
    """
    stock_rows = []

    if "stock_mentions_raw" not in df.columns:
        logger.warning("No stock_mentions_raw column. Skipping per-stock aggregation.")
        return pd.DataFrame()

    for _, row in df.iterrows():
        mentions = row.get("stock_mentions_raw", [])
        if isinstance(mentions, str):
            try:
                import ast
                mentions = ast.literal_eval(mentions)
            except (ValueError, SyntaxError):
                mentions = []

        for stock in mentions:
            stock_rows.append({
                "stock": stock,
                "sentiment_score": row["sentiment_score"],
                "sentiment_label": row["sentiment_label"],
                "predicted_direction": row["predicted_direction"],
                "date": row["date"],
                "created_utc": row["created_utc"],
                "score": row.get("score", 0),
            })

    if not stock_rows:
        return pd.DataFrame()

    stock_df = pd.DataFrame(stock_rows)

    per_stock = stock_df.groupby("stock").agg(
        mention_count=("sentiment_score", "count"),
        avg_sentiment=("sentiment_score", "mean"),
        median_sentiment=("sentiment_score", "median"),
        std_sentiment=("sentiment_score", "std"),
        bullish_count=("sentiment_label", lambda x: (x == "Bullish").sum()),
        bearish_count=("sentiment_label", lambda x: (x == "Bearish").sum()),
        neutral_count=("sentiment_label", lambda x: (x == "Neutral").sum()),
        up_predictions=("predicted_direction", lambda x: (x == "Up").sum()),
        down_predictions=("predicted_direction", lambda x: (x == "Down").sum()),
        avg_engagement=("score", "mean"),
        first_mention=("date", "min"),
        last_mention=("date", "max"),
    ).reset_index()

    per_stock["bullish_pct"] = (per_stock["bullish_count"] / per_stock["mention_count"] * 100).round(1)
    per_stock["bearish_pct"] = (per_stock["bearish_count"] / per_stock["mention_count"] * 100).round(1)
    per_stock["dominant_sentiment"] = per_stock.apply(
        lambda r: "Bullish" if r["bullish_count"] > r["bearish_count"]
        else ("Bearish" if r["bearish_count"] > r["bullish_count"] else "Mixed"),
        axis=1
    )

    per_stock = per_stock.sort_values("mention_count", ascending=False).reset_index(drop=True)

    return per_stock


def get_stock_daily_sentiment(df, stock_name):
    """Get daily sentiment timeseries for a specific stock."""
    if "stock_mentions_raw" not in df.columns:
        return pd.DataFrame()

    stock_entries = df[df["stock_mentions_raw"].apply(
        lambda x: stock_name in (x if isinstance(x, list) else [])
    )]

    if stock_entries.empty:
        return pd.DataFrame()

    daily = stock_entries.groupby("date").agg(
        entries=("sentiment_score", "count"),
        avg_sentiment=("sentiment_score", "mean"),
        bullish_pct=("sentiment_label", lambda x: (x == "Bullish").mean() * 100),
    ).reset_index()

    return daily


def _get_top_stocks(stock_lists, top_n=5):
    """Get top N mentioned stocks from a series of stock lists."""
    all_stocks = []
    for stocks in stock_lists:
        if isinstance(stocks, list):
            all_stocks.extend(stocks)
        elif isinstance(stocks, str):
            try:
                import ast
                all_stocks.extend(ast.literal_eval(stocks))
            except (ValueError, SyntaxError):
                pass
    counter = Counter(all_stocks)
    top = counter.most_common(top_n)
    return ", ".join([f"{s}({c})" for s, c in top]) if top else ""


def run_aggregation(df):
    """
    Execute full aggregation pipeline.
    Returns daily, weekly, and per-stock aggregations.
    """
    logger.info("Running time-based aggregation...")

    daily = aggregate_daily(df)
    weekly = aggregate_weekly(df)
    per_stock = aggregate_by_stock(df)

    daily.to_csv(config.RESULTS_DIR / "daily_aggregation.csv", index=False)
    weekly.to_csv(config.RESULTS_DIR / "weekly_aggregation.csv", index=False)
    if not per_stock.empty:
        per_stock.to_csv(config.RESULTS_DIR / "per_stock_aggregation.csv", index=False)

    logger.info(f"Aggregation complete:")
    logger.info(f"  Daily: {len(daily)} days")
    logger.info(f"  Weekly: {len(weekly)} weeks")
    logger.info(f"  Stocks tracked: {len(per_stock)}")

    if not per_stock.empty:
        logger.info(f"  Top 5 stocks by mentions:")
        for _, row in per_stock.head(5).iterrows():
            logger.info(
                f"    {row['stock']}: {row['mention_count']} mentions, "
                f"sentiment={row['avg_sentiment']:.3f} ({row['dominant_sentiment']})"
            )

    return daily, weekly, per_stock


if __name__ == "__main__":
    import ast
    data_path = config.CLEANED_DIR / "sentiment_analyzed.csv"
    if data_path.exists():
        df = pd.read_csv(data_path)
        df["created_utc"] = pd.to_datetime(df["created_utc"])
        df["date"] = pd.to_datetime(df["date"])
        if "stock_mentions_raw" in df.columns:
            df["stock_mentions_raw"] = df["stock_mentions_raw"].apply(
                lambda x: ast.literal_eval(x) if isinstance(x, str) else []
            )
        daily, weekly, per_stock = run_aggregation(df)
        print(f"\nDaily aggregation:\n{daily.head()}")
        print(f"\nWeekly aggregation:\n{weekly.head()}")
        print(f"\nTop stocks:\n{per_stock.head(10)}")
    else:
        print("No sentiment data found. Run sentiment_analyzer.py first.")
