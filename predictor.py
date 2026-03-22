"""
Predictive Modeling Module
Generates forward-looking predictions based on recent sentiment trends and historical reliability.
"""

import logging
from datetime import datetime, timedelta

import pandas as pd
import numpy as np

import config

logger = logging.getLogger(__name__)


def generate_future_predictions(sentiment_df, historical_stats_df, per_stock_accuracy=None):
    """
    Generate predictions for the next 1-4 weeks based on recent sentiment.
    
    Args:
        sentiment_df: Full sentiment dataset
        historical_stats_df: Per-stock aggregation
        per_stock_accuracy: Historical accuracy per stock from validator
    """
    logger.info("Generating future forecasts based on collective sentiment...")
    
    # 1. Filter for recent data (last 1-2 weeks)
    now = sentiment_df["created_utc"].max()
    cutoff = now - timedelta(days=config.PREDICTION_LOOKBACK_DAYS)
    recent_df = sentiment_df[sentiment_df["created_utc"] >= cutoff].copy()
    
    if recent_df.empty:
        logger.warning("No recent data found for prediction.")
        return pd.DataFrame()
        
    # 2. Extract per-stock recent sentiment
    stock_recent = []
    
    for _, row in recent_df.iterrows():
        mentions = row.get("stock_mentions_raw", [])
        if isinstance(mentions, str):
            import ast
            try: mentions = ast.literal_eval(mentions)
            except: mentions = []
        
        for stock in mentions:
            stock_recent.append({
                "stock": stock,
                "sentiment_score": row["sentiment_score"],
                "direction": row["predicted_direction"],
                "weight": 1 + (row["score"] / 100) # Weight by Reddit engagement
            })
            
    if not stock_recent:
        return pd.DataFrame()
        
    recent_stock_df = pd.DataFrame(stock_recent)
    
    # 3. Aggregate recent sentiment
    forecasts = recent_stock_df.groupby("stock").agg(
        mention_count=("sentiment_score", "count"),
        avg_sentiment=("sentiment_score", "mean"),
        weighted_sentiment=("sentiment_score", lambda x: np.average(x, weights=recent_stock_df.loc[x.index, "weight"])),
        up_votes=("direction", lambda x: (x == "Up").sum()),
        down_votes=("direction", lambda x: (x == "Down").sum()),
    ).reset_index()
    
    # 4. Filter by minimum volume
    forecasts = forecasts[forecasts["mention_count"] >= config.MIN_MENTIONS_FOR_PREDICTION].copy()
    
    # 5. Assign Directions and Confidence Scores
    def calculate_confidence(row):
        # Base confidence from sentiment spread
        total_votes = row["up_votes"] + row["down_votes"]
        if total_votes == 0:
            vote_conf = 0.5
        else:
            vote_conf = max(row["up_votes"], row["down_votes"]) / total_votes
            
        # Strength of sentiment
        strength_conf = abs(row["weighted_sentiment"])
        
        # Volume confidence (more mentions = more reliable crowd)
        volume_conf = min(row["mention_count"] / 20, 1.0) * 0.2
        
        # Combine
        confidence = (vote_conf * 0.5) + (strength_conf * 0.3) + volume_conf
        
        # Historical factor if available
        if per_stock_accuracy is not None and not per_stock_accuracy.empty:
            hist_acc = per_stock_accuracy[per_stock_accuracy["stock"] == row["stock"]]
            if not hist_acc.empty:
                # Use 14-day accuracy as weight
                h_acc = hist_acc.iloc[0].get("acc_14d", 0.5)
                confidence = (confidence * 0.7) + (h_acc * 0.3)
                
        return min(confidence, 1.0)

    forecasts["predicted_direction"] = forecasts.apply(
        lambda r: "Up" if r["weighted_sentiment"] > 0 else "Down", axis=1
    )
    
    forecasts["confidence_score"] = forecasts.apply(calculate_confidence, axis=1)
    
    # 6. Reasoning generation
    def generate_reasoning(row):
        sentiment = "Bullish" if row["weighted_sentiment"] > 0 else "Bearish"
        vol = "high" if row["mention_count"] > 15 else "moderate"
        trend = "strongly" if abs(row["weighted_sentiment"]) > 0.4 else "cautiously"
        
        return f"{vol.capitalize()} discussion volume with {trend} {sentiment.lower()} sentiment. " \
               f"Social sentiment lead of {abs(row['up_votes'] - row['down_votes'])} mentions."

    forecasts["reasoning"] = forecasts.apply(generate_reasoning, axis=1)
    
    forecasts = forecasts.sort_values("confidence_score", ascending=False)
    
    return forecasts


if __name__ == "__main__":
    pass
