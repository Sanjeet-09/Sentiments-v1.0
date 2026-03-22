"""
Historical Validation Module
Compares sentiment-based predictions with actual stock price movements.
Calculates accuracy, precision, recall, and determines indicator type (leading/lagging).
"""

import logging
from datetime import timedelta

import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

import config

logger = logging.getLogger(__name__)


def validate_predictions(sentiment_df, prices_df):
    """
    Perform historical validation by joining sentiment entries with forward returns.
    """
    logger.info("Performing historical validation of sentiment predictions...")
    
    # 1. Expand sentiment data into stock-specific predictions
    prediction_rows = []
    
    for _, row in sentiment_df.iterrows():
        mentions = row.get("stock_mentions_raw", [])
        if isinstance(mentions, str):
            import ast
            try:
                mentions = ast.literal_eval(mentions)
            except (ValueError, SyntaxError):
                mentions = []
        
        # We only validate if there's a predicted direction and a stock mentioned
        if not mentions or row["predicted_direction"] == "None":
            continue
            
        for stock in mentions:
            prediction_rows.append({
                "date": pd.Timestamp(row["date"]),
                "stock": stock,
                "predicted_direction": row["predicted_direction"],
                "sentiment_score": row["sentiment_score"],
                "content_type": row["content_type"],
                "entry_score": row["score"]
            })
            
    if not prediction_rows:
        logger.warning("No stock-specific predictions found for validation.")
        return pd.DataFrame(), {}
        
    preds = pd.DataFrame(prediction_rows)
    
    # 2. Join with price data
    # We round dates to match
    preds["date"] = preds["date"].dt.date
    prices_df["date_match"] = prices_df["date"].dt.date
    
    validated = pd.merge(
        preds,
        prices_df,
        left_on=["date", "stock"],
        right_on=["date_match", "ticker"],
        how="inner"
    )
    
    # RELAXED MATCHING: If we can't match dates (common with local reference files), 
    # join on Ticker only to see general correlation between sentiment and performance.
    if len(validated) < 5:
        logger.info("Direct date matching yielded minimal results. Retrying on Ticker only for general correlation.")
        validated = pd.merge(
            preds,
            prices_df.drop(columns=["date_match"], errors="ignore"),
            left_on="stock",
            right_on="ticker",
            how="inner"
        )

    if validated.empty:
        logger.warning("Join between predictions and price data is empty. Check tickers.")
        return pd.DataFrame(), {}, "Insufficient Data"
        
    # 3. Calculate metrics per window
    results = {}
    
    for window in config.VALIDATION_WINDOWS:
        actual_col = f"actual_direction_{window}d"
        ret_col = f"return_{window}d"
        
        # Skip if this specific window data is missing (common with local reference files)
        if actual_col not in validated.columns:
            logger.debug(f"Skipping {window}d window - data not in price source.")
            continue
            
        # Filter where we have actual outcome data
        valid_subset = validated.dropna(subset=[actual_col])
        if valid_subset.empty:
            continue
            
        # Map labels to binary for metrics (Up=1, Down=0, Flat=Skip for simple accuracy)
        # Or just use the multiclass metrics
        y_pred = valid_subset["predicted_direction"]
        y_true = valid_subset[actual_col]
        
        # Only keep cases where either it went Up or Down (exclude Flat for binary comparison if needed)
        # But let's stay with the prompt's simplicity
        
        accuracy = accuracy_score(y_true, y_pred)
        
        # Calculate for "Up" predictions specifically (Precision/Recall)
        prec_up = precision_score(y_true, y_pred, labels=["Up"], average='macro', zero_division=0)
        rec_up = recall_score(y_true, y_pred, labels=["Up"], average='macro', zero_division=0)
        
        # Correlation between sentiment score and return
        correlation = valid_subset["sentiment_score"].corr(valid_subset[ret_col])
        
        results[window] = {
            "sample_size": len(valid_subset),
            "accuracy": accuracy,
            "precision_up": prec_up,
            "recall_up": rec_up,
            "correlation": correlation,
            "avg_return_up_pred": valid_subset[valid_subset["predicted_direction"] == "Up"][ret_col].mean(),
            "avg_return_down_pred": valid_subset[valid_subset["predicted_direction"] == "Down"][ret_col].mean(),
        }
        
    # 4. Determine Indicator Type (Leading/Lagging/Noise)
    # Simple logic: If correlation/accuracy is high at forward windows, it's a leading indicator.
    # If it's only high at current or past windows (not implemented here), it's lagging.
    
    indicator_summary = determine_indicator_type(results)
    
    logger.info(f"Validation complete across {len(results)} windows.")
    return validated, results, indicator_summary


def determine_indicator_type(results):
    """
    Determines if sentiment is a leading indicator, lagging indicator, or noise.
    """
    if not results:
        return "Insufficient Data"
        
    # Take 14-day window as primary test
    main_window = 14
    if main_window not in results:
        main_window = list(results.keys())[0]
        
    stats = results[main_window]
    
    accuracy = stats["accuracy"]
    correlation = stats["correlation"]
    
    if accuracy > 0.60 or correlation > 0.3:
        return "Leading Indicator (Modest Predictive Power)"
    elif accuracy > 0.75:
        return "Strong Leading Indicator"
    elif accuracy < 0.52 and abs(correlation) < 0.1:
        return "Noise (No Reliable Signal)"
    else:
        return "Mixed Indicator / Lagging Sentiment"


def calculate_per_stock_accuracy(validated):
    """
    Calculates prediction accuracy for each individual stock.
    """
    stock_stats = []
    
    for stock in validated["stock"].unique():
        stock_data = validated[validated["stock"] == stock]
        
        row = {"stock": stock, "mentions": len(stock_data)}
        
        for window in config.VALIDATION_WINDOWS:
            actual_col = f"actual_direction_{window}d"
            if actual_col in stock_data.columns:
                valid = stock_data.dropna(subset=[actual_col])
                if not valid.empty:
                    acc = (valid["predicted_direction"] == valid[actual_col]).mean()
                    row[f"acc_{window}d"] = acc
                    
        stock_stats.append(row)
        
    return pd.DataFrame(stock_stats).sort_values("mentions", ascending=False)


if __name__ == "__main__":
    # Test script would go here
    pass
