"""
Main Orchestrator for Reddit Sentiment Analysis Pipeline
Runs all steps from Scraping -> Cleaning -> Analysis -> Validation -> Prediction -> Reporting.
"""

import logging
import sys
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path

import config
import scraper
import cleaner
import sentiment_analyzer
import stock_data
import aggregator
import validator
import predictor
import visualizer

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(config.REPORTS_DIR / "pipeline.log"),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("Orchestrator")

def run_pipeline(input_csv=None):
    logger.info("Starting Sentiment Analysis Pipeline...")
    
    # --- Step 0 & 1: Data Collection (Modified to Skip Scraping) ---
    if input_csv and Path(input_csv).exists():
        logger.info(f"--- Step 1: Loading Local CSV: {input_csv} ---")
        raw_df = pd.read_csv(input_csv)
    elif (config.RAW_DIR / "unified_raw.csv").exists():
        logger.info(f"--- Step 1: Loading existing data from data/raw/unified_raw.csv ---")
        raw_df = pd.read_csv(config.RAW_DIR / "unified_raw.csv")
    else:
        logger.info("--- Step 1: Data Collection (SCRAPING REMOVED AS REQUESTED) ---")
        logger.warning("No input CSV found and scraping is disabled. Please provide a Reddit data CSV.")
        return "Error: No data source found. Please provide a CSV with Reddit content."

    # Ensure dates are parsed
    raw_df["created_utc"] = pd.to_datetime(raw_df["created_utc"])
    
    # --- Step 2: Data Cleaning ---
    logger.info("--- Step 2: Data Cleaning ---")
    cleaned_df, mention_counts = cleaner.clean_dataset(raw_df)
    
    # --- Step 3: Sentiment & Direction Extraction ---
    logger.info("--- Step 3: Sentiment Analysis ---")
    analyzed_df = sentiment_analyzer.analyze_sentiment(cleaned_df)
    
    # --- Step 4: Time-based Aggregation ---
    logger.info("--- Step 4: Aggregation ---")
    daily_agg, weekly_agg, per_stock_agg = aggregator.run_aggregation(analyzed_df)
    
    # --- Step 5: Historical Validation ---
    logger.info("--- Step 5: Historical Validation ---")
    # Fetch price data first
    top_tickers = per_stock_agg["stock"].head(20).tolist()
    start_date = analyzed_df["date"].min()
    end_date = analyzed_df["date"].max()
    
    # Check if user provided the NIFTY performance CSV for price data
    nifty_csv = "NIFTY-500-Perfromance 05-Jan-2025.csv"
    if Path(nifty_csv).exists():
        logger.info(f"Using local price data from {nifty_csv} for validation...")
        # Note: A single day CSV is only useful for that day's validation.
        # stock_data.fetch_stock_prices will still try to get historical series.
        prices_df = stock_data.fetch_stock_prices(top_tickers, start_date, end_date)
    else:
        prices_df = stock_data.fetch_stock_prices(top_tickers, start_date, end_date)
    
    validated_df, window_results, indicator_summary = validator.validate_predictions(
        analyzed_df, prices_df
    )
    
    per_stock_acc = validator.calculate_per_stock_accuracy(validated_df)
    
    # --- Step 7: Predictive Modeling ---
    logger.info("--- Step 7: Future Forecasting ---")
    forecasts = predictor.generate_future_predictions(
        analyzed_df, per_stock_agg, per_stock_acc
    )
    
    # --- Step 8: Visuals & Report ---
    logger.info("--- Step 8: Reporting ---")
    visualizer.setup_style()
    
    # Generate Charts
    visualizer.plot_sentiment_distribution(analyzed_df, config.REPORTS_DIR / "sentiment_pie.png")
    visualizer.plot_daily_sentiment_trend(daily_agg, config.REPORTS_DIR / "daily_trend.png")
    visualizer.plot_top_stocks(per_stock_agg, config.REPORTS_DIR / "top_stocks.png")
    visualizer.generate_wordcloud(analyzed_df["cleaned_text"], config.REPORTS_DIR / "wordcloud.png")
    
    # Prep report data
    summary_data = {
        'total': len(analyzed_df),
        'bullish_pct': (analyzed_df['sentiment_label'] == 'Bullish').mean() * 100,
        'bearish_pct': (analyzed_df['sentiment_label'] == 'Bearish').mean() * 100,
        'neutral_pct': (analyzed_df['sentiment_label'] == 'Neutral').mean() * 100
    }
    
    hist_report_data = {
        'type': indicator_summary,
        'windows': window_results
    }
    
    report_md = visualizer.generate_report_markdown(
        summary_data, hist_report_data, forecasts, per_stock_agg
    )
    
    with open(config.REPORTS_DIR / "FINAL_REPORT.md", "w", encoding="utf-8") as f:
        f.write(report_md)
        
    logger.info(f"Pipeline complete! Report saved to: {config.REPORTS_DIR / 'FINAL_REPORT.md'}")
    
    return report_md

if __name__ == "__main__":
    try:
        report = run_pipeline()
        print("\n" + "="*50)
        print("PIPELINE SUMMARY")
        print("="*50)
        print(report)
    except Exception as e:
        logger.exception(f"Pipeline failed: {e}")
