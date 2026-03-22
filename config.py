"""
Configuration module for the Reddit Sentiment Analysis Pipeline.
Loads credentials from .env file and defines all project constants.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ─────────────────────────────────────────────
# Project Paths
# ─────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
CLEANED_DIR = DATA_DIR / "cleaned"
RESULTS_DIR = DATA_DIR / "results"
REPORTS_DIR = BASE_DIR / "reports"

for d in [RAW_DIR, CLEANED_DIR, RESULTS_DIR, REPORTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────
# Reddit API Credentials
# ─────────────────────────────────────────────
REDDIT_CLIENT_ID = os.getenv("REDDIT_CLIENT_ID", "")
REDDIT_CLIENT_SECRET = os.getenv("REDDIT_CLIENT_SECRET", "")
REDDIT_USER_AGENT = os.getenv("REDDIT_USER_AGENT", "IndianStockMarketSentiment/1.0")
REDDIT_USERNAME = os.getenv("REDDIT_USERNAME", "")
REDDIT_PASSWORD = os.getenv("REDDIT_PASSWORD", "")

# ─────────────────────────────────────────────
# Scraping Configuration
# ─────────────────────────────────────────────
TARGET_SUBREDDIT = "IndianStockMarket"
POST_LIMIT = 1000
COMMENT_DEPTH = 0
SORT_METHOD = "new"
SCRAPE_MONTHS = 6

# ─────────────────────────────────────────────
# Sentiment Analysis
# ─────────────────────────────────────────────
BULLISH_KEYWORDS = [
    "bullish", "buy", "long", "breakout", "rally", "moon", "bottom",
    "accumulate", "undervalued", "upside", "target", "support",
    "strong buy", "multibagger", "green", "profit booking",
    "all time high", "ath", "rocket", "surge", "pump",
    "growth", "uptrend", "reversal", "bounce", "recovery",
    "golden cross", "cup and handle", "ascending", "demand zone"
]

BEARISH_KEYWORDS = [
    "bearish", "sell", "short", "crash", "dump", "fall", "red",
    "overvalued", "downside", "resistance", "stop loss", "correction",
    "bubble", "panic", "blood bath", "circuit", "tank", "plunge",
    "decline", "downtrend", "breakdown", "death cross", "descending",
    "supply zone", "head and shoulders", "double top", "trap"
]

DIRECTION_UP_PATTERNS = [
    r"will\s+(go\s+)?up", r"gonna\s+rise", r"expect\s+(a\s+)?rise",
    r"target\s+\d+", r"heading\s+(to\s+)?\d+", r"break(ing)?\s+out",
    r"buy\s+on\s+dip", r"good\s+entry", r"accumulate",
    r"next\s+leg\s+up", r"bounce\s+back", r"reversal\s+coming"
]

DIRECTION_DOWN_PATTERNS = [
    r"will\s+(go\s+)?down", r"gonna\s+(crash|fall)", r"will\s+crash",
    r"expect\s+(a\s+)?(fall|decline|crash)", r"sell\s+off",
    r"avoid", r"stay\s+away", r"over\s*valued", r"bubble",
    r"head(ing)?\s+lower", r"more\s+downside", r"dead\s+cat\s+bounce"
]

# ─────────────────────────────────────────────
# Indian Stock Tickers (NSE)
# ─────────────────────────────────────────────
POPULAR_STOCKS = {
    "RELIANCE": "RELIANCE.NS",
    "TCS": "TCS.NS",
    "INFY": "INFY.NS",
    "INFOSYS": "INFY.NS",
    "HDFCBANK": "HDFCBANK.NS",
    "HDFC BANK": "HDFCBANK.NS",
    "HDFC": "HDFCBANK.NS",
    "ICICIBANK": "ICICIBANK.NS",
    "ICICI": "ICICIBANK.NS",
    "SBIN": "SBIN.NS",
    "SBI": "SBIN.NS",
    "TATAMOTORS": "TATAMOTORS.NS",
    "TATA MOTORS": "TATAMOTORS.NS",
    "TATASTEEL": "TATASTEEL.NS",
    "TATA STEEL": "TATASTEEL.NS",
    "ITC": "ITC.NS",
    "WIPRO": "WIPRO.NS",
    "ADANIENT": "ADANIENT.NS",
    "ADANI": "ADANIENT.NS",
    "ADANIPOWER": "ADANIPOWER.NS",
    "ADANIPORTS": "ADANIPORTS.NS",
    "BAJFINANCE": "BAJFINANCE.NS",
    "BAJAJ FINANCE": "BAJFINANCE.NS",
    "BHARTIARTL": "BHARTIARTL.NS",
    "AIRTEL": "BHARTIARTL.NS",
    "HCLTECH": "HCLTECH.NS",
    "HCL": "HCLTECH.NS",
    "MARUTI": "MARUTI.NS",
    "SUNPHARMA": "SUNPHARMA.NS",
    "TATACHEM": "TATACHEM.NS",
    "TECHM": "TECHM.NS",
    "TECH MAHINDRA": "TECHM.NS",
    "KOTAKBANK": "KOTAKBANK.NS",
    "KOTAK": "KOTAKBANK.NS",
    "AXISBANK": "AXISBANK.NS",
    "AXIS BANK": "AXISBANK.NS",
    "LT": "LT.NS",
    "LARSEN": "LT.NS",
    "ULTRACEMCO": "ULTRACEMCO.NS",
    "NESTLEIND": "NESTLEIND.NS",
    "ASIANPAINT": "ASIANPAINT.NS",
    "ASIAN PAINTS": "ASIANPAINT.NS",
    "POWERGRID": "POWERGRID.NS",
    "NTPC": "NTPC.NS",
    "HINDUNILVR": "HINDUNILVR.NS",
    "HUL": "HINDUNILVR.NS",
    "JSWSTEEL": "JSWSTEEL.NS",
    "JSW STEEL": "JSWSTEEL.NS",
    "ONGC": "ONGC.NS",
    "COALINDIA": "COALINDIA.NS",
    "COAL INDIA": "COALINDIA.NS",
    "BPCL": "BPCL.NS",
    "IOC": "IOC.NS",
    "GAIL": "GAIL.NS",
    "ZOMATO": "ZOMATO.NS",
    "PAYTM": "PAYTM.NS",
    "NYKAA": "NYKAA.NS",
    "IRCTC": "IRCTC.NS",
    "TATAPOWER": "TATAPOWER.NS",
    "TATA POWER": "TATAPOWER.NS",
    "TITAN": "TITAN.NS",
    "DMART": "DMART.NS",
    "BAJAJFINSV": "BAJAJFINSV.NS",
    "M&M": "M&M.NS",
    "MAHINDRA": "M&M.NS",
    "HEROMOTOCO": "HEROMOTOCO.NS",
    "HERO": "HEROMOTOCO.NS",
    "EICHERMOT": "EICHERMOT.NS",
    "NIFTY": None,
    "SENSEX": None,
    "BANKNIFTY": None,
    "NIFTYIT": None,
}

# ─────────────────────────────────────────────
# Validation Windows (in days)
# ─────────────────────────────────────────────
VALIDATION_WINDOWS = [7, 14, 30]

# ─────────────────────────────────────────────
# Prediction Configuration
# ─────────────────────────────────────────────
PREDICTION_LOOKBACK_DAYS = 14
MIN_MENTIONS_FOR_PREDICTION = 5
CONFIDENCE_THRESHOLD = 0.6
