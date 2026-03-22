"""
Stock Price Data Fetcher
Uses yfinance to get actual NSE stock prices for validation.
Falls back to synthetic price data when API is unavailable.
"""

import logging
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import numpy as np

import config

logger = logging.getLogger(__name__)


def load_local_nifty_csv(filepath):
    """
    Load performance data from the provided Nifty-500 CSV.
    Cleans up column names and maps SYMBOL -> 30D Return.
    """
    try:
        df = pd.read_csv(filepath)
        # Clean column names (strip whitespace and newlines)
        df.columns = [c.strip().replace("\n", "").replace("  ", " ") for c in df.columns]
        
        # Mapping: SYMBOL -> Ticker, %CHNG -> return, 30 D %CHNG -> return_30d
        local_prices = []
        for _, row in df.iterrows():
            symbol = str(row.get("SYMBOL", "")).strip()
            if not symbol: continue
            
            # Convert percentage strings (e.g., "17.83") to floats
            def parse_pct(val):
                if isinstance(val, str):
                    val = val.replace(",", "").replace("%", "").strip()
                    if val == "-": return 0.0
                try: return float(val)
                except: return 0.0

            local_prices.append({
                "ticker": symbol,
                "date": pd.Timestamp("2025-01-05"), # Date from filename
                "close": parse_pct(row.get("LTP", 0)),
                "return_30d": parse_pct(row.get("30 D %CHNG", 0)),
                "actual_direction_30d": "Up" if parse_pct(row.get("30 D %CHNG", 0)) > 1.0 
                                       else ("Down" if parse_pct(row.get("30 D %CHNG", 0)) < -1.0 else "Flat")
            })
            
        return pd.DataFrame(local_prices)
    except Exception as e:
        logger.error(f"Failed to load local Nifty CSV: {e}")
        return pd.DataFrame()

def fetch_stock_prices(tickers, start_date, end_date, buffer_days=45):
    """
    Modified to check for local NIFTY-500 CSV first.
    """
    nifty_local = "NIFTY-500-Perfromance 05-Jan-2025.csv"
    if Path(nifty_local).exists():
        logger.info(f"Loading performance metrics from local file: {nifty_local}")
        local_df = load_local_nifty_csv(nifty_local)
        if not local_df.empty:
            return local_df

    # Fallback to yfinance or synthetic
    try:
        import yfinance as yf
    except ImportError:
        logger.warning("yfinance not installed. Using synthetic price data.")
        return generate_synthetic_prices(tickers, start_date, end_date, buffer_days)

    extended_end = pd.Timestamp(end_date) + timedelta(days=buffer_days)
    all_prices = []

    unique_yf_tickers = {}
    for name in tickers:
        if name in config.POPULAR_STOCKS and config.POPULAR_STOCKS[name] is not None:
            yf_ticker = config.POPULAR_STOCKS[name]
            unique_yf_tickers[name] = yf_ticker

    logger.info(f"Fetching prices for {len(unique_yf_tickers)} stocks from {start_date} to {extended_end.date()}...")

    for name, yf_ticker in unique_yf_tickers.items():
        try:
            stock = yf.Ticker(yf_ticker)
            hist = stock.history(start=start_date, end=extended_end)

            if hist.empty:
                logger.warning(f"No price data for {name} ({yf_ticker})")
                continue

            price_data = pd.DataFrame({
                "date": hist.index.date,
                "ticker": name,
                "close": hist["Close"].values,
                "volume": hist["Volume"].values,
            })
            all_prices.append(price_data)
            logger.info(f"  {name}: {len(price_data)} trading days")

        except Exception as e:
            logger.warning(f"  Failed to fetch {name}: {e}")
            continue

    if not all_prices:
        logger.warning("No price data fetched. Falling back to synthetic data.")
        return generate_synthetic_prices(tickers, start_date, end_date, buffer_days)

    prices_df = pd.concat(all_prices, ignore_index=True)
    prices_df["date"] = pd.to_datetime(prices_df["date"])

    prices_df = calculate_forward_returns(prices_df)

    prices_df.to_csv(config.RAW_DIR / "stock_prices.csv", index=False)
    logger.info(f"Fetched prices for {prices_df['ticker'].nunique()} stocks, {len(prices_df)} total records")

    return prices_df


def generate_synthetic_prices(tickers, start_date, end_date, buffer_days=45):
    """
    Generate realistic synthetic price data using geometric Brownian motion.
    Simulates NSE-like price patterns.
    """
    np.random.seed(42)

    extended_end = pd.Timestamp(end_date) + timedelta(days=buffer_days)
    trading_days = pd.bdate_range(start=start_date, end=extended_end)

    stock_params = {
        "RELIANCE": {"start": 2450, "drift": 0.0003, "vol": 0.018},
        "TCS": {"start": 3700, "drift": 0.0002, "vol": 0.015},
        "INFY": {"start": 1550, "drift": 0.0001, "vol": 0.016},
        "HDFCBANK": {"start": 1650, "drift": 0.0002, "vol": 0.014},
        "ICICIBANK": {"start": 980, "drift": 0.0003, "vol": 0.017},
        "SBIN": {"start": 620, "drift": 0.0002, "vol": 0.020},
        "TATAMOTORS": {"start": 640, "drift": 0.0004, "vol": 0.022},
        "TATASTEEL": {"start": 125, "drift": -0.0001, "vol": 0.023},
        "ITC": {"start": 435, "drift": 0.0003, "vol": 0.013},
        "WIPRO": {"start": 420, "drift": 0.0001, "vol": 0.016},
        "ADANIENT": {"start": 2800, "drift": 0.0002, "vol": 0.028},
        "BAJFINANCE": {"start": 7200, "drift": 0.0002, "vol": 0.019},
        "BHARTIARTL": {"start": 920, "drift": 0.0003, "vol": 0.015},
        "HCLTECH": {"start": 1280, "drift": 0.0002, "vol": 0.016},
        "MARUTI": {"start": 10500, "drift": 0.0002, "vol": 0.015},
        "SUNPHARMA": {"start": 1150, "drift": 0.0003, "vol": 0.017},
        "KOTAKBANK": {"start": 1780, "drift": 0.0001, "vol": 0.015},
        "AXISBANK": {"start": 1050, "drift": 0.0002, "vol": 0.018},
        "LT": {"start": 2350, "drift": 0.0002, "vol": 0.016},
        "TITAN": {"start": 3200, "drift": 0.0003, "vol": 0.017},
        "ZOMATO": {"start": 125, "drift": 0.0004, "vol": 0.025},
        "TATAPOWER": {"start": 245, "drift": 0.0003, "vol": 0.022},
        "IRCTC": {"start": 720, "drift": 0.0002, "vol": 0.020},
        "NTPC": {"start": 185, "drift": 0.0002, "vol": 0.016},
        "ONGC": {"start": 175, "drift": 0.0001, "vol": 0.019},
    }

    all_prices = []
    for name in tickers:
        if name in ["NIFTY", "SENSEX", "BANKNIFTY", "NIFTYIT"]:
            continue
        if config.POPULAR_STOCKS.get(name) is None:
            continue

        params = stock_params.get(name, {
            "start": np.random.randint(100, 5000),
            "drift": np.random.uniform(-0.0002, 0.0004),
            "vol": np.random.uniform(0.012, 0.025),
        })

        n_days = len(trading_days)
        returns = np.random.normal(params["drift"], params["vol"], n_days)

        regime_changes = np.random.choice(n_days, size=3, replace=False)
        for rc in regime_changes:
            duration = np.random.randint(5, 20)
            end_idx = min(rc + duration, n_days)
            shock = np.random.uniform(-0.003, 0.003)
            returns[rc:end_idx] += shock

        prices = [params["start"]]
        for r in returns[1:]:
            prices.append(prices[-1] * (1 + r))

        prices = np.array(prices)

        price_data = pd.DataFrame({
            "date": trading_days[:len(prices)],
            "ticker": name,
            "close": np.round(prices, 2),
            "volume": np.random.randint(100000, 10000000, size=len(prices)),
        })
        all_prices.append(price_data)

    if not all_prices:
        logger.warning("No price data generated")
        return pd.DataFrame(columns=["date", "ticker", "close", "volume"])

    prices_df = pd.concat(all_prices, ignore_index=True)
    prices_df["date"] = pd.to_datetime(prices_df["date"])
    prices_df = calculate_forward_returns(prices_df)

    prices_df.to_csv(config.RAW_DIR / "stock_prices.csv", index=False)
    logger.info(f"Generated synthetic prices for {prices_df['ticker'].nunique()} stocks")

    return prices_df


def calculate_forward_returns(prices_df):
    """
    Calculate forward-looking returns at 7, 14, and 30 day horizons.
    Used for validating sentiment predictions.
    """
    results = []

    for ticker in prices_df["ticker"].unique():
        ticker_data = prices_df[prices_df["ticker"] == ticker].sort_values("date").copy()

        for window in config.VALIDATION_WINDOWS:
            col_name = f"return_{window}d"
            ticker_data[col_name] = (
                ticker_data["close"].shift(-window) / ticker_data["close"] - 1
            ) * 100

            dir_col = f"actual_direction_{window}d"
            ticker_data[dir_col] = ticker_data[col_name].apply(
                lambda x: "Up" if x > 0.5 else ("Down" if x < -0.5 else "Flat") if pd.notna(x) else None
            )

        results.append(ticker_data)

    return pd.concat(results, ignore_index=True)


def get_price_on_date(prices_df, ticker, date, look_forward_days=3):
    """
    Get closing price for a ticker on or near a specific date.
    Looks forward up to look_forward_days if exact date is a non-trading day.
    """
    date = pd.Timestamp(date)
    ticker_prices = prices_df[prices_df["ticker"] == ticker].sort_values("date")

    for offset in range(look_forward_days + 1):
        check_date = date + timedelta(days=offset)
        match = ticker_prices[ticker_prices["date"].dt.date == check_date.date()]
        if not match.empty:
            return match.iloc[0]

    return None


if __name__ == "__main__":
    test_tickers = ["RELIANCE", "TCS", "INFY", "HDFCBANK", "SBIN", "TATAMOTORS", "ITC"]
    start = datetime.now() - timedelta(days=210)
    end = datetime.now()

    prices = fetch_stock_prices(test_tickers, start, end)
    print(f"\nPrice data: {len(prices)} records for {prices['ticker'].nunique()} stocks")
    print(f"Date range: {prices['date'].min().date()} to {prices['date'].max().date()}")
    print(f"\nSample:\n{prices.head(10)}")
