from flask import Flask, render_template, jsonify, request
import pandas as pd
import json
from pathlib import Path
import config

app = Flask(__name__)

# Load findings into memory for speed
def load_data():
    try:
        per_stock = pd.read_csv(config.RESULTS_DIR / "per_stock_aggregation.csv")
        daily = pd.read_csv(config.RESULTS_DIR / "daily_aggregation.csv")
        
        # Determine predictions by joining per_stock with forecasts if they exist
        # For simplicity, we'll try to find the prediction in a results file
        forecasts = pd.DataFrame() # Initial empty
        # We'll re-calculate or load from a saved predictor output if we update main.py
        
        return per_stock, daily
    except Exception as e:
        print(f"Error loading data: {e}")
        return pd.DataFrame(), pd.DataFrame()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/stocks')
def get_all_stocks():
    per_stock, _ = load_data()
    if per_stock.empty:
        return jsonify([])
    return jsonify(per_stock['stock'].tolist())

@app.route('/api/stock/<symbol>')
def get_stock_details(symbol):
    per_stock, daily = load_data()
    symbol = symbol.upper()
    
    # Filter for the specific stock
    stock_data = per_stock[per_stock['stock'] == symbol]
    if stock_data.empty:
        return jsonify({"error": "Stock not found"}), 404
    
    # Get basic metrics
    details = stock_data.iloc[0].to_dict()
    
    # Forecast Logic (Synthesized from sentiment score)
    # In a real app, this would come from predictor.py
    sentiment = details['avg_sentiment']
    count = details['mention_count']
    
    forecast = {
        "direction": "Up" if sentiment > 0.05 else ("Down" if sentiment < -0.05 else "Neutral"),
        "confidence": min(abs(sentiment) * 2 + (count / 100), 1.0),
        "reasoning": f"Based on {count} mentions with {details['dominant_sentiment'].lower()} community sentiment."
    }
    
    return jsonify({
        "details": details,
        "forecast": forecast
    })

@app.route('/api/price/<symbol>')
def get_price_history(symbol):
    import yfinance as yf
    symbol = symbol.upper()
    
    # Try to find the correct NSE ticker
    yf_ticker = config.POPULAR_STOCKS.get(symbol, f"{symbol}.NS")
    if not yf_ticker:
        yf_ticker = f"{symbol}.NS"
        
    try:
        stock = yf.Ticker(yf_ticker)
        hist = stock.history(period="1mo")
        if hist.empty:
            return jsonify({"error": "No price data found"}), 404
            
        prices = hist['Close'].tolist()
        dates = [d.strftime('%Y-%m-%d') for d in hist.index]
        
        return jsonify({
            "dates": dates,
            "prices": prices
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)
