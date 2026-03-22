"""
Visualization & Reporting Module
Generates charts and formatted summaries for the sentiment analysis.
"""

import logging
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import pandas as pd
import config

logger = logging.getLogger(__name__)

def setup_style():
    """Configure premium look for charts."""
    try:
        sns.set_theme(style="whitegrid", palette="viridis")
        plt.rcParams['figure.figsize'] = (12, 7)
        plt.rcParams['axes.titlesize'] = 16
        plt.rcParams['axes.labelsize'] = 12
    except:
        pass

def plot_sentiment_distribution(df, output_path):
    """Plot pie chart of overall sentiment."""
    plt.figure(figsize=(8, 8))
    counts = df['sentiment_label'].value_counts()
    colors = ['#2ecc71', '#95a5a6', '#e74c3c'] # Green, Grey, Red
    
    plt.pie(counts, labels=counts.index, autopct='%1.1f%%', 
            startangle=140, colors=[colors[i % 3] for i in range(len(counts))])
    plt.title("Overall Market Sentiment (r/IndianStockMarket)")
    plt.savefig(output_path)
    plt.close()

def plot_daily_sentiment_trend(daily_df, output_path):
    """Plot daily sentiment score and moving average."""
    plt.figure(figsize=(14, 7))
    
    # Area for sentiment
    plt.fill_between(daily_df['date'], daily_df['avg_sentiment'], alpha=0.3, color='skyblue')
    
    # Line for moving average
    sns.lineplot(data=daily_df, x='date', y='sentiment_ma7', label='7-Day MA', linewidth=3, color='navy')
    
    plt.axhline(0, color='red', linestyle='--', alpha=0.5)
    plt.title("Daily Sentiment Trend - r/IndianStockMarket")
    plt.ylabel("Sentiment Score (-1 to +1)")
    plt.savefig(output_path)
    plt.close()

def plot_top_stocks(per_stock_df, output_path):
    """Bar chart of most discussed stocks."""
    plt.figure(figsize=(12, 8))
    top_stocks = per_stock_df.head(15)
    
    sns.barplot(data=top_stocks, x='mention_count', y='stock', hue='dominant_sentiment', 
                palette={'Bullish': '#2ecc71', 'Bearish': '#e74c3c', 'Mixed': '#f1c40f'})
    
    plt.title("Most Discussed Stocks and Their Sentiment")
    plt.xlabel("Number of Mentions")
    plt.savefig(output_path)
    plt.close()

def generate_wordcloud(text_series, output_path):
    """Generate WordCloud of popular financial terms."""
    text = " ".join(text_series.astype(str))
    wordcloud = WordCloud(width=800, height=400, background_color='white', 
                          colormap='Dark2', max_words=100).generate(text)
    
    plt.figure(figsize=(15, 7.5))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis("off")
    plt.savefig(output_path)
    plt.close()

def generate_report_markdown(summary_data, historical_data, prediction_df, per_stock_df):
    """Generate the final report string in markdown format."""
    
    # A. Sentiment Summary
    total = summary_data['total']
    bullish = summary_data['bullish_pct']
    bearish = summary_data['bearish_pct']
    mood = "Strongly Bullish" if bullish > 60 else ("Bearish" if bearish > 50 else "Cautiously Optimistic")
    
    report = f"""# Market Sentiment Analysis Report: r/IndianStockMarket
*Generated on: {datetime.now().strftime('%Y-%m-%d')}*

## A. Sentiment Summary
- **Overall Market Mood:** {mood}
- **Total Entries Analyzed:** {total}
- **Sentiment Breakdown:**
    - 🟢 **Bullish:** {bullish:.1f}%
    - 🔴 **Bearish:** {bearish:.1f}%
    - ⚪ **Neutral:** {summary_data['neutral_pct']:.1f}%

## B. Historical Performance & Validation
- **Indicator Type:** {historical_data.get('type', 'Under Analysis')}
- **Validation Accuracy per Window:**
"""
    for win, stats in historical_data.get('windows', {}).items():
        report += f"    - **{win}-Day Window:** {stats['accuracy']*100:.1f}% accurate (r={stats['correlation']:.2f})\n"
        
    report += "\n## C. Current Trends (Top Stocks)\n"
    report += "| Stock Ticker | Mentions | Sentiment Score | Dominant Mood |\n"
    report += "|--------------|----------|-----------------|---------------|\n"
    for _, r in per_stock_df.head(10).iterrows():
        report += f"| {r['stock']} | {r['mention_count']} | {r['avg_sentiment']:.2f} | {r['dominant_sentiment']} |\n"
        
    report += "\n## D. Forward Predictions (Up to 30 Days)\n"
    if prediction_df.empty:
        report += "*Insufficient recent data for reliable predictions.*\n"
    else:
        report += "| Stock | Predicted | Confidence | Reasoning |\n"
        report += "|-------|-----------|------------|-----------|\n"
        for _, r in prediction_df.head(8).iterrows():
            conf_stars = "⭐" * int(r['confidence_score'] * 5)
            report += f"| **{r['stock']}** | {r['predicted_direction']} | {conf_stars} ({r['confidence_score']:.2f}) | {r['reasoning']} |\n"
            
    report += f"""
## E. Critical Evaluation & Limitations
1. **Sarcasm & Slang:** VADER may misinterpret Indian financial sarcasm (e.g., "Reliance to the moon" while being ironic).
2. **Herd Behavior:** reddit sentiment often suffers from echo chambers; high discussion volume doesn't always equal smart money.
3. **External Shocks:** This analysis does not account for sudden global news, RBI policy changes, or war, which override crowd sentiment.
4. **Data Lag:** PRAW results depend on when the scrape occurs.
"""
    return report
