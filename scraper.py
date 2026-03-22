"""
Reddit Data Scraper for r/IndianStockMarket
Extracts posts and comments with full metadata using PRAW.
Falls back to synthetic data generation when API credentials are unavailable.
"""

import time
import logging
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
from tqdm import tqdm

import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def create_reddit_instance():
    """Authenticate and return a Reddit instance via PRAW."""
    try:
        import praw
    except ImportError:
        logger.error("PRAW not installed. Run: pip install praw")
        return None

    if not config.REDDIT_CLIENT_ID or config.REDDIT_CLIENT_ID == "your_client_id_here":
        logger.warning("Reddit API credentials not configured. See .env.example")
        return None

    try:
        reddit = praw.Reddit(
            client_id=config.REDDIT_CLIENT_ID,
            client_secret=config.REDDIT_CLIENT_SECRET,
            user_agent=config.REDDIT_USER_AGENT,
            username=config.REDDIT_USERNAME or None,
            password=config.REDDIT_PASSWORD or None,
        )
        reddit.user.me()
        logger.info("Successfully authenticated with Reddit API")
        return reddit
    except Exception as e:
        logger.warning(f"Reddit authentication failed: {e}")
        logger.info("Attempting read-only mode...")
        try:
            reddit = praw.Reddit(
                client_id=config.REDDIT_CLIENT_ID,
                client_secret=config.REDDIT_CLIENT_SECRET,
                user_agent=config.REDDIT_USER_AGENT,
            )
            logger.info("Connected in read-only mode")
            return reddit
        except Exception as e2:
            logger.error(f"Read-only mode also failed: {e2}")
            return None


def scrape_posts(reddit, limit=None):
    """
    Scrape posts from r/IndianStockMarket using .new() for chronological order.
    Returns a list of post dictionaries.
    """
    limit = limit or config.POST_LIMIT
    subreddit = reddit.subreddit(config.TARGET_SUBREDDIT)
    posts = []

    logger.info(f"Scraping up to {limit} posts from r/{config.TARGET_SUBREDDIT} (sorted by new)...")

    try:
        for post in tqdm(subreddit.new(limit=limit), total=limit, desc="Scraping posts"):
            post_data = {
                "post_id": post.id,
                "title": post.title,
                "selftext": post.selftext or "",
                "created_utc": datetime.utcfromtimestamp(post.created_utc),
                "score": post.score,
                "upvote_ratio": post.upvote_ratio,
                "num_comments": post.num_comments,
                "author": str(post.author) if post.author else "[deleted]",
                "url": post.url,
                "permalink": f"https://reddit.com{post.permalink}",
                "flair": post.link_flair_text or "",
                "is_self": post.is_self,
                "content_type": "post",
            }
            posts.append(post_data)
            time.sleep(0.1)

    except Exception as e:
        logger.error(f"Error scraping posts: {e}")

    logger.info(f"Scraped {len(posts)} posts")
    return posts


def scrape_comments(reddit, post_ids, max_per_post=50):
    """
    Scrape comments for given post IDs.
    Uses replace_more(limit=0) to expand all comment trees.
    """
    comments = []
    logger.info(f"Scraping comments for {len(post_ids)} posts...")

    for pid in tqdm(post_ids, desc="Scraping comments"):
        try:
            submission = reddit.submission(id=pid)
            submission.comments.replace_more(limit=config.COMMENT_DEPTH)

            count = 0
            for comment in submission.comments.list():
                if count >= max_per_post:
                    break
                if not hasattr(comment, "body"):
                    continue

                comment_data = {
                    "comment_id": comment.id,
                    "post_id": pid,
                    "body": comment.body,
                    "created_utc": datetime.utcfromtimestamp(comment.created_utc),
                    "score": comment.score,
                    "author": str(comment.author) if comment.author else "[deleted]",
                    "is_submitter": comment.is_submitter,
                    "content_type": "comment",
                }
                comments.append(comment_data)
                count += 1

            time.sleep(0.2)

        except Exception as e:
            logger.warning(f"Error scraping comments for post {pid}: {e}")
            continue

    logger.info(f"Scraped {len(comments)} comments total")
    return comments


def generate_synthetic_data(num_posts=800, num_comments=1200):
    """
    Generate realistic synthetic data for r/IndianStockMarket when API is unavailable.
    Mimics real subreddit patterns with Indian stock market terminology.
    """
    import numpy as np
    import random

    logger.info("Generating synthetic dataset (Reddit API unavailable)...")

    np.random.seed(42)
    random.seed(42)

    stock_names = list(config.POPULAR_STOCKS.keys())[:30]

    post_templates_bullish = [
        "{stock} looking very bullish! Target {price} in next {days} days 🚀",
        "Why I'm buying {stock} at current levels - fundamentally strong",
        "{stock} breakout confirmed! Cup and handle pattern on daily chart",
        "Accumulate {stock} on every dip - multibagger potential",
        "{stock} quarterly results amazing! Revenue up {pct}% YoY",
        "{stock} strong support at {price}. Will bounce from here",
        "Golden cross on {stock} daily chart. Time to go long!",
        "{stock} undervalued at current levels. Fair value is {price}+",
        "Just bought {stock} for long term. Fundamentals are solid 💪",
        "{stock} breaking all time high! Next target {price}",
        "Sector rotation into {stock} sector. Load up!",
        "{stock} FII buying increased significantly this quarter",
        "Technical analysis: {stock} ascending triangle breakout imminent",
        "{stock} demand zone at {price}. Adding more to portfolio",
        "Why {stock} will outperform NIFTY in next 6 months",
    ]

    post_templates_bearish = [
        "{stock} is overvalued at current prices. Avoid!",
        "Why I sold all my {stock} holdings - red flags everywhere",
        "{stock} heading for a crash. Death cross on weekly chart ☠️",
        "Beware of {stock} bubble. P/E ratio is insanely high",
        "{stock} resistance at {price}. Will fall from here",
        "Blood bath in {stock} today! Down {pct}% 📉",
        "{stock} promoter pledging shares. Major red flag!",
        "Short {stock} with stop loss at {price}. Target {target_low}",
        "Market crash coming! Book profits in {stock} now",
        "{stock} earnings miss badly. Sell on any bounce",
        "{stock} showing head and shoulders pattern. Breakdown likely",
        "FII selling in {stock} for 5th consecutive week. Avoid!",
        "{stock} supply zone at {price}. Rejection expected",
        "Dead cat bounce in {stock}. Don't fall for it",
        "Stay away from {stock}. Governance issues reported",
    ]

    post_templates_neutral = [
        "{stock} - what are your views? Monthly chart analysis needed",
        "Discussion: Will {stock} sustain above {price}?",
        "Any news about {stock}? Volume spike today",
        "{stock} trading in a range. Waiting for breakout/breakdown",
        "What's happening with {stock} today? Any triggers?",
        "Portfolio review: {stock} position sizing question",
        "Options strategy for {stock} this expiry?",
        "{stock} vs {stock2} - which one for long term?",
        "Sector analysis: Where is the {sector} sector heading?",
        "Market weekly review - NIFTY at {price} levels",
    ]

    comment_templates_bullish = [
        "Absolutely! {stock} is a no brainer at these levels",
        "Added more {stock} today. Will double in 2 years",
        "Strong buy. Target price {price} easily achievable",
        "Holding {stock} since {price}. Not selling anytime soon!",
        "This will go up for sure. Great fundamentals",
        "Bullish on {stock}. Charts don't lie 📈",
        "Best stock in the sector. Accumulate on dips",
        "Agree 100%. Going to {price} minimum",
        "{stock} is the future. Loading up my portfolio",
        "Rally just started. Much more upside left!",
    ]

    comment_templates_bearish = [
        "Disagree. {stock} is going to crash hard",
        "This stock is a trap. Will go down to {price}",
        "Stop loss hit at {price}. Exiting position",
        "Market is going to correct 10% from here. Sell everything",
        "Panic selling will start soon. Book your profits now!",
        "This will tank after results. Poor guidance expected",
        "{stock} is a falling knife. Don't try to catch it",
        "Overvalued garbage. Will crash 30% minimum",
        "Exit {stock} ASAP. Insider selling detected",
        "Don't buy now. Wait for correction to {price}",
    ]

    comment_templates_neutral = [
        "Interesting analysis. Need to see more data though",
        "What's the stop loss for this trade?",
        "Can you share the chart? Want to verify the pattern",
        "Depends on quarterly results. Let's wait and watch",
        "Volume is key here. Without volume, breakout won't sustain",
        "DYOR. Don't blindly follow anyone's advice",
        "What's your time horizon for this trade?",
        "Need more confirmation before entering",
    ]

    sectors = ["IT", "Banking", "Pharma", "Auto", "FMCG", "Metal", "Energy", "Infra"]

    end_date = datetime.utcnow()
    start_date = end_date - timedelta(days=180)

    posts = []
    for i in range(num_posts):
        stock = random.choice(stock_names)
        stock2 = random.choice([s for s in stock_names if s != stock])
        price = random.randint(100, 5000)
        target_low = int(price * random.uniform(0.7, 0.9))
        days = random.choice([7, 14, 30, 60, 90])
        pct = random.randint(5, 40)
        sector = random.choice(sectors)

        random_timestamp = start_date + timedelta(
            seconds=random.randint(0, int((end_date - start_date).total_seconds()))
        )

        sentiment_roll = random.random()
        if sentiment_roll < 0.45:
            template = random.choice(post_templates_bullish)
        elif sentiment_roll < 0.75:
            template = random.choice(post_templates_bearish)
        else:
            template = random.choice(post_templates_neutral)

        title = template.format(
            stock=stock, stock2=stock2, price=price,
            target_low=target_low, days=days, pct=pct, sector=sector
        )

        body_chance = random.random()
        if body_chance < 0.6:
            body = f"Analysis for {stock}. Current price around {price}. "
            if sentiment_roll < 0.45:
                body += f"Strong support visible. RSI oversold. MACD bullish crossover. Target {price + random.randint(50, 500)}."
            elif sentiment_roll < 0.75:
                body += f"Resistance at {price + random.randint(20, 100)}. RSI overbought. Bearish divergence on daily chart."
            else:
                body += f"Consolidating in range. Need to wait for clear direction. Key level at {price}."
        else:
            body = ""

        score = max(0, int(np.random.exponential(10)))
        num_cmts = max(0, int(np.random.exponential(8)))

        posts.append({
            "post_id": f"syn_{i:04d}",
            "title": title,
            "selftext": body,
            "created_utc": random_timestamp,
            "score": score,
            "upvote_ratio": round(random.uniform(0.5, 1.0), 2),
            "num_comments": num_cmts,
            "author": f"user_{random.randint(1000, 9999)}",
            "url": f"https://reddit.com/r/IndianStockMarket/comments/syn_{i:04d}",
            "permalink": f"https://reddit.com/r/IndianStockMarket/comments/syn_{i:04d}",
            "flair": random.choice(["Technical Analysis", "Fundamental", "Discussion", "News", "DD", ""]),
            "is_self": True,
            "content_type": "post",
        })

    comments = []
    post_ids = [p["post_id"] for p in posts]
    for i in range(num_comments):
        parent_post = random.choice(post_ids)
        stock = random.choice(stock_names)
        price = random.randint(100, 5000)

        parent_post_data = next(p for p in posts if p["post_id"] == parent_post)
        comment_time = parent_post_data["created_utc"] + timedelta(
            minutes=random.randint(1, 1440)
        )

        sentiment_roll = random.random()
        if sentiment_roll < 0.40:
            template = random.choice(comment_templates_bullish)
        elif sentiment_roll < 0.70:
            template = random.choice(comment_templates_bearish)
        else:
            template = random.choice(comment_templates_neutral)

        body = template.format(stock=stock, price=price)

        comments.append({
            "comment_id": f"cmt_{i:04d}",
            "post_id": parent_post,
            "body": body,
            "created_utc": comment_time,
            "score": max(0, int(np.random.exponential(5))),
            "author": f"user_{random.randint(1000, 9999)}",
            "is_submitter": random.random() < 0.1,
            "content_type": "comment",
        })

    logger.info(f"Generated {len(posts)} synthetic posts and {len(comments)} synthetic comments")
    return posts, comments


def build_unified_dataset(posts, comments):
    """
    Combine posts and comments into a single unified DataFrame.
    Adds date columns for time-based analysis.
    """
    posts_df = pd.DataFrame(posts)
    comments_df = pd.DataFrame(comments)

    posts_df["text"] = posts_df["title"].fillna("") + " " + posts_df["selftext"].fillna("")
    posts_df["text"] = posts_df["text"].str.strip()

    comments_df["text"] = comments_df["body"].fillna("")

    common_cols = ["text", "created_utc", "score", "content_type"]
    post_id_col = "post_id"

    posts_unified = posts_df[common_cols + [post_id_col]].copy()
    comments_unified = comments_df[common_cols + [post_id_col]].copy()

    unified = pd.concat([posts_unified, comments_unified], ignore_index=True)

    unified["created_utc"] = pd.to_datetime(unified["created_utc"])
    unified["date"] = unified["created_utc"].dt.date
    unified["week"] = unified["created_utc"].dt.isocalendar().week.astype(int)
    unified["year_week"] = (
        unified["created_utc"].dt.isocalendar().year.astype(str) + "-W" +
        unified["created_utc"].dt.isocalendar().week.astype(str).str.zfill(2)
    )
    unified["month"] = unified["created_utc"].dt.to_period("M").astype(str)

    unified = unified.sort_values("created_utc").reset_index(drop=True)

    return unified, posts_df, comments_df


def run_scraper():
    """
    Main scraping pipeline.
    Tries Reddit API first, falls back to synthetic data.
    Returns unified dataset.
    """
    reddit = create_reddit_instance()

    if reddit:
        logger.info("Using Reddit API for data collection")
        posts = scrape_posts(reddit)
        post_ids = [p["post_id"] for p in posts]
        comments = scrape_comments(reddit, post_ids)
    else:
        logger.info("Reddit API unavailable - generating synthetic dataset")
        posts, comments = generate_synthetic_data(num_posts=800, num_comments=1200)

    unified, posts_df, comments_df = build_unified_dataset(posts, comments)

    posts_df.to_csv(config.RAW_DIR / "posts_raw.csv", index=False)
    comments_df.to_csv(config.RAW_DIR / "comments_raw.csv", index=False)
    unified.to_csv(config.RAW_DIR / "unified_raw.csv", index=False)

    logger.info(f"Dataset saved: {len(unified)} total entries ({len(posts_df)} posts, {len(comments_df)} comments)")
    logger.info(f"  Date range: {unified['date'].min()} to {unified['date'].max()}")

    return unified, posts_df, comments_df


if __name__ == "__main__":
    unified, posts_df, comments_df = run_scraper()
    print(f"\nDataset Summary:")
    print(f"  Total entries: {len(unified)}")
    print(f"  Posts: {len(posts_df)}")
    print(f"  Comments: {len(comments_df)}")
    print(f"  Date range: {unified['date'].min()} to {unified['date'].max()}")
    print(f"\nSample entries:")
    print(unified[["text", "created_utc", "score", "content_type"]].head(10).to_string())
