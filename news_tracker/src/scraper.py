# src/scraper.py

import feedparser
import pandas as pd
import os

# -----------------------------
# Step 0: Ensure data folder exists
# -----------------------------
os.makedirs("data", exist_ok=True)

# -----------------------------
# Step 1: List of RSS feeds
# -----------------------------
feeds = [
    "http://feeds.bbci.co.uk/news/world/rss.xml",
    "http://rss.cnn.com/rss/edition.rss",
    "https://www.reutersagency.com/feed/?best-sectors=world"
]

# -----------------------------
# Step 2: Fetch articles from feeds
# -----------------------------
all_articles = []

for feed in feeds:
    news_feed = feedparser.parse(feed)
    for entry in news_feed.entries:
        all_articles.append({
            "title": entry.title,
            "link": entry.link,
            "source": feed.split("/")[2],
            "date": entry.published if "published" in entry else "",
            "snippet": entry.summary if "summary" in entry else ""
        })

# -----------------------------
# Step 3: Convert to DataFrame
# -----------------------------
df = pd.DataFrame(all_articles)

# -----------------------------
# Step 4: Save to CSV
# -----------------------------
csv_path = "data/news_data.csv"
df.to_csv(csv_path, index=False)
print(f"Scraping done! Saved {len(df)} articles to {csv_path}")
