import streamlit as st
import yfinance as yf
import pandas as pd
from textblob import TextBlob
from newsapi import NewsApiClient
import requests
from bs4 import BeautifulSoup
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime
import sqlite3
import math
import os

# -------------------------------
# CONFIG
# -------------------------------
st.set_page_config(page_title="Stock Sentiment Dashboard", layout="wide")
st.title("📊 Stock Sentiment Dashboard")

# ================================================================
# DATABASE SETUP (SQLite)
# ================================================================
DB_FILE = "sentiment_dashboard.db"

def get_db():
    """Get a database connection."""
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row  # lets us access columns by name
    return conn

def init_db():
    """
    Create all tables if they don't exist.
    3 tables:
      - sentiment_history : daily combined score per symbol
      - news_cache        : fetched news articles + sentiment score
      - reddit_cache      : fetched reddit posts + sentiment score
    """
    conn = get_db()
    c = conn.cursor()

    c.execute("""
        CREATE TABLE IF NOT EXISTS sentiment_history (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol    TEXT    NOT NULL,
            date      TEXT    NOT NULL,
            time      TEXT    NOT NULL,
            score     REAL    NOT NULL,
            run_at    TEXT    NOT NULL
        )
    """)

    c.execute("""
        CREATE TABLE IF NOT EXISTS news_cache (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol     TEXT NOT NULL,
            title      TEXT NOT NULL,
            source     TEXT,
            polarity   REAL,
            fetched_at TEXT NOT NULL
        )
    """)

    c.execute("""
        CREATE TABLE IF NOT EXISTS reddit_cache (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol      TEXT NOT NULL,
            title       TEXT NOT NULL,
            subreddit   TEXT,
            upvotes     INTEGER,
            polarity    REAL,
            fetched_at  TEXT NOT NULL
        )
    """)

    conn.commit()
    conn.close()

# Initialize DB on every run
init_db()

# -------------------------------
# DB HELPER FUNCTIONS
# -------------------------------
def record_sentiment(symbol, score):
    """Save sentiment score on every run with full timestamp."""
    now = datetime.utcnow()
    today = now.strftime("%Y-%m-%d")
    time_now = now.strftime("%H:%M:%S")
    run_at = now.strftime("%Y-%m-%d %H:%M:%S")
    conn = get_db()
    conn.execute(
        "INSERT INTO sentiment_history (symbol, date, time, score, run_at) VALUES (?, ?, ?, ?, ?)",
        (symbol, today, time_now, round(score, 4), run_at)
    )
    conn.commit()
    conn.close()

def load_history(symbol):
    """Load all sentiment runs for a symbol (last 500 entries)."""
    conn = get_db()
    rows = conn.execute("""
        SELECT date, time, score, run_at FROM sentiment_history
        WHERE symbol = ?
        ORDER BY run_at ASC
        LIMIT 500
    """, (symbol,)).fetchall()
    conn.close()
    return [{"date": r["date"], "time": r["time"], "score": r["score"], "run_at": r["run_at"]} for r in rows]

def save_news_to_db(symbol, articles_data):
    """Cache news articles with their sentiment scores."""
    fetched_at = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
    conn = get_db()
    # Clear old entries for this symbol (keep fresh)
    conn.execute("DELETE FROM news_cache WHERE symbol = ?", (symbol,))
    for a in articles_data:
        conn.execute("""
            INSERT INTO news_cache (symbol, title, source, polarity, fetched_at)
            VALUES (?, ?, ?, ?, ?)
        """, (symbol, a["title"], a.get("label", ""), a["polarity"], fetched_at))
    conn.commit()
    conn.close()

def save_reddit_to_db(symbol, posts, scores):
    """Cache reddit posts with their sentiment scores."""
    fetched_at = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
    conn = get_db()
    conn.execute("DELETE FROM reddit_cache WHERE symbol = ?", (symbol,))
    for p, score in zip(posts, scores):
        conn.execute("""
            INSERT INTO reddit_cache (symbol, title, subreddit, upvotes, polarity, fetched_at)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (symbol, p["title"], p["subreddit"], p["score"], score, fetched_at))
    conn.commit()
    conn.close()

def load_news_from_db(symbol):
    """Load cached news from DB for display in history."""
    conn = get_db()
    rows = conn.execute("""
        SELECT title, source, polarity, fetched_at
        FROM news_cache WHERE symbol = ?
        ORDER BY fetched_at DESC
    """, (symbol,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]

def load_reddit_from_db(symbol):
    """Load cached reddit posts from DB."""
    conn = get_db()
    rows = conn.execute("""
        SELECT title, subreddit, upvotes, polarity, fetched_at
        FROM reddit_cache WHERE symbol = ?
        ORDER BY fetched_at DESC
    """, (symbol,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]

# -------------------------------
# SIDEBAR INPUT
# -------------------------------
st.sidebar.header("Settings")

# ✅ FEATURE: Multiple stock comparison
raw_input = st.sidebar.text_input(
    "Enter Stock Symbol(s)", "AAPL",
    help="Enter one or more symbols separated by commas, e.g. AAPL, MSFT, NVDA"
)
stock_symbols = [s.strip().upper() for s in raw_input.split(",") if s.strip()]
if not stock_symbols:
    st.error("Please enter at least one stock symbol.")
    st.stop()

# Warn if too many symbols
if len(stock_symbols) > 5:
    st.sidebar.warning("Max 5 symbols recommended for performance.")
    stock_symbols = stock_symbols[:5]

# Date range
st.sidebar.markdown("### 📅 Date Range")
period_options = {
    "1 Month": "1mo",
    "3 Months": "3mo",
    "6 Months": "6mo",
    "1 Year": "1y",
    "2 Years": "2y",
}
selected_period_label = st.sidebar.selectbox("Select Period", list(period_options.keys()), index=2)
selected_period = period_options[selected_period_label]

# -------------------------------
# NEWS API
# -------------------------------
newsapi = NewsApiClient(api_key="b1a58620ad2a4982b622550be2936e6b")

# -------------------------------
# CACHED FETCHERS
# -------------------------------
@st.cache_data(ttl=300, show_spinner=False)
def fetch_stock_data(symbol, period):
    data = yf.download(symbol, period=period, auto_adjust=True)
    return data

@st.cache_data(ttl=600, show_spinner=False)
def fetch_news(symbol):
    try:
        news = newsapi.get_everything(
            q=f"{symbol} stock",
            language="en",
            sort_by="publishedAt",
            page_size=10,
        )
        return news["articles"], None
    except Exception as e:
        return [], str(e)

@st.cache_data(ttl=600, show_spinner=False)
def fetch_google_news(symbol):
    try:
        url = f"https://news.google.com/rss/search?q={symbol}+stock"
        response = requests.get(url, timeout=5)
        soup = BeautifulSoup(response.content, features="xml")
        items = soup.find_all("item")[:10]
        return [
            {
                "title": item.title.text,
                "description": item.description.text if item.description else "",
                "publishedAt": item.pubDate.text if item.pubDate else None,
            }
            for item in items
        ], None
    except Exception as e:
        return [], str(e)

# ✅ Reddit fetcher — no API key needed
@st.cache_data(ttl=300, show_spinner=False)
def fetch_reddit(symbol):
    """
    Fetches latest posts mentioning the symbol from r/wallstreetbets and r/stocks.
    Uses Reddit's public JSON API — no key required.
    """
    headers = {"User-Agent": "StockSentimentDashboard/1.0"}
    subreddits = ["wallstreetbets", "stocks", "investing"]
    posts = []
    for sub in subreddits:
        try:
            url = f"https://www.reddit.com/r/{sub}/search.json?q={symbol}&sort=new&limit=10&restrict_sr=1"
            resp = requests.get(url, headers=headers, timeout=5)
            if resp.status_code != 200:
                continue
            data = resp.json()
            for item in data.get("data", {}).get("children", []):
                p = item.get("data", {})
                posts.append({
                    "title": p.get("title", ""),
                    "body": p.get("selftext", ""),
                    "score": p.get("score", 0),        # Reddit upvotes
                    "num_comments": p.get("num_comments", 0),
                    "created_utc": p.get("created_utc", None),
                    "subreddit": sub,
                    "url": p.get("url", ""),
                })
        except Exception:
            continue
    return posts, None if posts else "No Reddit posts found"

def compute_reddit_sentiment(posts):
    """
    Runs TextBlob on Reddit post titles + body.
    Weights by recency and upvote score.
    Returns (avg_score, positive_count, negative_count, neutral_count, total)
    """
    scores = []
    positive, negative, neutral = 0, 0, 0
    now = datetime.utcnow()

    for p in posts:
        text = p["title"] + " " + p["body"]
        polarity = TextBlob(text).sentiment.polarity

        # Recency weight
        weight = 1.0
        if p["created_utc"]:
            try:
                pub = datetime.utcfromtimestamp(p["created_utc"])
                hours_old = max((now - pub).total_seconds() / 3600, 0)
                weight = max(0.5 ** (hours_old / 24), 0.1)
            except Exception:
                weight = 1.0

        # Boost weight for highly upvoted posts (log scale)
        upvote_boost = 1 + math.log1p(max(p["score"], 0)) / 10
        weight *= upvote_boost

        if polarity > 0.05:
            positive += 1
        elif polarity < -0.05:
            negative += 1
        else:
            neutral += 1

        scores.append(polarity * weight)

    avg = sum(scores) / len(scores) if scores else 0
    return avg, positive, negative, neutral, len(posts)

def compute_weighted_sentiment(articles):
    """Returns (weighted_avg_score, labels, per_article_list)"""
    sentiments, weights, labels = [], [], []
    seen_titles = set()
    now = datetime.utcnow()
    article_data = []

    for article in articles:
        title = article.get("title", "") if isinstance(article, dict) else article.title.text
        if not title or title in seen_titles:
            continue
        seen_titles.add(title)

        content = title
        if isinstance(article, dict):
            content += " " + str(article.get("description", "") or "")

        polarity = TextBlob(content).sentiment.polarity

        pub_date_str = article.get("publishedAt") if isinstance(article, dict) else None
        weight = 1.0
        if pub_date_str:
            try:
                pub_date = datetime.strptime(pub_date_str[:19], "%Y-%m-%dT%H:%M:%S")
                hours_old = max((now - pub_date).total_seconds() / 3600, 0)
                weight = max(0.5 ** (hours_old / 24), 0.1)
            except Exception:
                weight = 1.0

        sentiments.append(polarity)
        weights.append(weight)

        if polarity > 0.05:
            labels.append("Positive")
        elif polarity < -0.05:
            labels.append("Negative")
        else:
            labels.append("Neutral")

        article_data.append({
            "title": title,
            "polarity": polarity,
            "weight": weight,
            "label": labels[-1],
        })

    total_weight = sum(weights)
    weighted_avg = sum(s * w for s, w in zip(sentiments, weights)) / total_weight if total_weight else 0
    return weighted_avg, labels, article_data

# ================================================================
# SECTION 1: PRICE COMPARISON (multi-stock)
# ================================================================
st.header("📈 Price Comparison")

all_close = {}
all_data = {}

with st.spinner("Fetching stock data..."):
    for sym in stock_symbols:
        try:
            d = fetch_stock_data(sym, selected_period)
            if d.empty:
                st.warning(f"No data for {sym}, skipping.")
                continue
            if isinstance(d.columns, pd.MultiIndex):
                d.columns = d.columns.get_level_values(0)
            d.index = pd.to_datetime(d.index)
            d = d.sort_index().ffill()
            all_data[sym] = d
            all_close[sym] = d["Close"]
        except Exception as e:
            st.warning(f"Failed to fetch {sym}: {e}")

if not all_data:
    st.error("Could not load data for any symbol.")
    st.stop()

# --- Metrics row ---
metric_cols = st.columns(len(all_data))
for col, (sym, d) in zip(metric_cols, all_data.items()):
    close = d["Close"]
    latest = float(close.iloc[-1])
    prev = float(close.iloc[-2])
    change = latest - prev
    col.metric(f"💰 {sym}", f"${latest:.2f}", f"{change:+.2f}")

# --- Normalized price chart (base 100) for fair comparison ---
if len(stock_symbols) > 1:
    st.markdown("#### Normalized Price (Base = 100 at start of period)")
    fig_cmp, ax_cmp = plt.subplots(figsize=(5, 2.5))
    for sym, close in all_close.items():
        normalized = (close / close.iloc[0]) * 100
        ax_cmp.plot(normalized.index, normalized, label=sym, linewidth=1.8)
    ax_cmp.set_title(f"Normalized Price Comparison — {selected_period_label}")
    ax_cmp.set_ylabel("Indexed Price (start = 100)")
    ax_cmp.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    ax_cmp.xaxis.set_major_locator(mdates.MonthLocator())
    plt.setp(ax_cmp.xaxis.get_majorticklabels(), rotation=30, ha="right")
    ax_cmp.legend()
    ax_cmp.grid(True)
    fig_cmp.tight_layout()
    st.pyplot(fig_cmp)
else:
    # Single stock: show raw price with MAs
    sym = list(all_data.keys())[0]
    d = all_data[sym]
    close = d["Close"]
    d["MA20"] = close.rolling(20).mean()
    d["MA50"] = close.rolling(50).mean()
    fig_s, ax_s = plt.subplots(figsize=(5, 2.5))
    ax_s.plot(d.index, close, label="Close", linewidth=1.5)
    ax_s.plot(d.index, d["MA20"], label="MA20", linestyle="--")
    ax_s.plot(d.index, d["MA50"], label="MA50", linestyle="--")
    ax_s.set_title(f"{sym} — {selected_period_label}")
    ax_s.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    ax_s.xaxis.set_major_locator(mdates.MonthLocator())
    plt.setp(ax_s.xaxis.get_majorticklabels(), rotation=30, ha="right")
    ax_s.legend()
    ax_s.grid(True)
    fig_s.tight_layout()
    st.pyplot(fig_s)

# --- RSI (one chart per symbol, side by side if multiple) ---
st.markdown("#### 📉 RSI Indicator")
rsi_cols = st.columns(len(all_data))
for col, (sym, d) in zip(rsi_cols, all_data.items()):
    close = d["Close"]
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    rs = gain.rolling(14).mean() / loss.rolling(14).mean()
    rsi = (100 - (100 / (1 + rs))).clip(0, 100).ffill()

    fig_r, ax_r = plt.subplots(figsize=(4, 2.2))
    ax_r.plot(rsi.index, rsi, color="purple", linewidth=1.2, label="RSI")
    ax_r.axhline(70, linestyle="--", color="red", linewidth=0.8, label="Overbought (70)")
    ax_r.axhline(30, linestyle="--", color="green", linewidth=0.8, label="Oversold (30)")
    ax_r.fill_between(rsi.index, rsi, 70, where=(rsi >= 70), alpha=0.2, color="red")
    ax_r.fill_between(rsi.index, rsi, 30, where=(rsi <= 30), alpha=0.2, color="green")
    ax_r.set_ylim(0, 100)
    ax_r.set_title(f"{sym} RSI")
    ax_r.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    ax_r.xaxis.set_major_locator(mdates.MonthLocator())
    plt.setp(ax_r.xaxis.get_majorticklabels(), rotation=30, ha="right")
    ax_r.grid(True)
    fig_r.tight_layout()
    col.pyplot(fig_r)

# ================================================================
# SECTION 2: NEWS + STOCKTWITS SENTIMENT (per symbol)
# ================================================================
st.header("📰 News & Social Sentiment")

summary_rows = []  # for comparison table

for sym in all_data.keys():
    with st.expander(f"📌 {sym} — News & Social Sentiment", expanded=(len(all_data) == 1)):

        # --- NEWS ---
        st.markdown("#### 📰 News Sentiment")
        with st.spinner(f"Fetching news for {sym}..."):
            articles, err = fetch_news(sym)
            if not articles:
                if err:
                    st.warning(f"News API failed: {err}. Trying Google News...")
                articles, _ = fetch_google_news(sym)

        news_avg = 0.0
        news_labels = []
        if not articles:
            st.warning(f"No news found for {sym}.")
        else:
            news_avg, news_labels, article_data = compute_weighted_sentiment(articles)
            # ✅ Save news to DB
            save_news_to_db(sym, article_data)
            for a in article_data:
                if a["label"] == "Positive":
                    st.success(f"🟢 {a['title']}")
                elif a["label"] == "Negative":
                    st.error(f"🔴 {a['title']}")
                else:
                    st.info(f"⚪ {a['title']}")
                st.write(f"Sentiment: {a['polarity']:.2f} | ⏱ Weight: {a['weight']:.2f}x")
                st.markdown("---")
            st.markdown(f"**News Sentiment Score: `{news_avg:.2f}`**")

        # --- REDDIT ---
        st.markdown("#### 🤖 Reddit Social Sentiment")
        with st.spinner(f"Fetching Reddit posts for {sym}..."):
            posts, rd_err = fetch_reddit(sym)

        rd_avg = 0.0
        positive_count = negative_count = neutral_count = 0

        if not posts:
            st.warning(f"No Reddit posts found for {sym}.")
        else:
            rd_avg, positive_count, negative_count, neutral_count, total = compute_reddit_sentiment(posts)

            # ✅ Save reddit posts to DB
            reddit_polarities = [TextBlob(p["title"] + " " + p["body"]).sentiment.polarity for p in posts]
            save_reddit_to_db(sym, posts, reddit_polarities)

            # Summary metrics
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("💬 Total Posts", total)
            m2.metric("🟢 Positive", positive_count)
            m3.metric("🔴 Negative", negative_count)
            m4.metric("😐 Neutral", neutral_count)

            # Show latest 5 posts
            st.markdown("**Latest Reddit posts:**")
            for p in posts[:5]:
                polarity = TextBlob(p["title"] + " " + p["body"]).sentiment.polarity
                sub_label = f"r/{p['subreddit']} · ⬆️ {p['score']}"
                if polarity > 0.05:
                    st.success(f"🟢 {p['title']}")
                elif polarity < -0.05:
                    st.error(f"🔴 {p['title']}")
                else:
                    st.info(f"⚪ {p['title']}")
                st.caption(sub_label)
            st.markdown(f"**Reddit Sentiment Score: `{rd_avg:.2f}`**")

        # --- COMBINED SCORE (60% news, 40% Reddit) ---
        if articles and posts:
            combined_avg = round(0.6 * news_avg + 0.4 * rd_avg, 4)
            source_note = "News (60%) + Reddit (40%)"
        elif articles:
            combined_avg = round(news_avg, 4)
            source_note = "News only"
        elif posts:
            combined_avg = round(rd_avg, 4)
            source_note = "Reddit only"
        else:
            combined_avg = 0.0
            source_note = "No data"

        st.markdown(f"**🔀 Combined Score: `{combined_avg:.2f}` ({source_note})**")

        record_sentiment(sym, combined_avg)

        if combined_avg > 0.1:
            action = "BUY"
        elif combined_avg < -0.1:
            action = "SELL"
        else:
            action = "HOLD"

        summary_rows.append({
            "Symbol": sym,
            "Weighted Sentiment": combined_avg,
            "Action": action,
            "Labels": news_labels,
            "Positive": positive_count,
            "Negative": negative_count,
        })

# ================================================================
# SECTION 3: SENTIMENT COMPARISON TABLE
# ================================================================
if len(summary_rows) > 0:
    st.header("📊 Sentiment Comparison")

    cols = st.columns(len(summary_rows))
    for col, row in zip(cols, summary_rows):
        score = row["Weighted Sentiment"]
        action = row["Action"]
        emoji = "📈" if action == "BUY" else ("📉" if action == "SELL" else "😐")
        score_str = f"{score:.2f}" if score is not None else "N/A"
        col.metric(f"{emoji} {row['Symbol']}", f"Score: {score_str}", action)

    # Sentiment distribution side by side
    if any("Labels" in r for r in summary_rows):
        st.markdown("#### Sentiment Distribution per Symbol")
        dist_cols = st.columns(len(summary_rows))
        for col, row in zip(dist_cols, summary_rows):
            if "Labels" not in row:
                continue
            df_labels = pd.DataFrame(row["Labels"], columns=["Sentiment"])
            counts = df_labels["Sentiment"].value_counts().reindex(
                ["Positive", "Neutral", "Negative"]
            ).fillna(0)
            fig_d, ax_d = plt.subplots(figsize=(2.8, 2.2))
            bars = ax_d.bar(
                ["Positive", "Neutral", "Negative"],
                [counts.get("Positive", 0), counts.get("Neutral", 0), counts.get("Negative", 0)],
                color=["#2ecc71", "#95a5a6", "#e74c3c"]
            )
            ax_d.set_title(row["Symbol"])
            ax_d.set_ylabel("Count")
            ax_d.set_ylim(0, max(counts.max() + 1, 3))
            fig_d.tight_layout()
            col.pyplot(fig_d, clear_figure=True)

# ================================================================
# SECTION 4: HISTORICAL SENTIMENT CHART
# ================================================================
st.header("📅 Historical Sentiment Trend")

tracked_symbols = [s for s in all_data.keys()]
has_history = any(len(load_history(s)) > 0 for s in tracked_symbols)

if not has_history:
    st.info(
        "No historical data yet — sentiment scores are saved to the database each time you run the dashboard. "
        "Come back tomorrow to see your first trend line!"
    )
else:
    fig_h, ax_h = plt.subplots(figsize=(5, 2.5))
    all_dates = []

    for sym in tracked_symbols:
        entries = load_history(sym)
        if not entries:
            continue
        dates = [datetime.strptime(e["run_at"], "%Y-%m-%d %H:%M:%S") for e in entries]
        scores = [e["score"] for e in entries]
        all_dates.extend(dates)
        ax_h.plot(dates, scores, marker="o", markersize=4, label=sym, linewidth=1.8)

    ax_h.axhline(0.1, linestyle="--", color="green", linewidth=0.8, alpha=0.8, label="BUY threshold")
    ax_h.axhline(-0.1, linestyle="--", color="red", linewidth=0.8, alpha=0.8, label="SELL threshold")
    ax_h.axhline(0, linestyle="-", color="gray", linewidth=0.5, alpha=0.4)
    ax_h.set_ylim(-1, 1)
    ax_h.set_ylabel("Weighted Sentiment Score")
    ax_h.set_title("Sentiment Score Over Time (SQLite DB)")

    if all_dates:
        x_min = min(all_dates) - pd.Timedelta(days=1)
        x_max = max(all_dates) + pd.Timedelta(days=1)
        ax_h.set_xlim(x_min, x_max)

    date_range_days = (max(all_dates) - min(all_dates)).days if len(all_dates) > 1 else 1
    if date_range_days <= 14:
        ax_h.xaxis.set_major_locator(mdates.DayLocator(interval=1))
        ax_h.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    elif date_range_days <= 60:
        ax_h.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0))
        ax_h.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    else:
        ax_h.xaxis.set_major_locator(mdates.MonthLocator())
        ax_h.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))

    plt.setp(ax_h.xaxis.get_majorticklabels(), rotation=30, ha="right")
    ax_h.legend()
    ax_h.grid(True, alpha=0.4)
    fig_h.tight_layout()
    st.pyplot(fig_h)

    # ✅ Raw DB tables in expanders
    with st.expander("📋 View sentiment history (DB)"):
        all_entries = []
        for sym in tracked_symbols:
            for e in load_history(sym):
                all_entries.append({
                    "Symbol": sym,
                    "Date": e["date"],
                    "Time (UTC)": e["time"],
                    "Run At": e["run_at"],
                    "Score": e["score"]
                })
        if all_entries:
            hist_df = pd.DataFrame(all_entries).sort_values("Run At", ascending=False)
            st.dataframe(hist_df, use_container_width=True)

    with st.expander("📰 View cached news (DB)"):
        for sym in tracked_symbols:
            rows = load_news_from_db(sym)
            if rows:
                st.markdown(f"**{sym}**")
                st.dataframe(pd.DataFrame(rows), use_container_width=True)

    with st.expander("🤖 View cached Reddit posts (DB)"):
        for sym in tracked_symbols:
            rows = load_reddit_from_db(sym)
            if rows:
                st.markdown(f"**{sym}**")
                st.dataframe(pd.DataFrame(rows), use_container_width=True)

# ================================================================
# INVESTMENT SUGGESTION + DISCLAIMER
# ================================================================
st.header("💡 Investment Suggestions")

for row in summary_rows:
    score = row["Weighted Sentiment"]
    action = row["Action"]
    if action == "BUY":
        st.success(f"🟢 **{row['Symbol']}** — Suggested Action: **BUY** (score: {score:.2f})")
    elif action == "SELL":
        st.error(f"🔴 **{row['Symbol']}** — Suggested Action: **SELL** (score: {score:.2f})")
    else:
        score_str = f"{score:.2f}" if score is not None else "N/A"
        st.warning(f"🟡 **{row['Symbol']}** — Suggested Action: **HOLD** (score: {score_str})")

st.warning(
    "⚠️ **Disclaimer:** These suggestions are based on news and Reddit social sentiment analysis "
    "and do not constitute financial advice. Sentiment analysis has significant limitations "
    "and should not be used as the sole basis for any investment decision. "
    "Past sentiment trends do not guarantee future stock performance. "
    "Please consult a qualified financial advisor before making any investment decisions."
)

# -------------------------------
# FOOTER
# -------------------------------
st.markdown("---")
st.markdown("Built with ❤️ using Streamlit")