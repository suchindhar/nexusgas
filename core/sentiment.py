# ============================================
# core/sentiment.py
# News + sentiment. This is where the original app crashed: it called
# analyze_sentiment() but never defined it. Fixed here, with a real
# fallback so the page never crashes even if vaderSentiment isn't
# installed.
#
# Source choice: NewsAPI's free tier is developer-only (no production
# use, 100 req/day, often 429s on a public deploy) — a bad fit for
# something a recruiter will actually click. Google News RSS is free,
# keyless, and has no such restriction, so it's the default; NewsAPI
# is kept as an optional enhancement if the user supplies a key.
# ============================================
from __future__ import annotations
import xml.etree.ElementTree as ET
from urllib.parse import quote_plus

import numpy as np
import requests
import streamlit as st

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    _VADER = SentimentIntensityAnalyzer()
except ImportError:
    _VADER = None

# Tiny lexicon fallback so sentiment never hard-fails if vaderSentiment
# isn't installed in the deploy environment.
_POS_WORDS = {"rise", "rises", "rising", "surge", "surges", "gain", "gains", "rally",
              "record", "recover", "recovery", "boost", "high", "higher", "strong", "growth"}
_NEG_WORDS = {"fall", "falls", "falling", "drop", "drops", "plunge", "plunges", "crash",
              "low", "lower", "weak", "decline", "declines", "shortage", "cut", "cuts", "loss"}


def analyze_sentiment(text: str) -> float:
    """Returns a score in [-1, 1]. Always defined — this is the fix
    for the NameError."""
    if not text:
        return 0.0
    if _VADER is not None:
        return _VADER.polarity_scores(text)["compound"]

    words = text.lower().split()
    pos = sum(w.strip(".,!?") in _POS_WORDS for w in words)
    neg = sum(w.strip(".,!?") in _NEG_WORDS for w in words)
    if pos + neg == 0:
        return 0.0
    return (pos - neg) / (pos + neg)


def sentiment_label(score: float) -> tuple[str, str]:
    if score > 0.2:
        return "Positive", "🟢"
    elif score < -0.2:
        return "Negative", "🔴"
    return "Neutral", "🟡"


@st.cache_data(ttl=900, show_spinner=False)
def fetch_news_rss(query: str = "Henry Hub natural gas price", limit: int = 12) -> list[dict]:
    """Free, keyless, real-time-ish (RSS updates continuously). No
    account or API key needed, so it works the moment someone clones
    the repo."""
    url = f"https://news.google.com/rss/search?q={quote_plus(query)}&hl=en-US&gl=US&ceid=US:en"
    try:
        r = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        root = ET.fromstring(r.content)
        articles = []
        for item in root.findall(".//item")[:limit]:
            title = item.findtext("title", default="")
            link = item.findtext("link", default="")
            pub_date = item.findtext("pubDate", default="")
            source_el = item.find("source")
            source = source_el.text if source_el is not None else "Google News"
            articles.append({"title": title, "url": link, "publishedAt": pub_date, "source": source})
        return articles
    except Exception:
        return []


@st.cache_data(ttl=900, show_spinner=False)
def fetch_news_newsapi(api_key: str, query: str = "natural gas prices") -> list[dict]:
    if not api_key:
        return []
    url = (
        "https://newsapi.org/v2/everything"
        f"?q={quote_plus(query)}&language=en&sortBy=publishedAt&pageSize=12&apiKey={api_key}"
    )
    try:
        r = requests.get(url, timeout=10)
        data = r.json().get("articles", [])
        return [
            {
                "title": a.get("title", ""),
                "url": a.get("url", ""),
                "publishedAt": a.get("publishedAt", ""),
                "source": a.get("source", {}).get("name", ""),
            }
            for a in data
        ]
    except Exception:
        return []


def get_news_with_sentiment(newsapi_key: str = "") -> list[dict]:
    articles = fetch_news_rss()
    if not articles and newsapi_key:
        articles = fetch_news_newsapi(newsapi_key)
    for a in articles:
        score = analyze_sentiment(a["title"])
        label, icon = sentiment_label(score)
        a["sentiment_score"] = score
        a["sentiment_label"] = label
        a["sentiment_icon"] = icon
    return articles


def overall_sentiment(articles: list[dict]) -> tuple[float, str, str]:
    if not articles:
        return 0.0, "Neutral", "🟡"
    avg = float(np.mean([a["sentiment_score"] for a in articles]))
    label, icon = sentiment_label(avg)
    return avg, label, icon
