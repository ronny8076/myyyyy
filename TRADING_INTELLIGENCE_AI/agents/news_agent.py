
import requests
import xml.etree.ElementTree as ET

import re
import hashlib
import logging

from urllib.parse import quote
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# ==========================================================
# CONFIGURATION
# ==========================================================

MAX_ARTICLES_PER_QUERY = 8
MAX_ARTICLES_PER_MARKET = 12
REQUEST_TIMEOUT = 15

NEWS_URL = "https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ==========================================================
# MARKET NEWS TOPICS
# ==========================================================

NEWS_TOPICS = {
    "EUR/USD": [
        "US Federal Reserve interest rates CPI inflation NFP",
        "European Central Bank ECB interest rates eurozone economy",
        "EUR USD economic outlook dollar euro latest"
    ],

    "GBP/JPY": [
        "Bank of England UK inflation interest rates economy",
        "Bank of Japan BOJ yen interest rates monetary policy",
        "GBP JPY UK Japan economic outlook"
    ],

    "XAU/USD": [
        "Gold price outlook Federal Reserve interest rates",
        "US dollar Treasury yields inflation gold",
        "Central bank gold demand geopolitical gold market"
    ]
}


# ==========================================================
# KEYWORD DATABASE
# ==========================================================

EVENT_KEYWORDS = {
    "CPI / Inflation": [
        "cpi", "consumer price index", "inflation",
        "price pressures", "core inflation"
    ],

    "Employment / NFP": [
        "nfp", "nonfarm payrolls", "payrolls",
        "unemployment", "jobless claims", "employment"
    ],

    "Interest Rates": [
        "interest rate", "rate hike", "rate cut",
        "raises rates", "cuts rates", "policy rate"
    ],

    "Central Bank": [
        "federal reserve", "fed", "ecb", "boe",
        "boj", "central bank", "monetary policy"
    ],

    "GDP / Growth": [
        "gdp", "economic growth", "recession",
        "contraction", "economic activity"
    ],

    "Treasury Yields": [
        "treasury yields", "bond yields",
        "10-year yield", "real yields"
    ],

    "Geopolitical Risk": [
        "geopolitical", "war", "sanctions",
        "trade tensions", "conflict"
    ],

    "Gold Demand": [
        "gold demand", "central bank buying",
        "gold reserves", "safe haven"
    ]
}


# Directional keyword groups.
# These are heuristic signals, not economic certainty.

POSITIVE_WORDS = [
    "hawkish",
    "rate hike",
    "raises rates",
    "stronger than expected",
    "beats forecasts",
    "growth accelerates",
    "inflation hotter than expected",
    "yields rise",
    "dollar strengthens"
]

NEGATIVE_WORDS = [
    "dovish",
    "rate cut",
    "cuts rates",
    "weaker than expected",
    "misses forecasts",
    "recession",
    "contraction",
    "inflation cools",
    "yields fall",
    "dollar weakens"
]


# ==========================================================
# HTTP SESSION WITH RETRIES
# ==========================================================

def create_session():

    session = requests.Session()

    retry_strategy = Retry(
        total=3,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"]
    )

    adapter = HTTPAdapter(max_retries=retry_strategy)

    session.mount("https://", adapter)
    session.mount("http://", adapter)

    session.headers.update({
        "User-Agent": "Mozilla/5.0 TradingIntelligenceAI/1.0"
    })

    return session


SESSION = create_session()


# ==========================================================
# TEXT UTILITIES
# ==========================================================

def clean_text(text):

    if not text:
        return ""

    text = re.sub(r"<[^>]+>", " ", text)

    text = re.sub(r"\s+", " ", text)

    return text.strip()


def normalize_headline(headline):

    return re.sub(
        r"[^a-z0-9 ]",
        "",
        headline.lower()
    ).strip()


def get_event_type(headline):

    text = headline.lower()

    for event, keywords in EVENT_KEYWORDS.items():

        if any(keyword in text for keyword in keywords):
            return event

    return "General Economic News"


# ==========================================================
# NEWS DATE AND FRESHNESS
# ==========================================================

def parse_news_date(date_text):

    if not date_text:
        return None

    try:

        date = parsedate_to_datetime(date_text)

        if date.tzinfo is None:
            date = date.replace(tzinfo=timezone.utc)

        return date.astimezone(timezone.utc)

    except Exception:
        return None


def get_freshness(date_text):

    published = parse_news_date(date_text)

    if published is None:
        return "Unknown", None

    now = datetime.now(timezone.utc)

    age_hours = max(
        0,
        (now - published).total_seconds() / 3600
    )

    if age_hours <= 6:
        label = "Very Fresh"

    elif age_hours <= 24:
        label = "Fresh"

    elif age_hours <= 72:
        label = "Recent"

    else:
        label = "Old"

    return label, round(age_hours, 1)


# ==========================================================
# NEWS FETCHING
# ==========================================================

def fetch_news(query):

    url = NEWS_URL.format(query=quote(query))

    try:

        response = SESSION.get(
            url,
            timeout=REQUEST_TIMEOUT
        )

        response.raise_for_status()

        root = ET.fromstring(response.content)

        articles = []

        for item in root.findall(".//item")[:MAX_ARTICLES_PER_QUERY]:

            title = clean_text(item.findtext("title"))

            link = item.findtext("link")

            date = item.findtext("pubDate")

            source = item.findtext("source")

            if not title:
                continue

            articles.append({

                "headline": title,

                "link": link,

                "date": date,

                "source": clean_text(source)

            })

        return articles

    except Exception as error:

        logger.warning(
            "News fetching failed for '%s': %s",
            query,
            error
        )

        return []


# ==========================================================
# MARKET IMPACT ENGINE
# ==========================================================

def keyword_score(text):

    positive = sum(
        1 for word in POSITIVE_WORDS
        if word in text
    )

    negative = sum(
        1 for word in NEGATIVE_WORDS
        if word in text
    )

    return positive - negative


def get_market_analysis(market, headline):

    text = headline.lower()

    score = 0
    reasons = []

    # ------------------------------------------------------
    # EUR/USD
    # ------------------------------------------------------

    if market == "EUR/USD":

        eur_positive = [
            "ecb hawkish", "euro strengthens",
            "euro rises", "euro gains",
            "eurozone growth accelerates"
        ]

        eur_negative = [
            "ecb dovish", "euro weakens",
            "euro falls", "euro drops",
            "eurozone recession"
        ]

        usd_positive = [
            "fed hawkish", "dollar strengthens",
            "dollar rises", "dollar gains",
            "us yields rise", "strong us data"
        ]

        usd_negative = [
            "fed dovish", "dollar weakens",
            "dollar falls", "dollar drops",
            "us yields fall", "weak us data"
        ]

        for word in eur_positive:
            if word in text:
                score += 2
                reasons.append("Potentially supportive for EUR")

        for word in eur_negative:
            if word in text:
                score -= 2
                reasons.append("Potentially negative for EUR")

        for word in usd_positive:
            if word in text:
                score -= 2
                reasons.append("Potentially supportive for USD")

        for word in usd_negative:
            if word in text:
                score += 2
                reasons.append("Potentially negative for USD")


    # ------------------------------------------------------
    # GBP/JPY
    # ------------------------------------------------------

    elif market == "GBP/JPY":

        gbp_positive = [
            "boe hawkish", "pound strengthens",
            "sterling rises", "uk growth accelerates"
        ]

        gbp_negative = [
            "boe dovish", "pound weakens",
            "sterling falls", "uk recession"
        ]

        jpy_positive = [
            "boj hawkish", "yen strengthens",
            "yen rises", "boj raises rates"
        ]

        jpy_negative = [
            "boj dovish", "yen weakens",
            "yen falls", "boj cuts rates"
        ]

        for word in gbp_positive:
            if word in text:
                score += 2
                reasons.append("Potentially supportive for GBP")

        for word in gbp_negative:
            if word in text:
                score -= 2
                reasons.append("Potentially negative for GBP")

        for word in jpy_positive:
            if word in text:
                score -= 2
                reasons.append("Potentially supportive for JPY")

        for word in jpy_negative:
            if word in text:
                score += 2
                reasons.append("Potentially negative for JPY")


    # ------------------------------------------------------
    # XAU/USD
    # ------------------------------------------------------

    elif market == "XAU/USD":

        gold_positive = [
            "gold rises", "gold gains",
            "gold demand increases",
            "central bank buying gold",
            "safe haven demand"
        ]

        gold_negative = [
            "gold falls", "gold drops",
            "gold declines", "gold demand weakens"
        ]

        usd_positive = [
            "dollar strengthens",
            "dollar rises",
            "us yields rise",
            "real yields rise",
            "fed hawkish"
        ]

        usd_negative = [
            "dollar weakens",
            "dollar falls",
            "us yields fall",
            "real yields fall",
            "fed dovish"
        ]

        for word in gold_positive:
            if word in text:
                score += 2
                reasons.append("Potentially supportive for Gold")

        for word in gold_negative:
            if word in text:
                score -= 2
                reasons.append("Potentially negative for Gold")

        for word in usd_positive:
            if word in text:
                score -= 2
                reasons.append("Potentially negative for XAU/USD")

        for word in usd_negative:
            if word in text:
                score += 2
                reasons.append("Potentially supportive for XAU/USD")


    # General keyword score is a weak supporting signal.
    # It is deliberately not treated as market direction.

    general_score = keyword_score(text)

    if not reasons:
        bias = "NEUTRAL / UNCLEAR"

    elif score >= 2:
        bias = "POTENTIALLY BULLISH"

    elif score <= -2:
        bias = "POTENTIALLY BEARISH"

    else:
        bias = "NEUTRAL / MIXED"

    if score == 0 and general_score != 0:
        reasons.append(
            "General economic wording detected; market direction unclear"
        )

    return bias, score, reasons


# ==========================================================
# IMPACT AND CONFIDENCE
# ==========================================================

def get_impact(headline, score):

    text = headline.lower()

    high_impact_terms = [
        "federal reserve", "interest rate",
        "cpi", "inflation", "nfp",
        "nonfarm payrolls", "central bank",
        "rate decision", "fomc"
    ]

    medium_impact_terms = [
        "gdp", "unemployment", "treasury yields",
        "economic growth", "retail sales"
    ]

    if abs(score) >= 4 or any(
        word in text for word in high_impact_terms
    ):
        return "HIGH"

    if abs(score) >= 2 or any(
        word in text for word in medium_impact_terms
    ):
        return "MEDIUM"

    return "LOW"


def get_confidence(score, reasons, freshness):

    confidence = 30

    confidence += min(abs(score) * 8, 32)

    if reasons:
        confidence += 15

    if freshness == "Very Fresh":
        confidence += 10

    elif freshness == "Fresh":
        confidence += 7

    elif freshness == "Recent":
        confidence += 3

    return min(confidence, 90)


# ==========================================================
# COMPLETE ARTICLE ANALYSIS
# ==========================================================

def analyze_article(market, article):

    headline = article.get("headline", "")

    bias, score, reasons = get_market_analysis(
        market,
        headline
    )

    freshness, age_hours = get_freshness(
        article.get("date")
    )

    impact = get_impact(
        headline,
        score
    )

    confidence = get_confidence(
        score,
        reasons,
        freshness
    )

    event = get_event_type(headline)

    if score > 0:
        classification = "POTENTIALLY SUPPORTIVE"

    elif score < 0:
        classification = "POTENTIALLY NEGATIVE"

    else:
        classification = "NEUTRAL / UNCLEAR"

    return {

        **article,

        "market": market,

        "classification": classification,

        "bias": bias,

        "impact": impact,

        "event": event,

        "confidence": confidence,

        "score": score,

        "freshness": freshness,

        "age_hours": age_hours,

        "reasons": reasons,

        "analysis_type": "Headline-based heuristic"

    }


# ==========================================================
# DUPLICATE FILTER
# ==========================================================

def remove_duplicates(articles):

    unique = {}

    for article in articles:

        headline = normalize_headline(
            article.get("headline", "")
        )

        if not headline:
            continue

        key = hashlib.md5(
            headline.encode("utf-8")
        ).hexdigest()

        if key not in unique:
            unique[key] = article

    return list(unique.values())


# ==========================================================
# MARKET NEWS SUMMARY
# ==========================================================

def create_market_summary(articles):

    if not articles:

        return {
            "overall_bias": "NO DATA",
            "high_impact_count": 0,
            "news_count": 0,
            "average_confidence": 0
        }

    bullish = sum(
        1 for a in articles
        if a["bias"] == "POTENTIALLY BULLISH"
    )

    bearish = sum(
        1 for a in articles
        if a["bias"] == "POTENTIALLY BEARISH"
    )

    if bullish > bearish:
        overall_bias = "BULLISH NEWS LEAN"

    elif bearish > bullish:
        overall_bias = "BEARISH NEWS LEAN"

    else:
        overall_bias = "MIXED / NEUTRAL"

    high_impact = sum(
        1 for a in articles
        if a["impact"] == "HIGH"
    )

    average_confidence = round(
        sum(a["confidence"] for a in articles)
        / len(articles)
    )

    return {

        "overall_bias": overall_bias,

        "high_impact_count": high_impact,

        "news_count": len(articles),

        "average_confidence": average_confidence

    }


# ==========================================================
# MAIN NEWS AGENT
# ==========================================================

def news_agent():

    all_news = {}

    for market, queries in NEWS_TOPICS.items():

        logger.info("Fetching news for %s", market)

        market_articles = []

        for query in queries:

            articles = fetch_news(query)

            for article in articles:

                analyzed = analyze_article(
                    market,
                    article
                )

                market_articles.append(analyzed)

        market_articles = remove_duplicates(
            market_articles
        )

        # Fresh and recent news first
        market_articles.sort(
            key=lambda x: (
                x["age_hours"] is None,
                x["age_hours"] if x["age_hours"] is not None else 999999
            )
        )

        market_articles = market_articles[
            :MAX_ARTICLES_PER_MARKET
        ]

        summary = create_market_summary(
            market_articles
        )

        all_news[market] = market_articles

        logger.info(
            "%s: %s | Articles: %s",
            market,
            summary["overall_bias"],
            summary["news_count"]
        )

    return all_news


# ==========================================================
# INDEPENDENT TEST
# ==========================================================

if __name__ == "__main__":

    results = news_agent()

    for market, articles in results.items():

        print("\n" + "=" * 55)
        print("MARKET:", market)
        print("=" * 55)

        summary = create_market_summary(articles)

        print("Overall News Bias:", summary["overall_bias"])
        print("News Count:", summary["news_count"])
        print("High Impact:", summary["high_impact_count"])
        print("Average Confidence:", summary["average_confidence"])

        for article in articles:

            print("\nHeadline:", article["headline"])
            print("Bias:", article["bias"])
            print("Impact:", article["impact"])
            print("Event:", article["event"])
            print("Confidence:", article["confidence"], "%")
            print("Freshness:", article["freshness"])
            print("Reasons:", article["reasons"])
            print("Link:", article["link"])
