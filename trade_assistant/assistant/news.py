"""Zbieranie newsów i wpisów z social mediów (darmowe źródła, bez logowania).

  - Yahoo Finance RSS     - newsy przypisane do tickera
  - Google News RSS       - newsy o spółce i o sytuacji na świecie
  - Reddit (publiczny JSON) - nastroje inwestorów detalicznych
"""
from __future__ import annotations

import calendar
import logging
import time
import urllib.parse
from dataclasses import dataclass

import requests

log = logging.getLogger(__name__)

UA = {"User-Agent": "Mozilla/5.0 (trade-assistant signal scanner)"}

# Zapytania o "sytuację na świecie" - wpływają na wszystkie sygnały
GLOBAL_QUERIES = {
    "us": ["stock market today", "Federal Reserve interest rates", "geopolitics markets tariffs", "S&P 500 outlook"],
    "pl": ["GPW WIG20 dziś", "RPP stopy procentowe", "gospodarka Polska"],
    "de": ["DAX heute Börse", "ECB interest rates"],
}


@dataclass
class Headline:
    title: str
    source: str
    published: float  # unix time

    def age_hours(self) -> float:
        return (time.time() - self.published) / 3600


def _parse_rss(url: str, source: str) -> list[Headline]:
    import feedparser

    try:
        resp = requests.get(url, headers=UA, timeout=15)
        resp.raise_for_status()
    except Exception as exc:  # noqa: BLE001
        log.debug("RSS %s: %s", source, exc)
        return []
    feed = feedparser.parse(resp.content)
    out = []
    for e in feed.entries[:25]:
        ts = e.get("published_parsed") or e.get("updated_parsed")
        published = calendar.timegm(ts) if ts else time.time()
        title = (e.get("title") or "").strip()
        if not title:
            continue
        src = source
        if source == "Google News":  # Google podaje prawdziwego wydawcę: "Tytuł - Reuters"
            publisher = ((e.get("source") or {}).get("title") or "").strip()
            title, publisher = split_publisher(title, publisher)
            src = publisher or source
        out.append(Headline(title, src, published))
    return out


def split_publisher(title: str, publisher: str = "") -> tuple[str, str]:
    """'Fed holds rates - Reuters' -> ('Fed holds rates', 'Reuters')."""
    if publisher and title.endswith(f" - {publisher}"):
        return title[: -len(publisher) - 3].strip(), publisher
    head, sep, tail = title.rpartition(" - ")
    if sep and head and 0 < len(tail) <= 40:
        return head.strip(), publisher or tail.strip()
    return title, publisher


def _google_news(query: str, lang: str = "en") -> list[Headline]:
    region = {"en": ("en-US", "US", "US:en"), "pl": ("pl", "PL", "PL:pl"), "de": ("de", "DE", "DE:de")}[lang]
    q = urllib.parse.quote(query)
    url = f"https://news.google.com/rss/search?q={q}+when:3d&hl={region[0]}&gl={region[1]}&ceid={region[2]}"
    return _parse_rss(url, "Google News")


def _yahoo(ticker: str) -> list[Headline]:
    url = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={urllib.parse.quote(ticker)}&region=US&lang=en-US"
    return _parse_rss(url, "Yahoo Finance")


def _reddit(ticker: str) -> list[Headline]:
    symbol = ticker.split(".")[0]
    url = "https://www.reddit.com/search.json?" + urllib.parse.urlencode(
        {"q": f"${symbol} OR {symbol} stock", "sort": "new", "t": "week", "limit": 25}
    )
    try:
        resp = requests.get(url, headers=UA, timeout=15)
        resp.raise_for_status()
        posts = resp.json()["data"]["children"]
    except Exception as exc:  # noqa: BLE001
        log.debug("Reddit %s: %s", ticker, exc)
        return []
    out = []
    for p in posts:
        d = p.get("data", {})
        if d.get("score", 0) < 5:  # odfiltrowanie spamu
            continue
        out.append(Headline(f"[r/{d.get('subreddit')}] {d.get('title', '')}", "Reddit", float(d.get("created_utc", time.time()))))
    return out


def _dedupe(items: list[Headline], max_age_hours: float, limit: int) -> list[Headline]:
    seen, out = set(), []
    for h in sorted(items, key=lambda h: h.published, reverse=True):
        key = (h.title.lower()[:80], h.source.lower())  # ten sam tytuł u różnych wydawców = potwierdzenie
        if key in seen or h.age_hours() > max_age_hours:
            continue
        seen.add(key)
        out.append(h)
    return out[:limit]


def ticker_news(ticker: str, market: str, max_age_hours: float = 72, use_reddit: bool = True, name: str = "") -> list[Headline]:
    items: list[Headline] = []
    if market == "us":
        items += _yahoo(ticker)
        items += _google_news(f"{name or ticker} stock", "en")
    elif market == "pl":
        items += _google_news(f"{name or ticker.split('.')[0]} akcje", "pl")
    elif market == "de":
        items += _google_news(f"{name or ticker.split('.')[0]} Aktie", "de")
    if use_reddit and market == "us":
        items += _reddit(ticker)
    return _dedupe(items, max_age_hours, 20)


def global_news(markets: list[str], max_age_hours: float = 48) -> list[Headline]:
    items: list[Headline] = []
    for m in markets:
        m = "us" if m == "us_full" else m
        lang = {"us": "en", "pl": "pl", "de": "de"}.get(m, "en")
        for q in GLOBAL_QUERIES.get(m, []):
            items += _google_news(q, lang)
    return _dedupe(items, max_age_hours, 40)
