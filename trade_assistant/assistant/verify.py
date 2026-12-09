"""Weryfikacja newsów: wiarygodność źródła i potwierdzenie w kilku niezależnych serwisach.

Trzy zasady:
  1. Waga źródła: agencje i oficjalne komunikaty (Reuters, Bloomberg, AP, PAP, ESPI/EBI...) > duże media
     (CNBC, Bankier...) > nieznane portale > Reddit (opinie, nie fakty).
  2. Potwierdzenie: news jest "potwierdzony", gdy podaje go co najmniej 2 niezależnych wydawców
     (Reddit się nie liczy) albo pochodzi z agencji / komunikatu spółki.
  3. Niepotwierdzone newsy i Reddit NIE zmieniają ani nie blokują sygnałów LONG/SHORT (scanner.py),
     mogą najwyżej trafić do alertu z wyraźnym ostrzeżeniem (news_watch.py).
"""
from __future__ import annotations

import re

from .news import Headline

AGENCY, MAJOR, OTHER, SOCIAL = 3, 2, 1, 0
TIER_LABEL = {AGENCY: "agencja/komunikat", MAJOR: "duże medium", OTHER: "inne źródło", SOCIAL: "social media"}

# fragmenty nazw wydawców (małe litery) -> waga
_AGENCY = [
    "reuters", "bloomberg", "associated press", "ap news", "apnews", "pap", "espi", "ebi", "dpa",
    "financial times", "ft.com", "wall street journal", "wsj", "dow jones", "sec.gov", "gpw", "knf",
    "federal reserve", "european central bank", "nbp", "businesswire", "business wire", "globenewswire",
    "pr newswire", "prnewswire",
]
_MAJOR = [
    "cnbc", "marketwatch", "yahoo", "barron", "bankier", "money.pl", "parkiet", "rzeczpospolita", "rp.pl",
    "puls biznesu", "pb.pl", "businessinsider", "business insider", "forbes", "investing.com", "the economist",
    "bbc", "cnn", "fox business", "new york times", "nytimes", "washington post", "guardian", "axios",
    "handelsblatt", "börse", "boerse", "faz", "spiegel", "tagesschau", "der aktionär", "finanzen.net",
    "nikkei", "morningstar", "the motley fool", "fool.com", "seeking alpha", "tvn24", "stooq", "biznes.interia",
    "strefainwestorow", "stockwatch", "comparic", "xtb",
]
_SOCIAL = ["reddit", "twitter", "x.com", "stocktwits", "facebook", "tiktok", "youtube", "telegram"]


def tier(source: str) -> int:
    s = (source or "").lower()
    if any(k in s for k in _SOCIAL):
        return SOCIAL
    if any(re.search(rf"(^|[^a-z]){re.escape(k)}([^a-z]|$)", s) for k in _AGENCY):
        return AGENCY
    if any(k in s for k in _MAJOR):
        return MAJOR
    return OTHER


# ------------------------------------------------------------------ podobieństwo nagłówków
_STOP = set("""the a an and or of to in on for with at by from as is are was were be been it its this that
after amid over into than more most new says said will would could may might up down out about how why what
stock stocks shares share market markets news report reports today week year
i w z na do o że się jest są od po za dla przez nie ale oraz jak co już tylko
der die das und mit für von zu im ist auf den dem des ein eine nach""".split())
_W = re.compile(r"[\w$%.]+", re.UNICODE)


def tokens(title: str) -> set[str]:
    title = re.sub(r"^\[r/\w+\]\s*", "", title)
    out = set()
    for w in _W.findall(title.lower()):
        w = w.strip(".")
        if len(w) >= 3 and w not in _STOP:
            if len(w) > 3 and w.endswith("s"):
                w = w[:-1]
            out.add(w[:5])  # prosty "stemming": plunges/plunged -> plung, obniża/obniżył -> obniż
    return out


def similar(a: str, b: str) -> bool:
    ta, tb = tokens(a), tokens(b)
    if not ta or not tb:
        return False
    common = len(ta & tb)
    return common >= 3 and common / min(len(ta), len(tb)) >= 0.4


def corroborating_sources(title: str, source: str, pool: list[Headline]) -> list[str]:
    """Wydawcy (bez social mediów), którzy podają tę samą informację - łącznie ze źródłem newsa."""
    found = [source] if tier(source) > SOCIAL else []
    for h in pool:
        if h.source in found or tier(h.source) == SOCIAL:
            continue
        if similar(title, h.title):
            found.append(h.source)
    return found


def status(source: str, sources: list[str]) -> str:
    """confirmed (2+ niezależnych), agency (1 źródło, ale agencja/komunikat), single, rumor (tylko social)."""
    real = {s.lower() for s in sources if tier(s) > SOCIAL}
    if len(real) >= 2:
        return "confirmed"
    if any(tier(s) == AGENCY for s in sources) or tier(source) == AGENCY:
        return "agency"
    if real:
        return "single"
    return "rumor"


STATUS_LABEL = {
    "confirmed": "✅ potwierdzone: {n} źródła ({names})",
    "agency": "🟦 1 źródło, ale wiarygodne: {names}",
    "single": "⚠️ niepotwierdzone, tylko 1 źródło ({names}) - traktuj ostrożnie",
    "rumor": "🚫 PLOTKA - tylko social media, brak potwierdzenia w mediach",
}


def label(st: str, sources: list[str]) -> str:
    real = [s for s in dict.fromkeys(sources) if tier(s) > SOCIAL]
    names = ", ".join(real[:4]) or "Reddit"
    return STATUS_LABEL[st].format(n=len(real), names=names)


def trusted_headlines(heads: list[Headline]) -> list[Headline]:
    """Nagłówki, które mogą wpływać na sygnały: z agencji albo potwierdzone przez 2+ niezależnych wydawców.
    Reddit i pojedyncze doniesienia z nieznanych/zwykłych serwisów są pomijane."""
    out = []
    for h in heads:
        if tier(h.source) == SOCIAL:
            continue
        st = status(h.source, corroborating_sources(h.title, h.source, heads))
        if st in ("confirmed", "agency"):
            out.append(h)
    return out
