"""Monitor newsów na bieżąco: co kilka minut sprawdza media i wysyła tylko NOWE, WAŻNE wiadomości.

Źródła (darmowe, bez logowania):
  - kanały RSS: CNBC, MarketWatch, Yahoo Finance, Bankier.pl, Google News (rynek, Fed, geopolityka)
  - Yahoo Finance RSS dla spółek z listy obserwowanych
  - Reddit: r/wallstreetbets, r/stocks, r/StockMarket, r/investing

Każdy nagłówek jest oceniany (Claude albo słownik): ważność 0-100, wpływ na kurs -100..+100
i których spółek dotyczy. Alert idzie tylko wtedy, gdy ważność >= NEWS_ALERT_MIN.
Nagłówki już widziane są zapamiętywane w output/news_seen.json, więc nic nie przychodzi dwa razy.

Weryfikacja (verify.py): ważny news idzie od razu, jeśli podają go 2+ niezależni wydawcy albo agencja /
komunikat spółki (Reuters, Bloomberg, PAP, ESPI...). Pojedyncze doniesienie czeka do NEWS_CONFIRM_WAIT_MIN
minut na potwierdzenie (output/news_pending.json); potem idzie z ostrzeżeniem "niepotwierdzone".
Same wpisy z Reddita nie dają alertu, chyba że są bardzo głośne (ważność 85+) - wtedy jako PLOTKA.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd
import requests

from . import news, verify
from .news import UA, Headline

log = logging.getLogger(__name__)

FEEDS = {
    "CNBC": "https://www.cnbc.com/id/100003114/device/rss/rss.html",
    "CNBC Markets": "https://www.cnbc.com/id/20910258/device/rss/rss.html",
    "MarketWatch": "https://feeds.content.dowjones.io/public/rss/mw_topstories",
    "MarketWatch Pulse": "https://feeds.content.dowjones.io/public/rss/mw_marketpulse",
    "Yahoo Finance": "https://finance.yahoo.com/news/rssindex",
    "Bankier.pl": "https://www.bankier.pl/rss/wiadomosci.xml",
}
GOOGLE_QUERIES = [
    ("stock market breaking news", "en"),
    ("Federal Reserve Powell", "en"),
    ("tariffs trade war stocks", "en"),
    ("earnings stock plunges OR soars", "en"),
    ("GPW giełda akcje", "pl"),
]
SUBREDDITS = ["wallstreetbets", "stocks", "StockMarket", "investing"]

# słowa, które zwykle oznaczają ważną wiadomość (dla trybu bez Claude'a)
HIGH_IMPACT = """fed powell fomc rate rates cpi inflation jobs payrolls tariff tariffs sanctions war
earnings guidance downgrade upgrade sec fda approval recall bankruptcy merger acquisition acquire
buyout buyback dividend split ipo lawsuit probe halt halted plunge plunges soar soars surge crash record layoffs ceo resigns
rpp nbp stopy inflacja przejęcie wezwanie upadłość dywidenda skup wyniki""".split()
_WORD = re.compile(r"[\w\-]+", re.UNICODE)
_TICKER = re.compile(r"\$([A-Z]{1,5})\b|\(([A-Z]{1,5}(?:\.[A-Z]{1,2})?)\)")


@dataclass
class NewsItem:
    id: str
    title: str
    source: str
    published: float
    tickers: list[str] = field(default_factory=list)
    importance: float = 0.0
    impact: float = 0.0  # -100 negatywny .. +100 pozytywny dla wymienionych spółek / rynku
    summary: str = ""
    sources: list[str] = field(default_factory=list)  # wydawcy podający tę samą informację
    status: str = ""  # confirmed | agency | single | rumor (verify.status)
    first_seen: float = 0.0


RUMOR_ALERT_MIN = 85  # plotka z Reddita bez potwierdzenia - alert tylko, gdy jest naprawdę głośna


def _hash(title: str) -> str:
    norm = re.sub(r"\W+", " ", title.lower()).strip()[:120]
    return hashlib.sha1(norm.encode()).hexdigest()[:16]


def _reddit_new(sub: str) -> list[Headline]:
    try:
        r = requests.get(f"https://www.reddit.com/r/{sub}/hot.json?limit=25", headers=UA, timeout=15)
        r.raise_for_status()
        posts = r.json()["data"]["children"]
    except Exception as exc:  # noqa: BLE001
        log.debug("Reddit r/%s: %s", sub, exc)
        return []
    out = []
    for p in posts:
        d = p.get("data", {})
        if d.get("stickied") or d.get("score", 0) < 100:  # tylko posty, które realnie zyskują uwagę
            continue
        out.append(Headline(f"[r/{sub}] {d.get('title', '')}", "Reddit", float(d.get("created_utc", time.time()))))
    return out


def collect(watchlist: list[str], use_reddit: bool = True, max_age_hours: float = 6) -> list[Headline]:
    items: list[Headline] = []
    for name, url in FEEDS.items():
        items += news._parse_rss(url, name)
    for q, lang in GOOGLE_QUERIES:
        items += news._google_news(q, lang)
    us = [t for t in watchlist if "." not in t]
    for i in range(0, len(us), 10):  # Yahoo przyjmuje kilka tickerów naraz
        items += news._yahoo(",".join(us[i : i + 10]))
    if use_reddit:
        for sub in SUBREDDITS:
            items += _reddit_new(sub)
    return [h for h in items if h.age_hours() <= max_age_hours]


# ------------------------------------------------------------------ stan (widziane nagłówki)
class SeenStore:
    def __init__(self, path: Path, keep_hours: float = 72):
        self.path = path
        self.keep = keep_hours * 3600
        self.data: dict[str, float] = {}
        if path.exists():
            try:
                self.data = json.loads(path.read_text())
            except json.JSONDecodeError:
                self.data = {}

    @property
    def is_empty(self) -> bool:
        return not self.data

    def __contains__(self, key: str) -> bool:
        return key in self.data

    def add(self, key: str) -> None:
        self.data[key] = time.time()

    def save(self) -> None:
        cutoff = time.time() - self.keep
        self.data = {k: v for k, v in self.data.items() if v >= cutoff}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data))


# ------------------------------------------------------------------ ocena
def lexicon_rate(item: NewsItem) -> None:
    from .sentiment import NEG, POS

    words = [w.lower() for w in _WORD.findall(item.title)]
    hits = sum(w in HIGH_IMPACT for w in words)
    pos, neg = sum(w in POS for w in words), sum(w in NEG for w in words)
    item.importance = min(100.0, hits * 30 + (pos + neg) * 10)
    item.impact = 0.0 if pos + neg == 0 else 100 * (pos - neg) / (pos + neg)
    for m in _TICKER.finditer(item.title):
        t = m.group(1) or m.group(2)
        if t not in item.tickers:
            item.tickers.append(t)


SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "importance": {"type": "integer", "description": "0..100: jak mocno może ruszyć kursami w najbliższych godzinach/dniach"},
                    "impact": {"type": "integer", "description": "-100 bardzo negatywny .. +100 bardzo pozytywny dla wskazanych spółek lub całego rynku"},
                    "tickers": {"type": "array", "items": {"type": "string"},
                                "description": "tickery w formacie Yahoo (USA bez końcówki, GPW .WA, Niemcy .DE); pusta lista = cały rynek"},
                    "summary": {"type": "string", "description": "jedno zdanie po polsku: co się stało i dlaczego to ważne dla inwestora"},
                },
                "required": ["id", "importance", "impact", "tickers", "summary"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["items"],
    "additionalProperties": False,
}

SYSTEM = (
    "Jesteś analitykiem newsów giełdowych dla inwestora handlującego akcjami z USA, GPW i Niemiec na XTB. "
    "Dostajesz świeże nagłówki z mediów i Reddita. Dla KAŻDEGO zwróć ocenę. Wysoka ważność (70+) tylko dla "
    "informacji, które realnie mogą ruszyć kursem: decyzje banków centralnych, dane makro, cła, wojny/sankcje, "
    "wyniki i prognozy spółek, przejęcia, decyzje regulatorów, duże zaskoczenia. Komentarze, poradniki, "
    "podsumowania dnia i memy z Reddita = niska ważność. Nie wymyślaj faktów spoza nagłówka."
)


def claude_rate(analyst, items: list[NewsItem]) -> bool:
    """Ocena paczki nagłówków jednym zapytaniem. Zwraca False, gdy Claude niedostępny."""
    if analyst is None or analyst.disabled or not items:
        return False
    a = analyst._anthropic
    lines = "\n".join(f"{it.id} | {it.source} | {it.title}" for it in items)
    try:
        resp = analyst.client.beta.messages.create(
            model=analyst.model,
            max_tokens=16000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            system=SYSTEM,
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
            messages=[{"role": "user", "content": f"Nagłówki (id | źródło | tytuł):\n{lines}"}],
        )
    except a.AuthenticationError:
        log.warning("Brak/niepoprawny klucz Claude API - ocena słownikowa")
        analyst.disabled = True
        return False
    except a.APIStatusError as exc:
        log.warning("Błąd Claude API %s: %s", exc.status_code, exc.message)
        return False
    except a.APIConnectionError:
        log.warning("Brak połączenia z Claude API")
        return False
    except Exception as exc:  # noqa: BLE001
        log.info("Claude niedostępny (%s) - ocena słownikowa", exc)
        analyst.disabled = True
        return False
    if resp.stop_reason in ("refusal", "max_tokens"):
        return False
    text = next((b.text for b in resp.content if b.type == "text"), None)
    try:
        rated = {r["id"]: r for r in json.loads(text or "")["items"]}
    except (json.JSONDecodeError, KeyError, TypeError):
        return False
    for it in items:
        r = rated.get(it.id)
        if r is None:
            lexicon_rate(it)
            continue
        it.importance = float(max(0, min(100, r["importance"])))
        it.impact = float(max(-100, min(100, r["impact"])))
        it.tickers = [t.upper() for t in r["tickers"]][:6]
        it.summary = r["summary"].strip()
    return True


# ------------------------------------------------------------------ alerty
def format_alert(items: list[NewsItem], signals: dict[str, str]) -> str:
    lines = [f"📰 Ważne newsy ({time.strftime('%H:%M')})", ""]
    for it in items:
        icon = "🟢" if it.impact >= 25 else "🔴" if it.impact <= -25 else "⚪"
        tick = ", ".join(it.tickers) if it.tickers else "cały rynek"
        lines.append(f"{icon} [{it.importance:.0f}/100] {tick}")
        lines.append(f"   {it.summary or it.title}")
        if it.summary:
            lines.append(f"   ↳ {it.source}: {it.title}")
        if it.status:
            lines.append(f"   {verify.label(it.status, it.sources or [it.source])}")
        trusted = it.status in ("confirmed", "agency", "")
        for t in it.tickers:
            if t in signals:
                d = signals[t]
                agrees = (d == "LONG") == (it.impact > 0)
                lines.append(f"   ⚠️ Masz sygnał {d} na {t} - news {'go wspiera' if agrees else 'jest PRZECIWNY'}")
                if not trusted:
                    lines.append("   ↳ news niepotwierdzony - nie zmieniaj pozycji tylko na jego podstawie")
        lines.append("")
    return "\n".join(lines).strip()


# ------------------------------------------------------------------ weryfikacja źródeł
CONFIRM_SCHEMA = {
    "type": "object",
    "properties": {
        "matches": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "same_event": {"type": "array", "items": {"type": "integer"},
                                   "description": "numery nagłówków z puli, które opisują TO SAMO wydarzenie"},
                },
                "required": ["id", "same_event"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["matches"],
    "additionalProperties": False,
}


def claude_corroborate(analyst, items: list[NewsItem], pool: list[Headline]) -> dict[str, list[str]]:
    """Claude szuka w puli nagłówków tego samego wydarzenia także w innych językach (np. Bankier vs Reuters).
    Zwraca {id newsa: [wydawcy]}. Pusty słownik, gdy Claude niedostępny."""
    pool = [h for h in pool if verify.tier(h.source) > verify.SOCIAL][:150]
    if analyst is None or getattr(analyst, "disabled", True) or not items or not pool:
        return {}
    a = analyst._anthropic
    news_lines = "\n".join(f"{it.id} | {it.source} | {it.title}" for it in items)
    pool_lines = "\n".join(f"{i} | {h.source} | {h.title}" for i, h in enumerate(pool))
    try:
        resp = analyst.client.beta.messages.create(
            model=analyst.model,
            max_tokens=4000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            system="Sprawdzasz, czy newsy są potwierdzone przez inne media. Dla każdego newsa wskaż numery nagłówków "
                   "z puli, które opisują DOKŁADNIE to samo wydarzenie (w dowolnym języku). Podobny temat to za mało. "
                   "Jeśli żaden - pusta lista.",
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": CONFIRM_SCHEMA}},
            messages=[{"role": "user", "content": f"Newsy do sprawdzenia (id | źródło | tytuł):\n{news_lines}\n\n"
                                                  f"Pula nagłówków (nr | źródło | tytuł):\n{pool_lines}"}],
        )
        text = next((b.text for b in resp.content if b.type == "text"), "")
        matches = json.loads(text)["matches"]
    except a.AuthenticationError:
        analyst.disabled = True
        return {}
    except Exception as exc:  # noqa: BLE001
        log.warning("Weryfikacja newsów przez Claude nie wyszła: %s", exc)
        return {}
    out: dict[str, list[str]] = {}
    for m in matches:
        out[m["id"]] = [pool[i].source for i in m["same_event"] if isinstance(i, int) and 0 <= i < len(pool)]
    return out


def verify_items(items: list[NewsItem], pool: list[Headline], analyst=None) -> None:
    """Ustawia it.sources i it.status: podobne nagłówki (bez Claude) + dopasowanie przez Claude'a."""
    for it in items:
        others = [h for h in pool if not (h.title == it.title and h.source == it.source)]
        it.sources = verify.corroborating_sources(it.title, it.source, others)
    unsure = [it for it in items if verify.status(it.source, it.sources) in ("single", "rumor")]
    for item_id, srcs in claude_corroborate(analyst, unsure, pool).items():
        for it in unsure:
            if it.id == item_id:
                it.sources = list(dict.fromkeys(it.sources + srcs))
    for it in items:
        it.status = verify.status(it.source, it.sources)


class PendingStore:
    """Ważne, ale jeszcze niepotwierdzone newsy (czekają na drugie źródło)
    oraz wydarzenia już wysłane w ostatniej dobie (żeby to samo z innego serwisu nie przyszło drugi raz)."""

    SENT_KEEP = 24 * 3600

    def __init__(self, path: Path):
        self.path = path
        self.items: list[NewsItem] = []
        self.sent: list[tuple[str, float]] = []
        if path.exists():
            try:
                raw = json.loads(path.read_text())
                self.items = [NewsItem(**d) for d in raw.get("pending", [])]
                self.sent = [(t, float(ts)) for t, ts in raw.get("sent", [])]
            except (json.JSONDecodeError, TypeError, AttributeError, ValueError):
                self.items, self.sent = [], []

    def already_sent(self, title: str) -> bool:
        return any(verify.similar(title, t) for t, _ in self.sent)

    def mark_sent(self, items: list[NewsItem]) -> None:
        now = time.time()
        self.sent = [(t, ts) for t, ts in self.sent if now - ts < self.SENT_KEEP]
        self.sent += [(it.title, now) for it in items]

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"pending": [asdict(i) for i in self.items], "sent": self.sent},
                                        ensure_ascii=False))


def merge_same_events(items: list[NewsItem]) -> list[NewsItem]:
    """To samo wydarzenie z kilku serwisów -> jeden alert (najważniejsza wersja, źródła połączone)."""
    out: list[NewsItem] = []
    for it in sorted(items, key=lambda i: (verify.tier(i.source), i.importance), reverse=True):
        twin = next((o for o in out if verify.similar(o.title, it.title)), None)
        if twin is None:
            out.append(it)
            continue
        twin.sources = list(dict.fromkeys(twin.sources + it.sources + [it.source]))
        twin.status = verify.status(twin.source, twin.sources)
        twin.importance = max(twin.importance, it.importance)
        twin.tickers = list(dict.fromkeys(twin.tickers + it.tickers))
    return out


FEED_KEEP = 200


def record_feed(output_dir: str, items: list[NewsItem], sent_ids: set[str]) -> None:
    """Ostatnie ocenione newsy dla panelu na komputerze (output/news_feed.json), najnowsze pierwsze."""
    path = Path(output_dir) / "news_feed.json"
    try:
        feed = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    except (json.JSONDecodeError, OSError):
        feed = []
    known = {f["id"]: f for f in feed}
    now = time.time()
    for it in items:
        d = asdict(it)
        d["alert"] = it.id in sent_ids or known.get(it.id, {}).get("alert", False)
        d["checked_at"] = now
        known[it.id] = d
    feed = sorted(known.values(), key=lambda f: f.get("published", 0), reverse=True)[:FEED_KEEP]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(feed, ensure_ascii=False), encoding="utf-8")


def active_signals(output_dir: str, journal_path: str = "") -> dict[str, str]:
    """Spółki, na które masz sygnał - żeby ostrzegać, gdy news dotyczy Twojej pozycji.

    Najpierw otwarte pozycje z dziennika wyników, a gdy go nie ma - sygnały z ostatniego skanu."""
    if journal_path and Path(journal_path).exists():
        try:
            df = pd.read_csv(journal_path)
            return {r.ticker: r.direction for r in df.itertuples() if r.status in ("OCZEKUJE", "OTWARTA")}
        except Exception as exc:  # noqa: BLE001
            log.debug("Dziennik %s: %s", journal_path, exc)
    p = Path(output_dir) / "signals.json"
    if not p.exists():
        return {}
    try:
        return {s["ticker"]: s["direction"] for s in json.loads(p.read_text()).get("signals", [])}
    except (json.JSONDecodeError, KeyError):
        return {}


def check_once(cfg, analyst, watchlist: list[str]) -> list[NewsItem]:
    """Jeden cykl: pobierz, odfiltruj znane, oceń, zwróć ważne nowe newsy."""
    store = SeenStore(Path(cfg.output_dir) / "news_seen.json")
    first_run = store.is_empty
    heads = collect(watchlist, cfg.use_reddit)
    fresh: list[NewsItem] = []
    for h in heads:
        key = _hash(h.title)
        if key in store:
            continue
        store.add(key)
        fresh.append(NewsItem(key, h.title, h.source, h.published))
    log.info("Pobrano %d nagłówków, nowych: %d", len(heads), len(fresh))

    if first_run:
        # pierwsze uruchomienie: zapamiętaj stan bez zasypywania alertami starymi newsami
        store.save()
        log.info("Pierwsze uruchomienie - zapamiętano %d nagłówków, alerty od następnego cyklu", len(fresh))
        return []

    # wstępny filtr słownikowy: do Claude'a trafiają tylko nagłówki z oznakami ważności
    # (oszczędza koszty - większość nagłówków to komentarze i poradniki)
    for it in fresh:
        lexicon_rate(it)
    watched = {t.split(".")[0] for t in watchlist}
    candidates = [
        it for it in fresh
        if it.importance >= cfg.news_prefilter_min or any(t in watched for t in it.tickers)
        or any(w in it.title for w in watched)
    ]
    candidates = sorted(candidates, key=lambda i: i.published, reverse=True)[: cfg.news_max_batch]
    if candidates:
        claude_rate(analyst, candidates)  # gdy Claude niedostępny, zostaje ocena słownikowa
    store.save()
    now = time.time()
    important = [it for it in candidates if it.importance >= cfg.news_alert_min]
    for it in important:
        it.first_seen = now

    # weryfikacja: nowe ważne + te, które czekają na potwierdzenie z poprzednich cykli
    pending = PendingStore(Path(cfg.output_dir) / "news_pending.json")
    to_check = [it for it in important + pending.items if not pending.already_sent(it.title)]
    verify_items(to_check, heads, analyst)
    to_check = merge_same_events(to_check)
    wait = cfg.news_confirm_wait_min * 60
    send, keep = [], []
    for it in to_check:
        if it.status in ("confirmed", "agency"):
            send.append(it)
        elif now - it.first_seen >= wait:
            if it.status == "single" or it.importance >= RUMOR_ALERT_MIN:
                send.append(it)  # czekał wystarczająco - idzie z ostrzeżeniem
            else:
                log.info("Odrzucono niepotwierdzoną plotkę: %s", it.title[:80])
        else:
            keep.append(it)
            log.info("Czekam na potwierdzenie (%s): %s", it.status, it.title[:80])
    pending.items = keep
    pending.mark_sent(send)
    pending.save()
    verify_items([it for it in candidates if not it.status], heads)  # status także dla mniej ważnych (bez Claude'a)
    record_feed(cfg.output_dir, candidates + keep, {it.id for it in send})
    return sorted(send, key=lambda i: i.importance, reverse=True)
