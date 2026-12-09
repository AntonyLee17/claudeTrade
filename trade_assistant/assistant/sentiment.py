"""Ocena nastrojów z newsów.

Jeśli jest dostęp do Claude API (ANTHROPIC_API_KEY albo `ant auth login`),
Claude czyta nagłówki i ocenia ich wpływ na kurs. W przeciwnym razie działa
prosta analiza słownikowa - słabsza, ale darmowa i bez konfiguracji.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass

from .news import Headline

log = logging.getLogger(__name__)


@dataclass
class Sentiment:
    score: float  # -100 (bardzo negatywne) .. +100 (bardzo pozytywne)
    importance: float  # 0..100 - jak bardzo newsy mogą ruszyć kursem
    summary: str
    source: str  # "claude" | "lexicon" | "none"


NEUTRAL = Sentiment(0.0, 0.0, "", "none")

# ---------------------------------------------------------------- słownik (fallback)
POS = """beat beats surge surges soar soars jump jumps rally rallies record upgrade upgraded upgrades
raises raised raise strong growth bullish buyback outperform profit profits gain gains approval approved
partnership contract wins win breakthrough expands expansion higher top tops boom optimism rebound
wzrost wzrosty rekord zysk zyski podwyżka rekomendacja kupuj dywidenda umowa kontrakt odbicie
steigt steigen gewinn rekord kaufen""".split()
NEG = """miss misses plunge plunges drop drops fall falls slump slumps downgrade downgraded downgrades cut cuts
weak lawsuit probe investigation bearish loss losses recall fraud warning warns layoffs layoff bankruptcy
lower sell-off selloff tariff tariffs sanctions war crash fears fear recession default halt halted fine fined
spadek spadki strata straty obniżka sprzedaj pozew kara upadłość wojna recesja zwolnienia
fällt fallen verlust warnung krieg""".split()
_WORD = re.compile(r"[\w\-]+", re.UNICODE)


def lexicon_sentiment(headlines: list[Headline]) -> Sentiment:
    if not headlines:
        return NEUTRAL
    pos = neg = 0
    for h in headlines:
        words = [w.lower() for w in _WORD.findall(h.title)]
        pos += sum(w in POS for w in words)
        neg += sum(w in NEG for w in words)
    total = pos + neg
    if total == 0:
        return Sentiment(0.0, 10.0, "Brak wyraźnie nacechowanych newsów.", "lexicon")
    score = 100 * (pos - neg) / total
    importance = min(100.0, total * 8)
    return Sentiment(round(score, 1), importance, f"Analiza słownikowa: {pos} pozytywnych / {neg} negatywnych słów.", "lexicon")


# ---------------------------------------------------------------- Claude
SCHEMA = {
    "type": "object",
    "properties": {
        "score": {"type": "integer", "description": "-100 bardzo negatywne .. 100 bardzo pozytywne dla kursu"},
        "importance": {"type": "integer", "description": "0..100, jak mocno te informacje mogą ruszyć kursem w najbliższych dniach"},
        "summary": {"type": "string", "description": "1-2 zdania po polsku: co się dzieje i dlaczego to ważne"},
    },
    "required": ["score", "importance", "summary"],
    "additionalProperties": False,
}

SYSTEM = (
    "Jesteś analitykiem rynku akcji. Oceniasz, jak zebrane nagłówki newsów i wpisów z social mediów "
    "mogą wpłynąć na kurs w horyzoncie kilku dni. Wpisy z Reddita traktuj jako nastroje inwestorów "
    "detalicznych, nie jako fakty. Stare lub powtarzające się informacje są zwykle już w cenie - "
    "wtedy importance powinno być niskie. Jeśli newsy są nieistotne lub sprzeczne, daj score blisko 0. "
    "Nie wymyślaj faktów spoza nagłówków."
)


class ClaudeAnalyst:
    def __init__(self, model: str):
        self.model = model
        self.client = None
        try:
            import anthropic

            self._anthropic = anthropic
            self.client = anthropic.Anthropic()
        except Exception as exc:  # noqa: BLE001
            log.info("Claude niedostępny (%s) - używam analizy słownikowej", exc)
        self.disabled = self.client is None

    def _ask(self, prompt: str) -> Sentiment | None:
        if self.disabled:
            return None
        a = self._anthropic
        try:
            resp = self.client.beta.messages.create(
                model=self.model,
                max_tokens=4000,
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                system=SYSTEM,
                output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
                messages=[{"role": "user", "content": prompt}],
            )
        except a.AuthenticationError:
            log.warning("Brak/niepoprawny klucz Claude API - przełączam na analizę słownikową")
            self.disabled = True
            return None
        except a.RateLimitError:
            log.warning("Limit zapytań Claude API - ten ticker oceniony słownikowo")
            return None
        except a.APIStatusError as exc:
            log.warning("Błąd Claude API %s: %s", exc.status_code, exc.message)
            return None
        except a.APIConnectionError:
            log.warning("Brak połączenia z Claude API")
            return None
        except Exception as exc:  # noqa: BLE001 - np. brak skonfigurowanych danych logowania
            log.info("Claude niedostępny (%s) - używam analizy słownikowej", exc)
            self.disabled = True
            return None
        if resp.stop_reason == "refusal":
            return None
        text = next((b.text for b in resp.content if b.type == "text"), None)
        if not text:
            return None
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return None
        return Sentiment(
            float(max(-100, min(100, data["score"]))),
            float(max(0, min(100, data["importance"]))),
            data["summary"].strip(),
            "claude",
        )

    def ticker(self, ticker: str, direction: str, headlines: list[Headline]) -> Sentiment | None:
        lines = "\n".join(f"- ({h.source}, {h.age_hours():.0f}h temu) {h.title}" for h in headlines)
        prompt = (
            f"Spółka: {ticker}. Analiza techniczna daje sygnał {direction}.\n"
            f"Nagłówki z ostatnich dni:\n{lines}\n\n"
            "Oceń wpływ tych informacji na kurs tej spółki."
        )
        return self._ask(prompt)

    def market(self, headlines: list[Headline]) -> Sentiment | None:
        lines = "\n".join(f"- ({h.age_hours():.0f}h temu) {h.title}" for h in headlines)
        prompt = (
            "Poniżej nagłówki o ogólnej sytuacji na rynkach i na świecie (polityka monetarna, geopolityka, "
            f"cła, makroekonomia).\n{lines}\n\n"
            "Oceń ogólny klimat dla rynku akcji: score > 0 = risk-on (sprzyja wzrostom), "
            "score < 0 = risk-off (sprzyja spadkom / ostrożności)."
        )
        return self._ask(prompt)


def analyze(analyst: ClaudeAnalyst | None, headlines: list[Headline], *, ticker: str = "", direction: str = "") -> Sentiment:
    if not headlines:
        return NEUTRAL
    result = None
    if analyst is not None:
        result = analyst.ticker(ticker, direction, headlines) if ticker else analyst.market(headlines)
    return result or lexicon_sentiment(headlines)
