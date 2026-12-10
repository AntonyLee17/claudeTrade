"""Rozmowa z botem zwykłym językiem (bez komend).

Claude dostaje Twoją wiadomość i sam decyduje, których narzędzi użyć: analiza spółki,
newsy o spółce, skan rynku, ogólna sytuacja na świecie, dziennik wyników. Odpowiada po polsku
jak analityk. Pamięta kilka ostatnich wiadomości (np. "a co z orlenem?" po pytaniu o KGHM),
po 30 min przerwy zaczyna rozmowę od nowa.

Zakres: tylko rynki, spółki, makro i Twoje sygnały. Nie składa zleceń.
"""
from __future__ import annotations

import logging
import time
from typing import Callable

from . import journal, news, sentiment, verify
from .config import Settings

log = logging.getLogger(__name__)

HISTORY_TURNS = 8  # ile ostatnich wymian pamiętać
RESET_AFTER_SEC = 30 * 60
MAX_TOOL_ROUNDS = 6

SYSTEM = """Jesteś asystentem inwestycyjnym w Telegramie. Użytkownik gra na akcjach w XTB
(USA, GPW, Niemcy; SHORT tylko przez CFD). Rozmawiasz po polsku, krótko i konkretnie, jak doświadczony
analityk z kolegą - bez lania wody, bez nagłówków markdown (Telegram pokazuje zwykły tekst; możesz używać
emoji i punktorów "•").

Zakres: wyłącznie rynki finansowe - spółki, indeksy, sektory, makro, newsy rynkowe, sygnały bota
i ich wyniki. Na pytania spoza tego zakresu odpowiedz jednym zdaniem, że zajmujesz się tylko rynkami.

Zasady:
• Do konkretnych danych (ceny, wskaźniki, newsy, sygnały, wyniki) ZAWSZE używaj narzędzi - nie zgaduj
  cen ani faktów z pamięci. Twoja wiedza ogólna może być nieaktualna.
• Tickery: USA bez końcówki (AAPL), GPW z .WA (PKN.WA = Orlen, CDR.WA = CD Projekt, KGH.WA = KGHM),
  Niemcy z .DE (RHM.DE = Rheinmetall). Jeśli użytkownik poda nazwę firmy, sam dobierz ticker.
• Gdy narzędzie daje plan (wejście/SL/TP/liczba sztuk), przekaż go dokładnie - nie zmieniaj liczb.
• Mów wprost, co przemawia za i przeciw. Jeśli brak sygnału - powiedz to, nie naciągaj.
• Skan całego rynku trwa 1-3 minuty - używaj go tylko, gdy użytkownik pyta o okazje na rynku
  ("co kupić", "co ciekawego na GPW"), nie przy pytaniu o jedną spółkę.
• Weryfikuj informacje: opieraj wnioski na newsach potwierdzonych w kilku źródłach albo z agencji
  (Reuters, Bloomberg, PAP, ESPI/EBI). Pojedyncze doniesienia nazywaj niepotwierdzonymi, a wpisy z Reddita
  - nastrojami/plotkami, nie faktami. Nie zmieniaj oceny sygnału na podstawie niepotwierdzonego newsa.
• Analiza spółki podaje reżim trendu: 🌤️ mocny wzrostowy, 🌥️ wzrostowy, 🌧️ spadkowy, ⛈️ mocny spadkowy,
  bez ikony = konsolidacja. Ichimoku interpretuj tylko w trendzie; w konsolidacji mów, że sygnały są mniej pewne.
• Na końcu odpowiedzi z konkretną rekomendacją dodaj krótko: "To nie jest porada inwestycyjna."
"""

TOOLS = [
    {
        "name": "analizuj_spolke",
        "description": "Pełna analiza techniczna spółki: cena, trend, RSI, ADX, ocena -100..100, czy jest "
                       "sygnał LONG/SHORT, plan wejścia z SL/TP i wielkością pozycji, plus ocena świeżych newsów.",
        "input_schema": {
            "type": "object",
            "properties": {"ticker": {"type": "string", "description": "np. NVDA, PKN.WA, RHM.DE"}},
            "required": ["ticker"],
        },
    },
    {
        "name": "newsy_spolki",
        "description": "Najświeższe nagłówki newsów i wpisów z Reddita o spółce, z oceną wydźwięku.",
        "input_schema": {
            "type": "object",
            "properties": {"ticker": {"type": "string"}},
            "required": ["ticker"],
        },
    },
    {
        "name": "skanuj_rynek",
        "description": "Skanuje cały rynek i zwraca najlepsze sygnały LONG/SHORT. Trwa 1-3 minuty.",
        "input_schema": {
            "type": "object",
            "properties": {"rynek": {"type": "string", "enum": ["us", "us_full", "pl", "pl20", "de"],
                                     "description": "us=duże spółki USA, us_full=S&P 500, pl=GPW (WIG20+mWIG40+sWIG80), pl20=tylko WIG20, de=DAX"}},
            "required": ["rynek"],
        },
    },
    {
        "name": "sytuacja_na_swiecie",
        "description": "Najświeższe nagłówki o makro, geopolityce, stopach procentowych, cłach i nastrojach "
                       "na rynkach (risk-on / risk-off).",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "wyniki_sygnalow",
        "description": "Dziennik wysłanych sygnałów: otwarte pozycje, zamknięte (TP/SL/czas), skuteczność i wynik w R/PLN.",
        "input_schema": {"type": "object", "properties": {}},
    },
]


class ChatAgent:
    def __init__(self, cfg: Settings, analyst=None):
        self.cfg = cfg
        self.analyst = analyst
        self.history: list[dict] = []
        self.last_at = 0.0
        self.client = None
        try:
            import anthropic

            self._anthropic = anthropic
            self.client = anthropic.Anthropic()
        except Exception as exc:  # noqa: BLE001
            log.info("Rozmowa z Claude niedostępna (%s)", exc)
        self.disabled = self.client is None or not cfg.use_claude

    # ------------------------------------------------------------ narzędzia
    def run_tool(self, name: str, args: dict, progress: Callable[[str], None]) -> str:
        from . import telegram_bot as tb  # import tutaj - unikamy pętli importów

        cfg = self.cfg
        if name == "analizuj_spolke":
            t = tb.normalize_ticker(str(args.get("ticker", "")))
            return tb.analyze_ticker(t, cfg, self.analyst)
        if name == "newsy_spolki":
            t = tb.normalize_ticker(str(args.get("ticker", "")))
            return tb.news_for_ticker(t, cfg, self.analyst)
        if name == "skanuj_rynek":
            m = str(args.get("rynek", "us")).lower()
            if m not in tb.MARKETS:
                return f"Nieznany rynek {m}. Dostępne: {', '.join(tb.MARKETS)}"
            progress(f"⏳ Skanuję {tb.MARKETS[m]}... to potrwa 1-3 minuty.")
            return tb.scan_market(m, cfg, self.analyst)
        if name == "sytuacja_na_swiecie":
            heads = news.global_news(cfg.markets)
            if not heads:
                return "Brak świeżych nagłówków."
            trusted = verify.trusted_headlines(heads)
            sent = sentiment.analyze(self.analyst, trusted)
            lines = [f"Klimat rynkowy z potwierdzonych newsów {sent.score:+.0f} (ważność {sent.importance:.0f}): {sent.summary}",
                     "Nagłówki ([P] = potwierdzone w 2+ źródłach lub agencja, [1] = jedno źródło, niepotwierdzone):"]
            tids = {id(h) for h in trusted}
            lines += [f"{'[P]' if id(h) in tids else '[1]'} {h.title} ({h.source}, {h.age_hours():.0f}h)" for h in heads[:25]]
            return "\n".join(lines)
        if name == "wyniki_sygnalow":
            from pathlib import Path

            if not Path(cfg.journal_path).exists():
                journal.fetch_remote(cfg.journal_url, cfg.journal_path)
            j = journal.Journal(cfg.journal_path, cfg.journal_max_hold)
            return journal.format_summary(j, cfg.account_size, cfg.risk_per_trade_pct)
        return f"Nieznane narzędzie {name}"

    # ------------------------------------------------------------ rozmowa
    def reset(self) -> None:
        self.history = []

    def _trim(self) -> None:
        """Zostawia ostatnie HISTORY_TURNS wymian, zaczynając od zwykłej wiadomości użytkownika."""
        starts = [i for i, m in enumerate(self.history)
                  if m["role"] == "user" and isinstance(m["content"], str)]
        if len(starts) > HISTORY_TURNS:
            self.history = self.history[starts[-HISTORY_TURNS]:]

    def ask(self, text: str, progress: Callable[[str], None]) -> str | None:
        """Zwraca odpowiedź albo None, gdy Claude jest niedostępny (wtedy bot działa po staremu)."""
        if self.disabled:
            return None
        if time.time() - self.last_at > RESET_AFTER_SEC:
            self.reset()
        self.last_at = time.time()
        a = self._anthropic
        start_len = len(self.history)
        self.history.append({"role": "user", "content": text})
        try:
            for _ in range(MAX_TOOL_ROUNDS):
                resp = self.client.beta.messages.create(
                    model=self.cfg.claude_model,
                    max_tokens=8000,
                    betas=["server-side-fallback-2026-07-01"],
                    fallbacks="default",
                    system=SYSTEM,
                    tools=TOOLS,
                    output_config={"effort": "medium"},
                    messages=self.history,
                )
                self.history.append({"role": "assistant", "content": resp.content})
                if resp.stop_reason == "refusal":
                    self.reset()
                    return "Na to nie odpowiem. Zapytaj o spółkę albo rynek."
                calls = [b for b in resp.content if b.type == "tool_use"]
                if resp.stop_reason != "tool_use" or not calls:
                    answer = "\n".join(b.text for b in resp.content if b.type == "text").strip()
                    self._trim()
                    return answer or "Nie mam nic do dodania."
                results = []
                for c in calls:
                    log.info("Rozmowa: narzędzie %s %s", c.name, c.input)
                    try:
                        out = self.run_tool(c.name, dict(c.input or {}), progress)
                        results.append({"type": "tool_result", "tool_use_id": c.id, "content": out})
                    except Exception as exc:  # noqa: BLE001
                        log.exception("Narzędzie %s", c.name)
                        results.append({"type": "tool_result", "tool_use_id": c.id,
                                        "content": f"Błąd: {exc}", "is_error": True})
                self.history.append({"role": "user", "content": results})
            self._trim()
            return "Za dużo kroków analizy naraz - zapytaj prościej, np. o jedną spółkę."
        except a.AuthenticationError:
            log.warning("Niepoprawny klucz Claude API - rozmowa wyłączona, działają komendy")
            self.disabled = True
        except (a.APIStatusError, a.APIConnectionError) as exc:
            log.warning("Claude API: %s", exc)
        except Exception:  # noqa: BLE001
            log.exception("Rozmowa z Claude")
        # nie zostawiaj w historii urwanej wymiany
        del self.history[start_len:]
        return None
