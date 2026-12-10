"""Rozmowa z botem w Telegramie: piszesz spółkę lub rynek, bot odpisuje z analizą.

Komendy:
  /analiza NVDA PKN.WA   - pełna analiza spółek (technika + newsy + poziomy SL/TP)
  /rynek pl              - skan całego rynku: us, us_full, pl, de
  /newsy TSLA            - najnowsze newsy o spółce z oceną Claude'a
  /wyniki                - dziennik wyników wysłanych sygnałów
  /pomoc                 - lista komend
  zwykła wiadomość ("co sądzisz o orlenie?", "co ciekawego na GPW?") - rozmowa z Claude (chat.py),
  a bez klucza Claude: samo "NVDA" albo "orlen" działa jak /analiza

Bot odpowiada TYLKO na wiadomości z Twojego czatu (TELEGRAM_CHAT_ID) - obcy nie mogą go używać.
"""
from __future__ import annotations

import copy
import json
import logging
import re
import time
from pathlib import Path

import requests

from . import learning, ml, chat as chat_mod
from . import data, journal, news, notifier, risk, scanner, sentiment, verify
from .config import Settings
from .indicators import regime_label
from .signals import direction_from_score, explain, score_frame
from .universe import BENCHMARKS, DE, PL, US, market_of

log = logging.getLogger(__name__)

API = "https://api.telegram.org/bot{token}/{method}"
MAX_AGE_SEC = 2 * 3600  # starsze wiadomości ignorujemy (np. po długiej przerwie bota)
MAX_TICKERS = 5

# popularne nazwy -> ticker (żeby można było pisać po ludzku)
ALIASES = {
    "orlen": "PKN.WA", "cdprojekt": "CDR.WA", "cdr": "CDR.WA", "pko": "PKO.WA", "pkobp": "PKO.WA",
    "allegro": "ALE.WA", "kghm": "KGH.WA", "pzu": "PZU.WA", "lpp": "LPP.WA", "dino": "DNP.WA",
    "pepco": "PCO.WA", "xtb": "XTB.WA", "pekao": "PEO.WA", "mbank": "MBK.WA", "jsw": "JSW.WA",
    "cyfrowypolsat": "CPS.WA", "orange": "OPL.WA", "pge": "PGE.WA", "kruk": "KRU.WA", "budimex": "BDX.WA",
    "kety": "KTY.WA", "alior": "ALR.WA", "santander": "SPL.WA", "ccc": "CCC.WA", "tauron": "TPE.WA",
    "apple": "AAPL", "microsoft": "MSFT", "nvidia": "NVDA", "amazon": "AMZN", "google": "GOOGL",
    "alphabet": "GOOGL", "meta": "META", "facebook": "META", "tesla": "TSLA", "netflix": "NFLX",
    "palantir": "PLTR", "amd": "AMD", "intel": "INTC", "uber": "UBER", "coinbase": "COIN",
    "sap": "SAP.DE", "siemens": "SIE.DE", "rheinmetall": "RHM.DE", "allianz": "ALV.DE", "bmw": "BMW.DE",
    "mercedes": "MBG.DE", "volkswagen": "VOW3.DE", "vw": "VOW3.DE", "adidas": "ADS.DE", "bayer": "BAYN.DE",
    "deutschebank": "DBK.DE", "infineon": "IFX.DE", "basf": "BAS.DE", "airbus": "AIR.DE", "porsche": "P911.DE",
}
_PL_BASE = {t.split(".")[0] for t in PL}
_DE_BASE = {t.split(".")[0] for t in DE}
_US = set(US)
MARKETS = {"us": "USA (~120 dużych spółek)", "us_full": "całe S&P 500", "pl": "GPW: WIG20 + mWIG40 + sWIG80 (~110 spółek)", "pl20": "GPW: tylko WIG20", "de": "DAX 40"}

HELP = """🤖 Pisz do mnie normalnie, jak do analityka, np.:
• co sądzisz o orlenie?
• czy to dobry moment na nvidię, czy lepiej poczekać?
• co ciekawego dziś na GPW?
• jak idą moje sygnały?
• co się dzieje na świecie i jak to wpływa na rynek?

Skróty (działają też bez Claude):

/analiza NVDA - analiza spółki (możesz podać do 5: /analiza AAPL PKN.WA SAP.DE)
/rynek pl - przeskanuj cały rynek: us, us_full, pl, de
/newsy TSLA - najnowsze newsy o spółce z oceną
/wyniki - dziennik: ile zarobiły wysłane sygnały
/porownanie 5y - test na historii: filtr trendu, Ichimoku, trailing stop, wyjście przy zepsutej tezie
/nowa - zacznij rozmowę od nowa
/model - model uczenia maszynowego: jak sprawdza się na teście
/skutecznosc - jaki % transakcji wygrywa przy różnych TP/SL (z ostatniego treningu)
/trenuj - wytrenuj model ML od nowa (kilka minut)
/sito - czego nauczyło się sito (progi, wyniki odrzuconych sygnałów)
/raport - raport tygodnia (sam przychodzi w piątek wieczorem)
/kopia - kopie zapasowe pamięci bota (/kopia teraz - zrób od razu)
/reset - wyzeruj pozycje bota i zacznij od nowa (stary dziennik zostaje w archiwum)
/aktualizuj - pobierz nową wersję bota od razu
/pomoc - ta lista

Możesz też napisać samą nazwę: NVDA, orlen, cd projekt, rheinmetall.
Tickery: USA bez końcówki (AAPL), GPW z .WA (PKN.WA), Niemcy z .DE (SAP.DE).

⚠️ To nie jest porada inwestycyjna."""


# ------------------------------------------------------------------ rozpoznawanie spółek
_KNOWN = _US | {f"{b}.WA" for b in _PL_BASE} | {f"{b}.DE" for b in _DE_BASE} | set(ALIASES.values())


def normalize_ticker(word: str) -> str:
    raw = word.strip().strip(",;.$?!:()\"'")
    key = re.sub(r"[\s\-_.]", "", raw.lower())
    if key in ALIASES:
        return ALIASES[key]
    t = raw.upper()
    if "." in t or t in _US:
        return t
    if t in _PL_BASE:
        return f"{t}.WA"
    if t in _DE_BASE:
        return f"{t}.DE"
    return t


def _looks_like_ticker(word: str) -> bool:
    w = word.strip().strip(",;.$?!:()\"'")
    return bool(re.fullmatch(r"[A-Z0-9]{1,5}(-[A-Z])?(\.(WA|DE|wa|de))?", w))


def parse_tickers(text: str, strict: bool = False) -> list[str]:
    """Wyciąga spółki z tekstu. strict=True (zwykła wiadomość, nie komenda) bierze tylko
    znane nazwy/tickery albo słowa pisane jak ticker (NVDA, PKN.WA), żeby "co sądzisz o..." nie było spółką."""
    lowered = text.lower()
    found: list[str] = []
    for alias in ("cd projekt", "deutsche bank", "cyfrowy polsat", "pko bp"):
        if alias in lowered:
            found.append(ALIASES[alias.replace(" ", "")])
            lowered = lowered.replace(alias, " ")
    originals = {w.lower(): w for w in re.split(r"[\s,;]+", text) if w}
    for w in re.split(r"[\s,;]+", lowered):
        if not w.strip(",;.$?!:()\"'"):
            continue
        t = normalize_ticker(w)
        if strict and t not in _KNOWN and not _looks_like_ticker(originals.get(w, w)):
            continue
        if t not in found:
            found.append(t)
    return found[:MAX_TICKERS]


# ------------------------------------------------------------------ analiza spółki
def analyze_ticker(ticker: str, cfg: Settings, analyst, frames: dict | None = None) -> str:
    market = market_of(ticker)
    bench = BENCHMARKS.get(market)
    fx_t = scanner.FX_TICKERS.get(market)
    wanted = [t for t in (ticker, bench, fx_t) if t]
    if frames is None:
        frames = data.download(wanted, cfg.history_period, cfg.interval, fallback=cfg.data_fallback)
    df = frames.get(ticker)
    if df is None or df.empty:
        return f"❓ {ticker}: nie znalazłem notowań. Sprawdź ticker (USA bez końcówki, GPW .WA, Niemcy .DE)."
    if len(df) < 220:
        return f"❓ {ticker}: za krótka historia notowań ({len(df)} sesji, potrzeba ok. 220)."

    bret = frames[bench]["Close"].pct_change(60) if bench in frames else None
    d = score_frame(df, bret, cfg.ichimoku_score)
    last = d.iloc[-1]
    score = float(last["score"])
    cur = scanner.CURRENCY.get(market, "")
    reg = int(last["regime"])
    direction = direction_from_score(score, last["Close"], last["ema200"], cfg.signal_threshold, cfg.allow_short,
                                     reg if cfg.trend_filter else None)
    leaning = direction or ("LONG" if score > 0 else "SHORT")

    if direction:
        head = f"{notifier.ICON[direction]} {ticker}: sygnał {direction} (ocena techniczna {score:+.0f})"
    elif abs(score) >= 30:
        head = f"🟡 {ticker}: brak sygnału, lekka przewaga {leaning} (ocena {score:+.0f}, próg ±{cfg.signal_threshold})"
    else:
        head = f"⚪ {ticker}: brak sygnału, rynek bez kierunku (ocena {score:+.0f})"

    trend = "wzrostowy" if last["Close"] > last["ema200"] else "spadkowy"
    lines = [
        head,
        f"Cena {last['Close']:.2f} {cur} | RSI {last['rsi']:.0f} | ADX {last['adx']:.0f} | trend długoterminowy {trend}",
        f"Składowe: trend {last['sc_trend']:+.0f}, momentum {last['sc_momentum']:+.0f}, wybicie {last['sc_breakout']:+.0f}, "
        f"wolumen {last['sc_volume']:+.0f}, siła wzgl. {last['sc_rel']:+.0f}",
        f"Zmiana: 20 sesji {last['ret20'] * 100:+.1f}%, 60 sesji {last['ret60'] * 100:+.1f}%",
        f"Reżim: {regime_label(reg)}" + (ichimoku_note(last) if reg else ""),
    ]
    reasons = explain(last, leaning)
    if reasons:
        lines.append("Co widzę: " + "; ".join(reasons))

    if direction:
        eff = learning.effective(cfg)  # TP/SL dobrane na historii (cel skuteczności) - tak jak w skanerze
        sl, tp = risk.levels(direction, float(last["Close"]), float(last["atr"]), eff.atr_stop_mult, eff.reward_risk)
        rate = float(frames[fx_t]["Close"].iloc[-1]) if fx_t and fx_t in frames else 1.0
        qty, risk_amt = risk.position_size(cfg.account_size, cfg.risk_per_trade_pct, last["Close"] * rate, sl * rate)
        lines.append(f"Plan: wejście ~{last['Close']:.2f} | SL {sl:.2f} | TP {tp:.2f} | {qty} szt. (ryzyko ~{risk_amt:.0f} PLN)")
        if direction == "SHORT":
            lines.append("SHORT na XTB tylko przez CFD na akcje.")

    if cfg.use_news:
        heads = news.ticker_news(ticker, market, cfg.news_max_age_hours, cfg.use_reddit)
        trusted = verify.trusted_headlines(heads)
        skipped = len(heads) - len(trusted)
        if trusted:
            sent = sentiment.analyze(analyst, trusted, ticker=ticker, direction=leaning)
            lines.append(f"📰 Newsy potwierdzone ({len(trusted)}; wydźwięk {sent.score:+.0f}, ważność {sent.importance:.0f}): {sent.summary}")
        elif heads:
            lines.append("📰 Brak potwierdzonych newsów (żaden nie występuje w 2+ źródłach ani w agencji).")
        else:
            lines.append("📰 Brak świeżych newsów.")
        if skipped:
            lines.append(f"🔎 Pominięte jako niepotwierdzone / Reddit: {skipped} - nie wpływają na ocenę.")
    return "\n".join(lines)


def ichimoku_note(last) -> str:
    """Krótki opis Ichimoku dla spółki w trendzie."""
    top, bot = max(last["cloud_a"], last["cloud_b"]), min(last["cloud_a"], last["cloud_b"])
    where = "nad chmurą" if last["Close"] > top else "pod chmurą" if last["Close"] < bot else "w chmurze"
    tk = "Tenkan > Kijun" if last["tenkan"] > last["kijun"] else "Tenkan < Kijun"
    cloud = "zielona" if last["lead_a"] > last["lead_b"] else "czerwona"
    return f" | Ichimoku: cena {where}, {tk}, chmura przed ceną {cloud}, Kijun {last['kijun']:.2f}"


def news_for_ticker(ticker: str, cfg: Settings, analyst) -> str:
    heads = news.ticker_news(ticker, market_of(ticker), cfg.news_max_age_hours, cfg.use_reddit)
    if not heads:
        return f"📰 {ticker}: brak świeżych newsów z ostatnich {cfg.news_max_age_hours} h."
    trusted = verify.trusted_headlines(heads)
    lines = []
    if trusted:
        sent = sentiment.analyze(analyst, trusted, ticker=ticker, direction="LONG")
        lines += [f"📰 {ticker}: wydźwięk potwierdzonych newsów {sent.score:+.0f}, ważność {sent.importance:.0f}/100", sent.summary]
    else:
        lines.append(f"📰 {ticker}: brak potwierdzonych newsów - poniżej tylko pojedyncze doniesienia / Reddit.")
    lines += ["", "✅ potwierdzone/agencja  ⚠️ 1 źródło  🚫 Reddit/plotka"]
    trusted_ids = {id(h) for h in trusted}
    for h in heads[:10]:
        icon = "✅" if id(h) in trusted_ids else "🚫" if verify.tier(h.source) == verify.SOCIAL else "⚠️"
        lines.append(f"{icon} {h.title} ({h.source}, {h.age_hours():.0f}h)")
    return "\n".join(lines)


def compare_strategies(cfg: Settings, period: str) -> str:
    from . import backtest
    from .universe import build_universe

    universe = build_universe(cfg.markets, cfg.extra_tickers)
    benches = {m: BENCHMARKS[m] for m in set(universe.values()) if m in BENCHMARKS}
    frames = data.download(list(universe) + list(benches.values()), period, cfg.interval, fallback=cfg.data_fallback)
    res = backtest.compare_variants(frames, universe, benches, cfg)
    return backtest.format_comparison(res, period, sum(1 for t in universe if t in frames))


def scan_market(market: str, cfg: Settings, analyst) -> str:
    c = copy.copy(cfg)
    c.markets, c.extra_tickers = [market], []
    res = scanner.scan(c, analyst=analyst)
    return f"Rynek: {MARKETS[market]}\n" + notifier.format_report(res)


# ------------------------------------------------------------------ obsługa wiadomości
# ustawiane przez main.py w trybie serve: funkcja(sha) -> restart z aktualizacją (False = trwa skan)
RESTART_FOR_UPDATE = None
ML_TRAIN = None  # ustawiane przez main.py: trening modelu ML -> opis wyniku


def update_now(reply) -> None:
    """Sprawdza od razu, czy jest nowa wersja, i jeśli jest - restartuje bota z aktualizacją."""
    import update

    if RESTART_FOR_UPDATE is None:
        reply("Aktualizacja na żądanie działa, gdy bot jest uruchomiony na komputerze (ikona claudeTrade).")
        return
    update.LAST_ERROR = ""
    sha = update.update_available()
    if not sha:
        err = update.LAST_ERROR
        reply(f"⚠️ Nie udało się sprawdzić wersji: {err}" if err else "✅ Masz najnowszą wersję bota.")
        return
    reply(f"🔄 Jest nowa wersja ({sha[:7]}) - pobieram i uruchamiam się ponownie, wracam za ok. minutę.")
    if RESTART_FOR_UPDATE(sha) is False:
        reply("⏳ Trwa wieczorny skan - zaktualizuję się zaraz po nim.")


def reset_text(archived: list[str]) -> str:
    return ("🧹 Zrobione: pozycje bota wyzerowane, sito zaczyna naukę od nowa (startuje z ustawień z .env).\n"
            + (("Archiwum: " + ", ".join(archived)) if archived else "Nie było czego archiwizować."))


def levels_text(cfg: Settings) -> str:
    """Tabela skuteczności przy różnych TP/SL zapisana przy ostatnim pełnym treningu (output/skutecznosc.txt)."""
    from pathlib import Path

    p = Path(cfg.output_dir) / "skutecznosc.txt"
    if not p.exists():
        return ("🎯 Jeszcze nie ma porównania TP/SL. Powstaje przy pełnym treningu na historii "
                "(po aktualizacji: /trenuj, potem znowu /skutecznosc).")
    return p.read_text(encoding="utf-8")


def handle(text: str, cfg: Settings, analyst, reply, chat=None) -> None:
    """Rozpoznaje komendę i wysyła odpowiedź funkcją reply(text).
    Zwykłe wiadomości (bez "/") idą do rozmowy z Claude (chat.ChatAgent), jeśli jest dostępny."""
    text = text.strip()
    cmd, _, arg = text.partition(" ")
    cmd = cmd.lower().split("@")[0]  # /analiza@NazwaBota -> /analiza

    if cmd in ("/start", "/pomoc", "/help"):
        reply(HELP)
        return
    if cmd in ("/aktualizuj", "/update") or text.lower().strip(" !.") in ("aktualizuj", "zaktualizuj się", "zaktualizuj sie"):
        update_now(reply)
        return
    if cmd == "/model":
        reply(ml.describe(cfg))
        return
    if cmd in ("/skutecznosc", "/skuteczność"):
        reply(levels_text(cfg))
        return
    if cmd == "/trenuj":
        if ML_TRAIN is None:
            reply("Trening działa, gdy bot jest uruchomiony na komputerze (ikona claudeTrade).")
            return
        reply("⏳ Trenuję model na historii z kilku lat i transakcjach bota - to potrwa kilka minut.")
        reply(ML_TRAIN())
        return
    if cmd == "/raport":
        from . import report

        reply(report.week_text(cfg))
        return
    if cmd == "/kopia":
        from . import backup

        if arg.strip().lower() == "teraz":
            reply(backup.make_backup(cfg)[1])
        reply(backup.describe(cfg))
        return
    if cmd == "/sito":
        reply(learning.describe(cfg))
        return
    if cmd == "/reset":
        if arg.strip().lower() not in ("tak", "yes"):
            reply("⚠️ To wyzeruje wszystkie pozycje bota i naukę sita (stare pliki trafią do archiwum w folderze output).\n"
                  "Na pewno? Napisz: /reset tak")
            return
        reply(reset_text(learning.reset_all(cfg)))
        return
    if cmd == "/nowa":
        if chat is not None:
            chat.reset()
        reply("🆕 Zaczynamy od nowa. O co chcesz zapytać?")
        return
    if cmd == "/porownanie":
        period = arg.strip().lower() or "5y"
        if not re.fullmatch(r"\d{1,2}y", period):
            reply("Podaj okres w latach, np. /porownanie 5y")
            return
        reply(f"⏳ Porównuję strategie na danych z {period} (obecna, filtr trendu, Ichimoku, trailing stop, wyjście przy zepsutej tezie). "
              "To potrwa kilka minut - w tym czasie nie odpowiadam na inne wiadomości.")
        reply(compare_strategies(cfg, period))
        return
    if cmd in ("/wyniki", "/dziennik"):
        if not Path(cfg.journal_path).exists():  # np. bot w GitHub Actions: dziennik z gałęzi "dziennik"
            journal.fetch_remote(cfg.journal_url, cfg.journal_path)
        j = journal.Journal(cfg.journal_path, cfg.journal_max_hold)
        reply(journal.format_summary(j, cfg.account_size, cfg.risk_per_trade_pct))
        return
    if cmd == "/rynek":
        m = arg.strip().lower() or "us"
        if m not in MARKETS:
            reply("Podaj rynek: /rynek us, /rynek us_full, /rynek pl albo /rynek de")
            return
        reply(f"⏳ Skanuję {MARKETS[m]}... to potrwa 1-3 minuty.")
        reply(scan_market(m, cfg, analyst))
        return
    if cmd == "/newsy":
        tickers = parse_tickers(arg, strict=True) or parse_tickers(arg)
        if not tickers:
            reply("Podaj spółkę, np. /newsy TSLA")
            return
        for t in tickers:
            reply(news_for_ticker(t, cfg, analyst))
        return
    if cmd == "/analiza":
        tickers = parse_tickers(arg, strict=True) or parse_tickers(arg)
    elif cmd.startswith("/"):
        reply("Nie znam tej komendy.\n\n" + HELP)
        return
    else:
        if chat is not None and not chat.disabled:
            answer = chat.ask(text, reply)
            if answer is not None:
                reply(answer)
                return
        tickers = parse_tickers(text, strict=True)  # bez Claude: zwykła wiadomość z nazwą spółki
    if not tickers:
        reply("Nie rozpoznałem spółki. Napisz np. /analiza NVDA albo po prostu: orlen\n\n/pomoc - lista komend")
        return
    reply(f"⏳ Analizuję: {', '.join(tickers)}...")
    for t in tickers:
        try:
            reply(analyze_ticker(t, cfg, analyst))
        except Exception:  # noqa: BLE001
            log.exception("Analiza %s", t)
            reply(f"⚠️ {t}: błąd podczas analizy, spróbuj później.")
    reply("⚠️ To nie jest porada inwestycyjna.")


# ------------------------------------------------------------------ komunikacja z Telegramem
class TelegramBot:
    def __init__(self, cfg: Settings, analyst=None):
        self.cfg = cfg
        self.analyst = analyst
        self.state = Path(cfg.output_dir) / "telegram_offset.json"
        self.chat = chat_mod.ChatAgent(cfg, analyst)

    def _call(self, method: str, http_timeout: float = 30, **params):
        r = requests.post(API.format(token=self.cfg.telegram_token, method=method), data=params, timeout=http_timeout)
        r.raise_for_status()
        return r.json()

    def _offset(self) -> int:
        try:
            return int(json.loads(self.state.read_text())["offset"])
        except (FileNotFoundError, ValueError, KeyError, json.JSONDecodeError):
            return 0

    def _save_offset(self, offset: int) -> None:
        self.state.parent.mkdir(parents=True, exist_ok=True)
        self.state.write_text(json.dumps({"offset": offset}))

    def reply(self, text: str) -> None:
        notifier.send_telegram(text, self.cfg.telegram_token, self.cfg.telegram_chat_id)

    def typing(self) -> None:
        try:
            self._call("sendChatAction", http_timeout=10, chat_id=self.cfg.telegram_chat_id, action="typing")
        except requests.RequestException:
            pass

    def poll(self, wait: int = 0) -> int:
        """Pobiera i obsługuje nowe wiadomości. Zwraca liczbę obsłużonych komend."""
        updates = self._call("getUpdates", http_timeout=wait + 15, offset=self._offset(), timeout=wait)
        handled = 0
        for u in updates.get("result", []):
            # najpierw zapisz offset - komenda, która wywali bota, nie będzie się powtarzać w kółko
            self._save_offset(u["update_id"] + 1)
            msg = u.get("message") or u.get("edited_message") or {}
            chat_id = str(msg.get("chat", {}).get("id", ""))
            text = msg.get("text", "")
            if not text:
                continue
            if chat_id != str(self.cfg.telegram_chat_id):
                log.warning("Zignorowano wiadomość z obcego czatu %s", chat_id)
                continue
            if time.time() - msg.get("date", 0) > MAX_AGE_SEC:
                log.info("Pomijam starą wiadomość: %s", text[:40])
                continue
            log.info("Komenda: %s", text[:80])
            self.typing()
            handle(text, self.cfg, self.analyst, self.reply, self.chat)
            handled += 1
        return handled

    def run_forever(self) -> None:
        log.info("Bot czeka na wiadomości w Telegramie (Ctrl+C aby zatrzymać)...")
        while True:
            try:
                self.poll(wait=50)  # long polling: odpowiedź od razu po Twojej wiadomości
            except requests.RequestException as exc:
                log.warning("Telegram: %s - ponawiam za 10 s", exc)
                time.sleep(10)
