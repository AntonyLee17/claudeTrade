"""Ustawienia bota. Wszystko można nadpisać zmiennymi środowiskowymi lub plikiem .env."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _load_dotenv(path: Path) -> None:
    """Minimalny loader .env (bez dodatkowej zależności)."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(Path(__file__).resolve().parent.parent / ".env")


def _env(name: str, default):
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    if isinstance(default, bool):
        return raw.lower() in ("1", "true", "yes", "tak", "on")
    if isinstance(default, int):
        return int(raw)
    if isinstance(default, float):
        return float(raw)
    return raw


@dataclass
class Settings:
    # --- Rynki do skanowania: us, pl, de (rozdzielone przecinkami) ---
    markets: list[str] = field(
        default_factory=lambda: [m.strip() for m in _env("MARKETS", "us,pl,de").split(",") if m.strip()]
    )
    # Dodatkowe tickery (format Yahoo, np. "PLTR,CDR.WA,SAP.DE")
    extra_tickers: list[str] = field(
        default_factory=lambda: [t.strip() for t in _env("EXTRA_TICKERS", "").split(",") if t.strip()]
    )

    # --- Dane ---
    interval: str = _env("INTERVAL", "1d")  # 1d = swing; 1h = daytrading
    history_period: str = _env("HISTORY_PERIOD", "2y")
    data_fallback: bool = _env("DATA_FALLBACK", True)  # Stooq.pl jako zapas, gdy Yahoo nie zwróci danych

    # --- Filtry płynności (odrzucamy martwe spółki) ---
    min_price: float = _env("MIN_PRICE", 2.0)
    min_avg_turnover: float = _env("MIN_AVG_TURNOVER", 2_000_000.0)  # średni obrót dzienny w walucie notowań

    # --- Sygnały ---
    signal_threshold: int = _env("SIGNAL_THRESHOLD", 65)  # |score| >= próg => sygnał (wcześniej 55 - za dużo słabych)
    allow_short: bool = _env("ALLOW_SHORT", True)  # SHORT na XTB = CFD na akcje
    max_signals: int = _env("MAX_SIGNALS", 15)

    # --- Ryzyko ---
    account_size: float = _env("ACCOUNT_SIZE", 10_000.0)
    risk_per_trade_pct: float = _env("RISK_PER_TRADE_PCT", 1.0)
    atr_stop_mult: float = _env("ATR_STOP_MULT", 1.5)
    reward_risk: float = _env("REWARD_RISK", 2.0)
    # cel skuteczności (% wygranych transakcji): przy treningu bot dobiera TP i SL tak, żeby na historii wygrywać
    # co najmniej tyle transakcji, ale tylko gdy strategia nadal zarabia (średni wynik > 0). 0 = bez celu.
    target_win_rate: float = _env("TARGET_WIN_RATE", 50.0)
    # --- Wyjście z pozycji (lekcje z Market Wizards: tnij straty, pozwól zyskom rosnąć) ---
    exit_mode: str = _env("EXIT_MODE", "fixed")  # fixed = stały TP (REWARD_RISK); trail = stop podąża za ceną
    trail_atr: float = _env("TRAIL_ATR", 3.0)  # trailing: stop = najlepsza cena od wejścia - X * ATR
    trail_max_hold: int = _env("TRAIL_MAX_HOLD", 60)  # trailing: maks. sesji w pozycji
    # stop na zysku: gdy cena przejdzie +BE_TRIGGER_R R, stop idzie na wejście + koszty XTB + BE_LOCK_R R.
    # 0 = wyłączone; przy celu skuteczności bot sam sprawdza na historii, czy to pomaga
    be_trigger_r: float = _env("BE_TRIGGER_R", 0.0)
    be_lock_r: float = _env("BE_LOCK_R", 0.1)
    thesis_exit: bool = _env("THESIS_EXIT", False)  # wyjdź, gdy trend odwróci się przeciw pozycji (przed SL)

    # --- Strażnik ryzyka (assistant/riskguard.py) ---
    min_adx: int = _env("MIN_ADX", 20)  # słabszy trend = brak sygnału (rynek bez kierunku)
    max_stop_pct: float = _env("MAX_STOP_PCT", 8.0)  # stop dalej niż X% od ceny = spółka za zmienna
    market_filter: bool = _env("MARKET_FILTER", True)  # LONG tylko gdy indeks > EMA200, SHORT nie w silnej hossie
    max_open_positions: int = _env("MAX_OPEN_POSITIONS", 6)
    max_new_per_day: int = _env("MAX_NEW_PER_DAY", 3)
    max_per_market: int = _env("MAX_PER_MARKET", 3)  # us / pl / de
    max_same_direction: int = _env("MAX_SAME_DIRECTION", 4)  # nie więcej niż X pozycji LONG (albo SHORT) naraz
    risk_brake: bool = _env("RISK_BRAKE", True)  # po serii strat ryzyko na transakcję o połowę
    learning: bool = _env("LEARNING", True)
    shadows_per_code: int = _env("SHADOWS_PER_CODE", 15)  # ile odrzuconych sygnałów z jednego powodu śledzić na skan
    # --- Uczenie maszynowe (assistant/ml.py): model szansy zysku, trenowany co tydzień ---
    ml: bool = _env("ML", True)
    ml_period: str = _env("ML_PERIOD", "5y")  # ile historii do nauki
    ml_retrain_days: int = _env("ML_RETRAIN_DAYS", 7)
    # --- Wyniki kwartalne, sektory, wielkość pozycji, trend tygodniowy, raport ---
    earnings_filter: bool = _env("EARNINGS_FILTER", True)  # bez wejść tuż przed wynikami (luka przez SL)
    earnings_block_days: int = _env("EARNINGS_BLOCK_DAYS", 5)  # ile dni przed wynikami nie wchodzić
    earnings_warn_days: int = _env("EARNINGS_WARN_DAYS", 2)  # ostrzeżenie dla otwartej pozycji
    max_per_sector: int = _env("MAX_PER_SECTOR", 2)  # 0 = bez limitu
    quality_sizing: bool = _env("QUALITY_SIZING", True)  # mocny sygnał = większe ryzyko, słabszy = mniejsze
    weekly_filter: bool = _env("WEEKLY_FILTER", False)  # LONG/SHORT tylko zgodnie z trendem tygodniowym (sito włącza samo)
    weekly_report: bool = _env("WEEKLY_REPORT", True)  # raport tygodnia w piątek wieczorem
    # --- Koszty transakcji w XTB (% wartości pozycji, wejście + wyjście razem) ---
    # konto w PLN: akcje z USA/Niemiec = przewalutowanie ok. 0,5% w każdą stronę + spread
    cost_pl: float = _env("COST_PL", 0.2)
    cost_us: float = _env("COST_US", 1.2)
    cost_de: float = _env("COST_DE", 1.2)
    # filtr kosztów: bez sygnału, gdy koszt transakcji zjadłby więcej niż tyle R (koszt % / odległość stopa %)
    max_cost_r: float = _env("MAX_COST_R", 0.2)  # 0 = bez filtra; sito samo koryguje (0.1-0.4)
    # --- Ceny na żywo co do sekundy (spółki z USA, assistant/live.py) - darmowy klucz z finnhub.io ---
    finnhub_key: str = _env("FINNHUB_KEY", "")
    live_alerts: bool = _env("LIVE_ALERTS", True)  # Telegram od razu, gdy cena dotknie SL/TP otwartej pozycji
    # --- Kopia zapasowa output/ (assistant/backup.py): raz dziennie, poza folderem bota ---
    backup: bool = _env("BACKUP", True)
    backup_dir: str = _env("BACKUP_DIR", "")  # puste = OneDrive\claudeTrade_kopie albo Dokumenty\claudeTrade_kopie
    backup_keep: int = _env("BACKUP_KEEP", 30)  # ile ostatnich dziennych kopii trzymać

    # --- Newsy / sentyment ---
    use_news: bool = _env("USE_NEWS", True)
    use_reddit: bool = _env("USE_REDDIT", True)
    news_max_age_hours: int = _env("NEWS_MAX_AGE_HOURS", 72)
    sentiment_weight: float = _env("SENTIMENT_WEIGHT", 20.0)  # max wpływ newsów na score (+/-)
    block_on_strong_news: int = _env("BLOCK_ON_STRONG_NEWS", 60)  # silne newsy przeciwne => blokada sygnału

    # --- Claude (opcjonalnie; bez klucza działa analiza słownikowa) ---
    # Ichimoku w ocenie sygnałów (tylko spółki w trendzie) i filtr "sygnał tylko w trendzie".
    # Domyślnie wyłączone - włącz, gdy `python main.py porownanie` pokaże, że poprawiają wyniki.
    ichimoku_score: bool = _env("ICHIMOKU_SCORE", False)
    trend_filter: bool = _env("TREND_FILTER", False)
    claude_model: str = _env("CLAUDE_MODEL", "claude-opus-5-5")
    use_claude: bool = _env("USE_CLAUDE", True)

    # --- Alerty ---
    telegram_token: str = _env("TELEGRAM_BOT_TOKEN", "")
    telegram_chat_id: str = _env("TELEGRAM_CHAT_ID", "")

    # --- Monitor newsów na bieżąco (python main.py news) ---
    news_interval_min: int = _env("NEWS_INTERVAL_MIN", 5)
    news_alert_min: int = _env("NEWS_ALERT_MIN", 65)  # minimalna ważność newsa (0-100), żeby wysłać alert
    news_max_batch: int = _env("NEWS_MAX_BATCH", 25)  # max nagłówków ocenianych przez Claude'a w jednym cyklu
    dashboard_port: int = _env("DASHBOARD_PORT", 8765)  # panel na komputerze: http://127.0.0.1:8765
    news_confirm_wait_min: int = _env("NEWS_CONFIRM_WAIT_MIN", 15)  # ile minut czekać na 2. źródło niepotwierdzonego newsa
    news_prefilter_min: int = _env("NEWS_PREFILTER_MIN", 20)  # wstępny filtr słownikowy przed Claude'em
    news_model: str = _env("NEWS_MODEL", _env("CLAUDE_MODEL", "claude-opus-5-5"))  # model do oceny newsów
    watchlist: list[str] = field(
        default_factory=lambda: [t.strip() for t in _env(
            "WATCHLIST", "AAPL,MSFT,NVDA,AMZN,GOOGL,META,TSLA,AMD,NFLX,PLTR").split(",") if t.strip()]
    )

    # --- Dziennik wyników sygnałów ---
    journal_path: str = _env("JOURNAL_PATH", str(Path(__file__).resolve().parent.parent / "output" / "dziennik.csv"))
    journal_max_hold: int = _env("JOURNAL_MAX_HOLD", 20)  # po ilu sesjach zamykamy pozycję "czasowo"
    # adres dziennika prowadzonego wcześniej przez GitHub Actions - pobierany raz, gdy na komputerze go jeszcze nie ma
    journal_url: str = _env("JOURNAL_URL", "")

    # --- Tryb autonomiczny ---
    loop_minutes: int = _env("LOOP_MINUTES", 60)
    scan_time: str = _env("SCAN_TIME", "22:40")  # godzina wieczornego skanu w trybie serve (czas komputera)
    output_dir: str = _env("OUTPUT_DIR", str(Path(__file__).resolve().parent.parent / "output"))


settings = Settings()
