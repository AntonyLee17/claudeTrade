"""Kalendarz wyników kwartalnych i sektory spółek.

Wyniki: przed publikacją cena potrafi zrobić lukę o 10-20%, która przeskakuje przez Stop Loss.
Bot nie otwiera pozycji, gdy wyniki są za EARNINGS_BLOCK_DAYS dni lub mniej, i ostrzega,
gdy otwarta pozycja ma wyniki tuż-tuż.
  - USA z FINNHUB_KEY: jedno zapytanie o cały kalendarz na 30 dni (darmowe),
  - reszta (albo bez klucza): Yahoo, tylko dla kandydatów na sygnał i otwartych pozycji.
Sektory: Finnhub (USA z kluczem) albo Yahoo; zapamiętywane na stałe w output/sektory.json.
Wszystko w pamięci podręcznej - brak internetu nigdy nie zatrzymuje skanu (po prostu brak filtra).
"""
from __future__ import annotations

import json
import logging
import threading
from datetime import date, datetime, timedelta
from pathlib import Path

import requests

from .config import Settings

log = logging.getLogger(__name__)

FINNHUB = "https://finnhub.io/api/v1"
_lock = threading.Lock()


def _is_us(t: str) -> bool:
    return "." not in t and not t.startswith("^") and "=" not in t


def _read(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except (OSError, ValueError):
        return {}


def _write(path: Path, data: dict) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=0), encoding="utf-8")
    except OSError:
        pass


# ------------------------------------------------------------------ wyniki kwartalne
def _finnhub_calendar(key: str, today: date) -> dict[str, str] | None:
    """{symbol: najbliższa data wyników} na 30 dni albo None przy błędzie."""
    try:
        r = requests.get(f"{FINNHUB}/calendar/earnings", timeout=20,
                         params={"from": today.isoformat(), "to": (today + timedelta(days=30)).isoformat(), "token": key})
        r.raise_for_status()
        out: dict[str, str] = {}
        for x in r.json().get("earningsCalendar") or []:
            s, d = x.get("symbol"), x.get("date")
            if s and d and (s not in out or d < out[s]):
                out[s] = d
        return out
    except Exception as exc:  # noqa: BLE001
        log.warning("Kalendarz wyników (Finnhub): %s", exc)
        return None


def _yahoo_next_earnings(ticker: str, today: date) -> str | None | bool:
    """Najbliższa przyszła data wyników z Yahoo; None = brak w kalendarzu; False = błąd pobrania."""
    try:
        import yfinance as yf

        cal = yf.Ticker(ticker).calendar
        dates = cal.get("Earnings Date") if isinstance(cal, dict) else None
        if dates is None and hasattr(cal, "loc"):  # starsze yfinance: DataFrame
            dates = list(cal.loc["Earnings Date"]) if "Earnings Date" in cal.index else None
        future = sorted(str(pd_date(d)) for d in (dates or []) if pd_date(d) and pd_date(d) >= today)
        return future[0] if future else None
    except Exception as exc:  # noqa: BLE001
        log.debug("Kalendarz wyników (Yahoo) %s: %s", ticker, exc)
        return False


def pd_date(v) -> date | None:
    try:
        if isinstance(v, datetime):
            return v.date()
        if isinstance(v, date):
            return v
        return datetime.fromisoformat(str(v)[:10]).date()
    except (TypeError, ValueError):
        return None


def earnings_dates(cfg: Settings, tickers: list[str], today: date | None = None) -> dict[str, str | None]:
    """{ticker: 'RRRR-MM-DD' najbliższych wyników albo None}. Sprawdzane raz dziennie na spółkę."""
    today = today or date.today()
    tickers = sorted(set(tickers))
    path = Path(cfg.output_dir) / "kalendarz_wynikow.json"
    with _lock:
        cache = _read(path)
        day = today.isoformat()
        need = [t for t in tickers if cache.get(t, {}).get("checked") != day]
        if need:
            fin = None
            if cfg.finnhub_key and any(_is_us(t) for t in need):
                fin = cache.get("_finnhub", {}).get("data") if cache.get("_finnhub", {}).get("checked") == day else None
                if fin is None:
                    fin = _finnhub_calendar(cfg.finnhub_key, today)
                    if fin is not None:
                        cache["_finnhub"] = {"checked": day, "data": fin}
            for t in need:
                fs = t.replace("-", ".")  # Finnhub: BRK.B, Yahoo: BRK-B
                if fin is not None and (_is_us(t) or t in fin or fs in fin):
                    cache[t] = {"date": fin.get(t) or fin.get(fs), "checked": day}
                    continue
                got = _yahoo_next_earnings(t, today)
                if got is not False:
                    cache[t] = {"date": got, "checked": day}
            _write(path, cache)
        return {t: (cache.get(t) or {}).get("date") for t in tickers}


def days_to(d: str | None, today: date | None = None) -> int | None:
    dd = pd_date(d) if d else None
    return None if dd is None else (dd - (today or date.today())).days


def earnings_block(cfg: Settings, d: str | None, today: date | None = None) -> str | None:
    """Powód odrzucenia, gdy wyniki są za blisko (0..EARNINGS_BLOCK_DAYS dni), inaczej None."""
    n = days_to(d, today)
    if not cfg.earnings_filter or n is None or n < 0 or n > cfg.earnings_block_days:
        return None
    when = "dziś" if n == 0 else "jutro" if n == 1 else f"za {n} dni"
    return f"wyniki kwartalne {when} ({d}) - ryzyko luki przez Stop Loss"


# ------------------------------------------------------------------ sektory
def _finnhub_sector(key: str, ticker: str) -> str | None | bool:
    try:
        r = requests.get(f"{FINNHUB}/stock/profile2", params={"symbol": ticker.replace("-", "."), "token": key},
                         timeout=15)
        r.raise_for_status()
        return (r.json() or {}).get("finnhubIndustry") or None
    except Exception:  # noqa: BLE001
        return False


def _yahoo_sector(ticker: str) -> str | None | bool:
    try:
        import yfinance as yf

        info = yf.Ticker(ticker).info or {}
        return info.get("sector") or info.get("industry") or None
    except Exception:  # noqa: BLE001
        return False


# ujednolicenie nazw (Finnhub i Yahoo nazywają sektory inaczej)
SECTOR_ALIASES = {
    "Semiconductors": "Technologia", "Technology": "Technologia", "Software": "Technologia",
    "Information Technology": "Technologia", "Communications": "Komunikacja", "Communication Services": "Komunikacja",
    "Media": "Komunikacja", "Telecommunication": "Komunikacja", "Banking": "Finanse", "Financial Services": "Finanse",
    "Insurance": "Finanse", "Financials": "Finanse", "Energy": "Energia", "Oil & Gas": "Energia",
    "Utilities": "Energetyka", "Health Care": "Zdrowie", "Healthcare": "Zdrowie", "Pharmaceuticals": "Zdrowie",
    "Biotechnology": "Zdrowie", "Life Sciences Tools & Services": "Zdrowie", "Retail": "Konsumpcja",
    "Consumer Cyclical": "Konsumpcja", "Consumer products": "Konsumpcja", "Consumer Defensive": "Konsumpcja podst.",
    "Food Products": "Konsumpcja podst.", "Beverages": "Konsumpcja podst.", "Industrials": "Przemysł",
    "Machinery": "Przemysł", "Aerospace & Defense": "Przemysł", "Airlines": "Przemysł", "Logistics & Transportation": "Przemysł",
    "Basic Materials": "Surowce", "Metals & Mining": "Surowce", "Chemicals": "Surowce", "Real Estate": "Nieruchomości",
    "Automobiles": "Motoryzacja", "Auto Components": "Motoryzacja",
}


def sectors(cfg: Settings, tickers: list[str]) -> dict[str, str | None]:
    """{ticker: sektor albo None}. Pobierane raz na zawsze dla danej spółki."""
    path = Path(cfg.output_dir) / "sektory.json"
    with _lock:
        cache = _read(path)
        changed = False
        for t in sorted(set(tickers)):
            if t in cache:
                continue
            got = _finnhub_sector(cfg.finnhub_key, t) if cfg.finnhub_key and _is_us(t) else False
            if got is False or got is None:
                y = _yahoo_sector(t)
                got = y if y is not False else got
            if got is False:
                continue  # błąd sieci - spróbujemy przy następnym skanie
            cache[t] = SECTOR_ALIASES.get(got, got) if got else None
            changed = True
        if changed:
            _write(path, cache)
        return {t: cache.get(t) for t in tickers}
