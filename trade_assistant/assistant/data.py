"""Pobieranie notowań: Yahoo Finance (główne źródło) + Stooq.pl (zapas). Oba darmowe, bez klucza API.

XTB nie udostępnia już publicznego API, więc dane bierzemy z zewnątrz -
te same spółki, te same ceny (różnice mogą wynikać tylko ze spreadu XTB).
Gdy Yahoo nie zwróci danych dla spółki, bot próbuje pobrać ją ze Stooq (tylko świece dzienne).
"""
from __future__ import annotations

import io
import logging
import re
import time
from datetime import date, timedelta

import pandas as pd
import requests

log = logging.getLogger(__name__)

REQUIRED = ["Open", "High", "Low", "Close", "Volume"]


def _clean(df: pd.DataFrame) -> pd.DataFrame | None:
    if df is None or df.empty:
        return None
    df = df[[c for c in REQUIRED if c in df.columns]].dropna(subset=["Close"])
    if len(df.columns) < len(REQUIRED) or df.empty:
        return None
    df["Volume"] = df["Volume"].fillna(0)
    return df


# ------------------------------------------------------------------ Stooq (zapas)
STOOQ_URL = "https://stooq.com/q/d/l/"
# symbole, które w Stooq nazywają się inaczej niż w Yahoo
STOOQ_SPECIAL = {"^GDAXI": "^dax", "WIG20.WA": "wig20", "USDPLN=X": "usdpln", "EURPLN=X": "eurpln", "^GSPC": "^spx"}


def stooq_symbol(ticker: str) -> str:
    """Yahoo -> Stooq: AAPL -> aapl.us, PKN.WA -> pkn, SAP.DE -> sap.de, BRK-B -> brk-b.us."""
    if ticker in STOOQ_SPECIAL:
        return STOOQ_SPECIAL[ticker]
    t = ticker.lower()
    if t.endswith(".wa"):
        return t[:-3]
    if t.endswith(".de"):
        return t
    if t.endswith("=x"):
        return t[:-2]
    return f"{t}.us"


def _period_start(period: str) -> date:
    m = re.fullmatch(r"(\d+)(d|mo|y)", period)
    if not m:
        return date.today() - timedelta(days=5 * 365)
    n, unit = int(m.group(1)), m.group(2)
    days = {"d": 1, "mo": 31, "y": 366}[unit] * n
    return date.today() - timedelta(days=days)


def stooq_download(ticker: str, period: str = "2y") -> pd.DataFrame | None:
    """Świece dzienne ze Stooq. Zwraca None, gdy Stooq nie ma danych lub odpowiada czymś innym niż CSV."""
    params = {"s": stooq_symbol(ticker), "i": "d",
              "d1": _period_start(period).strftime("%Y%m%d"), "d2": date.today().strftime("%Y%m%d")}
    try:
        r = requests.get(STOOQ_URL, params=params, timeout=20, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
    except Exception as exc:  # noqa: BLE001
        log.debug("Stooq %s: %s", ticker, exc)
        return None
    text = r.text.lstrip()
    # Stooq przy braku danych lub przekroczonym limicie zwraca tekst zamiast CSV
    if not text.lower().startswith("date,"):
        log.debug("Stooq %s: brak danych (%s)", ticker, text[:60].replace("\n", " "))
        return None
    try:
        df = pd.read_csv(io.StringIO(text), parse_dates=["Date"], index_col="Date")
    except Exception:  # noqa: BLE001
        return None
    df.columns = [c.capitalize() for c in df.columns]
    if "Volume" not in df.columns:  # indeksy i waluty bywają bez wolumenu
        df["Volume"] = 0.0
    return _clean(df)


def stooq_fill(tickers: list[str], period: str, max_consecutive_fail: int = 8, pause: float = 0.3) -> dict[str, pd.DataFrame]:
    """Pobiera po kolei brakujące spółki ze Stooq. Przerywa, gdy Stooq wyraźnie nie działa."""
    out: dict[str, pd.DataFrame] = {}
    fails = 0
    for t in tickers:
        df = stooq_download(t, period)
        if df is None:
            fails += 1
            if fails >= max_consecutive_fail:
                log.warning("Stooq nie odpowiada (%d błędów z rzędu) - przerywam pobieranie zapasowe", fails)
                break
        else:
            fails = 0
            out[t] = df
        time.sleep(pause)  # nie przeciążaj darmowego serwisu
    return out


# ------------------------------------------------------------------ główna funkcja
def download(tickers: list[str], period: str = "2y", interval: str = "1d", chunk: int = 50,
             fallback: bool = True) -> dict[str, pd.DataFrame]:
    """Zwraca {ticker: DataFrame OHLCV}. Tickery bez danych w żadnym źródle są pomijane."""
    result = yahoo_download(tickers, period, interval, chunk)
    missing = [t for t in tickers if t not in result]
    if missing and fallback:
        if interval == "1d":
            log.info("Yahoo nie zwróciło %d tickerów - próbuję Stooq", len(missing))
            got = stooq_fill(missing, period)
            result.update(got)
            if got:
                log.info("Stooq uzupełnił %d tickerów", len(got))
        else:
            log.info("Stooq ma tylko świece dzienne - pomijam zapas dla interwału %s", interval)
    still = sorted(t for t in tickers if t not in result)
    if still:
        log.info("Brak danych dla %d tickerów: %s", len(still), ", ".join(still[:15]))
    return result


def yahoo_download(tickers: list[str], period: str = "2y", interval: str = "1d", chunk: int = 50) -> dict[str, pd.DataFrame]:
    import yfinance as yf

    result: dict[str, pd.DataFrame] = {}
    for i in range(0, len(tickers), chunk):
        batch = tickers[i : i + chunk]
        try:
            raw = yf.download(
                batch,
                period=period,
                interval=interval,
                group_by="ticker",
                auto_adjust=True,
                threads=True,
                progress=False,
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("Błąd pobierania paczki %s...: %s", batch[:3], exc)
            continue
        for t in batch:
            try:
                df = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
            except KeyError:
                continue
            df = _clean(df.copy())
            if df is not None:
                result[t] = df
    return result
