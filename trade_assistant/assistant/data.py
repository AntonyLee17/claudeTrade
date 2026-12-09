"""Pobieranie notowań z Yahoo Finance (darmowe, bez klucza API).

XTB nie udostępnia już publicznego API, więc dane bierzemy z Yahoo -
te same spółki, te same ceny (różnice mogą wynikać tylko ze spreadu XTB).
"""
from __future__ import annotations

import logging

import pandas as pd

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


def download(tickers: list[str], period: str = "2y", interval: str = "1d", chunk: int = 50) -> dict[str, pd.DataFrame]:
    """Zwraca {ticker: DataFrame OHLCV}. Tickery bez danych są pomijane."""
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
    missing = set(tickers) - set(result)
    if missing:
        log.info("Brak danych dla %d tickerów: %s", len(missing), ", ".join(sorted(missing)[:15]))
    return result
