"""Przewidywany czas trzymania pozycji - z historii podobnych sygnałów.

Źródło: zbiór danych modelu ML (output/ml_dane.csv) - tysiące historycznych sygnałów rozliczonych tym samym
sposobem wyjścia, którego używa bot, z liczbą sesji, ile trwała każda pozycja. Dla nowego sygnału bierzemy
sygnały z tego samego rynku i kierunku o podobnej sile i podajemy typowy zakres (25-75% przypadków) i medianę.
Zanim model ML zbierze dane: zakres z dziennika bota, a bez niego - sam limit czasu.
"""
from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Settings
from .risk import market_key

MIN_N = 30
_cache: dict = {"key": None, "df": None}
_lock = threading.Lock()


def _history(cfg: Settings) -> pd.DataFrame | None:
    p = Path(cfg.output_dir) / "ml_dane.csv"
    if not p.exists():
        return None
    key = (str(p), p.stat().st_mtime)
    with _lock:
        if _cache["key"] != key:
            try:
                df = pd.read_csv(p, usecols=lambda c: c in {"market", "direction", "abs_score", "sesje", "r"})
            except (OSError, ValueError):
                df = None
            if df is not None and "sesje" not in df.columns:
                df = None  # stary zbiór (przed tą wersją) - przebuduje się przy najbliższym treningu
            if df is not None:
                df["mk"] = [market_key(m) for m in df["market"].astype(str)]
            _cache.update(key=key, df=df)
        return _cache["df"]


def estimate(cfg: Settings, market: str, direction: str, score: float, journal_entries=None) -> dict | None:
    """{'lo', 'med', 'hi', 'n', 'zrodlo'} w sesjach albo None."""
    mk = market_key(market)
    df = _history(cfg)
    if df is not None and len(df):
        s = abs(score)
        tries = [
            (df["mk"] == mk) & (df["direction"] == direction) & (df["abs_score"].sub(s).abs() <= 10),
            (df["mk"] == mk) & (df["direction"] == direction) & (df["abs_score"] >= cfg.signal_threshold),
            (df["mk"] == mk) & (df["abs_score"] >= cfg.signal_threshold),
            df["abs_score"] >= cfg.signal_threshold,
        ]
        for m in tries:
            x = df.loc[m, "sesje"].dropna().to_numpy(dtype=float)
            if len(x) >= MIN_N:
                return _pack(x, "historia")
    if journal_entries:
        x = np.array([float(e.sessions) for e in journal_entries
                      if not e.is_open and e.sessions and market_key(e.market, e.ticker) == mk], dtype=float)
        if len(x) >= 10:
            return _pack(x, "dziennik")
    return None


def _pack(x: np.ndarray, src: str) -> dict:
    lo, med, hi = np.percentile(x, [25, 50, 75])
    return {"lo": max(1, int(round(lo))), "med": max(1, int(round(med))), "hi": max(1, int(round(hi))),
            "n": int(len(x)), "zrodlo": src}


def days(sessions: int | float) -> int:
    """Sesje giełdowe -> dni kalendarzowe (5 sesji = tydzień = 7 dni)."""
    return max(1, int(round(sessions * 7 / 5)))


def _dni(n: int) -> str:
    return "1 dzień" if n == 1 else f"{n} dni"


def text(est: dict | None, max_hold: int) -> str:
    """Np. 'zwykle 6-17 dni (mediana 10 dni), maks. 28 dni' - w dniach kalendarzowych."""
    if not est:
        return f"do {_dni(days(max_hold))} (limit czasu; dokładniej po pierwszym treningu modelu)"
    lo, med, hi = days(est["lo"]), days(est["med"]), days(est["hi"])
    rng = f"{lo}" if lo == hi else f"{lo}–{hi}"
    return f"zwykle {rng} dni (mediana {_dni(med)}), maks. {_dni(days(max_hold))}"
