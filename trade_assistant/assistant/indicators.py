"""Wskaźniki techniczne (czysty pandas, bez zewnętrznych bibliotek TA)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    out = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    out = out.where(loss != 0, 100.0)  # same wzrosty
    return out.where((gain != 0) | (loss != 0), 50.0)  # brak ruchu


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    line = ema(close, fast) - ema(close, slow)
    sig = ema(line, signal)
    return line, sig, line - sig


def true_range(df: pd.DataFrame) -> pd.Series:
    prev = df["Close"].shift()
    return pd.concat(
        [df["High"] - df["Low"], (df["High"] - prev).abs(), (df["Low"] - prev).abs()], axis=1
    ).max(axis=1)


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    return true_range(df).ewm(alpha=1 / n, adjust=False).mean()


def adx(df: pd.DataFrame, n: int = 14) -> pd.Series:
    up = df["High"].diff()
    down = -df["Low"].diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    tr = true_range(df).ewm(alpha=1 / n, adjust=False).mean()
    plus_di = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=1 / n, adjust=False).mean() / tr
    minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=1 / n, adjust=False).mean() / tr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False).mean().fillna(0)


ICHI_TENKAN, ICHI_KIJUN, ICHI_SPAN_B, ICHI_SHIFT = 9, 26, 52, 26


def _mid(df: pd.DataFrame, n: int) -> pd.Series:
    return (df["High"].rolling(n).max() + df["Low"].rolling(n).min()) / 2


def ichimoku(df: pd.DataFrame) -> pd.DataFrame:
    """Linie Ichimoku (9/26/52). Bez zaglądania w przyszłość:
    cloud_a/cloud_b = chmura POD dzisiejszą ceną (policzona 26 sesji temu),
    lead_a/lead_b   = chmura rysowana 26 sesji DO PRZODU (policzona dziś),
    chikou_ok       = porównanie dzisiejszego zamknięcia z ceną sprzed 26 sesji."""
    out = pd.DataFrame(index=df.index)
    out["tenkan"] = _mid(df, ICHI_TENKAN)
    out["kijun"] = _mid(df, ICHI_KIJUN)
    out["lead_a"] = (out["tenkan"] + out["kijun"]) / 2
    out["lead_b"] = _mid(df, ICHI_SPAN_B)
    out["cloud_a"] = out["lead_a"].shift(ICHI_SHIFT)
    out["cloud_b"] = out["lead_b"].shift(ICHI_SHIFT)
    out["chikou_diff"] = df["Close"] - df["Close"].shift(ICHI_SHIFT)
    return out


TREND_ADX = 25
STRONG_TREND_ADX = 35


def regime(d: pd.DataFrame) -> pd.Series:
    """Reżim rynku dla każdej świecy: 2 mocny wzrostowy, 1 wzrostowy, 0 konsolidacja,
    -1 spadkowy, -2 mocny spadkowy.

    Trend = ADX >= 25, EMA50 i EMA200 w jednym kierunku, EMA50 nachylona zgodnie z trendem
    i cena POZA chmurą Ichimoku (cena w chmurze = brak trendu).
    Mocny = dodatkowo ADX >= 35 i pełne potwierdzenie Ichimoku: Tenkan po właściwej stronie Kijun,
    chmura przed ceną w kolorze trendu i Chikou potwierdza."""
    c = d["Close"]
    top = d[["cloud_a", "cloud_b"]].max(axis=1)
    bot = d[["cloud_a", "cloud_b"]].min(axis=1)
    slope = d["ema50"] - d["ema50"].shift(10)
    trending = d["adx"] >= TREND_ADX
    up = trending & (c > d["ema200"]) & (d["ema50"] > d["ema200"]) & (slope > 0) & (c > top)
    down = trending & (c < d["ema200"]) & (d["ema50"] < d["ema200"]) & (slope < 0) & (c < bot)
    strong = d["adx"] >= STRONG_TREND_ADX
    up_strong = up & strong & (d["tenkan"] > d["kijun"]) & (d["lead_a"] > d["lead_b"]) & (d["chikou_diff"] > 0)
    down_strong = down & strong & (d["tenkan"] < d["kijun"]) & (d["lead_a"] < d["lead_b"]) & (d["chikou_diff"] < 0)
    out = np.select([up_strong, up, down_strong, down], [2, 1, -2, -1], default=0)
    return pd.Series(out, index=d.index)


REGIME_ICON = {2: "🌤️", 1: "🌥️", 0: "", -1: "🌧️", -2: "⛈️"}
REGIME_NAME = {2: "mocny trend wzrostowy", 1: "trend wzrostowy", 0: "konsolidacja (brak trendu)",
               -1: "trend spadkowy", -2: "mocny trend spadkowy"}


def weekly_trend(close: pd.Series) -> pd.Series:
    """Trend z wykresu tygodniowego dla każdej sesji: +1 wzrostowy, -1 spadkowy, 0 brak.
    Liczony tylko z ZAKOŃCZONYCH tygodni (bez zaglądania w przyszłość): zamknięcie tygodnia nad/pod EMA 30 tyg.
    i EMA 10 tyg. nad/pod EMA 30 tyg."""
    if close.empty or not isinstance(close.index, pd.DatetimeIndex):
        return pd.Series(0, index=close.index, dtype=float)
    wk = close.resample("W-FRI").last().dropna()
    e10, e30 = ema(wk, 10), ema(wk, 30)
    t = pd.Series(np.where((wk > e30) & (e10 > e30), 1, np.where((wk < e30) & (e10 < e30), -1, 0)), index=wk.index)
    t[: min(30, len(t))] = 0
    # sesja w danym tygodniu widzi trend z poprzedniego, zamkniętego tygodnia
    t.index = t.index + pd.Timedelta(days=1)
    return t.reindex(close.index, method="ffill").fillna(0)


def regime_label(r: int | float | None) -> str:
    r = 0 if r is None or r != r else int(r)
    return f"{REGIME_ICON[r]} {REGIME_NAME[r]}".strip()


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Dodaje do OHLCV wszystkie kolumny używane przez silnik sygnałów."""
    out = df.copy()
    c = out["Close"]
    out["ema20"] = ema(c, 20)
    out["ema50"] = ema(c, 50)
    out["ema200"] = ema(c, 200)
    out["rsi"] = rsi(c)
    out["macd"], out["macd_sig"], out["macd_hist"] = macd(c)
    out["atr"] = atr(out)
    out["adx"] = adx(out)
    out["hh20"] = out["High"].rolling(20).max().shift()  # Donchian (bez bieżącej świecy)
    out["ll20"] = out["Low"].rolling(20).min().shift()
    out["vol_avg20"] = out["Volume"].rolling(20).mean()
    out["vol_ratio"] = out["Volume"] / out["vol_avg20"]
    out["turnover20"] = (out["Close"] * out["Volume"]).rolling(20).mean()
    out["ret20"] = c.pct_change(20)
    out["ret60"] = c.pct_change(60)
    out = out.join(ichimoku(out))
    out["regime"] = regime(out)
    return out
