"""Silnik sygnałów LONG / SHORT.

Każda świeca dostaje ocenę (score) od -100 (mocny SHORT) do +100 (mocny LONG),
złożoną z pięciu niezależnych elementów:

  trend      (max 30) - położenie ceny względem EMA50 / EMA200
  momentum   (max 25) - MACD + RSI
  wybicie    (max 20) - wybicie 20-dniowego maksimum / minimum (kanał Donchiana)
  wolumen    (max 10) - potwierdzenie ruchu podwyższonym wolumenem
  siła wzgl. (max 15) - zachowanie spółki na tle indeksu (60 sesji)

Brak trendu (ADX < 18) osłabia ocenę o 40%.

Opcjonalnie (ICHIMOKU_SCORE=true): gdy spółka jest w trendzie (kolumna "regime", indicators.regime),
Ichimoku dokłada do +-20 pkt: cena vs chmura, Tenkan vs Kijun, kolor chmury przed ceną, Chikou.
W konsolidacji Ichimoku jest pomijane - tam daje najwięcej fałszywych sygnałów.
Ta sama funkcja liczy sygnały w skanerze i w backteście, więc wyniki są porównywalne.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from .indicators import add_indicators


def ichimoku_points(d: pd.DataFrame) -> pd.Series:
    """+-20 pkt potwierdzenia z Ichimoku, tylko dla świec w trendzie (regime != 0)."""
    c = d["Close"]
    top = d[["cloud_a", "cloud_b"]].max(axis=1)
    bot = d[["cloud_a", "cloud_b"]].min(axis=1)
    pts = (
        np.where(c > top, 5, np.where(c < bot, -5, 0))
        + np.sign(d["tenkan"] - d["kijun"]).fillna(0) * 5
        + np.sign(d["lead_a"] - d["lead_b"]).fillna(0) * 5
        + np.sign(d["chikou_diff"]).fillna(0) * 5
    )
    return pd.Series(np.where(d["regime"] != 0, pts, 0), index=d.index)


def score_frame(df: pd.DataFrame, bench_ret60: pd.Series | None = None, use_ichimoku: bool = False) -> pd.DataFrame:
    """Dodaje kolumny z oceną do ramki z danymi (wektorowo, dla całej historii)."""
    d = add_indicators(df)
    c = d["Close"]

    trend = (
        np.sign(c - d["ema200"]) * 10
        + np.sign(d["ema50"] - d["ema200"]) * 10
        + np.sign(c - d["ema50"]) * 10
    )

    hist_rising = d["macd_hist"] > d["macd_hist"].shift()
    macd_pts = np.where(
        (d["macd_hist"] > 0) & hist_rising, 15,
        np.where((d["macd_hist"] < 0) & ~hist_rising, -15, np.sign(d["macd_hist"]) * 5),
    )
    r = d["rsi"]
    rsi_pts = np.select(
        [r > 78, r >= 55, r < 22, r <= 45],
        [-5, 10, 5, -10],
        default=0,
    )
    momentum = pd.Series(macd_pts, index=d.index) + pd.Series(rsi_pts, index=d.index)

    breakout = np.where(c > d["hh20"], 20, np.where(c < d["ll20"], -20, 0))

    candle_dir = np.sign(c - d["Open"])
    volume = np.where(d["vol_ratio"] > 1.5, candle_dir * 10, 0)

    if bench_ret60 is not None:
        rel = (d["ret60"] - bench_ret60.reindex(d.index).ffill()).fillna(0)
    else:
        rel = d["ret60"].fillna(0)
    rel_strength = (rel / 0.10).clip(-1, 1) * 15

    ichi = ichimoku_points(d) if use_ichimoku else pd.Series(0.0, index=d.index)
    raw = trend + momentum + breakout + volume + rel_strength + ichi
    raw = raw.where(d["adx"] >= 18, raw * 0.6)

    d["sc_trend"] = trend
    d["sc_momentum"] = momentum
    d["sc_breakout"] = breakout
    d["sc_volume"] = volume
    d["sc_rel"] = rel_strength.round(1)
    d["sc_ichimoku"] = ichi
    d["score"] = raw.clip(-100, 100).round(1)
    from .indicators import weekly_trend
    d["weekly"] = weekly_trend(c)
    # bez pełnej historii EMA200 ocena jest niewiarygodna
    d.loc[d.index[: min(200, len(d))], "score"] = np.nan
    return d


def direction_from_score(score: float, close: float, ema200: float, threshold: float, allow_short: bool,
                         regime: int | None = None) -> str | None:
    """regime podany = filtr trendu: LONG tylko w trendzie wzrostowym, SHORT tylko w spadkowym."""
    if np.isnan(score):
        return None
    if score >= threshold and close > ema200 and (regime is None or regime > 0):
        return "LONG"
    if allow_short and score <= -threshold and close < ema200 and (regime is None or regime < 0):
        return "SHORT"
    return None


@dataclass
class Signal:
    ticker: str
    market: str
    direction: str
    score: float  # ocena techniczna
    final_score: float  # po uwzględnieniu newsów i sytuacji rynkowej
    price: float
    stop_loss: float
    take_profit: float
    atr: float
    rsi: float
    adx: float
    position_size: float
    risk_amount: float
    date: str
    reasons: list[str] = field(default_factory=list)
    news_score: float | None = None
    news_summary: str = ""
    headlines: list[str] = field(default_factory=list)
    regime: int = 0  # 2 mocny wzrostowy .. -2 mocny spadkowy (indicators.regime)
    market_ok: bool = True  # kierunek zgodny z indeksem (riskguard.market_trend)
    features: list[float] = field(default_factory=list)  # cechy dla modelu ML (ml.FEATURES)
    ml_prob: float | None = None  # szansa zysku wg modelu ML
    hold: str = ""  # przewidywany czas trzymania (assistant/hold.py)
    risk_mult: float = 1.0  # wielkość pozycji wg jakości sygnału (× zwykłego ryzyka)
    exit_plan: str = ""  # jak wychodzić z pozycji (trailing stop / wyjście przy zepsutej tezie)

    def to_dict(self) -> dict:
        return asdict(self)


def explain(row: pd.Series, direction: str) -> list[str]:
    """Krótkie, czytelne uzasadnienie sygnału."""
    s = 1 if direction == "LONG" else -1
    out = []
    if row["sc_trend"] * s >= 20:
        out.append("trend " + ("wzrostowy (cena > EMA50 > EMA200)" if s > 0 else "spadkowy (cena < EMA50 < EMA200)"))
    if row["sc_breakout"] * s > 0:
        out.append("wybicie 20-sesyjnego " + ("maksimum" if s > 0 else "minimum"))
    if row["sc_momentum"] * s >= 15:
        out.append(f"momentum MACD {'rośnie' if s > 0 else 'spada'}, RSI {row['rsi']:.0f}")
    if row["sc_volume"] * s > 0:
        out.append(f"wolumen {row['vol_ratio']:.1f}x średniej")
    if row["sc_rel"] * s >= 7:
        out.append(("silniejsza" if s > 0 else "słabsza") + " od indeksu (60 sesji)")
    if (s > 0 and row["rsi"] > 78) or (s < 0 and row["rsi"] < 22):
        out.append(f"UWAGA: RSI {row['rsi']:.0f} - rynek mocno rozgrzany, rozważ wejście na korekcie")
    if row["adx"] >= 25:
        out.append(f"silny trend (ADX {row['adx']:.0f})")
    return out
