"""Zarządzanie ryzykiem: Stop Loss, Take Profit i wielkość pozycji."""
from __future__ import annotations

import math


def market_key(market: str = "", ticker: str = "") -> str:
    """us / pl / de - z nazwy rynku (us_full -> us) albo z końcówki tickera."""
    m = (market or "").lower()
    if m == "pl" or ticker.upper().endswith(".WA"):
        return "pl"
    if m == "de" or ticker.upper().endswith(".DE"):
        return "de"
    return "us"


def cost_map(cfg) -> dict[str, float]:
    return {"pl": float(cfg.cost_pl), "us": float(cfg.cost_us), "de": float(cfg.cost_de)}


def cost_pct(cfg, market: str = "", ticker: str = "") -> float:
    """Koszt całej transakcji w % (prowizja/spread/przewalutowanie w XTB) dla danego rynku."""
    return cost_map(cfg)[market_key(market, ticker)]


def levels(direction: str, price: float, atr: float, stop_mult: float, reward_risk: float) -> tuple[float, float]:
    risk = atr * stop_mult
    if direction == "LONG":
        return price - risk, price + risk * reward_risk
    return price + risk, price - risk * reward_risk


def position_size(account: float, risk_pct: float, price: float, stop: float) -> tuple[float, float]:
    """Ile akcji kupić, żeby strata na SL = risk_pct% kapitału.

    XTB obsługuje akcje ułamkowe, więc wynik jest z dokładnością do 0.01 szt.
    Nie przekracza 100% kapitału (bez dźwigni)."""
    per_share = abs(price - stop)
    if per_share <= 0 or price <= 0:
        return 0, 0.0
    risk_amount = account * risk_pct / 100
    qty = math.floor(min(risk_amount / per_share, account / price) * 100) / 100
    return max(qty, 0), round(qty * per_share, 2)
