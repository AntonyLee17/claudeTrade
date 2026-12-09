"""Backtest strategii na danych historycznych.

Zasady symulacji (celowo ostrożne):
  - wejście po cenie otwarcia NASTĘPNEJ świecy po sygnale (bez zaglądania w przyszłość),
  - jeśli w jednej świecy padłby i SL, i TP - liczymy stratę (SL),
  - wyjście czasowe po `max_hold` świecach po cenie zamknięcia,
  - koszt transakcyjny (spread/prowizja) odejmowany od każdej transakcji,
  - jedna pozycja na spółkę naraz.
Newsy nie są uwzględniane (brak archiwum nagłówków) - backtest mierzy samą część techniczną.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import Settings
from .signals import direction_from_score, score_frame


@dataclass
class Trade:
    ticker: str
    direction: str
    entry_date: str
    exit_date: str
    entry: float
    exit: float
    r_multiple: float  # wynik w jednostkach ryzyka (1R = odległość do SL)
    pct: float
    reason: str


def backtest_ticker(ticker: str, df: pd.DataFrame, cfg: Settings, bench_ret60: pd.Series | None = None,
                    max_hold: int = 20, cost_pct: float = 0.2) -> list[Trade]:
    d = score_frame(df, bench_ret60)
    o, h, l, c = (d[k].to_numpy() for k in ("Open", "High", "Low", "Close"))
    score, ema200, atr = d["score"].to_numpy(), d["ema200"].to_numpy(), d["atr"].to_numpy()
    turnover = d["turnover20"].to_numpy()
    idx = d.index
    trades: list[Trade] = []
    i, n = 0, len(d)
    while i < n - 1:
        if c[i] < cfg.min_price or not (turnover[i] >= cfg.min_avg_turnover):
            i += 1
            continue
        direction = direction_from_score(score[i], c[i], ema200[i], cfg.signal_threshold, cfg.allow_short)
        if direction is None or np.isnan(atr[i]):
            i += 1
            continue
        s = 1 if direction == "LONG" else -1
        entry = o[i + 1]
        risk = atr[i] * cfg.atr_stop_mult
        sl = entry - s * risk
        tp = entry + s * risk * cfg.reward_risk
        exit_price, reason, j = None, "czas", i + 1
        for j in range(i + 1, min(i + 1 + max_hold, n)):
            hit_sl = l[j] <= sl if s > 0 else h[j] >= sl
            hit_tp = h[j] >= tp if s > 0 else l[j] <= tp
            if hit_sl:
                # luka cenowa poza SL => realizacja po otwarciu
                exit_price = min(o[j], sl) if s > 0 else max(o[j], sl)
                reason = "SL"
                break
            if hit_tp:
                exit_price = max(o[j], tp) if s > 0 else min(o[j], tp)
                reason = "TP"
                break
        if exit_price is None:
            exit_price = c[j]
        pct = s * (exit_price - entry) / entry * 100 - cost_pct
        r_mult = (s * (exit_price - entry) - entry * cost_pct / 100) / risk
        trades.append(Trade(ticker, direction, str(idx[i + 1].date()), str(idx[j].date()),
                            round(entry, 2), round(exit_price, 2), round(r_mult, 2), round(pct, 2), reason))
        i = j + 1
    return trades


def summarize(trades: list[Trade]) -> dict:
    if not trades:
        return {"transakcje": 0}
    r = np.array([t.r_multiple for t in trades])
    wins, losses = r[r > 0], r[r <= 0]
    equity = np.cumsum(r)
    dd = float((np.maximum.accumulate(equity) - equity).max())
    by_dir = {}
    for d in ("LONG", "SHORT"):
        rr = np.array([t.r_multiple for t in trades if t.direction == d])
        if len(rr):
            by_dir[d] = {"transakcje": int(len(rr)), "win_rate_%": round(float((rr > 0).mean() * 100), 1),
                         "sredni_R": round(float(rr.mean()), 3)}
    return {
        "transakcje": len(trades),
        "win_rate_%": round(len(wins) / len(r) * 100, 1),
        "sredni_R": round(float(r.mean()), 3),
        "suma_R": round(float(r.sum()), 1),
        "profit_factor": round(float(wins.sum() / abs(losses.sum())), 2) if losses.sum() != 0 else float("inf"),
        "max_drawdown_R": round(dd, 1),
        "wg_kierunku": by_dir,
    }
