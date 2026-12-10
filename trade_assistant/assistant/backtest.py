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

import dataclasses

from . import riskguard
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


def simulate_exit(o, h, l, c, i: int, s: int, risk: float, reward_risk: float, max_hold: int,
                  cost_pct: float) -> tuple[float, str, int, float, float]:
    """Wejście po otwarciu świecy i+1, wyjście na SL / TP / po max_hold świecach.
    Zwraca (cena wyjścia, powód, indeks świecy wyjścia, wynik w R, wynik w %). Używane też przez ml.py."""
    n = len(c)
    entry = o[i + 1]
    sl = entry - s * risk
    tp = entry + s * risk * reward_risk
    exit_price, reason, j = None, "czas", i + 1
    for j in range(i + 1, min(i + 1 + max_hold, n)):
        hit_sl = l[j] <= sl if s > 0 else h[j] >= sl
        hit_tp = h[j] >= tp if s > 0 else l[j] <= tp
        if hit_sl:  # luka cenowa poza SL => realizacja po otwarciu
            exit_price, reason = (min(o[j], sl) if s > 0 else max(o[j], sl)), "SL"
            break
        if hit_tp:
            exit_price, reason = (max(o[j], tp) if s > 0 else min(o[j], tp)), "TP"
            break
    if exit_price is None:
        exit_price = c[j]
    pct = s * (exit_price - entry) / entry * 100 - cost_pct
    r_mult = (s * (exit_price - entry) - entry * cost_pct / 100) / risk
    return float(exit_price), reason, j, float(r_mult), float(pct)


def backtest_ticker(ticker: str, df: pd.DataFrame, cfg: Settings, bench_ret60: pd.Series | None = None,
                    max_hold: int = 20, cost_pct: float = 0.2, use_ichimoku: bool | None = None,
                    trend_filter: bool | None = None, market: pd.DataFrame | None = None) -> list[Trade]:
    """market = riskguard.market_trend(indeks) - filtr kierunku rynku (gdy cfg.market_filter)."""
    use_ichimoku = cfg.ichimoku_score if use_ichimoku is None else use_ichimoku
    trend_filter = cfg.trend_filter if trend_filter is None else trend_filter
    d = score_frame(df, bench_ret60, use_ichimoku)
    reg = d["regime"].to_numpy()
    o, h, l, c = (d[k].to_numpy() for k in ("Open", "High", "Low", "Close"))
    score, ema200, atr = d["score"].to_numpy(), d["ema200"].to_numpy(), d["atr"].to_numpy()
    turnover = d["turnover20"].to_numpy()
    adx = d["adx"].to_numpy()
    mk = None
    if market is not None and cfg.market_filter:
        mk = market.reindex(d.index, method="ffill")
        long_ok = mk["long_ok"].fillna(True).to_numpy(dtype=bool)
        short_ok = mk["short_ok"].fillna(True).to_numpy(dtype=bool)
    idx = d.index
    trades: list[Trade] = []
    i, n = 0, len(d)
    while i < n - 1:
        if c[i] < cfg.min_price or not (turnover[i] >= cfg.min_avg_turnover):
            i += 1
            continue
        direction = direction_from_score(score[i], c[i], ema200[i], cfg.signal_threshold, cfg.allow_short,
                                         int(reg[i]) if trend_filter else None)
        if direction is None or np.isnan(atr[i]):
            i += 1
            continue
        m_ok = True if mk is None else bool(long_ok[i] if direction == "LONG" else short_ok[i])
        if riskguard.quality_reject(adx[i], atr[i], c[i], direction, cfg, m_ok):
            i += 1
            continue
        s = 1 if direction == "LONG" else -1
        exit_price, reason, j, r_mult, pct = simulate_exit(o, h, l, c, i, s, atr[i] * cfg.atr_stop_mult,
                                                           cfg.reward_risk, max_hold, cost_pct)
        trades.append(Trade(ticker, direction, str(idx[i + 1].date()), str(idx[j].date()),
                            round(o[i + 1], 2), round(exit_price, 2), round(r_mult, 2), round(pct, 2), reason))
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


# ------------------------------------------------------------------ porównanie wariantów
VARIANTS = [
    ("Obecna strategia", False, False),
    ("Poprzednie luźne zasady", False, False),  # próg 55, bez filtrów ADX / zmienności / rynku
    ("Tylko w trendzie", False, True),
    ("Trend + Ichimoku", True, True),
    ("Ichimoku bez filtra", True, False),
]


def compare_variants(frames: dict[str, pd.DataFrame], universe: dict[str, str], benches: dict[str, str],
                     cfg: Settings) -> dict[str, dict]:
    """Ta sama historia, cztery warianty. Każdy wynik ma też podział na pierwszą i drugą połowę okresu,
    żeby było widać, czy przewaga jest stała, czy przypadkowa."""
    bench_ret = {}
    for m, b in benches.items():
        if b in frames:
            bench_ret[m] = frames[b]["Close"].pct_change(60)
    out: dict[str, dict] = {}
    all_dates = sorted({d for t in universe if t in frames for d in frames[t].index})
    mid = str(all_dates[len(all_dates) // 2].date()) if all_dates else ""
    markets = {m: riskguard.market_trend(frames[b]["Close"]) for m, b in benches.items() if b in frames}
    loose = dataclasses.replace(cfg, signal_threshold=55, min_adx=0, max_stop_pct=1e9, market_filter=False)
    for name, ichi, trend in VARIANTS:
        c = loose if name == "Poprzednie luźne zasady" else cfg
        trades: list[Trade] = []
        for t, m in universe.items():
            if t in frames and len(frames[t]) >= 260:
                trades += backtest_ticker(t, frames[t], c, bench_ret.get(m), use_ichimoku=ichi, trend_filter=trend,
                                          market=markets.get(m))
        stats = summarize(trades)
        stats["1_polowa"] = summarize([x for x in trades if x.entry_date < mid])
        stats["2_polowa"] = summarize([x for x in trades if x.entry_date >= mid])
        out[name] = stats
    return out


def format_comparison(res: dict[str, dict], period: str, n_tickers: int) -> str:
    def cell(st: dict, key: str, fmt: str = "{}") -> str:
        v = st.get(key)
        return "–" if v is None else fmt.format(v)

    lines = [f"🧪 Porównanie strategii · {period} · {n_tickers} spółek", ""]
    base = res.get("Obecna strategia", {})
    for name, st in res.items():
        if not st.get("transakcje"):
            lines.append(f"{name}: brak transakcji")
            continue
        h1, h2 = st["1_polowa"], st["2_polowa"]
        lines += [
            f"▪️ {name}",
            f"   transakcje {st['transakcje']} · skuteczność {st['win_rate_%']}% · średnio {st['sredni_R']:+.3f} R",
            f"   suma {st['suma_R']:+.1f} R · profit factor {st['profit_factor']} · max obsunięcie {st['max_drawdown_R']} R",
            f"   1. połowa {cell(h1, 'sredni_R', '{:+.3f}')} R · 2. połowa {cell(h2, 'sredni_R', '{:+.3f}')} R",
        ]
    lines.append("")
    best = verdict(res)
    if best == "Poprzednie luźne zasady":
        lines.append("⚠️ Na tych danych luźniejsze zasady wypadły lepiej. Jeśli chcesz do nich wrócić, dopisz w .env: "
                     "SIGNAL_THRESHOLD=55, MIN_ADX=0, MAX_STOP_PCT=100, MARKET_FILTER=false.")
    elif best and best != "Obecna strategia":
        flags = {"Tylko w trendzie": "TREND_FILTER=true",
                 "Trend + Ichimoku": "TREND_FILTER=true i ICHIMOKU_SCORE=true",
                 "Ichimoku bez filtra": "ICHIMOKU_SCORE=true"}[best]
        lines.append(f"✅ Lepszy wariant: {best} (średni wynik wyższy o "
                     f"{res[best]['sredni_R'] - base.get('sredni_R', 0):+.3f} R, przewaga w obu połowach okresu).")
        lines.append(f"Aby włączyć: dopisz w .env {flags} i uruchom bota ponownie.")
    else:
        lines.append("➖ Żaden wariant nie jest wyraźnie i stabilnie lepszy od obecnej strategii - zostawiamy bez zmian.")
    lines.append("Backtest nie uwzględnia newsów; wyniki z przeszłości nie gwarantują przyszłych.")
    return "\n".join(lines)


def verdict(res: dict[str, dict], min_gain_r: float = 0.03, min_trades: int = 30) -> str | None:
    """Wariant wyraźnie lepszy od obecnego: wyższy średni R o min_gain_r w CAŁYM okresie i w OBU połowach,
    co najmniej min_trades transakcji i obsunięcie nie większe niż 1.25x obecnego. Inaczej None."""
    base = res.get("Obecna strategia", {})
    if not base.get("transakcje"):
        return None
    best, best_gain = None, 0.0
    for name, st in res.items():
        if name == "Obecna strategia" or st.get("transakcje", 0) < min_trades:
            continue
        gain = st["sredni_R"] - base["sredni_R"]
        halves_ok = all(
            st[h].get("transakcje") and base[h].get("transakcje")
            and st[h]["sredni_R"] - base[h]["sredni_R"] >= min_gain_r / 2
            for h in ("1_polowa", "2_polowa"))
        dd_ok = st["max_drawdown_R"] <= max(base["max_drawdown_R"] * 1.25, 3)
        if gain >= min_gain_r and halves_ok and dd_ok and gain > best_gain:
            best, best_gain = name, gain
    return best
