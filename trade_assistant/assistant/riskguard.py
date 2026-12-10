"""Strażnik ryzyka: odsiewa słabe sygnały i pilnuje portfela jako całości.

Dwa poziomy:
  1. jakość pojedynczego sygnału - siła trendu (ADX), szerokość stopa, kierunek całego rynku,
  2. portfel - limit otwartych pozycji, nowych wejść dziennie, pozycji na rynek i w jednym kierunku,
     a po serii strat automatycznie mniejsze ryzyko na transakcję ("hamulec").
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import Settings


# ------------------------------------------------------------------ 1. jakość sygnału
def market_trend(bench_close: pd.Series) -> pd.DataFrame:
    """Dla każdej sesji: czy indeks pozwala na LONG / SHORT.

    LONG tylko, gdy indeks jest nad EMA200 (nie kupujemy w bessie).
    SHORT tylko, gdy indeks NIE jest w zdrowym trendzie wzrostowym (cena > EMA50 > EMA200) -
    granie pod prąd silnej hossy to najczęstsze źródło strat na krótkiej sprzedaży."""
    c = bench_close.astype(float)
    e50 = c.ewm(span=50, adjust=False).mean()
    e200 = c.ewm(span=200, adjust=False).mean()
    healthy_up = (c > e50) & (e50 > e200)
    return pd.DataFrame({"long_ok": c > e200, "short_ok": ~healthy_up}, index=c.index)


def market_allows(market: pd.DataFrame | None, direction: str, when=None) -> bool:
    if market is None or market.empty:
        return True
    row = market.iloc[-1] if when is None else market.reindex([when], method="ffill").iloc[0]
    if row.isna().any():
        return True
    return bool(row["long_ok"] if direction == "LONG" else row["short_ok"])


def quality_check(adx: float, atr: float, price: float, direction: str, cfg: Settings,
                  market_ok: bool = True, weekly: float | None = None,
                  cost_pct: float = 0.0) -> tuple[str, str] | None:
    """(kod, powód) odrzucenia albo None, gdy sygnał jest wystarczająco dobry.
    Kody: adx / stop / market - po nich sito (learning.py) uczy się, czy odrzucanie się opłaca."""
    if cfg.min_adx and not (adx >= cfg.min_adx):
        return "adx", f"słaby trend (ADX {adx:.0f} < {cfg.min_adx:g})"
    stop_pct = atr * cfg.atr_stop_mult / price * 100 if price else np.inf
    if stop_pct > cfg.max_stop_pct:
        return "stop", f"za duża zmienność (stop {stop_pct:.1f}% > {cfg.max_stop_pct:g}%)"
    cr = cost_r(cost_pct, stop_pct)
    if cfg.max_cost_r and cr > cfg.max_cost_r:
        return "cost", (f"koszty XTB zjadłyby {cr:.2f} R (koszt {cost_pct:g}% przy stopie {stop_pct:.1f}%) - "
                        f"za mały ruch względem kosztów")
    if cfg.market_filter and not market_ok:
        return "market", "indeks w bessie - bez LONG" if direction == "LONG" else "indeks w silnej hossie - bez SHORT"
    if cfg.weekly_filter and weekly is not None and weekly == weekly and \
            weekly != (1 if direction == "LONG" else -1):
        return "weekly", "wykres tygodniowy nie potwierdza kierunku"
    return None


def cost_r(cost_pct: float, stop_pct: float) -> float:
    """Koszt transakcji w jednostkach ryzyka: ile R zjada prowizja/spread/przewalutowanie."""
    return float(cost_pct) / stop_pct if stop_pct and stop_pct > 0 else 0.0


def quality_reject(adx: float, atr: float, price: float, direction: str, cfg: Settings,
                   market_ok: bool = True, weekly: float | None = None, cost_pct: float = 0.0) -> str | None:
    """Sam powód odrzucenia (tekst) albo None."""
    r = quality_check(adx, atr, price, direction, cfg, market_ok, weekly, cost_pct)
    return r[1] if r else None


# ------------------------------------------------------------------ 2. portfel
@dataclass
class Book:
    """Stan portfela z dziennika: otwarte pozycje i ostatnie wyniki."""
    open: list[tuple[str, str, str]] = field(default_factory=list)  # (ticker, market, direction)
    opened_today: int = 0
    recent_r: list[float] = field(default_factory=list)  # wyniki zamkniętych, od najstarszego

    @classmethod
    def from_journal(cls, entries, today: str) -> "Book":
        b = cls()
        for e in entries:
            if e.is_open:
                b.open.append((e.ticker, e.market, e.direction))
                if e.signal_date == today:
                    b.opened_today += 1
        closed = sorted((e for e in entries if not e.is_open and e.r_multiple is not None),
                        key=lambda e: e.exit_date or "")
        b.recent_r = [float(e.r_multiple) for e in closed]
        return b


def risk_multiplier(book: Book, cfg: Settings) -> tuple[float, str]:
    """Hamulec: po 3 stratach z rzędu albo -3 R w ostatnich 10 transakcjach ryzyko spada o połowę."""
    if not cfg.risk_brake or not book.recent_r:
        return 1.0, ""
    last3 = book.recent_r[-3:]
    last10 = book.recent_r[-10:]
    if len(last3) == 3 and all(r <= 0 for r in last3):
        return 0.5, "hamulec: 3 straty z rzędu - ryzyko na transakcję obniżone o połowę"
    if sum(last10) <= -3:
        return 0.5, f"hamulec: {sum(last10):+.1f} R w ostatnich {len(last10)} transakcjach - ryzyko o połowę"
    return 1.0, ""


def quality_multiplier(score: float, cfg: Settings, ml_prob: float | None = None, model=None) -> tuple[float, str]:
    """Wielkość pozycji wg jakości sygnału: 0.5-1.25 × zwykłego ryzyka.
    Mocno nad progiem i wysoka szansa wg modelu ML = więcej; tuż nad progiem / niska szansa = mniej."""
    if not cfg.quality_sizing:
        return 1.0, ""
    extra = abs(score) - cfg.signal_threshold
    m, why = 1.0, []
    if extra >= 15:
        m, _ = 1.25, why.append("bardzo mocny sygnał")
    elif extra < 5:
        m, _ = 0.75, why.append("sygnał tuż nad progiem")
    if model is not None and getattr(model, "use", False) and ml_prob is not None:
        if ml_prob >= model.cut + 0.10:
            m *= 1.2
            why.append("wysoka szansa wg ML")
        elif ml_prob < model.cut + 0.03:
            m *= 0.8
            why.append("szansa wg ML blisko progu")
    m = float(min(1.25, max(0.5, round(m, 2))))
    return m, ", ".join(why)


def select(signals: list, book: Book, cfg: Settings, sectors: dict | None = None) -> tuple[list, list[tuple[str, str]]]:
    """Wybiera z posortowanych sygnałów te, które mieszczą się w limitach portfela.
    sectors = {ticker: sektor} - limit MAX_PER_SECTOR pozycji z jednej branży.
    Zwraca (przyjęte, [(ticker, powód odrzucenia)])."""
    sectors = sectors or {}
    per_sector: dict[str, int] = {}
    for t, _, _ in book.open:
        if sectors.get(t):
            per_sector[sectors[t]] = per_sector.get(sectors[t], 0) + 1
    taken, skipped = [], []
    held = {t for t, _, _ in book.open}
    n_open = len(book.open)
    per_market: dict[str, int] = {}
    per_dir: dict[str, int] = {}
    for _, m, d in book.open:
        per_market[m] = per_market.get(m, 0) + 1
        per_dir[d] = per_dir.get(d, 0) + 1
    new_today = book.opened_today
    for s in signals:
        if s.ticker in held:
            reason = "już jest w portfelu"
        elif n_open >= cfg.max_open_positions:
            reason = f"portfel pełny ({cfg.max_open_positions} pozycji)"
        elif new_today >= cfg.max_new_per_day:
            reason = f"limit {cfg.max_new_per_day} nowych wejść dziennie"
        elif per_market.get(s.market, 0) >= cfg.max_per_market:
            reason = f"już {cfg.max_per_market} pozycje na tym rynku"
        elif per_dir.get(s.direction, 0) >= cfg.max_same_direction:
            reason = f"już {cfg.max_same_direction} pozycje {s.direction}"
        elif cfg.max_per_sector and sectors.get(s.ticker) and \
                per_sector.get(sectors[s.ticker], 0) >= cfg.max_per_sector:
            reason = f"już {cfg.max_per_sector} pozycje z sektora {sectors[s.ticker]}"
        else:
            taken.append(s)
            held.add(s.ticker)
            n_open += 1
            new_today += 1
            per_market[s.market] = per_market.get(s.market, 0) + 1
            per_dir[s.direction] = per_dir.get(s.direction, 0) + 1
            if sectors.get(s.ticker):
                per_sector[sectors[s.ticker]] = per_sector.get(sectors[s.ticker], 0) + 1
            continue
        skipped.append((s.ticker, reason))
    return taken, skipped


def portfolio_line(book: Book, taken: int, cfg: Settings, risk_pct: float) -> str:
    n = len(book.open) + taken
    return (f"Portfel: {n}/{cfg.max_open_positions} pozycji · łączne ryzyko ~{n * risk_pct:.1f}% kapitału · "
            f"ryzyko na transakcję {risk_pct:g}%")
