"""Dziennik wyników sygnałów - sprawdza, ile faktycznie zarobiłyby wysłane sygnały.

Zasady (takie same jak w backteście, żeby wyniki były porównywalne):
  - wejście po cenie otwarcia NASTĘPNEJ sesji po sygnale,
  - wyjście, gdy cena dotknie Stop Loss lub Take Profit podanych w alercie
    (jeśli w jednej sesji padłoby oba - liczymy SL, ostrożnie),
  - luka cenowa poza SL/TP = realizacja po cenie otwarcia,
  - wyjście czasowe po JOURNAL_MAX_HOLD sesjach po cenie zamknięcia,
  - koszt transakcyjny (spread) odejmowany od wyniku,
  - nie dopisujemy sygnału, jeśli ta sama spółka w tym samym kierunku jest już otwarta.

Wynik liczony w R: 1R = odległość od ceny sygnału do Stop Loss. +2R = zysk dwa razy większy niż ryzyko.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import pandas as pd

from .signals import Signal

log = logging.getLogger(__name__)

OPEN_STATES = ("OCZEKUJE", "OTWARTA")
CLOSED_LABEL = {"TP": "✅ TP", "SL": "❌ SL", "CZAS": "⏱ czas", "TRAIL": "🔁 trailing stop", "TEZA": "🧭 teza zepsuta",
                "BE": "🔒 stop na zysku"}


@dataclass
class Entry:
    id: str
    signal_date: str
    ticker: str
    market: str
    direction: str
    signal_price: float
    stop_loss: float
    take_profit: float
    score: float
    news_score: float | None = None
    status: str = "OCZEKUJE"  # OCZEKUJE -> OTWARTA -> TP / SL / CZAS
    entry_date: str = ""
    entry_price: float | None = None
    exit_date: str = ""
    exit_price: float | None = None
    sessions: int = 0
    r_multiple: float | None = None
    pct: float | None = None
    last_price: float | None = None  # bieżąca cena (dla otwartych)
    # cechy sygnału - z nich uczy się sito (assistant/learning.py)
    code: str = ""  # dziennik cieni: dlaczego sito odrzuciło sygnał (score/adx/stop/market/news/limit/sito)
    adx: float | None = None
    regime: int = 0
    market_ok: bool = True
    features: str = ""  # JSON z cechami sygnału - z nich uczy się model ML
    current_stop: float | None = None  # aktualny stop (trailing) - tyle ustaw w XTB
    note: str = ""  # TEZA_JUTRO = trend odwrócił się przeciw pozycji, wyjście na najbliższym otwarciu

    @property
    def stop_pct(self) -> float:
        return abs(self.signal_price - self.stop_loss) / self.signal_price * 100 if self.signal_price else 0.0

    @property
    def is_open(self) -> bool:
        return self.status in OPEN_STATES

    @property
    def risk(self) -> float:
        return abs(self.signal_price - self.stop_loss)

    def unrealized_r(self) -> float | None:
        if self.status != "OTWARTA" or self.last_price is None or self.entry_price is None or self.risk == 0:
            return None
        s = 1 if self.direction == "LONG" else -1
        return round(s * (self.last_price - self.entry_price) / self.risk, 2)


class Journal:
    def __init__(self, path: str | Path, max_hold: int = 20, cost_pct: float = 0.2, exit_mode: str = "fixed",
                 trail_atr: float = 3.0, thesis_exit: bool = False, trail_max_hold: int = 60,
                 costs: dict[str, float] | None = None, partial_today: bool = False,
                 be_at: float = 0.0, be_lock: float = 0.0):
        self.path = Path(path)
        self.max_hold = max_hold
        self.exit_mode, self.trail_atr, self.thesis_exit, self.trail_max_hold = exit_mode, trail_atr, thesis_exit, trail_max_hold
        self.cost_pct = cost_pct
        self.be_at, self.be_lock = be_at, be_lock  # stop na zysku po +be_at R
        self.costs = costs  # koszty wg rynku (us/pl/de) - gdy brak, jeden cost_pct dla wszystkich
        # rozliczanie w trakcie sesji: dzisiejsza świeca jeszcze się tworzy - trailing stop, wyjście przy zepsutej
        # tezie i limit czasu liczymy tylko z zamkniętych świec, a dzisiaj sprawdzamy jedynie trafienie SL/TP
        self.partial_today = partial_today
        self.entries: list[Entry] = []
        if self.path.exists():
            self._load()

    # ---------------------------------------------------------------- zapis / odczyt
    def _load(self) -> None:
        df = pd.read_csv(self.path, dtype={"id": str, "signal_date": str, "entry_date": str, "exit_date": str})
        names = {f.name for f in fields(Entry)}
        for row in df.to_dict("records"):
            clean = {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in row.items() if k in names}
            for k in ("entry_date", "exit_date"):
                clean[k] = clean.get(k) or ""
            clean["sessions"] = int(clean.get("sessions") or 0)
            clean["code"] = clean.get("code") or ""
            clean["features"] = clean.get("features") or ""
            clean["note"] = clean.get("note") or ""
            clean["regime"] = int(clean.get("regime") or 0)
            mo = clean.get("market_ok")
            clean["market_ok"] = mo is None or str(mo).lower() in ("true", "1", "1.0")
            self.entries.append(Entry(**clean))

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        cols = [f.name for f in fields(Entry)]
        pd.DataFrame([asdict(e) for e in self.entries], columns=cols).to_csv(self.path, index=False)

    # ---------------------------------------------------------------- dopisywanie sygnałów
    def add_signals(self, signals: list[Signal], code: str | list[str] = "") -> list[Entry]:
        """code: powód odrzucenia (dziennik cieni) - jeden dla wszystkich albo lista równa liczbie sygnałów."""
        codes = code if isinstance(code, list) else [code] * len(signals)
        open_keys = {(e.ticker, e.direction) for e in self.entries if e.is_open}
        known_ids = {e.id for e in self.entries}
        added = []
        for s, c in zip(signals, codes):
            eid = f"{s.date}:{s.ticker}:{s.direction}"
            if (s.ticker, s.direction) in open_keys or eid in known_ids:
                continue
            e = Entry(eid, s.date, s.ticker, s.market, s.direction, s.price, s.stop_loss, s.take_profit,
                      s.final_score, s.news_score, code=c, adx=getattr(s, "adx", None),
                      regime=int(getattr(s, "regime", 0) or 0), market_ok=bool(getattr(s, "market_ok", True)),
                      features=json.dumps([round(float(x), 5) for x in getattr(s, "features", [])])
                      if getattr(s, "features", None) else "")
            self.entries.append(e)
            open_keys.add((s.ticker, s.direction))
            added.append(e)
        return added

    def open_tickers(self) -> list[str]:
        return sorted({e.ticker for e in self.entries if e.is_open})

    # ---------------------------------------------------------------- rozliczanie
    def update(self, frames: dict[str, pd.DataFrame]) -> list[Entry]:
        """Sprawdza otwarte pozycje na świeżych danych. Zwraca pozycje zamknięte w tym przebiegu."""
        closed = []
        for e in self.entries:
            if not e.is_open:
                continue
            df = frames.get(e.ticker)
            if df is None or df.empty:
                continue
            if self._evaluate(e, df):
                closed.append(e)
        return closed

    def _evaluate(self, e: Entry, df: pd.DataFrame) -> bool:
        from .backtest import exit_path
        from .indicators import add_indicators

        idx = pd.to_datetime(df.index)
        if getattr(idx, "tz", None) is not None:
            idx = idx.tz_localize(None)
        after_mask = np.asarray(idx.normalize() > pd.Timestamp(e.signal_date))
        if not after_mask.any():
            return False  # nie było jeszcze sesji po sygnale
        start = int(np.argmax(after_mask))
        s = 1 if e.direction == "LONG" else -1
        o, h, l, c = (df[k].to_numpy(dtype=float) for k in ("Open", "High", "Low", "Close"))
        dates = [str(d.date()) for d in idx]
        trail = self.exit_mode == "trail"
        atr = regime = None
        if trail or self.thesis_exit:
            d = add_indicators(df)
            atr, regime = d["atr"].to_numpy(dtype=float), d["regime"].to_numpy(dtype=float)
        e.entry_price = round(float(o[start]), 4)
        e.entry_date = dates[start]
        e.status = "OTWARTA"
        e.last_price = round(float(c[-1]), 4)
        hold = self.trail_max_hold if trail else self.max_hold
        tp = None if trail else e.take_profit
        be_lock = self.be_lock
        if self.be_at and e.risk:  # stop na zysku: zysk netto po kosztach XTB
            be_lock += e.entry_price * self._cost(e) / 100 / e.risk
        n = len(c)
        live = self.partial_today and dates[-1] == pd.Timestamp.now().strftime("%Y-%m-%d") and n - 1 >= start
        if live:
            n_full = n - 1  # bez dzisiejszej, niedokończonej świecy
            if n_full > start:
                price, reason, j, stop = exit_path(o[:n_full], h[:n_full], l[:n_full], c[:n_full], start, s,
                                                   e.entry_price, e.stop_loss, tp, e.risk, hold,
                                                   None if atr is None else atr[:n_full],
                                                   None if regime is None else regime[:n_full],
                                                   self.trail_atr if trail else 0.0, self.thesis_exit,
                                                   self.be_at, be_lock)
            else:
                price, reason, j, stop = None, "open", start, e.stop_loss
            if price is None:
                k = n - 1
                if reason == "TEZA_JUTRO":  # teza zepsuła się na wczorajszym zamknięciu: wyjście na dzisiejszym otwarciu
                    price, reason, j = float(o[k]), "TEZA", k
                elif (l[k] <= stop) if s > 0 else (h[k] >= stop):
                    price = min(o[k], stop) if s > 0 else max(o[k], stop)
                    reason, j = ("SL" if stop == e.stop_loss else "TRAIL" if trail else "BE"), k
                elif tp is not None and ((h[k] >= tp) if s > 0 else (l[k] <= tp)):
                    price, reason, j = (max(o[k], tp) if s > 0 else min(o[k], tp)), "TP", k
                else:
                    reason = "open"
        else:
            price, reason, j, stop = exit_path(o, h, l, c, start, s, e.entry_price, e.stop_loss, tp, e.risk, hold,
                                               atr, regime, self.trail_atr if trail else 0.0, self.thesis_exit,
                                               self.be_at, be_lock)
        e.sessions = min(len(c) - start, hold)
        e.current_stop = round(float(stop), 4)
        e.note = "TEZA_JUTRO" if reason == "TEZA_JUTRO" else ""
        if price is None:
            return False
        return self._close(e, reason, dates[j], price, j - start + 1)

    def _cost(self, e: Entry) -> float:
        """Koszt transakcji w XTB (% wartości pozycji) dla rynku tej spółki."""
        if self.costs:
            from .risk import market_key
            return self.costs.get(market_key(e.market, e.ticker), self.cost_pct)
        return self.cost_pct

    def _close(self, e: Entry, status: str, date: str, price: float, sessions: int) -> bool:
        s = 1 if e.direction == "LONG" else -1
        e.status, e.exit_date, e.exit_price, e.sessions = status, date, round(float(price), 4), sessions
        move = s * (e.exit_price - e.entry_price)
        cp = self._cost(e)
        cost = e.entry_price * cp / 100
        e.r_multiple = round((move - cost) / e.risk, 2) if e.risk else 0.0
        e.pct = round(move / e.entry_price * 100 - cp, 2)
        return True

    # ---------------------------------------------------------------- statystyki
    def stats(self, since_days: int | None = None) -> dict:
        closed = [e for e in self.entries if not e.is_open and e.r_multiple is not None]
        if since_days is not None:
            cutoff = pd.Timestamp.now() - pd.Timedelta(days=since_days)
            closed = [e for e in closed if pd.Timestamp(e.exit_date) >= cutoff]
        out: dict = {"zamkniete": len(closed), "otwarte": sum(e.status == "OTWARTA" for e in self.entries),
                     "oczekujace": sum(e.status == "OCZEKUJE" for e in self.entries)}
        if not closed:
            return out
        r = np.array([e.r_multiple for e in closed])
        wins, losses = r[r > 0], r[r <= 0]
        equity = np.cumsum(r)
        out.update({
            "win_rate": round(float((r > 0).mean() * 100), 1),
            "sredni_R": round(float(r.mean()), 2),
            "suma_R": round(float(r.sum()), 1),
            "profit_factor": round(float(wins.sum() / abs(losses.sum())), 2) if losses.sum() != 0 else None,
            "max_drawdown_R": round(float((np.maximum.accumulate(equity) - equity).max()), 1),
            "wg_kierunku": {},
            "wg_rynku": {},
        })
        for key, attr in (("wg_kierunku", "direction"), ("wg_rynku", "market")):
            for val in sorted({getattr(e, attr) for e in closed}):
                rr = np.array([e.r_multiple for e in closed if getattr(e, attr) == val])
                out[key][val] = {"n": int(len(rr)), "win_rate": round(float((rr > 0).mean() * 100), 1),
                                 "sredni_R": round(float(rr.mean()), 2)}
        return out


def fetch_remote(url: str, path: str | Path) -> bool:
    """Pobiera aktualny dziennik z GitHuba (gałąź "dziennik"). Zwraca True, gdy się udało."""
    if not url:
        return False
    import requests

    try:
        r = requests.get(url, timeout=20)
        r.raise_for_status()
    except Exception as exc:  # noqa: BLE001
        log.warning("Nie udało się pobrać dziennika z %s: %s", url, exc)
        return False
    if not r.text.startswith("id,"):
        return False
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(r.text, encoding="utf-8")
    return True


# ------------------------------------------------------------------ teksty na Telegram
def format_closed(closed: list[Entry]) -> str:
    if not closed:
        return ""
    lines = ["📒 Rozliczone sygnały:"]
    for e in closed:
        lines.append(f"{CLOSED_LABEL.get(e.status, e.status)} {e.direction} {e.ticker}: {e.r_multiple:+.2f}R "
                     f"({e.pct:+.1f}%) po {e.sessions} sesjach")
    return "\n".join(lines)


def format_summary(j: Journal, account_size: float, risk_pct: float) -> str:
    st, st30 = j.stats(), j.stats(since_days=30)
    risk_pln = account_size * risk_pct / 100
    lines = ["📒 Dziennik wyników sygnałów", ""]
    if st["zamkniete"] == 0:
        lines.append("Brak jeszcze rozliczonych sygnałów - pierwsze wyniki pojawią się po kilku sesjach.")
    else:
        lines += [
            f"Rozliczone: {st['zamkniete']} | trafność {st['win_rate']}% | średnio {st['sredni_R']:+.2f}R",
            f"Suma: {st['suma_R']:+.1f}R (≈ {st['suma_R'] * risk_pln:+.0f} PLN przy ryzyku {risk_pln:.0f} PLN/transakcję)",
            f"Profit factor: {st['profit_factor'] if st['profit_factor'] is not None else '∞'} | "
            f"największe obsunięcie: {st['max_drawdown_R']}R",
        ]
        if st30.get("zamkniete"):
            lines.append(f"Ostatnie 30 dni: {st30['zamkniete']} transakcji, {st30['win_rate']}%, {st30['suma_R']:+.1f}R")
        for name, key in (("Kierunek", "wg_kierunku"), ("Rynek", "wg_rynku")):
            parts = [f"{k} {v['n']}x {v['win_rate']}% {v['sredni_R']:+.2f}R" for k, v in st[key].items()]
            lines.append(f"{name}: " + " | ".join(parts))
    open_e = [e for e in j.entries if e.status == "OTWARTA"]
    if open_e:
        lines += ["", f"Otwarte ({len(open_e)}):"]
        for e in sorted(open_e, key=lambda x: x.signal_date):
            u = e.unrealized_r()
            lines.append(f"• {e.direction} {e.ticker} od {e.entry_date}: {u:+.2f}R" if u is not None
                         else f"• {e.direction} {e.ticker} od {e.entry_date}")
    if st["oczekujace"]:
        lines.append(f"Czeka na otwarcie sesji: {st['oczekujace']}")
    lines += ["", "Wejście = otwarcie sesji po sygnale, wyjście na SL/TP z alertu lub po 20 sesjach, z kosztem spreadu."]
    return "\n".join(lines)
