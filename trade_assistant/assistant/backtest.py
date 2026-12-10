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


def exit_path(o, h, l, c, start: int, s: int, entry: float, sl: float, tp: float | None, risk: float,
              max_hold: int, atr=None, regime=None, trail_atr: float = 0.0, thesis: bool = False,
              be_at: float = 0.0, be_lock: float = 0.0):
    """Wspólna logika wyjścia (backtest, dane do ML, dziennik). Pozycja otwarta na świecy `start` po cenie entry.

    - Stop Loss: luka poza stop = realizacja po otwarciu. Jeśli w jednej świecy padłby i stop, i TP - liczymy stop.
    - trail_atr > 0: brak stałego TP; stop podąża za ceną (najlepsza cena od wejścia - trail_atr x ATR),
      a po zysku +1R nie spada poniżej ceny wejścia. Stop tylko się zacieśnia.
    - thesis: gdy reżim trendu odwróci się przeciw pozycji (zamknięcie świecy), wyjście na otwarciu następnej sesji.
    - be_at > 0: gdy cena przejdzie +be_at R (po zamknięciu świecy), stop idzie na wejście + be_lock R
      ("stop na zysku" - pozycja, która była już na plusie, nie kończy się stratą; be_lock zawiera koszty).
    Zwraca (cena wyjścia | None, powód, indeks świecy, aktualny stop). None = pozycja nadal otwarta
    (powód "open" albo "TEZA_JUTRO" - teza zepsuta, wyjście na najbliższym otwarciu)."""
    n = len(c)
    stop, best = sl, entry
    last = min(start + max_hold, n)
    for j in range(start, last):
        if (l[j] <= stop) if s > 0 else (h[j] >= stop):
            price = min(o[j], stop) if s > 0 else max(o[j], stop)
            return float(price), ("SL" if stop == sl else "TRAIL" if trail_atr else "BE"), j, stop
        if tp is not None and ((h[j] >= tp) if s > 0 else (l[j] <= tp)):
            return float(max(o[j], tp) if s > 0 else min(o[j], tp)), "TP", j, stop
        if thesis and regime is not None and not np.isnan(regime[j]) and regime[j] * s < 0:
            if j + 1 < n:
                return float(o[j + 1]), "TEZA", j + 1, stop
            return None, "TEZA_JUTRO", j, stop
        if trail_atr or be_at:
            best = max(best, h[j]) if s > 0 else min(best, l[j])
        if be_at and s * (best - entry) >= be_at * risk:
            lock = entry + s * be_lock * risk
            stop = max(stop, lock) if s > 0 else min(stop, lock)
        if trail_atr and atr is not None and not np.isnan(atr[j]):
            cand = best - s * trail_atr * atr[j]
            if s * (best - entry) >= risk:  # po +1R stop co najmniej na cenie wejścia
                cand = max(cand, entry) if s > 0 else min(cand, entry)
            stop = max(stop, cand) if s > 0 else min(stop, cand)
    if last - start >= max_hold:
        return float(c[last - 1]), "CZAS", last - 1, stop
    return None, "open", last - 1, stop


def exit_params(cfg: Settings) -> dict:
    """Parametry wyjścia z ustawień: tryb stałego TP albo trailing stop, opcjonalnie wyjście przy zepsutej tezie."""
    trail = cfg.exit_mode == "trail"
    return {"trail_atr": cfg.trail_atr if trail else 0.0, "thesis": cfg.thesis_exit,
            "max_hold": cfg.trail_max_hold if trail else cfg.journal_max_hold, "use_tp": not trail,
            "be_at": cfg.be_trigger_r, "be_lock": cfg.be_lock_r if cfg.be_trigger_r else 0.0}


def simulate_exit(o, h, l, c, i: int, s: int, risk: float, reward_risk: float, max_hold: int,
                  cost_pct: float, atr=None, regime=None, trail_atr: float = 0.0,
                  thesis: bool = False, be_at: float = 0.0, be_lock: float = 0.0) -> tuple[float, str, int, float, float]:
    """Wejście po otwarciu świecy i+1. Zwraca (cena wyjścia, powód, indeks świecy wyjścia, wynik w R, wynik w %).
    Koniec danych przed wyjściem = wyjście po ostatnim zamknięciu. Używane też przez ml.py."""
    entry = o[i + 1]
    sl = entry - s * risk
    tp = None if trail_atr else entry + s * risk * reward_risk
    if be_at:  # stop na zysku: zablokowany zysk netto, po kosztach
        be_lock += entry * cost_pct / 100 / risk
    price, reason, j, _ = exit_path(o, h, l, c, i + 1, s, entry, sl, tp, risk, max_hold, atr, regime, trail_atr, thesis,
                                  be_at, be_lock)
    if price is None:
        price, reason, j = float(c[min(j, len(c) - 1)]), "czas", min(j, len(c) - 1)
    pct = s * (price - entry) / entry * 100 - cost_pct
    r_mult = (s * (price - entry) - entry * cost_pct / 100) / risk
    return float(price), reason.lower() if reason == "CZAS" else reason, j, float(r_mult), float(pct)


def backtest_ticker(ticker: str, df: pd.DataFrame, cfg: Settings, bench_ret60: pd.Series | None = None,
                    max_hold: int | None = None, cost_pct: float | None = None, use_ichimoku: bool | None = None,
                    trend_filter: bool | None = None, market: pd.DataFrame | None = None,
                    scored: pd.DataFrame | None = None) -> list[Trade]:
    """market = riskguard.market_trend(indeks) - filtr kierunku rynku (gdy cfg.market_filter).
    scored = gotowy wynik score_frame (przyspiesza sprawdzanie wielu wariantów na tych samych danych)."""
    use_ichimoku = cfg.ichimoku_score if use_ichimoku is None else use_ichimoku
    if cost_pct is None:  # prawdziwy koszt XTB dla rynku tej spółki
        from .risk import cost_pct as _cost
        cost_pct = _cost(cfg, ticker=ticker)
    trend_filter = cfg.trend_filter if trend_filter is None else trend_filter
    d = scored if scored is not None else score_frame(df, bench_ret60, use_ichimoku)
    reg = d["regime"].to_numpy(dtype=float)
    o, h, l, c = (d[k].to_numpy() for k in ("Open", "High", "Low", "Close"))
    score, ema200, atr = d["score"].to_numpy(), d["ema200"].to_numpy(), d["atr"].to_numpy()
    turnover = d["turnover20"].to_numpy()
    adx = d["adx"].to_numpy()
    weekly = d["weekly"].to_numpy(dtype=float)
    mk = None
    if market is not None and cfg.market_filter:
        mk = market.reindex(d.index, method="ffill")
        long_ok = mk["long_ok"].fillna(True).to_numpy(dtype=bool)
        short_ok = mk["short_ok"].fillna(True).to_numpy(dtype=bool)
    idx = d.index
    ep = exit_params(cfg)
    hold = ep["max_hold"] if (ep["trail_atr"] or max_hold is None) else max_hold  # domyślnie JOURNAL_MAX_HOLD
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
        if riskguard.quality_reject(adx[i], atr[i], c[i], direction, cfg, m_ok, weekly[i], cost_pct):
            i += 1
            continue
        s = 1 if direction == "LONG" else -1
        exit_price, reason, j, r_mult, pct = simulate_exit(o, h, l, c, i, s, atr[i] * cfg.atr_stop_mult,
                                                           cfg.reward_risk, hold, cost_pct, atr, reg,
                                                           ep["trail_atr"], ep["thesis"], ep["be_at"], ep["be_lock"])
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
    ("Trailing stop", False, False),
    ("Wyjście przy zepsutej tezie", False, False),
    ("Trailing + teza", False, False),
    ("Stały TP bez tezy", False, False),
    ("Potwierdzenie tygodniowe", False, False),
    ("Bez potwierdzenia tygodniowego", False, False),
]
# filtr trendu tygodniowego: włączany przez sito tylko, gdy na historii stabilnie pomaga
WEEKLY_VARIANTS = {"Potwierdzenie tygodniowe": {"weekly_filter": True},
                   "Bez potwierdzenia tygodniowego": {"weekly_filter": False}}
# warianty wyjścia z pozycji: zmienione ustawienia względem obecnych
EXIT_VARIANTS = {
    "Trailing stop": {"exit_mode": "trail", "thesis_exit": False},
    "Wyjście przy zepsutej tezie": {"exit_mode": "fixed", "thesis_exit": True},
    "Trailing + teza": {"exit_mode": "trail", "thesis_exit": True},
    "Stały TP bez tezy": {"exit_mode": "fixed", "thesis_exit": False},
}
FLAGS = {"Tylko w trendzie": "TREND_FILTER=true",
         "Trend + Ichimoku": "TREND_FILTER=true i ICHIMOKU_SCORE=true",
         "Ichimoku bez filtra": "ICHIMOKU_SCORE=true",
         "Trailing stop": "EXIT_MODE=trail i THESIS_EXIT=false",
         "Wyjście przy zepsutej tezie": "EXIT_MODE=fixed i THESIS_EXIT=true",
         "Trailing + teza": "EXIT_MODE=trail i THESIS_EXIT=true",
         "Stały TP bez tezy": "EXIT_MODE=fixed i THESIS_EXIT=false",
         "Potwierdzenie tygodniowe": "WEEKLY_FILTER=true",
         "Bez potwierdzenia tygodniowego": "WEEKLY_FILTER=false"}


def compare_variants(frames: dict[str, pd.DataFrame], universe: dict[str, str], benches: dict[str, str],
                     cfg: Settings, names: list[str] | None = None) -> dict[str, dict]:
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
        if names is not None and name not in names and name != "Obecna strategia":
            continue
        c = loose if name == "Poprzednie luźne zasady" else cfg
        if name in EXIT_VARIANTS:
            c = dataclasses.replace(cfg, **EXIT_VARIANTS[name])
        if name in WEEKLY_VARIANTS:
            if all(getattr(cfg, k) == v for k, v in WEEKLY_VARIANTS[name].items()):
                continue  # to jest obecna strategia
            c = dataclasses.replace(cfg, **WEEKLY_VARIANTS[name])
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
        flags = FLAGS[best]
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


def choose_weekly(frames: dict[str, pd.DataFrame], universe: dict[str, str], benches: dict[str, str],
                  cfg: Settings) -> tuple[dict | None, str]:
    """Czy filtr trendu tygodniowego pomaga? Włącza/wyłącza tylko przy stabilnej przewadze w obu połowach historii."""
    res = compare_variants(frames, universe, benches, cfg, names=list(WEEKLY_VARIANTS))
    best = verdict(res)
    base = res.get("Obecna strategia", {})
    state = "włączone" if cfg.weekly_filter else "wyłączone"
    if best is None:
        return None, f"potwierdzenie tygodniowe bez zmian ({state}; {base.get('sredni_R', 0):+.3f} R na transakcję)"
    gain = res[best]["sredni_R"] - base.get("sredni_R", 0)
    return dict(WEEKLY_VARIANTS[best]), f"{best} ({gain:+.3f} R na transakcję, przewaga w obu połowach historii)"


def choose_exit(frames: dict[str, pd.DataFrame], universe: dict[str, str], benches: dict[str, str],
                cfg: Settings) -> tuple[dict | None, str]:
    """Automatyczny wybór sposobu wyjścia: obecny vs trailing / teza / oba, na tej samej historii.
    Zmiana tylko, gdy wariant jest lepszy w CAŁYM okresie i w OBU połowach (verdict). Zwraca (ustawienia | None, opis)."""
    res = compare_variants(frames, universe, benches, cfg, names=list(EXIT_VARIANTS))
    best = verdict(res)
    base = res.get("Obecna strategia", {})
    if best is None:
        return None, f"wyjście bez zmian (żaden wariant nie był stabilnie lepszy od obecnego {base.get('sredni_R', 0):+.3f} R)"
    gain = res[best]["sredni_R"] - base.get("sredni_R", 0)
    return dict(EXIT_VARIANTS[best]), f"sposób wyjścia: {best} ({gain:+.3f} R na transakcję, przewaga w obu połowach historii)"


# ------------------------------------------------------------------ dobór TP / SL pod cel skuteczności
LEVEL_RR = [0.75, 1.0, 1.25, 1.5, 2.0]  # TP w wielokrotnościach ryzyka
LEVEL_STOP = [1.5, 2.0, 2.5, 3.0]  # SL w wielokrotnościach ATR
LEVEL_BE = [0.0, 0.75, 1.0]  # stop na zysku po +X R (0 = bez); tylko gdy X < TP
LEVEL_MIN_TRADES = 30
LEVEL_GAIN = 0.03  # zmiana na lepszy wariant tylko przy wyraźnej przewadze (R na transakcję)


def level_variants(cfg: Settings) -> list[dict]:
    """Siatka: TP x SL x stop na zysku x wyjście przy zepsutej tezie. Zawsze stały TP (trailing z natury wygrywa rzadko).
    Filtr zmienności (MAX_STOP_PCT) skalowany razem z SL: odcina te same zbyt zmienne spółki co teraz."""
    out = []
    scale = lambda sm: cfg.max_stop_pct * sm / cfg.atr_stop_mult  # noqa: E731
    for rr in LEVEL_RR:
        for sm in LEVEL_STOP:
            for th in (False, True):
                for be in (b for b in LEVEL_BE if b < rr):
                    out.append({"reward_risk": rr, "atr_stop_mult": sm, "thesis_exit": th, "exit_mode": "fixed",
                                "be_trigger_r": be,
                                "max_stop_pct": round(min(15.0, max(3.0, scale(sm))), 1) if cfg.max_stop_pct <= 15
                                else cfg.max_stop_pct})
    return out


LEVEL_HOLD = [10, 15, 20, 30, 40]  # limit sesji w pozycji (drugi krok, dla wybranych TP/SL)


def level_grid(frames: dict[str, pd.DataFrame], universe: dict[str, str], benches: dict[str, str],
               cfg: Settings, variants: list[dict] | None = None) -> list[dict]:
    """Każdy wariant TP/SL na tej samej historii. Zwraca [{"ustawienia", "obecny", statystyki z połowami}].
    variants = własna lista wariantów (domyślnie level_variants)."""
    bench_ret = {m: frames[b]["Close"].pct_change(60) for m, b in benches.items() if b in frames}
    markets = {m: riskguard.market_trend(frames[b]["Close"]) for m, b in benches.items() if b in frames}
    tickers = [(t, m) for t, m in universe.items() if t in frames and len(frames[t]) >= 260]
    scored = {t: score_frame(frames[t], bench_ret.get(m), cfg.ichimoku_score) for t, m in tickers}
    all_dates = sorted({d for t, _ in tickers for d in frames[t].index})
    mid = str(all_dates[len(all_dates) // 2].date()) if all_dates else ""
    current = {"reward_risk": cfg.reward_risk, "atr_stop_mult": cfg.atr_stop_mult, "thesis_exit": cfg.thesis_exit,
               "exit_mode": cfg.exit_mode, "be_trigger_r": cfg.be_trigger_r, "max_stop_pct": cfg.max_stop_pct}
    if variants is not None:
        current.update({k: getattr(cfg, k) for v in variants for k in v})
    variants = [current] + [v for v in (level_variants(cfg) if variants is None else variants)
                            if {**current, **v} != current]
    variants = [variants[0]] + [{**current, **v} for v in variants[1:]]
    rows = []
    for v in variants:
        c = dataclasses.replace(cfg, **v)
        trades: list[Trade] = []
        for t, m in tickers:
            trades += backtest_ticker(t, frames[t], c, market=markets.get(m), scored=scored[t])
        st = summarize(trades)
        st["1_polowa"] = summarize([x for x in trades if x.entry_date < mid])
        st["2_polowa"] = summarize([x for x in trades if x.entry_date >= mid])
        rows.append({"ustawienia": v, "obecny": v is current, **st})
    return rows


def _meets(row: dict, target: float) -> bool:
    """Cel osiągnięty stabilnie: skuteczność >= cel (w każdej połowie min. cel - 3 pkt) i wynik > 0 w całości
    i w obu połowach, przy min. LEVEL_MIN_TRADES transakcjach."""
    if row.get("transakcje", 0) < LEVEL_MIN_TRADES or row["win_rate_%"] < target or row["sredni_R"] <= 0:
        return False
    return all(row[h].get("transakcje") and row[h]["win_rate_%"] >= target - 3 and row[h]["sredni_R"] > 0
               for h in ("1_polowa", "2_polowa"))


def level_label(v: dict) -> str:
    return (f"TP {v['reward_risk']:g}R, SL {v['atr_stop_mult']:g}×ATR"
            + (f", stop na zysku po +{v['be_trigger_r']:g}R" if v.get("be_trigger_r") else "")
            + (", wyjście przy zepsutej tezie" if v.get("thesis_exit") else "")
            + (f", maks. {v['journal_max_hold']} sesji" if v.get("journal_max_hold") else "")
            + (" (trailing)" if v.get("exit_mode") == "trail" else ""))


def hold_variants(cfg: Settings) -> list[dict]:
    return [{"journal_max_hold": h} for h in LEVEL_HOLD]


def choose_levels(rows: list[dict], target: float) -> tuple[dict | None, str]:
    """Wybór TP/SL: spośród wariantów, które stabilnie osiągają cel skuteczności i zarabiają, ten z najwyższym
    średnim wynikiem. Bez zmiany, gdy obecny też spełnia cel i nie jest wyraźnie gorszy, albo gdy nikt nie spełnia."""
    cur = next((r for r in rows if r["obecny"]), None)
    ok = [r for r in rows if _meets(r, target)]
    cur_txt = (f"{cur['win_rate_%']}% wygranych, {cur['sredni_R']:+.3f} R" if cur and cur.get("transakcje")
               else "brak transakcji")
    if not ok:
        pos = [r for r in rows if r.get("transakcje", 0) >= LEVEL_MIN_TRADES and r["sredni_R"] > 0]
        best = max(pos, key=lambda r: r["win_rate_%"], default=None)
        extra = (f"; najwyższa skuteczność przy wyniku na plusie: {best['win_rate_%']}% "
                 f"({level_label(best['ustawienia'])}, {best['sredni_R']:+.3f} R)") if best else \
            "; żaden wariant nie zarabia na tej historii"
        return None, f"cel {target:g}% nieosiągalny bez straty - TP/SL bez zmian ({cur_txt}){extra}"
    best = max(ok, key=lambda r: (r["sredni_R"], r["suma_R"]))
    if cur in ok and (best is cur or best["sredni_R"] < cur["sredni_R"] + LEVEL_GAIN):
        return None, f"TP/SL bez zmian - obecne spełnia cel {target:g}% ({cur_txt})"
    return dict(best["ustawienia"]), (f"TP/SL: {level_label(best['ustawienia'])} - na historii "
                                      f"{best['win_rate_%']}% wygranych, {best['sredni_R']:+.3f} R na transakcję "
                                      f"(było: {cur_txt})")


def format_levels(rows: list[dict], target: float, period: str = "") -> str:
    """Tabela wariantów dla /skutecznosc (najlepsze wg średniego wyniku, z zaznaczeniem celu)."""
    lines = [f"🎯 Skuteczność a ustawienia TP/SL{' · ' + period if period else ''} · cel {target:g}%", ""]
    good = sorted((r for r in rows if r.get("transakcje", 0) >= LEVEL_MIN_TRADES),
                  key=lambda r: -r["sredni_R"])
    cur = next((r for r in rows if r["obecny"]), None)
    seen, uniq = set(), []
    for r in good:  # wariant z tezą bez wpływu na wynik = ten sam wiersz, pokazujemy raz
        key = (r["ustawienia"]["reward_risk"], r["ustawienia"]["atr_stop_mult"], r["ustawienia"].get("be_trigger_r"),
               r["transakcje"], r["sredni_R"])
        if key not in seen or r["obecny"]:
            seen.add(key)
            uniq.append(r)
    show = uniq[:12] + ([cur] if cur and cur not in uniq[:12] and cur.get("transakcje") else [])
    if not show:
        lines.append(f"Za mało transakcji na historii (min. {LEVEL_MIN_TRADES} na wariant) - poluzuj filtry albo dodaj rynki.")
    for r in show:
        mark = "✅" if _meets(r, target) else ("➖" if r["sredni_R"] > 0 else "❌")
        lines.append(f"{mark} {level_label(r['ustawienia'])}{' ← obecne' if r['obecny'] else ''}")
        lines.append(f"     {r['transakcje']} transakcji · {r['win_rate_%']}% wygranych · {r['sredni_R']:+.3f} R "
                     f"· połowy {r['1_polowa'].get('win_rate_%', '–')}% / {r['2_polowa'].get('win_rate_%', '–')}%")
    lines += ["", "✅ cel osiągnięty i na plusie · ➖ na plusie, ale poniżej celu · ❌ na minusie",
              "Wyższa skuteczność = bliższy TP, więc pojedyncza wygrana jest mniejsza. Liczy się średni wynik w R."]
    return "\n".join(lines)
