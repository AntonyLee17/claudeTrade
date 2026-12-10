"""Skaner: przegląda wszystkie spółki i wybiera te z najmocniejszymi sygnałami."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, events, hold, journal, learning, ml, news, risk, riskguard, sentiment, verify
from .config import Settings
from .signals import Signal, direction_from_score, explain, score_frame
from .universe import BENCHMARKS, build_universe

log = logging.getLogger(__name__)

CURRENCY = {"us": "USD", "pl": "PLN", "de": "EUR"}
FX_TICKERS = {"us": "USDPLN=X", "de": "EURPLN=X"}  # przeliczenie ryzyka na PLN (konto XTB w PLN)


@dataclass
class ScanResult:
    signals: list[Signal]
    market_sentiment: sentiment.Sentiment
    scanned: int
    passed_liquidity: int
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"))
    global_headlines: list[str] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)  # (ticker, powód) - odrzucone przez strażnika ryzyka
    risk_note: str = ""  # stan portfela / hamulec ryzyka
    shadows: list = field(default_factory=list)  # [(Signal, kod)] - odrzucone, do dziennika cieni
    frames: dict = field(default_factory=dict, repr=False)  # dane ze skanu (do rozliczenia dzienników bez ponownego pobierania)


def _news_adjustment(sent: sentiment.Sentiment, weight: float) -> float:
    """Ile punktów dodać do oceny (znak: + sprzyja LONG, - sprzyja SHORT)."""
    return sent.score / 100 * sent.importance / 100 * weight


SHADOW_MARGIN = 10  # sygnały do 10 pkt poniżej progu też idą do cienia - żeby sito wiedziało, czy próg nie jest za wysoki


def evaluate_ticker(df: pd.DataFrame, bench_ret60: pd.Series | None, cfg: Settings,
                    margin: float = 0) -> tuple[pd.Series, str | None] | None:
    """Ocena techniczna ostatniej świecy. Zwraca (wiersz, kierunek) lub None, gdy spółka odpada.
    margin > 0: kierunek liczony z progiem obniżonym o margin (kandydaci do dziennika cieni)."""
    if len(df) < 220:
        return None
    d = score_frame(df, bench_ret60, cfg.ichimoku_score)
    last = d.iloc[-1]
    if last["Close"] < cfg.min_price or not (last["turnover20"] >= cfg.min_avg_turnover):
        return None
    if np.isnan(last["atr"]) or last["atr"] <= 0:
        return None
    direction = direction_from_score(last["score"], last["Close"], last["ema200"], cfg.signal_threshold - margin,
                                     cfg.allow_short, int(last["regime"]) if cfg.trend_filter else None)
    return last, direction


def _load_book(cfg: Settings, today: str) -> riskguard.Book:
    try:
        if Path(cfg.journal_path).exists():
            return riskguard.Book.from_journal(journal.Journal(cfg.journal_path, cfg.journal_max_hold).entries, today)
    except Exception:  # noqa: BLE001 - uszkodzony dziennik nie może zatrzymać skanu
        log.exception("Strażnik ryzyka: nie udało się wczytać dziennika")
    return riskguard.Book()


def _make_signal(ticker: str, market: str, last: pd.Series, direction: str, final: float, cfg: Settings,
                 fx: dict, risk_pct: float, market_ok: bool, reasons: list[str] | None = None,
                 tick_sent: sentiment.Sentiment = sentiment.NEUTRAL, heads: list | None = None) -> Signal:
    price = float(last["Close"])
    sl, tp = risk.levels(direction, price, float(last["atr"]), cfg.atr_stop_mult, cfg.reward_risk)
    rate = fx.get(market, 1.0)  # ryzyko liczone w PLN: cena w walucie spółki * kurs
    qty, risk_amt = risk.position_size(cfg.account_size, risk_pct, price * rate, sl * rate)
    heads = heads or []
    return Signal(
        ticker=ticker, market=market, direction=direction,
        score=round(float(last["score"]), 1),
        final_score=round(float(np.clip(final, -100, 100)), 1),
        price=round(price, 2), stop_loss=round(sl, 2), take_profit=round(tp, 2),
        atr=round(float(last["atr"]), 2), rsi=round(float(last["rsi"]), 1), adx=round(float(last["adx"]), 1),
        position_size=qty, risk_amount=risk_amt,
        date=str(last.name.date() if hasattr(last.name, "date") else last.name),
        reasons=reasons if reasons is not None else explain(last, direction),
        news_score=tick_sent.score if tick_sent.source != "none" else None,
        news_summary=tick_sent.summary, headlines=[h.title for h in heads[:5]],
        regime=int(last["regime"]), market_ok=market_ok,
        features=ml.directed(ml.raw_from_row(last), direction, market_ok).tolist(),
        exit_plan=exit_plan(cfg),
    )


def exit_params_max_hold(cfg: Settings) -> int:
    return cfg.trail_max_hold if cfg.exit_mode == "trail" else cfg.journal_max_hold


def exit_plan(cfg: Settings) -> str:
    parts = []
    if cfg.exit_mode == "trail":
        parts.append(f"bez stałego TP - stop podąża za ceną ({cfg.trail_atr:g}× ATR od najlepszej ceny), "
                     "po zysku +1R stop na cenę wejścia; bot napisze, kiedy przesunąć SL")
    if cfg.thesis_exit:
        parts.append("zamknij wcześniej, gdy trend odwróci się przeciw pozycji (bot da znać)")
    return "; ".join(parts)


def scan(cfg: Settings, frames: dict[str, pd.DataFrame] | None = None, analyst: sentiment.ClaudeAnalyst | None = None,
         book: riskguard.Book | None = None) -> ScanResult:
    state = learning.load_state(cfg) if cfg.learning else {}
    cfg = learning.effective(cfg, state)  # progi nauczone przez sito
    blocked = learning.blocked(cfg, state)
    universe = build_universe(cfg.markets, cfg.extra_tickers)
    markets_used = sorted(set(universe.values()))
    bench_tickers = [BENCHMARKS[m] for m in markets_used if m in BENCHMARKS]
    fx_tickers = [FX_TICKERS[m] for m in markets_used if m in FX_TICKERS]

    if frames is None:
        log.info("Pobieram dane dla %d spółek...", len(universe))
        frames = data.download(list(universe) + bench_tickers + fx_tickers, cfg.history_period, cfg.interval,
                               fallback=cfg.data_fallback)

    bench_ret = {
        m: frames[BENCHMARKS[m]]["Close"].pct_change(60) for m in markets_used if BENCHMARKS.get(m) in frames
    }
    market_tr = {m: riskguard.market_trend(frames[BENCHMARKS[m]]["Close"])
                 for m in markets_used if BENCHMARKS.get(m) in frames}
    fx = {"pl": 1.0}
    for m, t in FX_TICKERS.items():
        fx[m] = float(frames[t]["Close"].iloc[-1]) if t in frames else 1.0

    today = datetime.now().strftime("%Y-%m-%d")
    if book is None:
        book = _load_book(cfg, today)
    mult, brake_note = riskguard.risk_multiplier(book, cfg)
    risk_pct = cfg.risk_per_trade_pct * mult

    candidates: list[tuple[str, str, pd.Series, str, bool]] = []
    skipped: list[tuple[str, str]] = []
    shadows: list[tuple[Signal, str]] = []  # odrzucone sygnały do dziennika cieni (nauka sita)
    liquid = 0
    for ticker, market in universe.items():
        df = frames.get(ticker)
        if df is None:
            continue
        res = evaluate_ticker(df, bench_ret.get(market), cfg, margin=SHADOW_MARGIN if cfg.learning else 0)
        if res is None:
            continue
        liquid += 1
        last, direction = res
        if not direction:
            continue
        m_ok = riskguard.market_allows(market_tr.get(market), direction)
        if abs(last["score"]) < cfg.signal_threshold:  # tuż pod progiem: tylko cień
            shadows.append((_make_signal(ticker, market, last, direction, float(last["score"]), cfg, fx, risk_pct, m_ok),
                            "score"))
            continue
        q = riskguard.quality_check(float(last["adx"]), float(last["atr"]), float(last["Close"]), direction, cfg, m_ok,
                                    float(last.get("weekly", np.nan)), risk.cost_pct(cfg, market, ticker))
        if q is None and (market, direction) in blocked:
            q = ("sito", f"sito zablokowało {direction} na tym rynku (seria strat)")
        if q:
            skipped.append((ticker, q[1]))
            shadows.append((_make_signal(ticker, market, last, direction, float(last["score"]), cfg, fx, risk_pct, m_ok),
                            q[0]))
            continue
        candidates.append((ticker, market, last, direction, m_ok))
    log.info("Przeskanowano %d spółek, %d płynnych, %d kandydatów, %d odrzuconych przez filtry jakości",
             len(universe), liquid, len(candidates), len(skipped))

    candidates.sort(key=lambda c: abs(c[2]["score"]), reverse=True)
    candidates = candidates[: cfg.max_signals * 2]

    # --- wyniki kwartalne: bez wejść tuż przed publikacją (luka cenowa przeskakuje przez Stop Loss) ---
    earn: dict[str, str | None] = {}
    if cfg.earnings_filter and candidates:
        try:
            earn = events.earnings_dates(cfg, [c[0] for c in candidates])
        except Exception:  # noqa: BLE001 - kalendarz nie może zatrzymać skanu
            log.exception("Kalendarz wyników")
        kept_c = []
        for c in candidates:
            why = events.earnings_block(cfg, earn.get(c[0]))
            if why:
                skipped.append((c[0], why))
                shadows.append((_make_signal(c[0], c[1], c[2], c[3], float(c[2]["score"]), cfg, fx, risk_pct, c[4]),
                                "earnings"))
                continue
            kept_c.append(c)
        candidates = kept_c

    # --- sytuacja na świecie (raz na skan) ---
    market_sent = sentiment.NEUTRAL
    global_heads: list[news.Headline] = []
    if cfg.use_news and candidates:
        global_heads = news.global_news(cfg.markets)
        # na sygnały wpływają tylko newsy potwierdzone (2+ wydawców) albo z agencji - bez plotek i Reddita
        market_sent = sentiment.analyze(analyst, verify.trusted_headlines(global_heads))
        log.info("Nastroje rynkowe: %+.0f (ważność %.0f) [%s]", market_sent.score, market_sent.importance, market_sent.source)

    signals: list[Signal] = []
    for ticker, market, last, direction, m_ok in candidates:
        s = 1 if direction == "LONG" else -1
        final = float(last["score"]) + _news_adjustment(market_sent, cfg.sentiment_weight / 2)
        reasons = explain(last, direction)
        tick_sent = sentiment.NEUTRAL
        heads: list[news.Headline] = []
        if cfg.use_news:
            heads = news.ticker_news(ticker, market, cfg.news_max_age_hours, cfg.use_reddit)
            trusted = verify.trusted_headlines(heads)
            if len(trusted) < len(heads):
                log.debug("%s: %d z %d nagłówków pominięte (niepotwierdzone/Reddit)", ticker, len(heads) - len(trusted), len(heads))
            tick_sent = sentiment.analyze(analyst, trusted, ticker=ticker, direction=direction)
            final += _news_adjustment(tick_sent, cfg.sentiment_weight)
            opposing = tick_sent.score * s
            if opposing <= -cfg.block_on_strong_news and tick_sent.importance >= 50:
                log.info("%s %s zablokowany przez newsy: %s", direction, ticker, tick_sent.summary)
                skipped.append((ticker, "silne newsy przeciw kierunkowi"))
                shadows.append((_make_signal(ticker, market, last, direction, final, cfg, fx, risk_pct, m_ok, reasons,
                                             tick_sent, heads), "news"))
                continue
            if tick_sent.score * s >= 30 and tick_sent.importance >= 40:
                reasons.append("newsy wspierają kierunek")
        sig = _make_signal(ticker, market, last, direction, final, cfg, fx, risk_pct, m_ok, reasons, tick_sent, heads)
        if final * s < cfg.signal_threshold:
            skipped.append((ticker, "za słaby po uwzględnieniu newsów"))
            shadows.append((sig, "news"))
            continue
        signals.append(sig)

    # --- uczenie maszynowe: szansa zysku dla każdego sygnału; gdy model przeszedł test - odsiewa słabe ---
    model = ml.load(cfg)
    if model is not None:
        kept_ml = []
        for sig in signals:
            sig.ml_prob = round(float(model.prob(np.array(sig.features))[0]), 3)
            plus, minus = model.explain(np.array(sig.features))
            note = f"model ML: szansa zysku {sig.ml_prob * 100:.0f}%"
            if plus:
                note += " (pomaga: " + ", ".join(plus) + (("; szkodzi: " + ", ".join(minus)) if minus else "") + ")"
            elif minus:
                note += " (szkodzi: " + ", ".join(minus) + ")"
            sig.reasons.append(note)
            if model.use and sig.ml_prob < model.cut:
                skipped.append((sig.ticker, f"model ML: szansa {sig.ml_prob * 100:.0f}% < {model.cut * 100:.0f}%"))
                shadows.append((sig, "ml"))
                continue
            kept_ml.append(sig)
        signals = kept_ml
    if model is not None and model.use:  # najpierw największa szansa (przy równych - mocniejsza ocena)
        signals.sort(key=lambda x: (x.ml_prob or 0, abs(x.final_score)), reverse=True)
    else:
        signals.sort(key=lambda x: abs(x.final_score), reverse=True)
    # --- wielkość pozycji wg jakości sygnału (mocny = więcej, słabszy = mniej) ---
    for sig in signals:
        q_mult, why = riskguard.quality_multiplier(sig.final_score, cfg, sig.ml_prob, model)
        if q_mult != 1.0:
            rate = fx.get(sig.market, 1.0)
            sig.position_size, sig.risk_amount = risk.position_size(cfg.account_size, risk_pct * q_mult,
                                                                    sig.price * rate, sig.stop_loss * rate)
            sig.reasons.append(f"wielkość pozycji ×{q_mult:g} ({why})")
        sig.risk_mult = q_mult
        stop_pct = abs(sig.price - sig.stop_loss) / sig.price * 100 if sig.price else 0
        sig.reasons.append(f"koszt XTB ~{riskguard.cost_r(risk.cost_pct(cfg, sig.market, sig.ticker), stop_pct):.2f} R")
        sig.hold = hold.text(hold.estimate(cfg, sig.market, sig.direction, sig.final_score),
                             exit_params_max_hold(cfg))
        if earn.get(sig.ticker):
            n = events.days_to(earn[sig.ticker])
            if n is not None and 0 <= n <= 30:
                sig.reasons.append(f"wyniki kwartalne {earn[sig.ticker]} (za {n} dni) - przed nimi rozważ zamknięcie")
    by_ticker = {x.ticker: x for x in signals}
    sect: dict[str, str | None] = {}
    if cfg.max_per_sector and signals:
        try:
            sect = events.sectors(cfg, [x.ticker for x in signals[: cfg.max_signals]] + [t for t, _, _ in book.open])
        except Exception:  # noqa: BLE001
            log.exception("Sektory spółek")
    signals, full = riskguard.select(signals[: cfg.max_signals], book, cfg, sect)
    skipped += full
    shadows += [(by_ticker[t], "limit") for t, why in full if t in by_ticker and why != "już jest w portfelu"]
    note = riskguard.portfolio_line(book, len(signals), cfg, risk_pct)
    if brake_note:
        note += "\n" + brake_note
    # limit cieni z jednego powodu - najmocniejsze
    shadows.sort(key=lambda x: abs(x[0].score), reverse=True)
    per_code: dict[str, int] = {}
    kept = []
    for sig, code in shadows:
        per_code[code] = per_code.get(code, 0) + 1
        if per_code[code] <= cfg.shadows_per_code:
            kept.append((sig, code))
    return ScanResult(
        signals=signals,
        skipped=skipped,
        risk_note=note,
        shadows=kept,
        frames=frames,
        market_sentiment=market_sent,
        scanned=len(universe),
        passed_liquidity=liquid,
        global_headlines=[h.title for h in global_heads[:8]],
    )
