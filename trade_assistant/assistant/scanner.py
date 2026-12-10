"""Skaner: przegląda wszystkie spółki i wybiera te z najmocniejszymi sygnałami."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, journal, news, risk, riskguard, sentiment, verify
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


def _news_adjustment(sent: sentiment.Sentiment, weight: float) -> float:
    """Ile punktów dodać do oceny (znak: + sprzyja LONG, - sprzyja SHORT)."""
    return sent.score / 100 * sent.importance / 100 * weight


def evaluate_ticker(df: pd.DataFrame, bench_ret60: pd.Series | None, cfg: Settings) -> tuple[pd.Series, str | None] | None:
    """Ocena techniczna ostatniej świecy. Zwraca (wiersz, kierunek) lub None, gdy spółka odpada."""
    if len(df) < 220:
        return None
    d = score_frame(df, bench_ret60, cfg.ichimoku_score)
    last = d.iloc[-1]
    if last["Close"] < cfg.min_price or not (last["turnover20"] >= cfg.min_avg_turnover):
        return None
    if np.isnan(last["atr"]) or last["atr"] <= 0:
        return None
    direction = direction_from_score(last["score"], last["Close"], last["ema200"], cfg.signal_threshold, cfg.allow_short,
                                     int(last["regime"]) if cfg.trend_filter else None)
    return last, direction


def _load_book(cfg: Settings, today: str) -> riskguard.Book:
    try:
        if Path(cfg.journal_path).exists():
            return riskguard.Book.from_journal(journal.Journal(cfg.journal_path, cfg.journal_max_hold).entries, today)
    except Exception:  # noqa: BLE001 - uszkodzony dziennik nie może zatrzymać skanu
        log.exception("Strażnik ryzyka: nie udało się wczytać dziennika")
    return riskguard.Book()


def scan(cfg: Settings, frames: dict[str, pd.DataFrame] | None = None, analyst: sentiment.ClaudeAnalyst | None = None,
         book: riskguard.Book | None = None) -> ScanResult:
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

    candidates: list[tuple[str, str, pd.Series, str]] = []
    skipped: list[tuple[str, str]] = []
    liquid = 0
    for ticker, market in universe.items():
        df = frames.get(ticker)
        if df is None:
            continue
        res = evaluate_ticker(df, bench_ret.get(market), cfg)
        if res is None:
            continue
        liquid += 1
        last, direction = res
        if direction:
            why = riskguard.quality_reject(float(last["adx"]), float(last["atr"]), float(last["Close"]), direction, cfg,
                                           riskguard.market_allows(market_tr.get(market), direction))
            if why:
                skipped.append((ticker, why))
                continue
            candidates.append((ticker, market, last, direction))
    log.info("Przeskanowano %d spółek, %d płynnych, %d kandydatów, %d odrzuconych przez filtry jakości",
             len(universe), liquid, len(candidates), len(skipped))
    today = datetime.now().strftime("%Y-%m-%d")
    if book is None:
        book = _load_book(cfg, today)
    mult, brake_note = riskguard.risk_multiplier(book, cfg)
    risk_pct = cfg.risk_per_trade_pct * mult

    candidates.sort(key=lambda c: abs(c[2]["score"]), reverse=True)
    candidates = candidates[: cfg.max_signals * 2]

    # --- sytuacja na świecie (raz na skan) ---
    market_sent = sentiment.NEUTRAL
    global_heads: list[news.Headline] = []
    if cfg.use_news and candidates:
        global_heads = news.global_news(cfg.markets)
        # na sygnały wpływają tylko newsy potwierdzone (2+ wydawców) albo z agencji - bez plotek i Reddita
        market_sent = sentiment.analyze(analyst, verify.trusted_headlines(global_heads))
        log.info("Nastroje rynkowe: %+.0f (ważność %.0f) [%s]", market_sent.score, market_sent.importance, market_sent.source)

    signals: list[Signal] = []
    for ticker, market, last, direction in candidates:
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
                continue
            if tick_sent.score * s >= 30 and tick_sent.importance >= 40:
                reasons.append("newsy wspierają kierunek")
        if final * s < cfg.signal_threshold:
            skipped.append((ticker, "za słaby po uwzględnieniu newsów"))
            continue

        price = float(last["Close"])
        sl, tp = risk.levels(direction, price, float(last["atr"]), cfg.atr_stop_mult, cfg.reward_risk)
        # ryzyko liczone w PLN: cena w walucie spółki * kurs
        rate = fx.get(market, 1.0)
        qty, risk_amt = risk.position_size(cfg.account_size, risk_pct, price * rate, sl * rate)
        signals.append(
            Signal(
                ticker=ticker,
                market=market,
                direction=direction,
                score=round(float(last["score"]), 1),
                final_score=round(float(np.clip(final, -100, 100)), 1),
                price=round(price, 2),
                stop_loss=round(sl, 2),
                take_profit=round(tp, 2),
                atr=round(float(last["atr"]), 2),
                rsi=round(float(last["rsi"]), 1),
                adx=round(float(last["adx"]), 1),
                position_size=qty,
                risk_amount=risk_amt,
                date=str(last.name.date() if hasattr(last.name, "date") else last.name),
                reasons=reasons,
                news_score=tick_sent.score if tick_sent.source != "none" else None,
                news_summary=tick_sent.summary,
                headlines=[h.title for h in heads[:5]],
                regime=int(last["regime"]),
            )
        )

    signals.sort(key=lambda x: abs(x.final_score), reverse=True)
    signals, full = riskguard.select(signals[: cfg.max_signals], book, cfg)
    skipped += full
    note = riskguard.portfolio_line(book, len(signals), cfg, risk_pct)
    if brake_note:
        note += "\n" + brake_note
    return ScanResult(
        signals=signals,
        skipped=skipped,
        risk_note=note,
        market_sentiment=market_sent,
        scanned=len(universe),
        passed_liquidity=liquid,
        global_headlines=[h.title for h in global_heads[:8]],
    )
