"""Testy na danych syntetycznych (bez internetu)."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from assistant import backtest, indicators, notifier, risk, scanner, sentiment  # noqa: E402
from assistant.config import Settings  # noqa: E402
from assistant.news import Headline  # noqa: E402
from assistant.signals import score_frame  # noqa: E402


def make_df(drift: float, n: int = 400, seed: int = 0, vol: float = 0.01, start: float = 100.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rets = drift + rng.normal(0, vol, n)
    close = start * np.exp(np.cumsum(rets))
    open_ = close * (1 - rng.normal(0, vol / 3, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, vol / 2, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, vol / 2, n)))
    volume = rng.integers(1_000_000, 2_000_000, n).astype(float)
    idx = pd.bdate_range("2024-01-01", periods=n)
    return pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume}, index=idx)


def with_breakout(df: pd.DataFrame, direction: int, bars: int = 3) -> pd.DataFrame:
    """Dokleja kilka mocnych świec z dużym wolumenem (wybicie) na końcu historii."""
    rows, last = [], df["Close"].iloc[-1]
    idx = pd.bdate_range(df.index[-1] + pd.Timedelta(days=1), periods=bars)
    for _ in range(bars):
        o = last
        c = o * (1 + direction * 0.03)
        rows.append({"Open": o, "High": max(o, c) * 1.002, "Low": min(o, c) * 0.998, "Close": c, "Volume": 6_000_000.0})
        last = c
    return pd.concat([df, pd.DataFrame(rows, index=idx)])


def cfg(**kw) -> Settings:
    s = Settings()
    s.use_news = False
    s.markets = ["us"]
    s.extra_tickers = []
    s.journal_path = "/nonexistent/dziennik.csv"  # testy nie czytają prawdziwego dziennika
    s.output_dir = tempfile.mkdtemp(prefix="ct_test_")  # i nie piszą do prawdziwego output/
    s.market_filter = False  # filtr rynku ma osobne testy (test_riskguard.py)
    s.learning = False  # sito ma osobne testy (test_learning.py)
    s.ml = False  # model ML ma osobne testy (test_ml.py)
    for k, v in kw.items():
        setattr(s, k, v)
    return s


def test_rsi_bounds():
    r = indicators.rsi(make_df(0.001)["Close"]).dropna()
    assert ((r >= 0) & (r <= 100)).all()
    assert indicators.rsi(pd.Series(np.arange(1, 50, dtype=float))).iloc[-1] == 100


def test_uptrend_scores_long_downtrend_scores_short():
    up = score_frame(make_df(0.004))
    down = score_frame(make_df(-0.004))
    assert up["score"].iloc[-60:].mean() > 40
    assert down["score"].iloc[-60:].mean() < -40
    assert score_frame(with_breakout(make_df(0.004, seed=1), 1))["score"].iloc[-1] >= 80
    assert up["score"].iloc[:200].isna().all()  # brak oceny bez historii EMA200


def test_risk_levels_and_size():
    sl, tp = risk.levels("LONG", 100, 2, 1.5, 2)
    assert (sl, tp) == (97, 106)
    sl, tp = risk.levels("SHORT", 100, 2, 1.5, 2)
    assert (sl, tp) == (103, 94)
    qty, amt = risk.position_size(10_000, 1, 100, 97)
    assert qty == 33.33 and amt == pytest.approx(99.99)
    qty, _ = risk.position_size(10_000, 5, 100, 99.9)  # bardzo ciasny SL -> limit 100% kapitału
    assert qty == 100


def test_scan_finds_long_and_short(monkeypatch):
    frames = {"UPCO": with_breakout(make_df(0.004, seed=1), 1), "DNCO": with_breakout(make_df(-0.004, seed=2), -1), "FLAT": make_df(0.0, seed=3, vol=0.002),
              "SPY": make_df(0.0005, seed=4)}
    monkeypatch.setattr(scanner, "build_universe", lambda m, e: {"UPCO": "us", "DNCO": "us", "FLAT": "us"})
    res = scanner.scan(cfg(min_avg_turnover=0), frames=frames)
    dirs = {s.ticker: s.direction for s in res.signals}
    assert dirs.get("UPCO") == "LONG"
    assert dirs.get("DNCO") == "SHORT"
    assert "FLAT" not in dirs
    for s in res.signals:
        if s.direction == "LONG":
            assert s.stop_loss < s.price < s.take_profit
        else:
            assert s.take_profit < s.price < s.stop_loss
    text = notifier.format_report(res)
    assert "LONG UPCO" in text and "SHORT DNCO" in text


def test_short_disabled(monkeypatch):
    frames = {"DNCO": with_breakout(make_df(-0.004, seed=2), -1)}
    monkeypatch.setattr(scanner, "build_universe", lambda m, e: {"DNCO": "us"})
    res = scanner.scan(cfg(min_avg_turnover=0, allow_short=False), frames=frames)
    assert res.signals == []


def test_liquidity_filter(monkeypatch):
    frames = {"UPCO": with_breakout(make_df(0.004, seed=1), 1)}
    monkeypatch.setattr(scanner, "build_universe", lambda m, e: {"UPCO": "us"})
    res = scanner.scan(cfg(min_avg_turnover=1e12), frames=frames)
    assert res.passed_liquidity == 0 and res.signals == []


def test_strong_negative_news_blocks_long(monkeypatch):
    frames = {"UPCO": with_breakout(make_df(0.004, seed=1), 1)}
    monkeypatch.setattr(scanner, "build_universe", lambda m, e: {"UPCO": "us"})
    monkeypatch.setattr(scanner.news, "global_news", lambda m: [])
    monkeypatch.setattr(scanner.sentiment, "analyze",
                        lambda a, h, **k: sentiment.Sentiment(-90, 90, "fraud probe", "claude") if h else sentiment.NEUTRAL)
    # agencja (Reuters) -> news wiarygodny -> blokuje LONG
    monkeypatch.setattr(scanner.news, "ticker_news", lambda *a, **k: [Headline("UPCO fraud probe", "Reuters", 0)])
    assert scanner.scan(cfg(min_avg_turnover=0, use_news=True), frames=frames).signals == []


def test_unconfirmed_news_does_not_block(monkeypatch):
    frames = {"UPCO": with_breakout(make_df(0.004, seed=1), 1)}
    monkeypatch.setattr(scanner, "build_universe", lambda m, e: {"UPCO": "us"})
    monkeypatch.setattr(scanner.news, "global_news", lambda m: [])
    monkeypatch.setattr(scanner.sentiment, "analyze",
                        lambda a, h, **k: sentiment.Sentiment(-90, 90, "fraud probe", "claude") if h else sentiment.NEUTRAL)
    # jedno nieznane źródło + Reddit = niepotwierdzone -> sygnał zostaje
    monkeypatch.setattr(scanner.news, "ticker_news", lambda *a, **k: [
        Headline("UPCO hit by massive fraud probe", "randomblog.xyz", 0),
        Headline("[r/wallstreetbets] UPCO fraud probe incoming", "Reddit", 0)])
    assert [s.ticker for s in scanner.scan(cfg(min_avg_turnover=0, use_news=True), frames=frames).signals] == ["UPCO"]


def test_lexicon_sentiment():
    import time
    pos = sentiment.lexicon_sentiment([Headline("Apple beats estimates, shares surge to record", "y", time.time())])
    neg = sentiment.lexicon_sentiment([Headline("Company faces fraud probe, shares plunge", "y", time.time())])
    assert pos.score > 0 > neg.score
    assert sentiment.lexicon_sentiment([]).source == "none"


def test_backtest_runs_and_profits_on_trend():
    trades = backtest.backtest_ticker("UPCO", make_df(0.003, n=800, seed=5), cfg(min_avg_turnover=0))
    stats = backtest.summarize(trades)
    assert stats["transakcje"] > 0
    assert stats["sredni_R"] > 0
    assert backtest.summarize([]) == {"transakcje": 0}


def test_html_report_escapes(monkeypatch, tmp_path):
    frames = {"UPCO": with_breakout(make_df(0.004, seed=1), 1)}
    monkeypatch.setattr(scanner, "build_universe", lambda m, e: {"UPCO": "us"})
    res = scanner.scan(cfg(min_avg_turnover=0), frames=frames)
    res.signals[0].news_summary = "<script>alert(1)</script>"
    paths = notifier.save(res, str(tmp_path))
    html = paths["html"].read_text()
    assert "<script>" not in html and "UPCO" in html
    assert paths["json"].exists() and paths["csv"].exists()
