"""Strażnik ryzyka: filtry jakości, filtr rynku, limity portfela i hamulec po stratach."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from assistant import riskguard, scanner  # noqa: E402
from assistant.journal import Entry  # noqa: E402
from test_assistant import cfg, make_df, with_breakout  # noqa: E402


class S:  # minimalny sygnał
    def __init__(self, ticker, market="us", direction="LONG"):
        self.ticker, self.market, self.direction = ticker, market, direction


def test_quality_filters():
    c = cfg()
    assert riskguard.quality_reject(30, 2, 100, "LONG", c) is None
    assert "ADX" in riskguard.quality_reject(15, 2, 100, "LONG", c)
    assert "zmienność" in riskguard.quality_reject(30, 8, 100, "LONG", c)  # stop 12% > 8%
    c.market_filter = True
    assert "bessie" in riskguard.quality_reject(30, 2, 100, "LONG", c, market_ok=False)
    assert "hossie" in riskguard.quality_reject(30, 2, 100, "SHORT", c, market_ok=False)


def test_market_trend():
    up = riskguard.market_trend(make_df(0.003, seed=1)["Close"])
    down = riskguard.market_trend(make_df(-0.003, seed=2)["Close"])
    assert up["long_ok"].iloc[-1] and not up["short_ok"].iloc[-1]
    assert not down["long_ok"].iloc[-1] and down["short_ok"].iloc[-1]
    assert riskguard.market_allows(None, "LONG")


def test_portfolio_limits():
    c = cfg(max_open_positions=4, max_new_per_day=3, max_per_market=2, max_same_direction=3)
    book = riskguard.Book(open=[("AAA", "us", "LONG")])
    sigs = [S("AAA"), S("BBB"), S("CCC"), S("DDD", "pl"), S("EEE", "pl", "SHORT"), S("FFF", "de")]
    taken, skipped = riskguard.select(sigs, book, c)
    assert [s.ticker for s in taken] == ["BBB", "DDD", "EEE"]
    why = dict(skipped)
    assert why["AAA"] == "już jest w portfelu"
    assert "na tym rynku" in why["CCC"]
    assert "pełny" in why["FFF"]


def test_daily_limit_and_direction():
    c = cfg(max_open_positions=10, max_new_per_day=2, max_per_market=10, max_same_direction=10)
    taken, skipped = riskguard.select([S("A"), S("B"), S("C")], riskguard.Book(opened_today=1), c)
    assert [s.ticker for s in taken] == ["A"] and "dziennie" in dict(skipped)["B"]
    c = cfg(max_open_positions=10, max_new_per_day=10, max_per_market=10, max_same_direction=1)
    taken, _ = riskguard.select([S("A"), S("B"), S("C", direction="SHORT")], riskguard.Book(), c)
    assert [s.ticker for s in taken] == ["A", "C"]


def test_risk_brake():
    c = cfg()
    assert riskguard.risk_multiplier(riskguard.Book(recent_r=[2, -1, -1, -1]), c)[0] == 0.5
    assert riskguard.risk_multiplier(riskguard.Book(recent_r=[2, -1, 2, -1]), c)[0] == 1.0
    assert riskguard.risk_multiplier(riskguard.Book(recent_r=[-1, -1, 1, -1, -1, 0.5, -1]), c)[0] == 0.5  # suma -3.5 R
    c.risk_brake = False
    assert riskguard.risk_multiplier(riskguard.Book(recent_r=[-1, -1, -1]), c)[0] == 1.0


def test_book_from_journal():
    e1 = Entry("1", "2026-12-10", "AAA", "us", "LONG", 100, 97, 106, 70)
    e2 = Entry("2", "2026-12-01", "BBB", "pl", "SHORT", 50, 52, 46, -70, status="SL", exit_date="2026-12-05", r_multiple=-1.0)
    b = riskguard.Book.from_journal([e1, e2], "2026-12-10")
    assert b.open == [("AAA", "us", "LONG")] and b.opened_today == 1 and b.recent_r == [-1.0]


def test_scan_applies_guard(monkeypatch):
    frames = {"UPCO": with_breakout(make_df(0.004, seed=1), 1), "UP2": with_breakout(make_df(0.004, seed=5), 1),
              "SPY": make_df(0.003, seed=4)}
    monkeypatch.setattr(scanner, "build_universe", lambda m, e: {"UPCO": "us", "UP2": "us"})
    res = scanner.scan(cfg(min_avg_turnover=0, max_new_per_day=1), frames=frames, book=riskguard.Book())
    assert len(res.signals) == 1
    assert any("dziennie" in why for _, why in res.skipped)
    assert "Portfel: 1/" in res.risk_note
    # hamulec: połowa ryzyka => mniejsza pozycja
    half = scanner.scan(cfg(min_avg_turnover=0, max_new_per_day=1), frames=frames,
                        book=riskguard.Book(recent_r=[-1, -1, -1]))
    assert half.signals[0].risk_amount < res.signals[0].risk_amount * 0.6
    assert "hamulec" in half.risk_note
