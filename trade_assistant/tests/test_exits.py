"""Wyjście z pozycji: stały TP, trailing stop, wyjście przy zepsutej tezie (backtest i dziennik)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from assistant import backtest  # noqa: E402
from assistant.journal import Entry, Journal  # noqa: E402
from test_assistant import cfg, make_df  # noqa: E402


def path(closes, spread=0.5):
    c = np.asarray(closes, dtype=float)
    o = np.r_[c[0], c[:-1]]
    return o, np.maximum(o, c) + spread, np.minimum(o, c) - spread, c


def test_fixed_tp_and_sl():
    o, h, l, c = path([100, 100, 101, 103, 106, 108])
    price, reason, j, _ = backtest.exit_path(o, h, l, c, 1, 1, 100, 97, 106, 3, 20)
    assert reason == "TP" and price == 106
    o, h, l, c = path([100, 100, 98, 96])
    price, reason, _, _ = backtest.exit_path(o, h, l, c, 1, 1, 100, 97, 106, 3, 20)
    assert reason == "SL" and price == 97


def test_trailing_lets_profit_run_and_locks_it():
    closes = [100, 100] + list(np.linspace(101, 130, 30)) + [129, 125, 120, 115]
    o, h, l, c = path(closes)
    atr = np.full(len(c), 2.0)
    price, reason, j, stop = backtest.exit_path(o, h, l, c, 1, 1, 100, 97, None, 3, 60, atr=atr, trail_atr=3.0)
    assert reason == "TRAIL"
    assert price > 120  # zysk ok. +8R, a nie stałe +2R
    fixed, _, _, _ = backtest.exit_path(o, h, l, c, 1, 1, 100, 97, 106, 3, 60)
    assert price > fixed


def test_trailing_breakeven_after_1r():
    closes = [100, 100, 102, 104, 103.5, 101, 99]  # +1R (103) osiągnięte, potem powrót
    o, h, l, c = path(closes, spread=0.2)
    atr = np.full(len(c), 3.0)  # 3*ATR = 9 -> sam trailing byłby daleko; działa próg wejścia
    price, reason, _, stop = backtest.exit_path(o, h, l, c, 1, 1, 100, 97, None, 3, 60, atr=atr, trail_atr=3.0)
    assert reason == "TRAIL" and stop == 100 and price >= 99


def test_short_trailing_mirror():
    closes = [100, 100] + list(np.linspace(99, 80, 20)) + [82, 86, 90]
    o, h, l, c = path(closes)
    atr = np.full(len(c), 1.5)
    price, reason, _, stop = backtest.exit_path(o, h, l, c, 1, -1, 100, 103, None, 3, 60, atr=atr, trail_atr=3.0)
    assert reason == "TRAIL" and price < 90


def test_thesis_exit_next_open():
    o, h, l, c = path([100, 100, 101, 100.5, 100.2, 99.8])
    regime = np.array([1, 1, 1, -1, -1, -1], dtype=float)
    price, reason, j, _ = backtest.exit_path(o, h, l, c, 1, 1, 100, 97, 106, 3, 20, regime=regime, thesis=True)
    assert reason == "TEZA" and j == 4 and price == o[4]
    # odwrócenie na ostatniej świecy: pozycja otwarta, polecenie zamknięcia jutro
    price, reason, _, _ = backtest.exit_path(o[:4], h[:4], l[:4], c[:4], 1, 1, 100, 97, 106, 3, 20,
                                             regime=regime[:4], thesis=True)
    assert price is None and reason == "TEZA_JUTRO"


def test_simulate_exit_fixed_unchanged():
    o, h, l, c = path([100, 100, 101, 103, 106, 108])
    price, reason, j, r, pct = backtest.simulate_exit(o, h, l, c, 0, 1, 3, 2, 20, 0.0)
    assert reason == "TP" and np.isclose(r, 2.0)


def test_journal_trailing_and_actions(tmp_path):
    import main
    from assistant import learning

    idx = pd.bdate_range("2026-01-02", periods=260)
    closes = np.r_[np.linspace(80, 100, 230), np.linspace(101, 125, 30)]
    df = pd.DataFrame({"Open": closes, "High": closes + 0.5, "Low": closes - 0.5, "Close": closes,
                       "Volume": 1e6}, index=idx)
    sig_date = str(idx[229].date())
    e = Entry(f"{sig_date}:AAA:LONG", sig_date, "AAA", "us", "LONG", 100, 97, 106, 70)
    j = Journal(tmp_path / "d.csv", exit_mode="trail", trail_atr=3.0)
    j.entries.append(e)
    before = {e.id: (e.stop_loss, "")}
    closed = j.update({"AAA": df})
    assert not closed and e.status == "OTWARTA" and e.current_stop > 110
    eff = cfg(exit_mode="trail")
    acts = main.position_actions(j, before, eff)
    assert acts and "przesuń Stop Loss" in acts[0]
    j.save()
    assert Journal(tmp_path / "d.csv").entries[0].current_stop == e.current_stop
    assert learning  # import ok


def test_compare_has_exit_variants():
    frames = {"UP": make_df(0.002, n=500, seed=1), "SPY": make_df(0.0005, n=500, seed=4)}
    c = cfg(min_avg_turnover=0)
    res = backtest.compare_variants(frames, {"UP": "us"}, {"us": "SPY"}, c, names=list(backtest.EXIT_VARIANTS))
    assert set(res) == {"Obecna strategia", *backtest.EXIT_VARIANTS}
    chosen, note = backtest.choose_exit(frames, {"UP": "us"}, {"us": "SPY"}, c)
    assert chosen is None or set(chosen) == {"exit_mode", "thesis_exit"}
    assert note


def test_stop_on_profit_after_trigger():
    # LONG 100, SL 97 (ryzyko 3), TP 106; po +1R (103) stop idzie na 100 + 0.1R = 100.3, potem cena wraca
    o, h, l, c = path([100, 100, 101, 103.5, 102, 99, 96], spread=0.2)
    price, reason, _, stop = backtest.exit_path(o, h, l, c, 1, 1, 100, 97, 106, 3, 20, be_at=1.0, be_lock=0.1)
    assert reason == "BE" and price == stop and stop > 100
    # bez reguły ta sama ścieżka kończy się pełną stratą
    assert backtest.exit_path(o, h, l, c, 1, 1, 100, 97, 106, 3, 20)[1] == "SL"
    # SHORT lustrzanie
    o, h, l, c = path([100, 100, 99, 96.5, 98, 101, 104], spread=0.2)
    price, reason, _, stop = backtest.exit_path(o, h, l, c, 1, -1, 100, 103, 94, 3, 20, be_at=1.0, be_lock=0.1)
    assert reason == "BE" and stop < 100


def test_simulate_exit_stop_on_profit_is_net_positive():
    o, h, l, c = path([100, 100, 101, 103.5, 102, 99, 96], spread=0.2)
    _, reason, _, r, _ = backtest.simulate_exit(o, h, l, c, 0, 1, 3.0, 2.0, 20, 1.2, be_at=1.0, be_lock=0.1)
    assert reason == "BE" and r > 0  # koszt 1,2% (0,4R) pokryty


def test_journal_stop_on_profit_and_action(tmp_path):
    import main

    idx = pd.bdate_range("2026-01-02", periods=234)
    closes = np.r_[np.linspace(80, 100, 230), [101, 103.5, 104.5, 102.5]]
    df = pd.DataFrame({"Open": closes, "High": closes + 0.2, "Low": closes - 0.2, "Close": closes,
                       "Volume": 1e6}, index=idx)
    sig_date = str(idx[229].date())
    e = Entry(f"{sig_date}:AAA:LONG", sig_date, "AAA", "pl", "LONG", 100, 97, 106, 70)
    j = Journal(tmp_path / "d.csv", be_at=1.0, be_lock=0.1, costs={"pl": 0.2})
    j.entries.append(e)
    before = {e.id: (e.stop_loss, "")}
    j.update({"AAA": df})
    assert e.status == "OTWARTA" and e.current_stop > e.entry_price
    acts = main.position_actions(j, before, cfg(be_trigger_r=1.0))
    assert acts and "stop na zysku" in acts[0]
