"""Testy dziennika wyników (bez internetu)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from assistant import journal  # noqa: E402
from assistant.signals import Signal  # noqa: E402


def sig(ticker="AAA", direction="LONG", date="2026-12-01", price=100.0, sl=95.0, tp=110.0, market="us") -> Signal:
    return Signal(ticker, market, direction, 70, 72, price, sl, tp, 3.3, 60, 30, 1, 100, date)


def bars(rows, start="2026-12-01"):
    """rows: lista (open, high, low, close); pierwsza świeca = dzień sygnału."""
    idx = pd.bdate_range(start, periods=len(rows))
    return pd.DataFrame(rows, columns=["Open", "High", "Low", "Close"], index=idx).assign(Volume=1e6)


def test_long_hits_take_profit(tmp_path):
    j = journal.Journal(tmp_path / "d.csv")
    j.add_signals([sig()])
    df = bars([(99, 101, 98, 100), (101, 103, 100, 102), (102, 111, 101, 110)])
    closed = j.update({"AAA": df})
    e = closed[0]
    assert (e.status, e.entry_price, e.exit_price, e.sessions) == ("TP", 101, 110, 2)
    assert e.r_multiple == pytest.approx((9 - 101 * 0.002) / 5, abs=0.01)


def test_short_hits_stop_and_same_bar_counts_as_loss(tmp_path):
    j = journal.Journal(tmp_path / "d.csv")
    j.add_signals([sig(direction="SHORT", sl=105, tp=90)])
    df = bars([(100, 101, 99, 100), (100, 106, 89, 95)])  # w jednej świecy i SL, i TP
    e = j.update({"AAA": df})[0]
    assert e.status == "SL" and e.exit_price == 105 and e.r_multiple < -0.9


def test_gap_through_stop_fills_at_open(tmp_path):
    j = journal.Journal(tmp_path / "d.csv")
    j.add_signals([sig()])
    df = bars([(100, 100, 100, 100), (101, 102, 100, 101), (92, 93, 90, 91)])  # luka poniżej SL 95
    e = j.update({"AAA": df})[0]
    assert e.status == "SL" and e.exit_price == 92


def test_pending_then_open_then_time_exit(tmp_path):
    j = journal.Journal(tmp_path / "d.csv", max_hold=3)
    j.add_signals([sig()])
    assert j.update({"AAA": bars([(100, 101, 99, 100)])}) == []
    assert j.entries[0].status == "OCZEKUJE"
    assert j.update({"AAA": bars([(100, 101, 99, 100), (100, 102, 99, 101)])}) == []
    assert j.entries[0].status == "OTWARTA" and j.entries[0].unrealized_r() == pytest.approx(0.2)
    df = bars([(100, 101, 99, 100), (100, 102, 99, 101), (101, 103, 100, 102), (102, 104, 101, 103), (103, 104, 102, 104)])
    e = j.update({"AAA": df})[0]
    assert e.status == "CZAS" and e.exit_price == 103 and e.sessions == 3


def test_no_duplicates_while_open_and_persistence(tmp_path):
    path = tmp_path / "d.csv"
    j = journal.Journal(path)
    assert len(j.add_signals([sig(), sig(date="2026-12-02"), sig(ticker="BBB")])) == 2
    j.save()
    j2 = journal.Journal(path)
    assert [e.ticker for e in j2.entries] == ["AAA", "BBB"] and j2.entries[0].entry_date == ""
    assert j2.add_signals([sig()]) == []


def test_stats_and_summary(tmp_path):
    j = journal.Journal(tmp_path / "d.csv")
    j.add_signals([sig("AAA"), sig("BBB", direction="SHORT", sl=105, tp=90, market="pl")])
    j.update({
        "AAA": bars([(99, 101, 98, 100), (101, 111, 100, 110)]),
        "BBB": bars([(100, 101, 99, 100), (100, 106, 99, 104)]),
    })
    st = j.stats()
    assert st["zamkniete"] == 2 and st["win_rate"] == 50.0
    assert set(st["wg_kierunku"]) == {"LONG", "SHORT"} and set(st["wg_rynku"]) == {"us", "pl"}
    text = journal.format_summary(j, 10_000, 1)
    assert "trafność 50.0%" in text and "PLN" in text
    assert "✅ TP" in journal.format_closed([e for e in j.entries if e.status == "TP"])


def test_empty_summary(tmp_path):
    assert "Brak jeszcze" in journal.format_summary(journal.Journal(tmp_path / "x.csv"), 10_000, 1)


def test_fetch_remote_journal(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import requests

    good = "id,signal_date,ticker\nx,2026-12-01,AAA\n"
    monkeypatch.setattr(requests, "get", lambda url, timeout: SimpleNamespace(text=good, raise_for_status=lambda: None))
    assert journal.fetch_remote("https://example/d.csv", tmp_path / "d.csv")
    assert (tmp_path / "d.csv").read_text() == good
    monkeypatch.setattr(requests, "get", lambda url, timeout: SimpleNamespace(text="404: Not Found", raise_for_status=lambda: None))
    assert not journal.fetch_remote("https://example/d.csv", tmp_path / "e.csv")
    assert not journal.fetch_remote("", tmp_path / "f.csv")


def test_active_signals_from_journal_url(tmp_path):
    from assistant import news_watch

    j = journal.Journal(tmp_path / "d.csv")
    j.add_signals([sig("AAA"), sig("BBB", direction="SHORT", sl=105, tp=90)])
    j.save()
    assert news_watch.active_signals(str(tmp_path), str(tmp_path / "d.csv")) == {"AAA": "LONG", "BBB": "SHORT"}
