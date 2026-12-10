"""Testy rozmowy z botem w Telegramie (bez internetu)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from assistant import telegram_bot as tb  # noqa: E402
from assistant.config import Settings  # noqa: E402
from test_assistant import make_df, with_breakout  # noqa: E402


def cfg(tmp_path) -> Settings:
    s = Settings()
    s.use_news = False
    s.output_dir = str(tmp_path)
    s.telegram_token = "TEST"
    s.telegram_chat_id = "111"
    return s


def test_parse_tickers_names_and_noise():
    assert tb.parse_tickers("orlen", strict=True) == ["PKN.WA"]
    assert tb.parse_tickers("co sądzisz o orlen?", strict=True) == ["PKN.WA"]
    assert tb.parse_tickers("cd projekt i rheinmetall", strict=True) == ["CDR.WA", "RHM.DE"]
    assert tb.parse_tickers("AAPL, pkn sap.de", strict=True) == ["AAPL", "PKN.WA", "SAP.DE"]
    assert tb.parse_tickers("jak tam rynek", strict=True) == []
    assert tb.parse_tickers("a b c d e f g") == ["A", "B", "C", "D", "E"]  # limit 5


def test_analyze_ticker_long_signal(tmp_path):
    c = cfg(tmp_path)
    frames = {"NVDA": with_breakout(make_df(0.004, seed=1), 1), "SPY": make_df(0.0005, seed=4)}
    text = tb.analyze_ticker("NVDA", c, None, frames)
    assert "sygnał LONG" in text and "SL" in text and "TP" in text


def test_analyze_ticker_unknown_and_short_history(tmp_path):
    c = cfg(tmp_path)
    assert "nie znalazłem" in tb.analyze_ticker("XXXX", c, None, {})
    assert "za krótka" in tb.analyze_ticker("NEW", c, None, {"NEW": make_df(0.001, n=100)})


def test_handle_routes_commands(tmp_path, monkeypatch):
    c = cfg(tmp_path)
    out = []
    monkeypatch.setattr(tb, "analyze_ticker", lambda t, *a, **k: f"ANALIZA {t}")
    monkeypatch.setattr(tb, "scan_market", lambda m, *a: f"SKAN {m}")
    tb.handle("/analiza nvidia PKN.WA", c, None, out.append)
    assert "ANALIZA NVDA" in out and "ANALIZA PKN.WA" in out
    out.clear()
    tb.handle("orlen", c, None, out.append)
    assert "ANALIZA PKN.WA" in out
    out.clear()
    tb.handle("/rynek pl", c, None, out.append)
    assert out[-1] == "SKAN pl"
    out.clear()
    tb.handle("/rynek mars", c, None, out.append)
    assert "Podaj rynek" in out[0]
    out.clear()
    tb.handle("dzień dobry", c, None, out.append)
    assert "Nie rozpoznałem" in out[0]
    out.clear()
    tb.handle("/pomoc", c, None, out.append)
    assert "/analiza" in out[0]


def test_poll_only_own_chat_and_fresh_messages(tmp_path, monkeypatch):
    c = cfg(tmp_path)
    bot = tb.TelegramBot(c)
    now = int(time.time())
    updates = {"result": [
        {"update_id": 10, "message": {"chat": {"id": 111}, "date": now, "text": "/pomoc"}},
        {"update_id": 11, "message": {"chat": {"id": 999}, "date": now, "text": "/rynek us"}},  # obcy czat
        {"update_id": 12, "message": {"chat": {"id": 111}, "date": now - 10 * 3600, "text": "/rynek us"}},  # stara
    ]}
    calls = []
    monkeypatch.setattr(bot, "_call", lambda method, **kw: calls.append(kw) or updates)
    handled = []
    monkeypatch.setattr(tb, "handle", lambda text, *a: handled.append(text))
    assert bot.poll() == 1 and handled == ["/pomoc"]
    assert bot._offset() == 13  # kolejne wywołanie nie pobierze tych samych wiadomości
    assert calls[0]["offset"] == 0 and calls[0]["timeout"] == 0


def test_update_now(monkeypatch):
    import update
    from assistant import telegram_bot as tb
    from assistant.config import Settings
    out, calls = [], []
    monkeypatch.setattr(tb, "RESTART_FOR_UPDATE", lambda sha: calls.append(sha))
    monkeypatch.setattr(update, "update_available", lambda: None)
    tb.handle("/aktualizuj", Settings(), None, out.append)
    assert "najnowszą" in out[-1] and not calls
    monkeypatch.setattr(update, "update_available", lambda: "abcdef1234")
    tb.handle("aktualizuj", Settings(), None, out.append)
    assert calls == ["abcdef1234"] and "abcdef1" in out[-1]
