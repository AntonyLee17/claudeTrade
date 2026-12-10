"""Ceny na żywo (Finnhub): wiadomości websocket, subskrypcje, alarmy SL/TP, panel."""
from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from assistant import dashboard, live  # noqa: E402
from assistant.config import Settings  # noqa: E402


class FakeWS:
    def __init__(self):
        self.sent = []

    def send(self, s):
        self.sent.append(json.loads(s))


def test_is_us():
    assert live.is_us("NVDA") and live.is_us("BRK-B")
    assert not live.is_us("PKN.WA") and not live.is_us("SAP.DE") and not live.is_us("^GSPC") and not live.is_us("EURPLN=X")


def test_messages_and_subscriptions():
    f = live.LiveFeed("klucz")
    f.on_message(json.dumps({"type": "trade", "data": [
        {"s": "NVDA", "p": 100.0, "t": time.time() * 1000 - 2000},
        {"s": "NVDA", "p": 101.5, "t": time.time() * 1000}]}))
    f.on_message("śmieci")
    f.on_message(json.dumps({"type": "ping"}))
    assert f.get("NVDA")[0] == 101.5
    assert f.get("AAPL") is None
    f._ws, f.connected = FakeWS(), True
    f.watch(["NVDA", "AAPL", "PKN.WA", "^GSPC"])
    assert sorted(m["symbol"] for m in f._ws.sent) == ["AAPL", "NVDA"]
    f._ws.sent.clear()
    f.watch(["NVDA"])
    assert f._ws.sent == [{"type": "unsubscribe", "symbol": "AAPL"}]


def test_alerts_once_per_level(tmp_path):
    sent = []
    a = live.Alerts(sent.append, tmp_path / "alarmy.json")
    a.set_positions([{"id": "1", "ticker": "NVDA", "direction": "LONG", "sl": 90.0, "tp": 120.0},
                     {"id": "2", "ticker": "TSLA", "direction": "SHORT", "sl": 210.0, "tp": 180.0}])
    a.check("NVDA", 100)
    assert sent == []
    a.check("NVDA", 89.9)
    a.check("NVDA", 89.5)
    assert len(sent) == 1 and "Stop Loss" in sent[0]
    a.check("TSLA", 179)
    assert len(sent) == 2 and "Take Profit" in sent[1]
    again = live.Alerts(sent.append, tmp_path / "alarmy.json")  # po restarcie bota bez powtórki
    again.set_positions([{"id": "1", "ticker": "NVDA", "direction": "LONG", "sl": 90.0, "tp": 120.0}])
    again.check("NVDA", 80)
    assert len(sent) == 2
    again.set_positions([{"id": "1", "ticker": "NVDA", "direction": "LONG", "sl": 95.0, "tp": 120.0}])  # SL przesunięty
    again.check("NVDA", 94)
    assert len(sent) == 3


def test_panel_uses_live_price(tmp_path, monkeypatch):
    f = live.LiveFeed("klucz")
    f.on_message(json.dumps({"type": "trade", "data": [{"s": "NVDA", "p": 110.0, "t": time.time() * 1000}]}))
    f.connected = True
    c = Settings()
    c.output_dir, c.journal_path = str(tmp_path), str(tmp_path / "dziennik.csv")
    (tmp_path / "signals.json").write_text(json.dumps({"timestamp": "t", "scanned": 5, "signals": [
        {"ticker": "NVDA", "market": "us", "direction": "LONG", "final_score": 70, "price": 100, "stop_loss": 90,
         "take_profit": 120, "position_size": 1, "risk_amount": 100, "reasons": [], "news_summary": "", "rsi": 60}]}))
    monkeypatch.setattr(dashboard.App, "price_loop", lambda self: None)
    server = dashboard.start(c, None, port=8794, live=f)
    try:
        req = urllib.request.Request("http://127.0.0.1:8794/api/state", headers={"X-ClaudeTrade": "1"})
        st = json.loads(urllib.request.urlopen(req, timeout=5).read())
        sig = st["scan"]["signals"][0]
        assert sig["live"] == 110.0 and sig["rt"] is True and sig["progress"] == 50
        assert st["status"]["live"] == "na żywo (USA, waluty)"
        req = urllib.request.Request("http://127.0.0.1:8794/api/prices?t=NVDA,PKN.WA", headers={"X-ClaudeTrade": "1"})
        assert json.loads(urllib.request.urlopen(req, timeout=5).read()) == {"NVDA": {"price": 110.0, "change_pct": None}}
    finally:
        server.shutdown()


def test_fx_live():
    f = live.LiveFeed("klucz")
    f._ws, f.connected = FakeWS(), True
    f.watch(["USDPLN=X", "EURPLN=X", "WIG20.WA", "SPY"])
    assert sorted(m["symbol"] for m in f._ws.sent) == ["OANDA:EUR_PLN", "OANDA:USD_PLN", "SPY"]
    f.on_message(json.dumps({"type": "trade", "data": [{"s": "OANDA:USD_PLN", "p": 3.6123, "t": time.time() * 1000}]}))
    assert f.get("USDPLN=X")[0] == 3.6123
    p = dashboard.Prices(f)
    p.prev["USDPLN=X"] = 3.6
    v = p.get("USDPLN=X")
    assert v["rt"] and round(v["change_pct"], 3) == round((3.6123 / 3.6 - 1) * 100, 3)
