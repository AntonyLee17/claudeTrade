"""Panel na komputerze: API stanu, ochrona przed obcymi stronami."""
from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from assistant import dashboard  # noqa: E402
from assistant.config import Settings  # noqa: E402


def test_progress():
    assert dashboard._progress("LONG", 100, 90, 120, 110) == 50
    assert dashboard._progress("LONG", 100, 90, 120, 95) == -50
    assert dashboard._progress("SHORT", 100, 110, 80, 90) == 50
    assert dashboard._progress("LONG", 100, 90, 120, None) is None


def test_server_state_and_forbidden(tmp_path, monkeypatch):
    c = Settings()
    c.output_dir = str(tmp_path)
    c.journal_path = str(tmp_path / "dziennik.csv")
    (tmp_path / "signals.json").write_text(json.dumps({"timestamp": "t", "scanned": 5, "signals": [
        {"ticker": "NVDA", "market": "us", "direction": "LONG", "final_score": 70, "price": 100, "stop_loss": 90,
         "take_profit": 120, "position_size": 1, "risk_amount": 100, "reasons": [], "news_summary": "", "rsi": 60}]}))
    (tmp_path / "news_feed.json").write_text(json.dumps([{"id": "1", "title": "x", "source": "Reuters",
                                                          "published": time.time(), "importance": 80}]))
    monkeypatch.setattr(dashboard.App, "price_loop", lambda self: None)
    server = dashboard.start(c, None, port=8791)
    assert server is not None
    try:
        req = urllib.request.Request("http://127.0.0.1:8791/api/state", headers={"X-ClaudeTrade": "1"})
        state = json.loads(urllib.request.urlopen(req, timeout=5).read())
        assert state["scan"]["signals"][0]["ticker"] == "NVDA"
        assert state["news"][0]["source"] == "Reuters"
        page = urllib.request.urlopen("http://127.0.0.1:8791/", timeout=5).read().decode()
        assert "claudeTrade" in page
        try:
            urllib.request.urlopen("http://127.0.0.1:8791/api/state", timeout=5)
            raise AssertionError("bez nagłówka panelu powinno być 403")
        except urllib.error.HTTPError as e:
            assert e.code == 403
    finally:
        server.shutdown()
