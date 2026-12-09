"""Testy monitora newsów (bez internetu)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from assistant import news_watch  # noqa: E402
from assistant.config import Settings  # noqa: E402
from assistant.news import Headline  # noqa: E402


def cfg(tmp_path) -> Settings:
    s = Settings()
    s.output_dir = str(tmp_path)
    s.news_alert_min = 60
    s.use_reddit = False
    return s


def feed(monkeypatch, titles):
    now = time.time()
    monkeypatch.setattr(news_watch, "collect", lambda *a, **k: [Headline(t, "CNBC", now) for t in titles])


def test_first_run_is_silent_then_only_new_items(monkeypatch, tmp_path):
    c = cfg(tmp_path)
    feed(monkeypatch, ["Fed raises rates, stocks plunge"])
    assert news_watch.check_once(c, None, []) == []  # pierwsze uruchomienie: tylko zapamiętanie

    feed(monkeypatch, ["Fed raises rates, stocks plunge", "Nvidia ($NVDA) beats earnings, raises guidance, shares soar",
                       "5 tips for your retirement savings"])
    items = news_watch.check_once(c, None, [])
    titles = [i.title for i in items]
    assert len(items) == 1 and "Nvidia" in titles[0]  # stary news pominięty, poradnik odfiltrowany
    assert items[0].tickers == ["NVDA"] and items[0].impact > 0

    assert news_watch.check_once(c, None, []) == []  # ten sam news nie przychodzi drugi raz


def test_claude_rating_used_when_available(monkeypatch, tmp_path):
    c = cfg(tmp_path)
    feed(monkeypatch, ["seed"])
    news_watch.check_once(c, None, [])
    feed(monkeypatch, ["Orlen announces huge buyback"])

    def fake_rate(analyst, items):
        for it in items:
            it.importance, it.impact, it.tickers, it.summary = 80, 60, ["PKN.WA"], "Orlen skupi akcje."
        return True

    monkeypatch.setattr(news_watch, "claude_rate", fake_rate)
    items = news_watch.check_once(c, object(), [])
    assert items[0].tickers == ["PKN.WA"] and items[0].summary == "Orlen skupi akcje."


def test_claude_rate_parses_structured_output():
    class FakeAnthropic:
        class AuthenticationError(Exception): ...
        class APIStatusError(Exception): ...
        class APIConnectionError(Exception): ...

    item = news_watch.NewsItem("abc", "Tesla recall", "CNBC", time.time())
    payload = {"items": [{"id": "abc", "importance": 75, "impact": -50, "tickers": ["tsla"], "summary": "Tesla wycofuje auta."}]}
    resp = SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=json.dumps(payload))])
    client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: resp)))
    analyst = SimpleNamespace(disabled=False, _anthropic=FakeAnthropic, client=client, model="m")
    assert news_watch.claude_rate(analyst, [item])
    assert (item.importance, item.impact, item.tickers) == (75, -50, ["TSLA"])


def test_alert_warns_about_conflicting_signal():
    it = news_watch.NewsItem("x", "Tesla recall", "CNBC", time.time(), ["TSLA"], 80, -60, "Tesla wycofuje auta.")
    text = news_watch.format_alert([it], {"TSLA": "LONG"})
    assert "🔴" in text and "PRZECIWNY" in text and "TSLA" in text


def test_seen_store_prunes_old(tmp_path):
    s = news_watch.SeenStore(tmp_path / "seen.json", keep_hours=1)
    s.data = {"old": time.time() - 7200, "new": time.time()}
    s.save()
    assert set(json.loads((tmp_path / "seen.json").read_text())) == {"new"}
