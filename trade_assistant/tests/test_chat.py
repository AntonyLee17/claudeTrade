"""Rozmowa zwykłym językiem: Claude wywołuje narzędzia bota (bez internetu, sztuczny klient)."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from assistant import chat, telegram_bot as tb  # noqa: E402
from assistant.config import Settings  # noqa: E402


class FakeMessages:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def create(self, **kw):
        self.calls.append([m for m in kw["messages"]])
        return self.replies.pop(0)


def agent(tmp_path, replies):
    s = Settings()
    s.output_dir = str(tmp_path)
    a = chat.ChatAgent(s, None)
    a.client = NS(beta=NS(messages=FakeMessages(replies)))
    import anthropic
    a._anthropic = anthropic
    a.disabled = False
    return a


def test_chat_uses_tool_and_answers(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(tb, "analyze_ticker", lambda t, cfg, an: seen.setdefault("t", t) and f"analiza {t}")
    replies = [
        NS(stop_reason="tool_use", content=[NS(type="tool_use", id="1", name="analizuj_spolke", input={"ticker": "orlen"})]),
        NS(stop_reason="end_turn", content=[NS(type="text", text="Orlen wygląda dobrze.")]),
    ]
    a = agent(tmp_path, replies)
    out = a.ask("co sądzisz o orlenie?", lambda m: None)
    assert out == "Orlen wygląda dobrze."
    assert seen["t"] == "PKN.WA"
    tool_result = a.client.beta.messages.calls[1][-1]["content"][0]
    assert tool_result["type"] == "tool_result" and "analiza PKN.WA" in tool_result["content"]


def test_chat_remembers_and_resets(tmp_path):
    replies = [NS(stop_reason="end_turn", content=[NS(type="text", text="a")]),
               NS(stop_reason="end_turn", content=[NS(type="text", text="b")])]
    a = agent(tmp_path, replies)
    a.ask("pierwsze", lambda m: None)
    a.ask("drugie", lambda m: None)
    assert len(a.client.beta.messages.calls[1]) == 3  # pamięta poprzednią wymianę
    a.reset()
    assert a.history == []


def test_handle_routes_plain_text_to_chat(tmp_path):
    out = []

    class C:
        disabled = False

        def ask(self, text, progress):
            return f"odp: {text}"

    s = Settings()
    s.use_news = False
    tb.handle("jak tam rynek?", s, None, out.append, C())
    assert out == ["odp: jak tam rynek?"]
