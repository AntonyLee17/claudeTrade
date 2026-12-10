"""Testy nie łączą się z internetem: kalendarz wyników i sektory zwracają "brak danych"."""
from __future__ import annotations

import os
import sys
from pathlib import Path

# dane syntetyczne mają małą zmienność - filtr kosztów (osobne testy) wyciąłby wszystkie sygnały
os.environ.setdefault("MAX_COST_R", "0")

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from assistant import events  # noqa: E402


@pytest.fixture(autouse=True)
def _offline_events(monkeypatch):
    monkeypatch.setattr(events, "_yahoo_next_earnings", lambda t, today: None)
    monkeypatch.setattr(events, "_yahoo_sector", lambda t: None)
    monkeypatch.setattr(events, "_finnhub_calendar", lambda key, today: {})
    monkeypatch.setattr(events, "_finnhub_sector", lambda key, t: None)
