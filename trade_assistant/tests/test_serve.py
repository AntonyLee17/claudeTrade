"""Testy harmonogramu wieczornego skanu w trybie serve."""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import main  # noqa: E402


def test_scan_due():
    wed_evening = datetime(2026, 12, 9, 22, 45)
    assert main.scan_due(wed_evening, "22:40", "")
    assert not main.scan_due(wed_evening, "22:40", "2026-12-09")  # już był dziś
    assert not main.scan_due(datetime(2026, 12, 9, 22, 39), "22:40", "")  # za wcześnie
    assert main.scan_due(datetime(2026, 12, 9, 23, 30), "22:40", "2026-12-08")  # nadrabia po włączeniu komputera
    assert not main.scan_due(datetime(2026, 12, 12, 23, 0), "22:40", "")  # sobota
