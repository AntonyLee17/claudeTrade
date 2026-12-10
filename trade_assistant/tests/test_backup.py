"""Kopia zapasowa output/: tworzenie, limit kopii, przywracanie."""
from __future__ import annotations

import sys
import zipfile
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from assistant import backup  # noqa: E402
from assistant.config import Settings  # noqa: E402


def cfg(tmp_path) -> Settings:
    c = Settings()
    c.output_dir = str(tmp_path / "output")
    c.journal_path = str(tmp_path / "output" / "dziennik.csv")
    c.backup, c.backup_dir, c.backup_keep = True, str(tmp_path / "kopie"), 3
    out = tmp_path / "output"
    out.mkdir()
    (out / "dziennik.csv").write_text("id,ticker\n1,NVDA\n")
    (out / "sito.json").write_text("{}")
    (out / "ml_dane.csv").write_text("duże dane do odtworzenia")
    (out / "bot.log").write_text("log")
    return c


def test_backup_and_rotation(tmp_path):
    c = cfg(tmp_path)
    assert backup.needs_backup(c, datetime(2026, 12, 1))
    for day in range(1, 6):
        ok, msg = backup.make_backup(c, datetime(2026, 12, day))
        assert ok, msg
    files = backup.list_backups(c)
    assert [f.name for f in files] == [f"claudeTrade_2026-12-0{d}.zip" for d in (3, 4, 5)]
    assert not backup.needs_backup(c, datetime(2026, 12, 5))
    assert backup.needs_backup(c, datetime(2026, 12, 6))
    names = zipfile.ZipFile(files[-1]).namelist()
    assert sorted(names) == ["dziennik.csv", "sito.json"]  # bez logów i danych do odtworzenia
    assert "Najnowsza: claudeTrade_2026-12-05.zip" in backup.describe(c)


def test_restore(tmp_path):
    c = cfg(tmp_path)
    backup.make_backup(c, datetime(2026, 12, 1))
    (tmp_path / "output" / "dziennik.csv").write_text("zepsute")
    ok, msg = backup.restore(c)
    assert ok, msg
    assert (tmp_path / "output" / "dziennik.csv").read_text() == "id,ticker\n1,NVDA\n"
    old = [p for p in tmp_path.iterdir() if p.name.startswith("output_przed_przywroceniem_")]
    assert len(old) == 1 and (old[0] / "dziennik.csv").read_text() == "zepsute"


def test_disabled_and_empty(tmp_path):
    c = Settings()
    c.output_dir, c.journal_path, c.backup_dir = str(tmp_path / "brak"), str(tmp_path / "brak.csv"), str(tmp_path / "k")
    assert backup.make_backup(c)[0] is False
    assert backup.restore(c)[0] is False
    c.backup = False
    assert not backup.needs_backup(c)
