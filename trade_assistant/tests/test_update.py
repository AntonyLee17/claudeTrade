"""Automatyczna aktualizacja: podmienia pliki programu, nie rusza .env ani output/."""
from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import update  # noqa: E402


def make_zip(files: dict[str, str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, text in files.items():
            z.writestr(f"claudeTrade-abc123/trade_assistant/{name}", text)
        z.writestr("claudeTrade-abc123/README.md", "root")
    return buf.getvalue()


def test_install_replaces_code_keeps_user_data(tmp_path):
    (tmp_path / "assistant").mkdir()
    (tmp_path / "assistant" / "chat.py").write_text("old")
    (tmp_path / "main.py").write_text("old")
    (tmp_path / "requirements.txt").write_text("pandas\n")
    (tmp_path / ".env").write_text("TELEGRAM_BOT_TOKEN=secret")
    (tmp_path / "output").mkdir()
    (tmp_path / "output" / "dziennik.csv").write_text("moje wyniki")
    (tmp_path / "start_bot.bat").write_text("my bat")
    z = make_zip({"main.py": "new", "assistant/chat.py": "new", "assistant/verify.py": "new",
                  "requirements.txt": "pandas\n", ".env": "HACK=1", "output/dziennik.csv": "x",
                  "start_bot.bat": "new bat"})
    deps_changed = update.install(z, tmp_path)
    assert not deps_changed
    assert (tmp_path / "main.py").read_text() == "new"
    assert (tmp_path / "assistant" / "verify.py").read_text() == "new"
    assert (tmp_path / ".env").read_text() == "TELEGRAM_BOT_TOKEN=secret"
    assert (tmp_path / "output" / "dziennik.csv").read_text() == "moje wyniki"
    assert (tmp_path / "start_bot.bat").read_text() == "my bat"


def test_install_detects_new_requirements(tmp_path):
    (tmp_path / "requirements.txt").write_text("pandas\n")
    assert update.install(make_zip({"main.py": "x", "requirements.txt": "pandas\nnewlib\n"}), tmp_path)


def test_update_disabled(monkeypatch):
    monkeypatch.setenv("AUTO_UPDATE", "false")
    assert update.update_available("x/y") is None
