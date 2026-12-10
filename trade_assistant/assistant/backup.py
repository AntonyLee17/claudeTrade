"""Automatyczna kopia zapasowa pamięci bota (folder output/: dziennik, sito, model ML).

Raz dziennie bot pakuje output/ do pliku claudeTrade_RRRR-MM-DD.zip w folderze POZA folderem bota
(domyślnie OneDrive\\claudeTrade_kopie, a bez OneDrive: Dokumenty\\claudeTrade_kopie), więc kopia przetrwa
nawet usunięcie folderu bota. Trzyma ostatnie BACKUP_KEEP kopii.
Przywracanie: `python main.py przywroc` (najnowsza kopia; obecny output/ zostaje odłożony obok).
"""
from __future__ import annotations

import logging
import os
import shutil
import zipfile
from datetime import datetime
from pathlib import Path

from .config import Settings

log = logging.getLogger(__name__)

PREFIX = "claudeTrade_"
# pliki, które bot i tak odtworzy sam - bez nich kopia jest dużo mniejsza
SKIP_NAMES = {"ml_dane.csv", "version.txt"}
SKIP_SUFFIXES = (".log", ".log.1", ".log.2", ".tmp")


def backup_dir(cfg: Settings) -> Path:
    if cfg.backup_dir:
        return Path(cfg.backup_dir).expanduser()
    onedrive = os.environ.get("OneDrive") or os.environ.get("OneDriveConsumer")
    if onedrive and Path(onedrive).is_dir():
        return Path(onedrive) / "claudeTrade_kopie"
    docs = Path.home() / "Documents"
    return (docs if docs.is_dir() else Path.home()) / "claudeTrade_kopie"


def _files(cfg: Settings) -> list[tuple[Path, str]]:
    """(plik, nazwa w archiwum). Dziennik dokładany osobno, gdy JOURNAL_PATH leży poza output/."""
    out = Path(cfg.output_dir)
    files: list[tuple[Path, str]] = []
    if out.is_dir():
        for p in sorted(out.rglob("*")):
            if not p.is_file() or p.name in SKIP_NAMES or p.name.endswith(SKIP_SUFFIXES):
                continue
            files.append((p, str(p.relative_to(out)).replace("\\", "/")))
    j = Path(cfg.journal_path)
    if j.is_file() and out.resolve() not in j.resolve().parents:
        files.append((j, "_dziennik_spoza_output/" + j.name))
    return files


def list_backups(cfg: Settings) -> list[Path]:
    d = backup_dir(cfg)
    return sorted(d.glob(PREFIX + "*.zip")) if d.is_dir() else []


def last_backup_date(cfg: Settings) -> str | None:
    b = list_backups(cfg)
    return b[-1].stem[len(PREFIX):len(PREFIX) + 10] if b else None


def needs_backup(cfg: Settings, now: datetime | None = None) -> bool:
    if not cfg.backup:
        return False
    return last_backup_date(cfg) != (now or datetime.now()).strftime("%Y-%m-%d")


def make_backup(cfg: Settings, now: datetime | None = None) -> tuple[bool, str]:
    """Tworzy dzisiejszą kopię (nadpisuje dzisiejszą, jeśli już była) i usuwa najstarsze ponad limit."""
    files = _files(cfg)
    if not files:
        return False, "Nie ma jeszcze czego kopiować (folder output/ jest pusty)."
    d = backup_dir(cfg)
    try:
        d.mkdir(parents=True, exist_ok=True)
        target = d / f"{PREFIX}{(now or datetime.now()).strftime('%Y-%m-%d')}.zip"
        tmp = target.with_suffix(".tmp")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            for p, name in files:
                try:
                    z.write(p, name)
                except OSError as exc:  # plik akurat zapisywany - pomiń, będzie w następnej kopii
                    log.warning("Kopia: pominięto %s (%s)", p.name, exc)
        os.replace(tmp, target)
        for old in list_backups(cfg)[:-max(1, cfg.backup_keep)]:
            old.unlink(missing_ok=True)
    except OSError as exc:
        log.warning("Kopia zapasowa nie powiodła się: %s", exc)
        return False, f"Kopia zapasowa nie powiodła się: {exc}"
    kb = target.stat().st_size / 1024
    log.info("Kopia zapasowa: %s (%.0f KB, %d plików)", target, kb, len(files))
    return True, f"💾 Kopia zapasowa: {target} ({kb:.0f} KB, {len(files)} plików)"


def restore(cfg: Settings, path: Path | None = None) -> tuple[bool, str]:
    """Przywraca output/ z kopii (domyślnie najnowszej). Obecny output/ zostaje jako output_przed_przywroceniem_*."""
    b = list_backups(cfg)
    src = path or (b[-1] if b else None)
    if src is None or not Path(src).is_file():
        return False, f"Brak kopii w {backup_dir(cfg)}"
    out = Path(cfg.output_dir)
    with zipfile.ZipFile(src) as z:
        names = z.namelist()
        if any(n.startswith("/") or ".." in Path(n).parts for n in names):
            return False, f"Podejrzany plik kopii: {src}"
        moved = ""
        if out.exists():
            moved = str(out.with_name(f"{out.name}_przed_przywroceniem_{datetime.now():%Y%m%d_%H%M%S}"))
            shutil.move(str(out), moved)
        out.mkdir(parents=True, exist_ok=True)
        for n in names:
            if n.startswith("_dziennik_spoza_output/"):
                dest = Path(cfg.journal_path)
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(z.read(n))
            else:
                z.extract(n, out)
    return True, f"Przywrócono {len(names)} plików z {src}" + (f"\nPoprzedni output/ odłożony jako {moved}" if moved else "")


def describe(cfg: Settings) -> str:
    b = list_backups(cfg)
    if not cfg.backup:
        return "💾 Kopie zapasowe wyłączone (BACKUP=false w .env)."
    if not b:
        return f"💾 Kopii jeszcze nie ma. Będą codziennie w: {backup_dir(cfg)}"
    return (f"💾 Kopie zapasowe: {len(b)} (trzymam {cfg.backup_keep} ostatnich)\n"
            f"Najnowsza: {b[-1].name}\nFolder: {backup_dir(cfg)}\n"
            "Przywrócenie: wyłącz bota i w folderze bota uruchom: python main.py przywroc")
