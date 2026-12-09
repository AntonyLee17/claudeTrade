"""Automatyczna aktualizacja bota z GitHuba (uruchamiana przez start_bot.bat przed startem bota).

Sprawdza najnowszą wersję gałęzi main. Jeśli jest nowsza niż zainstalowana, pobiera ZIP i podmienia
pliki programu: folder assistant/, main.py, update.py, requirements.txt, README.md, .env.example
 NIGDY nie rusza Twoich danych: .env, output/ (dziennik, stan newsów), journal_data/.
Gdy zmienią się biblioteki (requirements.txt), doinstalowuje je.

Wyłączenie: w .env ustaw AUTO_UPDATE=false. Inne repozytorium: UPDATE_REPO=użytkownik/repo.
Tylko biblioteka standardowa Pythona - działa nawet, gdy coś jest nie tak z bibliotekami bota.
"""
from __future__ import annotations

import io
import json
import re
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
VERSION_FILE = HERE / "output" / "version.txt"
DEFAULT_REPO = "AntonyLee17/claudeTrade"
# start_bot.bat celowo pomijamy: Windows czyta go w trakcie działania, podmiana mogłaby go popsuć
APP_FILES = ["main.py", "update.py", "requirements.txt", "README.md", ".env.example", "claudeTrade.bat"]
APP_DIRS = ["assistant", "tests", "assets"]
UA = {"User-Agent": "claudeTrade-updater"}


def _env(name: str, default: str) -> str:
    if name in os.environ:
        return os.environ[name]
    env = HERE / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8", errors="replace").splitlines():
            key, sep, val = line.strip().partition("=")
            if sep and key.strip() == name:
                return val.strip().strip('"').strip("'")
    return default


LAST_ERROR = ""


def _get(url: str, timeout: float = 30) -> bytes:
    """Pobiera URL: requests (własne certyfikaty) -> urllib -> curl z Windowsa. Pierwszy, który zadziała."""
    global LAST_ERROR
    errors = []
    try:
        import requests

        r = requests.get(url, headers=UA, timeout=timeout)
        r.raise_for_status()
        return r.content
    except Exception as exc:  # noqa: BLE001
        errors.append(f"requests: {exc}")
    try:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()
    except Exception as exc:  # noqa: BLE001
        errors.append(f"urllib: {exc}")
    try:
        r = subprocess.run(["curl", "-sSL", "--fail", "-m", str(int(timeout)), "-A", UA["User-Agent"], url],
                           capture_output=True, timeout=timeout + 10)
        if r.returncode == 0 and r.stdout:
            return r.stdout
        errors.append(f"curl: {r.stderr.decode(errors='replace').strip()}")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"curl: {exc}")
    LAST_ERROR = " | ".join(errors)[:600]
    raise ConnectionError(LAST_ERROR)


def latest_sha(repo: str, branch: str = "main") -> str:
    global LAST_ERROR
    try:
        sha = json.loads(_get(f"https://api.github.com/repos/{repo}/commits/{branch}", timeout=15))["sha"]
    except Exception:  # noqa: BLE001 - np. limit zapytań API: numer wersji z kanału Atom
        atom = _get(f"https://github.com/{repo}/commits/{branch}.atom", timeout=15).decode("utf-8", "replace")
        m = re.search(r"Commit/([0-9a-f]{40})", atom)
        if not m:
            raise
        sha = m.group(1)
    LAST_ERROR = ""
    return sha


def installed_sha() -> str:
    return VERSION_FILE.read_text().strip() if VERSION_FILE.exists() else ""


def save_sha(sha: str) -> None:
    VERSION_FILE.parent.mkdir(parents=True, exist_ok=True)
    VERSION_FILE.write_text(sha)


def update_available(repo: str | None = None) -> str | None:
    """SHA nowej wersji albo None (brak nowej / brak internetu / aktualizacje wyłączone)."""
    if _env("AUTO_UPDATE", "true").lower() in ("0", "false", "no", "nie"):
        return None
    global LAST_ERROR
    try:
        sha = latest_sha(repo or _env("UPDATE_REPO", DEFAULT_REPO))
    except Exception as exc:  # noqa: BLE001
        LAST_ERROR = LAST_ERROR or str(exc)
        return None
    return sha if sha != installed_sha() else None


def install(zip_bytes: bytes, target: Path = HERE) -> bool:
    """Podmienia pliki programu z ZIP-a. Zwraca True, gdy zmieniły się biblioteki."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as z:
        names = z.namelist()
        prefix = next((n[: n.index("trade_assistant/") + len("trade_assistant/")]
                       for n in names if "trade_assistant/main.py" in n), None)
        if prefix is None:
            raise RuntimeError("W paczce nie ma trade_assistant/main.py")
        old_req = (target / "requirements.txt").read_bytes() if (target / "requirements.txt").exists() else b""
        for name in names:
            if not name.startswith(prefix) or name.endswith("/"):
                continue
            rel = name[len(prefix):]
            top = rel.split("/")[0]
            if rel not in APP_FILES and top not in APP_DIRS:
                continue  # .env, output/ itp. zostają nietknięte
            dest = target / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(z.read(name))
        new_req = (target / "requirements.txt").read_bytes() if (target / "requirements.txt").exists() else b""
    return new_req != old_req


def run(force: bool = False) -> None:
    """force=True (python update.py --force): pobierz najnowszą wersję bez względu na zapisany numer."""
    repo = _env("UPDATE_REPO", DEFAULT_REPO)
    if force:
        try:
            sha = latest_sha(repo)
        except Exception:  # noqa: BLE001 - np. limit zapytań GitHub API: pobierz po prostu gałąź main
            sha = ""
    else:
        sha = update_available(repo)
        if not sha:
            if LAST_ERROR:
                print(f"Aktualizacja: nie mogę połączyć się z GitHubem ({LAST_ERROR}) - uruchamiam obecną wersję.")
            else:
                print("Aktualizacja: masz najnowszą wersję.")
            return
    print(f"Aktualizacja: pobieram nową wersję {sha[:7] or 'main'}...")
    try:
        zip_bytes = _get(f"https://codeload.github.com/{repo}/zip/{sha or 'refs/heads/main'}", timeout=120)
        deps_changed = install(zip_bytes)
        cache = HERE / "assistant" / "__pycache__"
        shutil.rmtree(cache, ignore_errors=True)
        if deps_changed:
            print("Aktualizacja: instaluję nowe biblioteki...")
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(HERE / "requirements.txt")], check=False)
        if sha:
            save_sha(sha)
        print("Aktualizacja: gotowe.")
    except Exception as exc:  # noqa: BLE001 - bot ma wystartować nawet, gdy aktualizacja nie wyjdzie
        print(f"Aktualizacja nie powiodła się ({exc}) - uruchamiam obecną wersję.")


if __name__ == "__main__":
    run(force="--force" in sys.argv)
