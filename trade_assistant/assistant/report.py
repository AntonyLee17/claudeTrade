"""Raport tygodnia w Telegramie (piątek wieczorem, po skanie) i na żądanie: /raport.

Wynik zamkniętych pozycji, najlepsza i najgorsza, otwarte pozycje, czego nauczyło się sito,
stan modelu ML - żeby raz w tygodniu było widać, czy bot idzie w dobrą stronę.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path

from . import journal, learning, ml
from .config import Settings


def sieve_changes(history: list[dict], since: str) -> list[str]:
    """Zmiany sita od danego dnia: bez wpisów, które niczego nie zmieniły, bez powtórzeń, najnowsza na końcu."""
    out: list[str] = []
    for h in history:
        if str(h.get("data", "")) < since:
            continue
        txt = str(h.get("zmiana", "")).strip()
        txt = txt.removeprefix("start na historii: ")
        if not txt or "obecne ustawienia sita są najlepsze" in txt or "bez zmian" in txt:
            continue
        if txt in out:
            out.remove(txt)
        out.append(txt)
    return out


def week_text(cfg: Settings, today: date | None = None) -> str:
    today = today or date.today()
    start = today - timedelta(days=6)
    lines = [f"📊 Raport tygodnia {start:%d.%m} – {today:%d.%m}"]
    entries = journal.Journal(cfg.journal_path, cfg.journal_max_hold).entries if Path(cfg.journal_path).exists() else []
    closed = [e for e in entries if not e.is_open and e.r_multiple is not None and e.exit_date
              and start.isoformat() <= str(e.exit_date)[:10] <= today.isoformat()]
    if closed:
        r = [float(e.r_multiple) for e in closed]
        wins = sum(x > 0 for x in r)
        pln = sum(r) * cfg.account_size * cfg.risk_per_trade_pct / 100
        lines.append(f"\nZamknięte: {len(r)} · trafione {wins}/{len(r)} · razem {sum(r):+.2f} R (~{pln:+.0f} zł)")
        best = max(closed, key=lambda e: e.r_multiple)
        worst = min(closed, key=lambda e: e.r_multiple)
        lines.append(f"• najlepsza: {best.direction} {best.ticker} {best.r_multiple:+.2f} R ({journal.CLOSED_LABEL.get(best.status, best.status)})")
        if worst is not best:
            lines.append(f"• najgorsza: {worst.direction} {worst.ticker} {worst.r_multiple:+.2f} R ({journal.CLOSED_LABEL.get(worst.status, worst.status)})")
    else:
        lines.append("\nW tym tygodniu nie zamknęła się żadna pozycja.")
    new = [e for e in entries if str(e.signal_date)[:10] >= start.isoformat()]
    opened = [e for e in entries if e.is_open]
    lines.append(f"Nowe sygnały w tygodniu: {len(new)} · otwarte teraz: {len(opened)}"
                 + (" (" + ", ".join(f"{e.ticker} {e.direction}" for e in opened[:8]) + ")" if opened else ""))
    all_closed = [float(e.r_multiple) for e in entries if not e.is_open and e.r_multiple is not None]
    if all_closed:
        win = sum(x > 0 for x in all_closed) / len(all_closed) * 100
        goal = f" (cel {cfg.target_win_rate:g}%)" if cfg.target_win_rate else ""
        lines.append(f"Od początku: {len(all_closed)} zamkniętych · skuteczność {win:.0f}%{goal} · średnio "
                     f"{sum(all_closed) / len(all_closed):+.2f} R · razem {sum(all_closed):+.1f} R")
        if len(all_closed) < 50:
            lines.append(f"(do wiarygodnej oceny potrzeba ok. 50 zamkniętych - jest {len(all_closed)})")

    if cfg.learning:
        changes = sieve_changes(learning.load_state(cfg).get("history", []), start.isoformat())
        lines.append("\n🧠 Sito w tym tygodniu: " + ("\n" + "\n".join(f"• {c}" for c in changes) if changes else "bez zmian"))
        lines.append(learning.summary_line(cfg))
    if cfg.ml:
        lines.append(ml.summary_line(cfg))
    lines.append("\nSzczegóły: /wyniki · /sito · /model")
    return "\n".join(x for x in lines if x is not None)


def due(now: datetime, last_week: str, scan_time: str = "22:40") -> bool:
    """Piątek po skanie (od godziny skanu + 30 min) albo weekend, jeśli w piątek się nie udało. Raz na tydzień."""
    week = f"{now.isocalendar()[0]}-{now.isocalendar()[1]}"
    if last_week == week:
        return False
    if now.weekday() >= 5:
        return True
    if now.weekday() != 4:
        return False
    try:
        h, m = (int(x) for x in scan_time.split(":"))
    except ValueError:
        h, m = 22, 40
    return now >= now.replace(hour=h, minute=m, second=0, microsecond=0) + timedelta(minutes=30)


def week_id(now: datetime) -> str:
    return f"{now.isocalendar()[0]}-{now.isocalendar()[1]}"
