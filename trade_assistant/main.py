"""AI Trade Assistant - skaner sygnałów LONG/SHORT dla akcji (XTB: USA, GPW, Niemcy).

Użycie:
  python main.py scan                 # jednorazowy skan + alert
  python main.py run                  # tryb autonomiczny: skan co LOOP_MINUTES minut
  python main.py news                 # newsy na bieżąco: sprawdzanie mediów co NEWS_INTERVAL_MIN minut
  python main.py news --once          # jeden cykl (np. dla GitHub Actions)
  python main.py bot                  # rozmowa w Telegramie: /analiza NVDA, /rynek pl, /newsy TSLA
  python main.py bot --once           # obsłuż zaległe wiadomości i zakończ (GitHub Actions)
  python main.py wyniki               # dziennik: ile zarobiły wysłane sygnały
  python main.py serve                # tryb autonomiczny: rozmowa w Telegramie, newsy co 5 min, wieczorny skan
  python main.py backtest             # test strategii na historii
  python main.py backtest --tickers AAPL,PKN.WA
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from assistant import backtest, dashboard, learning, ml, risk, riskguard, data, journal, news_watch, notifier, scanner, sentiment, telegram_bot
from assistant.config import settings
from assistant.universe import BENCHMARKS, build_universe, market_of

log = logging.getLogger("trade_assistant")


def _analyst():
    return sentiment.ClaudeAnalyst(settings.claude_model) if settings.use_claude and settings.use_news else None


def _already_sent(res: scanner.ScanResult) -> list:
    """Nie wysyłaj ponownie tego samego sygnału tego samego dnia."""
    state_file = Path(settings.output_dir) / "sent_today.json"
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    state = {}
    if state_file.exists():
        state = json.loads(state_file.read_text())
    sent = set(state.get(today, []))
    fresh = [s for s in res.signals if f"{s.ticker}:{s.direction}" not in sent]
    sent |= {f"{s.ticker}:{s.direction}" for s in fresh}
    state_file.parent.mkdir(parents=True, exist_ok=True)
    state_file.write_text(json.dumps({today: sorted(sent)}))
    return fresh


def journal_kwargs(partial_today: bool = False) -> dict:
    """Zasady wyjścia (także nauczone przez sito) i koszty XTB - takie same przy każdym rozliczaniu dziennika."""
    eff = learning.effective(settings)
    return {"max_hold": eff.journal_max_hold, "exit_mode": eff.exit_mode, "trail_atr": eff.trail_atr, "thesis_exit": eff.thesis_exit,
            "trail_max_hold": eff.trail_max_hold, "costs": risk.cost_map(settings), "partial_today": partial_today,
            "be_at": eff.be_trigger_r, "be_lock": eff.be_lock_r if eff.be_trigger_r else 0.0}


def update_journal(res: scanner.ScanResult | None = None, partial_today: bool = False) -> str:
    """Rozlicza dziennik pozycji i dziennik cieni (odrzucone sygnały), dopisuje nowe sygnały ze skanu,
    a potem sito uczy się na wynikach. Zwraca tekst dla użytkownika: rozliczone pozycje i zmiany sita."""
    eff = learning.effective(settings)
    kw = journal_kwargs(partial_today)
    j = journal.Journal(settings.journal_path, **kw)
    sj = journal.Journal(learning.shadow_path(settings), **kw)
    before = {e.id: (e.current_stop or e.stop_loss, e.note) for e in j.entries if e.is_open}
    frames = dict(res.frames) if res is not None else {}
    missing = sorted((set(j.open_tickers()) | set(sj.open_tickers())) - set(frames))
    if missing:  # trend (EMA200) do wyjścia przy zepsutej tezie potrzebuje dłuższej historii
        frames.update(data.download(missing, "2y" if eff.thesis_exit else "6mo", "1d", fallback=settings.data_fallback))
    closed = j.update(frames)
    actions = position_actions(j, before, eff) + earnings_warnings(j)
    shadow_closed = sj.update(frames)
    added = []
    if res is not None:
        added = j.add_signals(res.signals)
        sj.add_signals([sig for sig, _ in res.shadows], [code for _, code in res.shadows])
    j.save()
    sj.save()
    log.info("Dziennik: %d rozliczonych, %d nowych, %d w toku; cienie: %d rozliczonych, %d w toku",
             len(closed), len(added), len(j.open_tickers()), len(shadow_closed), len(sj.open_tickers()))
    text = journal.format_closed(closed)
    if actions:
        text += ("\n\n" if text else "") + "📌 Do zrobienia w XTB:\n" + "\n".join(actions)
    if settings.learning:
        state, changes = learning.learn(settings, j.entries, sj.entries)
        learning.save_state(settings, state)
        if changes:
            log.info("Sito: %s", "; ".join(changes))
            text += ("\n\n" if text else "") + "🧠 Sito nauczyło się na wynikach:\n" + "\n".join("• " + c for c in changes)
    return text


def ml_train(notify: bool = True) -> str:
    """Trening modelu ML na historii + transakcjach bota. Zwraca opis wyniku (też na Telegram)."""
    entries = journal.Journal(settings.journal_path, settings.journal_max_hold).entries + \
        journal.Journal(learning.shadow_path(settings), settings.journal_max_hold).entries
    model = ml.retrain(settings, entries)
    text = ml.describe(settings, model)
    if notify:
        notifier.send_telegram(text, settings.telegram_token, settings.telegram_chat_id)
    return text


def ml_loop() -> None:
    """Wątek: trenuje model ML od razu, gdy go nie ma, a potem co ML_RETRAIN_DAYS dni -
    w nocy (0-7) albo w weekend, żeby nie spowalniać bota w trakcie sesji."""
    time.sleep(120)  # najpierw niech wystartuje reszta bota
    while True:
        try:
            now = datetime.now()
            missing = ml.load(settings) is None or ml.dataset_stale(settings)  # brak albo stara wersja danych
            quiet = now.weekday() >= 5 or now.hour < 7
            if ml.needs_training(settings) and (missing or quiet) and BUSY.acquire(timeout=600):
                try:
                    log.info("ML: trening modelu...")
                    ml_train()
                finally:
                    BUSY.release()
        except Exception:  # noqa: BLE001
            log.exception("ML: trening modelu")
        time.sleep(3600)


def position_actions(j: journal.Journal, before: dict, eff) -> list[str]:
    """Polecenia dla otwartych pozycji: przesuń stop (trailing / stop na zysku) albo zamknij, bo teza się zepsuła."""
    out = []
    for e in j.entries:
        if not e.is_open or e.id not in before:
            continue
        old_stop, old_note = before[e.id]
        s = 1 if e.direction == "LONG" else -1
        if e.note == "TEZA_JUTRO" and old_note != "TEZA_JUTRO":
            out.append(f"🧭 {e.direction} {e.ticker}: trend odwrócił się przeciw pozycji - zamknij na najbliższym otwarciu")
        elif (eff.exit_mode == "trail" or eff.be_trigger_r) and e.current_stop and old_stop and \
                s * (e.current_stop - old_stop) > 0.002 * e.current_stop:
            on_profit = eff.exit_mode != "trail" and e.entry_price and s * (e.current_stop - e.entry_price) > 0
            out.append(f"{'🔒' if on_profit else '🔁'} {e.direction} {e.ticker}: przesuń Stop Loss na {e.current_stop:g} "
                       f"(było {old_stop:g})" + (" - pozycja zarobiła już swoje, stop na zysku" if on_profit else ""))
    return out


def earnings_warnings(j: journal.Journal) -> list[str]:
    """Ostrzeżenie, gdy otwarta pozycja ma wyniki kwartalne za EARNINGS_WARN_DAYS dni lub mniej (raz na pozycję)."""
    from assistant import events

    if not settings.earnings_filter:
        return []
    open_e = [e for e in j.entries if e.is_open]
    if not open_e:
        return []
    try:
        dates = events.earnings_dates(settings, [e.ticker for e in open_e])
    except Exception:  # noqa: BLE001
        log.exception("Kalendarz wyników: otwarte pozycje")
        return []
    path = Path(settings.output_dir) / "ostrzezenia_wyniki.json"
    try:
        warned = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except (OSError, ValueError):
        warned = {}
    out = []
    for e in open_e:
        d = dates.get(e.ticker)
        n = events.days_to(d)
        if n is None or not 0 <= n <= settings.earnings_warn_days or warned.get(e.id) == d:
            continue
        when = "dziś" if n == 0 else "jutro" if n == 1 else f"za {n} dni"
        out.append(f"📅 {e.direction} {e.ticker}: wyniki kwartalne {when} ({d}) - rozważ zamknięcie albo zmniejszenie "
                   "pozycji przed publikacją (cena może przeskoczyć Stop Loss)")
        warned[e.id] = d
    if out:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(warned), encoding="utf-8")
    return out


def start_live_prices():
    """Ceny na żywo z Finnhub (USA) dla panelu + alarmy SL/TP w Telegramie. Bez FINNHUB_KEY: None."""
    from assistant import live

    if not settings.finnhub_key:
        return None
    feed = live.LiveFeed(settings.finnhub_key).start()
    if settings.live_alerts:
        alerts = live.Alerts(lambda text: notifier.send_telegram(text, settings.telegram_token, settings.telegram_chat_id),
                             Path(settings.output_dir) / "alarmy_na_zywo.json")
        feed.listeners.append(alerts.check)

        def positions_loop() -> None:  # co minutę: które pozycje są otwarte i gdzie mają SL/TP
            while True:
                try:
                    if Path(settings.journal_path).exists():
                        j = journal.Journal(settings.journal_path, settings.journal_max_hold)
                        tp_on = learning.effective(settings).exit_mode != "trail"  # przy trailing stopie TP nie obowiązuje
                        alerts.set_positions([{"id": e.id, "ticker": e.ticker, "direction": e.direction,
                                               "sl": e.current_stop or e.stop_loss,
                                               "tp": e.take_profit if tp_on else None}
                                              for e in j.entries if e.status == "OTWARTA"])
                except Exception:  # noqa: BLE001
                    log.exception("Ceny na żywo: pozycje do alarmów")
                time.sleep(60)

        threading.Thread(target=positions_loop, name="alarmy", daemon=True).start()
    log.info("Ceny na żywo (Finnhub) włączone dla spółek z USA")
    return feed


def report_loop() -> None:
    """Wątek: raport tygodnia w Telegramie - piątek po wieczornym skanie (albo w weekend, jeśli się nie udało)."""
    from assistant import report

    marker = Path(settings.output_dir) / "raport_tydzien.txt"
    while True:
        try:
            now = datetime.now()
            last = marker.read_text().strip() if marker.exists() else ""
            if settings.weekly_report and report.due(now, last, settings.scan_time):
                with BUSY:  # po skanie i rozliczeniu, nie w trakcie
                    text = report.week_text(settings)
                notifier.send_telegram(text, settings.telegram_token, settings.telegram_chat_id)
                marker.parent.mkdir(parents=True, exist_ok=True)
                marker.write_text(report.week_id(now))
        except Exception:  # noqa: BLE001
            log.exception("Raport tygodnia")
        time.sleep(600)


def backup_loop() -> None:
    """Wątek: raz dziennie kopia zapasowa output/ (dziennik, sito, model) poza folder bota."""
    from assistant import backup

    time.sleep(120)  # po starcie, gdy bot już się rozkręcił
    while True:
        try:
            if backup.needs_backup(settings):
                with BUSY:  # nie w trakcie zapisu skanu
                    backup.make_backup(settings)
        except Exception:  # noqa: BLE001
            log.exception("Kopia zapasowa")
        time.sleep(3600)


def learning_loop() -> None:
    """Wątek: w dni robocze co godzinę (9-22) rozlicza pozycje i cienie na bieżących cenach i uczy sito -
    bot uczy się w trakcie sesji, a nie tylko przy wieczornym skanie."""
    while True:
        time.sleep(LEARN_EVERY_MIN * 60)
        now = datetime.now()
        if now.weekday() >= 5 or not 9 <= now.hour <= 22:
            continue
        if not BUSY.acquire(timeout=600):
            continue
        try:
            text = update_journal(partial_today=True)  # sesja trwa: dzisiejsza świeca jeszcze niezamknięta
            if text:
                notifier.send_telegram(text, settings.telegram_token, settings.telegram_chat_id)
        except Exception:  # noqa: BLE001
            log.exception("Nauka sita w trakcie sesji")
        finally:
            BUSY.release()


def cmd_scan(only_new: bool = False) -> scanner.ScanResult:
    res = scanner.scan(settings, analyst=_analyst())
    paths = notifier.save(res, settings.output_dir)
    if only_new:
        res.signals = _already_sent(res)
    try:
        closed_text = update_journal(res)
    except Exception:  # noqa: BLE001 - błąd dziennika nie może blokować alertu
        log.exception("Błąd dziennika wyników")
        closed_text = ""
    text = notifier.format_report(res)
    if closed_text:
        text += "\n\n" + closed_text
    print(text)
    if res.signals or closed_text or not only_new:
        if notifier.send_telegram(text, settings.telegram_token, settings.telegram_chat_id):
            log.info("Wysłano alert na Telegram")
    log.info("Raport: %s", paths["html"])
    return res


def cmd_run() -> None:
    log.info("Tryb autonomiczny: skan co %d min. Ctrl+C aby zatrzymać.", settings.loop_minutes)
    while True:
        try:
            cmd_scan(only_new=True)
        except Exception:  # noqa: BLE001 - bot ma działać dalej mimo pojedynczego błędu
            log.exception("Błąd skanu - ponowię w następnym cyklu")
        time.sleep(settings.loop_minutes * 60)


def cmd_news(once: bool) -> None:
    analyst = sentiment.ClaudeAnalyst(settings.news_model) if settings.use_claude else None
    if not once:
        log.info("Monitor newsów: sprawdzam media co %d min (próg ważności %d). Ctrl+C aby zatrzymać.",
                 settings.news_interval_min, settings.news_alert_min)
    while True:
        started = time.time()
        try:
            signals = news_watch.active_signals(settings.output_dir, settings.journal_path)
            watch = sorted(set(settings.watchlist) | set(signals))
            items = news_watch.check_once(settings, analyst, watch)
            dashboard.STATUS["last_news"] = time.time()
            if items:
                text = news_watch.format_alert(items, signals)
                print(text, flush=True)
                if notifier.send_telegram(text, settings.telegram_token, settings.telegram_chat_id):
                    log.info("Wysłano %d newsów na Telegram", len(items))
            else:
                log.info("Brak nowych ważnych newsów")
        except Exception:  # noqa: BLE001 - monitor ma działać dalej
            log.exception("Błąd cyklu newsów - ponowię za chwilę")
        if once:
            return
        time.sleep(max(30.0, settings.news_interval_min * 60 - (time.time() - started)))


def cmd_bot(once: bool) -> None:
    if not settings.telegram_token or not settings.telegram_chat_id:
        log.error("Ustaw TELEGRAM_BOT_TOKEN i TELEGRAM_CHAT_ID, żeby rozmawiać z botem")
        return
    bot = telegram_bot.TelegramBot(settings, _analyst())
    if once:
        n = bot.poll(wait=0)
        log.info("Obsłużono komend: %d", n)
    else:
        bot.run_forever()


def cmd_results() -> None:
    j = journal.Journal(settings.journal_path, **journal_kwargs())
    tickers = j.open_tickers()
    if tickers:
        j.update(data.download(tickers, "1y", "1d", fallback=settings.data_fallback))
        j.save()
    print(journal.format_summary(j, settings.account_size, settings.risk_per_trade_pct))


def scan_due(now: datetime, scan_time: str, last_scan: str) -> bool:
    """Czy pora na wieczorny skan: dzień roboczy, po godzinie SCAN_TIME i dziś jeszcze nie było skanu.

    Jeśli komputer był wyłączony o tej porze, skan nadrabia się po włączeniu (tego samego dnia)."""
    if now.weekday() >= 5:
        return False
    hh, mm = (int(x) for x in scan_time.split(":"))
    return (now.hour, now.minute) >= (hh, mm) and last_scan != now.strftime("%Y-%m-%d")


BUSY = threading.Lock()  # trwa wieczorny skan - nie restartuj wtedy bota do aktualizacji
UPDATE_CHECK_MIN = 10
LEARN_EVERY_MIN = 60  # nowa wersja dociera najpóźniej po ok. 10 minutach


def restart_for_update(sha: str) -> bool:
    """Kończy program, żeby start_bot.bat pobrał nową wersję (update.py) i uruchomił bota od nowa.
    Zwraca False, gdy trwa wieczorny skan - wtedy restart przy następnym sprawdzeniu."""
    import os

    if not BUSY.acquire(blocking=False):
        return False
    log.info("Jest nowa wersja bota (%s) - restart i aktualizacja", sha[:7])
    notifier.send_telegram("🔄 Jest nowa wersja bota - aktualizuję się, wracam za ok. minutę.",
                           settings.telegram_token, settings.telegram_chat_id)
    os._exit(3)  # start_bot.bat: update.py + ponowny start


def stop_bot() -> None:
    """Wyłączenie z panelu (bot działa w tle bez okna). Kod 4 = start_bot.bat nie uruchamia go ponownie."""
    import os

    BUSY.acquire(timeout=300)  # nie przerywaj skanu w połowie zapisu
    log.info("Wyłączenie bota z panelu")
    notifier.send_telegram("⏻ Bot wyłączony z panelu. Włączysz go ikoną claudeTrade na pulpicie.",
                           settings.telegram_token, settings.telegram_chat_id)
    os._exit(4)


def update_watcher() -> None:
    """Wątek: co UPDATE_CHECK_MIN minut sprawdza, czy na GitHubie jest nowa wersja."""
    import update

    while True:
        time.sleep(UPDATE_CHECK_MIN * 60)
        try:
            sha = update.update_available()
            if sha:
                restart_for_update(sha)
        except Exception:  # noqa: BLE001
            log.exception("Sprawdzanie aktualizacji")


def scan_scheduler() -> None:
    """Wątek: codzienny skan sygnałów + rozliczenie dziennika o SCAN_TIME (czas lokalny komputera)."""
    marker = Path(settings.output_dir) / "last_scan.txt"
    log.info("Wieczorny skan sygnałów: dni robocze o %s (czas komputera)", settings.scan_time)
    while True:
        try:
            now = datetime.now()
            last = marker.read_text().strip() if marker.exists() else ""
            if scan_due(now, settings.scan_time, last):
                log.info("Pora na wieczorny skan sygnałów")
                with BUSY:
                    cmd_scan()
                dashboard.STATUS["last_scan"] = time.time()
                marker.parent.mkdir(parents=True, exist_ok=True)
                marker.write_text(now.strftime("%Y-%m-%d"))
        except Exception:  # noqa: BLE001
            log.exception("Błąd wieczornego skanu - spróbuję za chwilę")
        time.sleep(60)


def ensure_desktop_shortcut(force: bool = False) -> tuple[bool, str]:
    """Windows: tworzy na pulpicie ikonę "claudeTrade", która otwiera panel jak aplikację.
    Automatycznie raz (tryb serve); `python main.py ikona` tworzy ją od nowa i pokazuje wynik."""
    import os
    import subprocess

    marker = Path(settings.output_dir) / "shortcut_done.txt"
    version = "ukryty-start-v1"  # zmiana wersji = ikona tworzona od nowa przy następnym starcie
    if os.name != "nt":
        return False, "Ikona na pulpicie działa tylko na Windowsie."
    if marker.exists() and marker.read_text().strip() == version and not force:
        return True, "Ikona była już utworzona."
    here = Path(__file__).resolve().parent
    launcher, icon = here / "assets" / "claudeTrade.vbs", here / "assets" / "claudetrade.ico"
    if not launcher.exists():
        return False, f"Brak pliku {launcher} - najpierw zaktualizuj bota (python update.py)."
    # wscript.exe uruchamia launcher bez żadnego okna konsoli
    wscript = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "wscript.exe"
    q = lambda p: str(p).replace("'", "''")  # noqa: E731 - cudzysłów w ścieżce dla PowerShella
    ps = (
        "$d=[Environment]::GetFolderPath('Desktop');"
        "$l=Join-Path $d 'claudeTrade.lnk';"
        "$s=(New-Object -ComObject WScript.Shell).CreateShortcut($l);"
        f"$s.TargetPath='{q(wscript)}';$s.Arguments='\"{q(launcher)}\"';$s.WorkingDirectory='{q(here)}';"
        + (f"$s.IconLocation='{q(icon)},0';" if icon.exists() else "")
        + "$s.WindowStyle=1;$s.Description='claudeTrade - panel sygnalow i newsow';$s.Save();Write-Output $l"
    )
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps],
                           timeout=60, capture_output=True, text=True, errors="replace")
    except Exception as exc:  # noqa: BLE001
        return False, f"Nie udało się uruchomić PowerShella: {exc}"
    if r.returncode != 0:
        return False, f"PowerShell zgłosił błąd: {(r.stderr or r.stdout).strip()[:500]}"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(version)
    return True, f"Utworzono ikonę: {r.stdout.strip()}"


def cmd_icon() -> None:
    ok, msg = ensure_desktop_shortcut(force=True)
    print(("✅ " if ok else "❌ ") + msg)


def cmd_serve() -> None:
    """Tryb autonomiczny na własnym komputerze: rozmowa w Telegramie, newsy co 5 min i wieczorny skan."""
    if not settings.telegram_token or not settings.telegram_chat_id:
        log.error("Ustaw TELEGRAM_BOT_TOKEN i TELEGRAM_CHAT_ID w pliku .env")
        return
    # jednorazowo przenieś dziennik prowadzony wcześniej przez GitHub (jeśli lokalnego jeszcze nie ma)
    if not Path(settings.journal_path).exists() and journal.fetch_remote(settings.journal_url, settings.journal_path):
        log.info("Pobrano dotychczasowy dziennik z GitHuba")
    threading.Thread(target=cmd_news, args=(False,), name="newsy", daemon=True).start()
    threading.Thread(target=scan_scheduler, name="skan", daemon=True).start()
    threading.Thread(target=update_watcher, name="aktualizacje", daemon=True).start()
    threading.Thread(target=learning_loop, name="nauka", daemon=True).start()
    threading.Thread(target=ml_loop, name="ml", daemon=True).start()
    threading.Thread(target=backup_loop, name="kopia", daemon=True).start()
    threading.Thread(target=report_loop, name="raport", daemon=True).start()
    telegram_bot.ML_TRAIN = lambda: ml_train(notify=False)  # komenda /trenuj
    telegram_bot.RESTART_FOR_UPDATE = restart_for_update  # komenda /aktualizuj
    dashboard.STOP = stop_bot  # przycisk "Wyłącz bota" w panelu
    dashboard.start(settings, _analyst(), live=start_live_prices())
    ok, msg = ensure_desktop_shortcut()
    (log.info if ok else log.warning)("Ikona na pulpicie: %s", msg)
    notifier.send_telegram(
        f"🟢 Bot działa na komputerze.\n• pisz do mnie normalnie, np. „co sądzisz o orlenie?”\n• newsy co {settings.news_interval_min} min\n"
        f"• sygnały LONG/SHORT w dni robocze o {settings.scan_time}\n• sam się aktualizuję, gdy jest nowa wersja\n"
        f"• panel na komputerze: ikona claudeTrade na pulpicie",
        settings.telegram_token, settings.telegram_chat_id)
    log.info("Bot działa w tle. Wyłączenie: przycisk ⏻ w panelu (albo zamknięcie tego okna).")
    cmd_bot(once=False)


def cmd_backtest(tickers: list[str] | None, period: str) -> None:
    universe = {t: market_of(t) for t in tickers} if tickers else build_universe(settings.markets, settings.extra_tickers)
    benches = {m: BENCHMARKS[m] for m in set(universe.values()) if m in BENCHMARKS}
    frames = data.download(list(universe) + list(benches.values()), period, settings.interval,
                           fallback=settings.data_fallback)
    all_trades = []
    for t, m in universe.items():
        if t not in frames:
            continue
        b = frames.get(benches.get(m, ""))
        bret = b["Close"].pct_change(60) if b is not None else None
        mk = riskguard.market_trend(b["Close"]) if b is not None else None
        all_trades += backtest.backtest_ticker(t, frames[t], settings, bret, market=mk)
    stats = backtest.summarize(all_trades)
    print(f"\nBacktest {period}, {len(universe)} spółek, próg {settings.signal_threshold}, "
          f"SL {settings.atr_stop_mult}xATR, R:R 1:{settings.reward_risk}")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    if all_trades:
        out = Path(settings.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        path = out / "backtest_trades.csv"
        with path.open("w", encoding="utf-8") as f:
            f.write("ticker,direction,entry_date,exit_date,entry,exit,R,pct,reason\n")
            for tr in all_trades:
                f.write(f"{tr.ticker},{tr.direction},{tr.entry_date},{tr.exit_date},{tr.entry},{tr.exit},"
                        f"{tr.r_multiple},{tr.pct},{tr.reason}\n")
        print(f"Wszystkie transakcje: {path}")
        if stats.get("sredni_R", 0) <= 0:
            print("\n⚠️  Strategia na tych danych NIE zarabia. Zmień parametry zanim zaryzykujesz pieniądze.")


def cmd_compare(period: str) -> None:
    """Porównanie: obecna strategia vs tylko w trendzie vs trend + Ichimoku (wynik też na Telegram)."""
    universe = build_universe(settings.markets, settings.extra_tickers)
    benches = {m: BENCHMARKS[m] for m in set(universe.values()) if m in BENCHMARKS}
    log.info("Porównanie strategii: pobieram %s danych dla %d spółek (kilka minut)...", period, len(universe))
    frames = data.download(list(universe) + list(benches.values()), period, settings.interval,
                           fallback=settings.data_fallback)
    res = backtest.compare_variants(frames, universe, benches, settings)
    text = backtest.format_comparison(res, period, sum(1 for t in universe if t in frames))
    print(text)
    out = Path(settings.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "porownanie.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    if settings.telegram_token and settings.telegram_chat_id:
        notifier.send_telegram(text, settings.telegram_token, settings.telegram_chat_id)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["scan", "run", "news", "bot", "wyniki", "serve", "backtest", "ikona", "porownanie",
                                       "sito", "reset", "trenuj", "model", "kopia", "przywroc", "raport", "skutecznosc"])
    p.add_argument("--once", action="store_true", help="news/bot: tylko jeden cykl")
    p.add_argument("--tickers", help="lista tickerów po przecinku (backtest)")
    p.add_argument("--period", default="5y", help="okres backtestu, np. 3y, 5y, 10y")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):  # konsola Windows: emoji nie mogą wywalić programu
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    if args.command == "serve":  # bot działa bez okna - błędy zapisujemy do output/bot.log
        from logging.handlers import RotatingFileHandler

        try:
            Path(settings.output_dir).mkdir(parents=True, exist_ok=True)
            fh = RotatingFileHandler(Path(settings.output_dir) / "bot.log", maxBytes=2_000_000,
                                     backupCount=2, encoding="utf-8")
            fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S"))
            logging.getLogger().addHandler(fh)
        except OSError:
            pass
    for noisy in ("yfinance", "urllib3", "httpx", "peewee"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    if args.command == "scan":
        cmd_scan()
    elif args.command == "run":
        cmd_run()
    elif args.command == "news":
        cmd_news(args.once)
    elif args.command == "bot":
        cmd_bot(args.once)
    elif args.command == "wyniki":
        cmd_results()
    elif args.command == "serve":
        cmd_serve()
    elif args.command == "ikona":
        cmd_icon()
    elif args.command == "porownanie":
        cmd_compare(args.period)
    elif args.command == "trenuj":
        print(ml_train(notify=False))
    elif args.command == "model":
        print(ml.describe(settings))
    elif args.command == "skutecznosc":
        print(telegram_bot.levels_text(settings))
    elif args.command == "raport":
        from assistant import report

        print(report.week_text(settings))
    elif args.command == "kopia":
        from assistant import backup

        print(backup.make_backup(settings)[1])
        print(backup.describe(settings))
    elif args.command == "przywroc":
        from assistant import backup

        print(backup.describe(settings))
        if input("Przywrócić najnowszą kopię? Bot musi być wyłączony. Wpisz tak: ").strip().lower() == "tak":
            print(backup.restore(settings)[1])
    elif args.command == "sito":
        print(learning.describe(settings))
    elif args.command == "reset":
        if input("Zresetować pozycje bota i naukę sita? Stare pliki zostaną zarchiwizowane. Wpisz tak: ").strip().lower() == "tak":
            print(telegram_bot.reset_text(learning.reset_all(settings)))
    else:
        cmd_backtest(args.tickers.split(",") if args.tickers else None, args.period)
    return 0


if __name__ == "__main__":
    sys.exit(main())
