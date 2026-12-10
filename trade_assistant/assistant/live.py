"""Ceny na żywo co do sekundy dla spółek z USA i kursów USD/PLN, EUR/PLN (Finnhub, darmowy klucz: finnhub.io).

Stałe połączenie websocket: Finnhub przysyła każdą transakcję na giełdzie, więc cena w panelu zmienia się
na bieżąco, a bot od razu pisze w Telegramie, gdy cena otwartej pozycji dotknie Stop Loss albo Take Profit.
GPW i DAX zostają na Yahoo (opóźnienie ok. 15 min) - dane na żywo z tych giełd są płatne.
Bez FINNHUB_KEY w .env moduł nic nie robi.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from typing import Callable

log = logging.getLogger(__name__)

WS_URL = "wss://ws.finnhub.io?token={key}"
MAX_SYMBOLS = 50  # limit darmowego konta Finnhub
# kursy walut na żywo (Finnhub forex): ticker Yahoo -> symbol Finnhub
FX = {"USDPLN=X": "OANDA:USD_PLN", "EURPLN=X": "OANDA:EUR_PLN"}


def fh_symbol(ticker: str) -> str:
    """Ticker Yahoo -> symbol Finnhub: kursy walut przez OANDA, klasy akcji z kropką (BRK-B -> BRK.B)."""
    return FX.get(ticker) or ticker.replace("-", ".")


def is_us(ticker: str) -> bool:
    """Akcje z USA: bez końcówki giełdy (.WA, .DE), bez indeksów (^) i walut (=X)."""
    return bool(ticker) and "." not in ticker and not ticker.startswith("^") and "=" not in ticker


class LiveFeed:
    def __init__(self, key: str):
        self.key = key.strip()
        self.lock = threading.Lock()
        self.prices: dict[str, tuple[float, float]] = {}  # ticker -> (cena, czas transakcji w s)
        self.wanted: set[str] = set()
        self.subscribed: set[str] = set()
        self.listeners: list[Callable[[str, float], None]] = []
        self.rev: dict[str, str] = {}  # symbol Finnhub -> ticker Yahoo (alarmy używają tickerów z dziennika)
        self.connected = False
        self.error = ""
        self._ws = None

    # ------------------------------------------------------------ dane
    def get(self, ticker: str, max_age: float = 4 * 3600) -> tuple[float, float] | None:
        with self.lock:
            hit = self.prices.get(fh_symbol(ticker))
        return hit if hit and time.time() - hit[1] <= max_age else None

    def watch(self, tickers) -> None:
        """Ustala listę śledzonych spółek (USA + kursy PLN, max 50). Zmiany wysyła od razu, gdy jest połączenie."""
        tickers = list(tickers)
        fx = sorted({FX[t] for t in tickers if t in FX})
        us = sorted({t for t in tickers if is_us(t)})[:MAX_SYMBOLS - len(fx)]
        want = fx + [fh_symbol(t) for t in us]
        self.rev.update({fh_symbol(t): t for t in us})
        with self.lock:
            self.wanted = set(want)
        self._sync()

    def on_message(self, raw: str) -> None:
        try:
            msg = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            return
        if msg.get("type") == "error":
            self.error = str(msg.get("msg", ""))[:200]
            log.warning("Finnhub: %s", self.error)
            return
        if msg.get("type") != "trade":
            return
        last: dict[str, tuple[float, float]] = {}
        for tr in msg.get("data") or []:
            try:
                t, p, ts = str(tr["s"]), float(tr["p"]), float(tr.get("t", time.time() * 1000)) / 1000
            except (KeyError, TypeError, ValueError):
                continue
            if p > 0 and (t not in last or ts >= last[t][1]):
                last[t] = (p, ts)
        with self.lock:
            for t, v in last.items():
                if t not in self.prices or v[1] >= self.prices[t][1]:
                    self.prices[t] = v
        for t, (p, _) in last.items():
            for fn in list(self.listeners):
                try:
                    fn(self.rev.get(t, t), p)
                except Exception:  # noqa: BLE001
                    log.exception("Ceny na żywo: alarm")

    # ------------------------------------------------------------ połączenie
    def _send(self, obj: dict) -> bool:
        ws = self._ws
        if ws is None:
            return False
        try:
            ws.send(json.dumps(obj))
            return True
        except Exception:  # noqa: BLE001
            return False

    def _sync(self) -> None:
        if not self.connected:
            return
        with self.lock:
            add, drop = self.wanted - self.subscribed, self.subscribed - self.wanted
        for t in sorted(add):
            if self._send({"type": "subscribe", "symbol": t}):
                self.subscribed.add(t)
        for t in sorted(drop):
            if self._send({"type": "unsubscribe", "symbol": t}):
                self.subscribed.discard(t)

    def run_forever(self) -> None:
        """Wątek: łączy się i po zerwaniu wraca (co 5 s, potem rzadziej)."""
        try:
            import websocket  # pakiet websocket-client
        except ImportError:
            self.error = "brak biblioteki websocket-client (pip install websocket-client)"
            log.warning("Ceny na żywo wyłączone: %s", self.error)
            return
        delay = 5
        while True:
            started = time.time()
            try:
                ws = websocket.create_connection(WS_URL.format(key=self.key), timeout=30)
                self._ws, self.connected, self.error = ws, True, ""
                self.subscribed = set()
                log.info("Ceny na żywo (Finnhub): połączono")
                self._sync()
                while True:
                    try:
                        raw = ws.recv()
                    except websocket.WebSocketTimeoutException:
                        ws.ping()
                        continue
                    if not raw:
                        break
                    self.on_message(raw)
            except Exception as exc:  # noqa: BLE001
                self.error = str(exc)[:200]
                log.warning("Ceny na żywo: połączenie zerwane (%s)", self.error)
            finally:
                self.connected = False
                ws, self._ws = self._ws, None
                try:
                    if ws is not None:
                        ws.close()
                except Exception:  # noqa: BLE001
                    pass
            delay = 5 if time.time() - started > 120 else min(delay * 2, 300)
            time.sleep(delay)

    def start(self) -> "LiveFeed":
        threading.Thread(target=self.run_forever, name="ceny-na-zywo", daemon=True).start()
        return self


class Alerts:
    """Jednorazowy alarm, gdy cena otwartej pozycji dotknie SL albo TP (każdy poziom raz na pozycję)."""

    def __init__(self, send: Callable[[str], None], path=None):
        self.send = send
        self.path = path  # plik z wysłanymi alarmami - po restarcie bota nie przychodzą drugi raz
        self.lock = threading.Lock()
        self.levels: dict[str, list[dict]] = {}  # ticker -> pozycje [{id, direction, sl, tp}]
        self.fired: set[tuple[str, str, float]] = set()
        try:
            if path and path.exists():
                self.fired = {(a, b, float(c)) for a, b, c in json.loads(path.read_text(encoding="utf-8"))}
        except (OSError, ValueError, TypeError):
            pass

    def _save(self) -> None:
        if not self.path:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(sorted(self.fired)[-500:]), encoding="utf-8")
        except OSError:
            pass

    def set_positions(self, positions: list[dict]) -> None:
        by: dict[str, list[dict]] = {}
        for p in positions:
            by.setdefault(p["ticker"], []).append(p)
        with self.lock:
            self.levels = by

    def check(self, ticker: str, price: float) -> None:
        with self.lock:
            pos = list(self.levels.get(ticker, []))
        for p in pos:
            s = 1 if p["direction"] == "LONG" else -1
            hits = []
            if p.get("sl") and s * (price - p["sl"]) <= 0:
                hits.append(("SL", p["sl"], "🛑", "dotknęła Stop Loss", "zamknij pozycję w XTB, jeśli zlecenie SL się nie wykonało"))
            if p.get("tp") and s * (price - p["tp"]) >= 0:
                hits.append(("TP", p["tp"], "🎯", "dotknęła Take Profit", "zrealizuj zysk w XTB, jeśli zlecenie TP się nie wykonało"))
            for kind, level, icon, what, todo in hits:
                key = (p["id"], kind, round(float(level), 4))
                with self.lock:
                    if key in self.fired:
                        continue
                    self.fired.add(key)
                    self._save()
                self.send(f"{icon} {p['direction']} {ticker}: cena {price:.2f} {what} ({level:.2f}).\n"
                          f"👉 {todo}. (Cena na żywo; dziennik bota rozliczy to po zamknięciu sesji.)")
