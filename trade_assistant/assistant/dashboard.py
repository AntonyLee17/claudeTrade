"""Panel na komputerze: okno aplikacji z sygnałami, pozycjami, cenami na żywo, newsami i rozmową z botem.

Bot (tryb serve) uruchamia mały serwer na http://127.0.0.1:8765 (tylko ten komputer - z sieci nie
da się na niego wejść). Ikona "claudeTrade" na pulpicie otwiera go w osobnym oknie jak aplikację.

  /             - panel
  /api/state    - wszystko naraz w JSON (panel odświeża co 30 s)
  /api/analyze  - ?t=NVDA: analiza spółki (to samo co /analiza w Telegramie)
  /api/chat     - POST {"text": ...}: rozmowa jak w Telegramie
"""
from __future__ import annotations

import json
import logging
import threading
import time
import urllib.parse
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd

from . import learning, ml, data, journal
from .config import Settings

log = logging.getLogger(__name__)

INDICES = [("S&P 500", "SPY"), ("Nasdaq 100", "QQQ"), ("WIG20", "WIG20.WA"), ("DAX", "^GDAXI"),
           ("USD/PLN", "USDPLN=X"), ("EUR/PLN", "EURPLN=X")]
PRICE_REFRESH_SEC = 60  # Yahoo (GPW, DAX, indeksy) co minutę; USA z Finnhub na żywo

# stan bota - uzupełniany przez main.py (serve)
STATUS: dict = {"started": time.time(), "last_news": None, "last_scan": None, "news_count": 0}


class Prices:
    """Ceny dla indeksów, sygnałów i otwartych pozycji: Yahoo (opóźnienie ok. 15 min) co 5 min,
    a spółki z USA co do sekundy z Finnhub (assistant/live.py), gdy w .env jest FINNHUB_KEY."""

    def __init__(self, live=None):
        self.lock = threading.Lock()
        self.data: dict[str, dict] = {}
        self.prev: dict[str, float] = {}  # zamknięcie poprzedniej sesji - do zmiany % przy cenie na żywo
        self.updated: float | None = None
        self.live = live

    def refresh(self, tickers: list[str], fallback: bool) -> None:
        if not tickers:
            return
        frames = data.download(sorted(set(tickers)), "10d", "1d", fallback=fallback)
        out = {}
        for t, df in frames.items():
            if df is None or df.empty:
                continue
            close = df["Close"].dropna()
            if close.empty:
                continue
            last = float(close.iloc[-1])
            prev = float(close.iloc[-2]) if len(close) > 1 else last
            out[t] = {"price": last, "change_pct": (last / prev - 1) * 100 if prev else 0.0}
            # poprzednia sesja względem dzisiaj: gdy dzisiejszej świecy jeszcze nie ma, to ostatnia
            today = datetime.now().date()
            self.prev[t] = prev if close.index[-1].date() >= today else last
        with self.lock:
            self.data.update(out)
            self.updated = time.time()

    def get(self, t: str) -> dict | None:
        hit = self.live.get(t) if self.live is not None else None
        if hit:
            price, ts = hit
            prev = self.prev.get(t)
            return {"price": price, "change_pct": (price / prev - 1) * 100 if prev else None, "rt": True, "ts": ts}
        with self.lock:
            return self.data.get(t)


def _read_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default
    except (json.JSONDecodeError, OSError):
        return default


def _progress(direction: str, entry: float, sl: float, tp: float, price: float | None) -> float | None:
    """Gdzie jest cena między SL (-100%) a TP (+100%), licząc od wejścia (0)."""
    if price is None or entry is None:
        return None
    s = 1 if direction == "LONG" else -1
    move = s * (price - entry)
    if move >= 0:
        span = abs(tp - entry)
        return round(min(1.5, move / span) * 100, 0) if span else None
    span = abs(entry - sl)
    return round(max(-1.5, move / span) * 100, 0) if span else None


CHART_RANGES = {"3m": 63, "6m": 126, "1y": 252, "2y": 504}
CHART_CACHE_SEC = 60  # wykres otwarty w panelu odświeża się co minutę


STOP = None  # ustawiane przez main.py (serve): wyłącza bota z panelu


class App:
    def __init__(self, cfg: Settings, analyst=None, live=None):
        self.cfg = cfg
        self.analyst = analyst
        self.live = live
        self.prices = Prices(live)
        self._charts: dict[str, tuple[float, dict]] = {}
        self.regimes: dict[str, int] = {}
        self._charts_lock = threading.Lock()
        self._chat = None
        self._chat_lock = threading.Lock()

    # ------------------------------------------------------------ dane
    def watched_tickers(self) -> list[str]:
        sig = _read_json(Path(self.cfg.output_dir) / "signals.json", {})
        tickers = [s["ticker"] for s in sig.get("signals", [])]
        if Path(self.cfg.journal_path).exists():
            tickers += journal.Journal(self.cfg.journal_path, self.cfg.journal_max_hold).open_tickers()
        return [t for _, t in INDICES] + tickers

    def price_loop(self) -> None:
        n = 0
        while True:
            try:
                watched = self.watched_tickers()
                if self.live is not None:
                    self.live.watch(watched)
                self.prices.refresh(watched, self.cfg.data_fallback)
                if n % 60 == 0:  # co godzinę
                    self.refresh_regimes()
            except Exception:  # noqa: BLE001
                log.exception("Panel: odświeżanie cen")
            n += 1
            time.sleep(PRICE_REFRESH_SEC)

    def _hold(self, e) -> dict:
        """Przewidywany czas trzymania otwartej pozycji: mediana i zakres z historii podobnych sygnałów."""
        from . import hold
        from .scanner import exit_params_max_hold

        eff = learning.effective(self.cfg)
        est = hold.estimate(eff, e.market, e.direction, e.score)
        out = {"hold": hold.text(est, exit_params_max_hold(eff)), "hold_med_days": hold.days(est["med"]) if est else None,
               "days_open": None}
        if e.entry_date:
            try:
                out["days_open"] = (datetime.now().date() - datetime.strptime(str(e.entry_date)[:10], "%Y-%m-%d").date()).days
            except ValueError:
                pass
        return out

    def live_status(self) -> str:
        if self.live is None:
            return ""
        if self.live.connected:
            return "na żywo (USA, waluty)"
        return "łączę…" if not self.live.error else "brak połączenia: " + self.live.error[:80]

    def live_prices(self, tickers: list[str]) -> dict:
        """Lekkie API dla panelu (co 2 s): tylko ceny na żywo, bez czytania plików."""
        out = {}
        for t in tickers[:100]:
            v = self.prices.get(t)
            if v and v.get("rt"):
                out[t] = {"price": v["price"], "change_pct": v.get("change_pct")}
        return out

    def state(self) -> dict:
        cfg = self.cfg
        out_dir = Path(cfg.output_dir)
        sig = _read_json(out_dir / "signals.json", {})
        signals = []
        for s in sig.get("signals", []):
            live = self.prices.get(s["ticker"]) or {}
            price = live.get("price")
            signals.append({**{k: s.get(k) for k in ("ticker", "market", "direction", "final_score", "price",
                                                     "stop_loss", "take_profit", "position_size", "risk_amount",
                                                     "reasons", "news_summary", "rsi", "hold")},
                            "live": price, "change_pct": live.get("change_pct"), "rt": bool(live.get("rt")),
                            "regime": self.regimes.get(s["ticker"], s.get("regime", 0)),
                            "progress": _progress(s["direction"], s["price"], s["stop_loss"], s["take_profit"], price)})
        positions, closed, stats = [], [], {}
        if Path(cfg.journal_path).exists():
            j = journal.Journal(cfg.journal_path, cfg.journal_max_hold)
            stats = j.stats()
            for e in j.entries:
                if e.is_open:
                    live = self.prices.get(e.ticker) or {}
                    price = live.get("price") or e.last_price
                    ref = e.entry_price or e.signal_price
                    s = 1 if e.direction == "LONG" else -1
                    risk = abs(ref - e.stop_loss) or None
                    stop_now = e.current_stop or e.stop_loss
                    positions.append({"ticker": e.ticker, "direction": e.direction, "status": e.status,
                                      "signal_date": e.signal_date, "entry": ref, "stop_loss": stop_now,
                                      "note": "zamknij na otwarciu - trend odwrócił się" if e.note == "TEZA_JUTRO" else "",
                                      "take_profit": e.take_profit, "live": price, "sessions": e.sessions,
                                      **self._hold(e),
                                      "change_pct": live.get("change_pct"), "rt": bool(live.get("rt")),
                                      "risk": risk, "first_stop": e.stop_loss,
                                      "regime": self.regimes.get(e.ticker),
                                      "r_now": round(s * (price - ref) / risk, 2) if price and risk else None,
                                      "progress": _progress(e.direction, ref, e.stop_loss, e.take_profit, price)})
            done = [e for e in j.entries if not e.is_open]
            closed = [{"ticker": e.ticker, "direction": e.direction, "status": e.status, "exit_date": e.exit_date,
                       "r": e.r_multiple, "pct": e.pct} for e in sorted(done, key=lambda e: e.exit_date or "",
                                                                       reverse=True)[:12]]
        indices = []
        for name, t in INDICES:
            live = self.prices.get(t)
            if live:
                indices.append({"name": name, "ticker": t, **live, "rt": bool(live.get("rt"))})
        feed = _read_json(out_dir / "news_feed.json", [])[:80]
        last_scan_file = out_dir / "last_scan.txt"
        return {
            "now": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "status": {**STATUS, "scan_time": cfg.scan_time, "news_interval": cfg.news_interval_min,
                       "prices_updated": self.prices.updated,
                       "live": self.live_status(),
                       "last_scan_day": last_scan_file.read_text().strip() if last_scan_file.exists() else ""},
            "account_size": cfg.account_size,
            "risk_pct": cfg.risk_per_trade_pct,
            "indices": indices,
            "scan": {"timestamp": sig.get("timestamp"), "scanned": sig.get("scanned"),
                     "sentiment": sig.get("market_sentiment"), "signals": signals,
                     "skipped": sig.get("skipped", []), "risk_note": sig.get("risk_note", ""),
                     "sieve": "\n".join(x for x in (learning.summary_line(cfg), ml.summary_line(cfg)) if x)},
            "positions": positions,
            "closed": closed,
            "stats": stats,
            "news": feed,
        }

    def chart(self, ticker: str, rng: str = "6m") -> dict:
        """Świece dzienne + EMA50/EMA200 + Ichimoku i reżim trendu (wskaźniki liczone z 3 lat)."""
        from . import telegram_bot as tb
        from .indicators import ICHI_SHIFT, add_indicators, regime_label

        t = tb.normalize_ticker(ticker)
        bars = CHART_RANGES.get(rng, 126)
        with self._charts_lock:
            hit = self._charts.get(t)
        if hit and time.time() - hit[0] < CHART_CACHE_SEC:
            full = hit[1]
        else:
            frames = data.download([t], "3y", "1d", fallback=self.cfg.data_fallback)
            df = frames.get(t)
            if df is None or df.empty:
                return {"ticker": t, "error": "Brak notowań dla tej spółki."}
            d = add_indicators(df.dropna(subset=["Open", "High", "Low", "Close"]))
            r4 = lambda v: None if v != v else round(float(v), 4)  # noqa: E731 - NaN -> None
            rows = []
            for i, (ts, r) in enumerate(d.iterrows()):
                rows.append([ts.strftime("%Y-%m-%d"), r4(r.Open), r4(r.High), r4(r.Low), r4(r.Close),
                             float(r.Volume) if r.Volume == r.Volume else 0.0,
                             r4(r.ema50) if i >= 50 else None, r4(r.ema200) if i >= 200 else None,
                             r4(r.tenkan), r4(r.kijun), r4(r.cloud_a), r4(r.cloud_b)])
            # chmura 26 sesji do przodu (policzona z ostatnich 26 świec)
            future_dates = pd.bdate_range(d.index[-1], periods=ICHI_SHIFT + 1)[1:]
            tail = d.iloc[-ICHI_SHIFT:]
            future = [[dt.strftime("%Y-%m-%d"), r4(a), r4(b)]
                      for dt, a, b in zip(future_dates, tail["lead_a"], tail["lead_b"])]
            reg = int(d["regime"].iloc[-1])
            full = {"rows": rows, "future": future, "regime": reg, "regime_label": regime_label(reg)}
            with self._charts_lock:
                self._charts[t] = (time.time(), full)
            self.regimes[t] = reg
        return {"ticker": t, "range": rng,
                "columns": ["date", "open", "high", "low", "close", "volume", "ema50", "ema200",
                            "tenkan", "kijun", "cloud_a", "cloud_b"],
                "rows": full["rows"][-bars:], "future": full["future"],
                "regime": full["regime"], "regime_label": full["regime_label"]}

    def refresh_regimes(self) -> None:
        """Reżim trendu dla spółek z sygnałów i pozycji (raz na godzinę, dane z 2 lat)."""
        from .indicators import add_indicators

        tickers = [t for t in self.watched_tickers() if t not in {x for _, x in INDICES}]
        if not tickers:
            return
        frames = data.download(sorted(set(tickers)), "2y", "1d", fallback=self.cfg.data_fallback)
        for t, df in frames.items():
            if df is not None and len(df) >= 220:
                self.regimes[t] = int(add_indicators(df)["regime"].iloc[-1])

    def analyze(self, ticker: str) -> str:
        from . import telegram_bot as tb

        t = tb.normalize_ticker(ticker)
        return tb.analyze_ticker(t, self.cfg, self.analyst)

    def chat(self, text: str) -> str:
        from . import telegram_bot as tb
        from .chat import ChatAgent

        with self._chat_lock:
            if self._chat is None:
                self._chat = ChatAgent(self.cfg, self.analyst)
            if text.strip().lower() in ("/nowa", "nowa rozmowa"):
                self._chat.reset()
                return "🆕 Zaczynamy od nowa."
            notes: list[str] = []
            if not self._chat.disabled:
                answer = self._chat.ask(text, notes.append)
                if answer is not None:
                    return "\n\n".join(notes + [answer])
            # bez Claude'a: jak w Telegramie - nazwa spółki = analiza
            tickers = tb.parse_tickers(text, strict=True)
            if not tickers:
                return "Rozmowa wymaga klucza Claude (ANTHROPIC_API_KEY). Wpisz nazwę spółki, np. NVDA albo orlen."
            return "\n\n".join(tb.analyze_ticker(t, self.cfg, self.analyst) for t in tickers)


def make_handler(app: App):
    page = (Path(__file__).parent / "dashboard.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # bez zaśmiecania okna bota
            log.debug("panel: " + fmt, *args)

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200) -> None:
            self._send(code, json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8"),
                       "application/json; charset=utf-8")

        def _allowed(self) -> bool:
            # nagłówek ustawiany tylko przez panel: obce strony w przeglądarce nie mogą wołać API
            return self.headers.get("X-ClaudeTrade") == "1"

        def do_GET(self):  # noqa: N802
            url = urllib.parse.urlparse(self.path)
            if url.path in ("/", "/index.html"):
                return self._send(200, page, "text/html; charset=utf-8")
            if url.path == "/api/ping":
                return self._json({"ok": True})
            if not self._allowed():
                return self._json({"error": "forbidden"}, 403)
            if url.path == "/api/state":
                return self._json(app.state())
            if url.path == "/api/prices":
                ts = urllib.parse.parse_qs(url.query).get("t", [""])[0]
                return self._json(app.live_prices([t for t in ts.split(",") if t]))
            if url.path == "/api/analyze":
                t = urllib.parse.parse_qs(url.query).get("t", [""])[0].strip()
                if not t:
                    return self._json({"error": "podaj spółkę"}, 400)
                try:
                    return self._json({"text": app.analyze(t)})
                except Exception as exc:  # noqa: BLE001
                    log.exception("Panel: analiza %s", t)
                    return self._json({"text": f"⚠️ Błąd analizy: {exc}"})
            if url.path == "/api/chart":
                q = urllib.parse.parse_qs(url.query)
                t = q.get("t", [""])[0].strip()
                if not t:
                    return self._json({"error": "podaj spółkę"}, 400)
                try:
                    return self._json(app.chart(t, q.get("range", ["6m"])[0]))
                except Exception as exc:  # noqa: BLE001
                    log.exception("Panel: wykres %s", t)
                    return self._json({"ticker": t, "error": f"Błąd: {exc}"})
            return self._json({"error": "not found"}, 404)

        def do_POST(self):  # noqa: N802
            if not self._allowed():
                return self._json({"error": "forbidden"}, 403)
            if self.path == "/api/stop":
                if STOP is None:
                    return self._json({"ok": False, "text": "Wyłączanie działa tylko w trybie serve."})
                threading.Timer(0.5, STOP).start()  # najpierw odpowiedź, potem wyłączenie
                return self._json({"ok": True})
            if self.path != "/api/chat":
                return self._json({"error": "forbidden"}, 403)
            try:
                n = min(int(self.headers.get("Content-Length", 0)), 20000)
                text = str(json.loads(self.rfile.read(n) or b"{}").get("text", "")).strip()
            except (ValueError, json.JSONDecodeError):
                return self._json({"error": "zły format"}, 400)
            if not text:
                return self._json({"text": "Napisz coś 🙂"})
            try:
                return self._json({"text": app.chat(text)})
            except Exception as exc:  # noqa: BLE001
                log.exception("Panel: rozmowa")
                return self._json({"text": f"⚠️ Błąd: {exc}"})

    return Handler


def start(cfg: Settings, analyst=None, port: int | None = None, live=None) -> ThreadingHTTPServer | None:
    """Uruchamia panel w tle. Zwraca serwer albo None, gdy port jest zajęty."""
    app = App(cfg, analyst, live)
    port = port or cfg.dashboard_port
    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(app))
    except OSError as exc:
        log.warning("Panel nie wystartował (port %d zajęty?): %s", port, exc)
        return None
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, name="panel", daemon=True).start()
    threading.Thread(target=app.price_loop, name="ceny", daemon=True).start()
    log.info("Panel: http://127.0.0.1:%d (ikona claudeTrade na pulpicie)", port)
    return server
