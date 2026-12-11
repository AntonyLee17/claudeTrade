"""Koszty XTB, wyniki kwartalne, sektory, wielkość pozycji, trend tygodniowy, raport tygodnia."""
from __future__ import annotations

import json
import sys
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from assistant import backtest, events, indicators, journal, report, risk, riskguard, scanner  # noqa: E402
from assistant.config import Settings  # noqa: E402
from test_assistant import cfg, make_df, with_breakout  # noqa: E402
from test_journal import bars, sig  # noqa: E402


# ------------------------------------------------------------------ koszty
def test_costs_per_market(tmp_path):
    c = Settings()
    assert risk.market_key("us_full") == "us" and risk.market_key("", "PKN.WA") == "pl" and risk.market_key("de") == "de"
    assert risk.cost_pct(c, "pl") < risk.cost_pct(c, "us")
    res = {}
    for m, t in (("us", "AAA"), ("pl", "BBB.WA")):
        j = journal.Journal(tmp_path / f"{m}.csv", costs=risk.cost_map(c))
        j.add_signals([sig(ticker=t, market=m)])
        res[m] = j.update({t: bars([(99, 101, 98, 100), (101, 103, 100, 102), (102, 111, 101, 110)])})[0].r_multiple
    assert res["us"] == pytest.approx((9 - 101 * c.cost_us / 100) / 5, abs=0.01)
    assert res["pl"] > res["us"]  # przewalutowanie USA kosztuje więcej


def test_backtest_uses_market_cost():
    df = make_df(0.003, n=800, seed=5)
    c = cfg(min_avg_turnover=0)
    us = backtest.backtest_ticker("UPCO", df, c)
    pl = backtest.backtest_ticker("UPCO.WA", df, c)
    assert us and len(us) == len(pl)
    assert sum(t.r_multiple for t in pl) > sum(t.r_multiple for t in us)


# ------------------------------------------------------------------ trend tygodniowy
def test_weekly_trend_no_lookahead():
    df = make_df(0.003, n=500, seed=1)
    w = indicators.weekly_trend(df["Close"])
    assert w.iloc[-1] == 1
    cut = df.index[400]
    changed = df.copy()
    changed.loc[changed.index > cut, "Close"] *= 0.5  # przyszłość się zmienia...
    w2 = indicators.weekly_trend(changed["Close"])
    assert (w2[w2.index <= cut] == w[w.index <= cut]).all()  # ...przeszłość nie
    c = cfg(weekly_filter=True)
    assert riskguard.quality_check(30, 1, 100, "LONG", c, True, 1.0) is None
    assert riskguard.quality_check(30, 1, 100, "LONG", c, True, 0.0)[0] == "weekly"
    assert riskguard.quality_check(30, 1, 100, "SHORT", c, True, -1.0) is None


def test_choose_weekly_runs():
    frames = {"UP": make_df(0.003, n=700, seed=5), "DN": make_df(-0.003, n=700, seed=6)}
    chosen, note = backtest.choose_weekly(frames, {"UP": "us", "DN": "us"}, {}, cfg(min_avg_turnover=0))
    assert chosen is None or chosen == {"weekly_filter": True}
    assert "tygodniow" in note.lower()


# ------------------------------------------------------------------ wielkość pozycji
def test_quality_multiplier():
    c = cfg()
    assert riskguard.quality_multiplier(c.signal_threshold + 20, c)[0] == 1.25
    assert riskguard.quality_multiplier(c.signal_threshold + 2, c)[0] == 0.75
    assert riskguard.quality_multiplier(c.signal_threshold + 8, c)[0] == 1.0

    class M:
        use, cut = True, 0.5
    assert riskguard.quality_multiplier(c.signal_threshold + 2, c, 0.51, M())[0] == 0.6
    assert riskguard.quality_multiplier(c.signal_threshold + 20, c, 0.7, M())[0] == 1.25  # górny limit
    c.quality_sizing = False
    assert riskguard.quality_multiplier(c.signal_threshold + 20, c)[0] == 1.0


# ------------------------------------------------------------------ sektory
def test_sector_limit():
    class S:
        def __init__(self, t):
            self.ticker, self.market, self.direction = t, "us", "LONG"
    c = cfg(max_per_sector=2, max_new_per_day=10, max_per_market=10, max_same_direction=10, max_open_positions=10)
    book = riskguard.Book(open=[("NVDA", "us", "LONG")])
    sect = {"NVDA": "Technologia", "AMD": "Technologia", "AVGO": "Technologia", "JPM": "Finanse"}
    taken, skipped = riskguard.select([S("AMD"), S("AVGO"), S("JPM")], book, c, sect)
    assert [s.ticker for s in taken] == ["AMD", "JPM"]
    assert skipped == [("AVGO", "już 2 pozycje z sektora Technologia")]


def test_sectors_cache_and_alias(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(events, "_yahoo_sector", lambda t: calls.append(t) or "Technology")
    c = Settings()
    c.output_dir, c.finnhub_key = str(tmp_path), ""
    assert events.sectors(c, ["AMD"]) == {"AMD": "Technologia"}
    assert events.sectors(c, ["AMD"]) == {"AMD": "Technologia"}
    assert calls == ["AMD"]  # pobrane raz na zawsze


# ------------------------------------------------------------------ wyniki kwartalne
def test_earnings_block_and_cache(tmp_path, monkeypatch):
    c = Settings()
    c.output_dir, c.finnhub_key = str(tmp_path), "klucz"
    today = date(2026, 12, 10)
    calls = []
    monkeypatch.setattr(events, "_finnhub_calendar", lambda k, d: calls.append(d) or {"NVDA": "2026-12-12"})
    monkeypatch.setattr(events, "_yahoo_next_earnings", lambda t, d: "2027-02-01")
    got = events.earnings_dates(c, ["NVDA", "AAPL", "PKN.WA"], today)
    assert got == {"NVDA": "2026-12-12", "AAPL": None, "PKN.WA": "2027-02-01"}
    events.earnings_dates(c, ["NVDA"], today)
    assert len(calls) == 1  # raz dziennie
    assert "wyniki kwartalne za 2 dni" in events.earnings_block(c, "2026-12-12", today)
    assert events.earnings_block(c, "2026-12-30", today) is None
    assert events.earnings_block(c, "2026-12-01", today) is None
    assert events.earnings_block(c, None, today) is None


def test_scan_skips_before_earnings(monkeypatch):
    frames = {"UPCO": with_breakout(make_df(0.004, seed=1), 1), "SPY": make_df(0.0005, seed=4)}
    monkeypatch.setattr(scanner, "build_universe", lambda m, e: {"UPCO": "us"})
    tomorrow = (pd.Timestamp.today() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    monkeypatch.setattr(events, "earnings_dates", lambda cfg_, tickers, today=None: {t: tomorrow for t in tickers})
    res = scanner.scan(cfg(min_avg_turnover=0, earnings_filter=True), frames=frames)
    assert res.signals == []
    assert any(t == "UPCO" and "wyniki kwartalne" in why for t, why in res.skipped)
    assert [code for _, code in res.shadows] == ["earnings"]
    monkeypatch.setattr(events, "earnings_dates", lambda cfg_, tickers, today=None: {t: None for t in tickers})
    assert [s.ticker for s in scanner.scan(cfg(min_avg_turnover=0, earnings_filter=True), frames=frames).signals] == ["UPCO"]


# ------------------------------------------------------------------ raport tygodnia
def test_weekly_report(tmp_path):
    c = Settings()
    c.output_dir, c.journal_path, c.learning, c.ml = str(tmp_path), str(tmp_path / "d.csv"), False, False
    j = journal.Journal(c.journal_path)
    j.add_signals([sig(ticker="AAA", date="2026-12-07"), sig(ticker="BBB", date="2026-12-07", sl=99, tp=130)])
    j.update({"AAA": bars([(99, 101, 98, 100), (101, 103, 100, 102), (102, 111, 101, 110)], "2026-12-07"),
              "BBB": bars([(99, 101, 98, 100), (101, 103, 100, 102), (102, 104, 98, 99)], "2026-12-07")})
    j.save()
    text = report.week_text(c, date(2026, 12, 11))
    assert "Zamknięte: 2" in text and "najlepsza: LONG AAA" in text and "najgorsza: LONG BBB" in text
    fri = datetime(2026, 12, 11, 23, 30)
    assert report.due(fri, "", "22:40") and not report.due(fri, report.week_id(fri), "22:40")
    assert not report.due(datetime(2026, 12, 11, 20, 0), "", "22:40")
    assert not report.due(datetime(2026, 12, 9, 23, 30), "", "22:40")
    assert report.due(datetime(2026, 12, 12, 10, 0), "", "22:40")


# ------------------------------------------------------------------ czas trzymania pozycji
def test_hold_estimate(tmp_path):
    from assistant import hold, ml, notifier
    from assistant.signals import Signal

    c = Settings()
    c.output_dir = str(tmp_path)
    assert hold.estimate(c, "us", "LONG", 70) is None
    assert "do 28 dni" in hold.text(None, 20)
    assert hold.text({"lo": 4, "med": 7, "hi": 12, "n": 50}, 20) == "zwykle 6–17 dni (mediana 10 dni), maks. 28 dni"
    rng = np.random.default_rng(0)
    n = 200
    pd.DataFrame({"date": "2025-01-01", "ticker": "X", "market": ["us_full"] * n, "direction": "LONG",
                  "abs_score": rng.uniform(60, 90, n), "r": 0.1, "sesje": rng.integers(3, 15, n)}).to_csv(
        tmp_path / "ml_dane.csv", index=False)
    est = hold.estimate(c, "us", "LONG", 72)
    assert est and 3 <= est["lo"] <= est["med"] <= est["hi"] <= 15 and est["zrodlo"] == "historia"
    assert hold.estimate(c, "pl", "SHORT", 72)["n"] >= 30  # za mało danych dla PL - szerszy zbiór
    t = hold.text(est, 20)
    assert t.startswith("zwykle") and "maks. 28 dni" in t
    s = Signal("AAA", "us", "LONG", 70, 72, 100, 95, 110, 3.3, 60, 30, 1, 100, "2026-12-01", hold=t)
    assert "⏳ Przewidywany czas: zwykle" in notifier.format_signal(s)
    # zbiór ML zapisuje długość pozycji
    frames = {"UPCO": make_df(0.003, n=500, seed=5)}
    data = ml.build_dataset(frames, {"UPCO": "us"}, {}, cfg(min_avg_turnover=0))
    assert "sesje" in data.columns and (data["sesje"] >= 1).all() and (data["sesje"] <= 20).all()


# ------------------------------------------------------------------ rozliczanie w trakcie sesji
def _hist_to_today(last_rows):
    """40 spokojnych sesji historii + podane świece; ostatnia świeca = dzisiaj."""
    n = 40 + len(last_rows)
    idx = pd.bdate_range(end=pd.Timestamp.now().normalize(), periods=n)
    if idx[-1].strftime("%Y-%m-%d") != pd.Timestamp.now().strftime("%Y-%m-%d"):
        pytest.skip("weekend - dzisiejszej sesji nie ma")
    rows = [(100, 101, 99, 100)] * 40 + list(last_rows)
    return pd.DataFrame(rows, columns=["Open", "High", "Low", "Close"], index=idx).assign(Volume=1e6), idx


def test_partial_today_bar(tmp_path):
    rows = [(100, 101, 99, 100), (100, 102, 99.5, 101), (101, 130, 100.5, 128)]  # sygnał, wejście, dziś: skok
    df, idx = _hist_to_today(rows)
    sig_date = idx[-3].strftime("%Y-%m-%d")
    out = {}
    for partial in (False, True):
        j = journal.Journal(tmp_path / f"t{partial}.csv", exit_mode="trail", trail_atr=1.0, partial_today=partial)
        j.add_signals([sig(date=sig_date, sl=95, tp=110)])
        j.update({"AAA": df})
        out[partial] = j.entries[0]
    assert out[False].current_stop > 110  # zamknięta świeca ze skokiem podciąga stop wysoko
    assert out[True].current_stop < 101  # niedokończona - jeszcze nie (tylko wczorajsza świeca)
    assert out[True].is_open
    # trafienie stopu w trakcie dzisiejszej sesji liczy się od razu
    rows = [(100, 101, 99, 100), (100, 102, 99.5, 101), (101, 101.5, 90, 92)]
    df, idx = _hist_to_today(rows)
    j = journal.Journal(tmp_path / "sl.csv", partial_today=True)
    j.add_signals([sig(date=idx[-3].strftime("%Y-%m-%d"), sl=95, tp=110)])
    e = j.update({"AAA": df})[0]
    assert (e.status, e.exit_price) == ("SL", 95)


def test_finnhub_symbols():
    from assistant import live
    f = live.LiveFeed("k")
    got = []
    f.listeners.append(lambda t, p: got.append((t, p)))
    f.watch(["BRK-B"])
    f.on_message(json.dumps({"type": "trade", "data": [{"s": "BRK.B", "p": 450.0, "t": 1e15}]}))
    assert f.get("BRK-B", max_age=1e12)[0] == 450.0 and got == [("BRK-B", 450.0)]


def test_dataset_stale(tmp_path):
    from assistant import ml
    c = Settings()
    c.output_dir = str(tmp_path)
    assert not ml.dataset_stale(c)
    (tmp_path / "ml_dane.csv").write_text("date\n")
    assert ml.dataset_stale(c)  # brak podpisu = stara wersja
    (tmp_path / "ml_dane.json").write_text(json.dumps(ml.dataset_signature(c)))
    assert not ml.dataset_stale(c)
    c.cost_us = 0.2
    assert ml.dataset_stale(c)


# ------------------------------------------------------------------ filtr kosztów
def test_cost_filter():
    c = cfg(max_cost_r=0.2)
    # stop 1.5 x ATR 2 = 3% ceny: USA 1.2% -> 0.4 R (odrzucony), GPW 0.2% -> 0.07 R (ok)
    q = riskguard.quality_check(30, 2, 100, "LONG", c, True, None, risk.cost_pct(c, "us"))
    assert q[0] == "cost" and "0.40 R" in q[1]
    assert riskguard.quality_check(30, 2, 100, "LONG", c, True, None, risk.cost_pct(c, "pl")) is None
    # szeroki stop (zmienna spółka): ten sam koszt to mniejszy ułamek ryzyka
    assert riskguard.quality_check(30, 5, 100, "LONG", c, True, None, risk.cost_pct(c, "us")) is None
    c.max_cost_r = 0
    assert riskguard.quality_check(30, 2, 100, "LONG", c, True, None, 1.2) is None


def test_scan_cost_filter(monkeypatch):
    frames = {"UPCO": with_breakout(make_df(0.004, seed=1), 1), "SPY": make_df(0.0005, seed=4)}
    monkeypatch.setattr(scanner, "build_universe", lambda m, e: {"UPCO": "us"})
    res = scanner.scan(cfg(min_avg_turnover=0, max_cost_r=0.1), frames=frames)
    assert res.signals == [] and [code for _, code in res.shadows] == ["cost"]
    res = scanner.scan(cfg(min_avg_turnover=0, max_cost_r=0), frames=frames)
    assert any(r.startswith("koszt XTB ~") for r in res.signals[0].reasons)


def test_bootstrap_cost_knob(tmp_path):
    from assistant import learning
    rng = np.random.default_rng(0)
    n = 2000
    stop_like = rng.uniform(0.8, 4, n)  # "zmienność" = ATR% ; stop = 1.5x
    market = np.where(rng.random(n) < 0.5, "us", "pl")
    cost = np.where(market == "us", 1.2, 0.2)
    costr = cost / (stop_like * 1.5)
    r = rng.normal(0.15, 1, n) - costr * 2  # drogie transakcje wyraźnie gorsze
    hist = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=n, freq="D").astype(str), "market": market,
                         "abs_score": 80, "r": r, "adx": 0.8, "zmienność": stop_like, "zgodny_z_rynkiem": 1.0})
    c = Settings()
    c.output_dir, c.max_cost_r = str(tmp_path), 0
    vals, changes = learning.bootstrap(c, hist)
    assert 0 < vals.get("max_cost_r", 0) <= 0.4, changes
    # stary start na historii (wersja 1) uruchamia się jeszcze raz
    learning.save_state(c, {"bootstrap": "2026-01-01"})
    assert learning.apply_bootstrap(c, hist)
    assert learning.load_state(c)["bootstrap_v"] == learning.BOOT_VERSION
    assert learning.apply_bootstrap(c, hist) == []


def test_weekly_report_sieve_changes_clean():
    from assistant import report

    hist = [{"data": "2026-12-01", "zmiana": "minimalny ADX: 18 → 20"},
            {"data": "2026-12-07", "zmiana": "start na historii: obecne ustawienia sita są najlepsze"},
            {"data": "2026-12-08", "zmiana": "start na historii: obecne ustawienia sita są najlepsze"},
            {"data": "2026-12-09", "zmiana": "start na historii: minimalny ADX: 20 → 28"},
            {"data": "2026-12-10", "zmiana": "potwierdzenie tygodniowe bez zmian"},
            {"data": "2026-12-10", "zmiana": "start na historii: minimalny ADX: 28 → 26"}]
    assert report.sieve_changes(hist, "2026-12-05") == ["minimalny ADX: 20 → 28", "minimalny ADX: 28 → 26"]
    assert report.sieve_changes(hist[1:3], "2026-12-05") == []
