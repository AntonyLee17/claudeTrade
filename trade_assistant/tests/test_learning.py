"""Uczące się sito: dziennik cieni, luzowanie / zaostrzanie progów, blokady grup, reset."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from assistant import learning, riskguard, scanner  # noqa: E402
from assistant.journal import Entry, Journal  # noqa: E402
from test_assistant import cfg, make_df, with_breakout  # noqa: E402


def lcfg(tmp_path, **kw):
    c = cfg(learning=True, output_dir=str(tmp_path), journal_path=str(tmp_path / "dziennik.csv"), **kw)
    return c


def closed(i, r, code="", market="us", direction="LONG", score=70.0, adx=25.0, date="2026-11-01", market_ok=True):
    return Entry(f"{date}:{code}{i}:{direction}", date, f"T{i}", market, direction, 100, 97, 106, score,
                 status="TP" if r > 0 else "SL", exit_date=date, r_multiple=r, code=code, adx=adx, market_ok=market_ok)


def test_loosens_when_rejected_would_win(tmp_path):
    c = lcfg(tmp_path)
    pos = [closed(i, -0.2, score=90, adx=40) for i in range(15)]
    sh = [closed(100 + i, 1.0 if i % 3 else -1.0, code="adx", adx=18) for i in range(24)]  # średnio +0.33 R
    state, changes = learning.learn(c, pos, sh, today="2026-12-01")
    assert state["values"]["min_adx"] == c.min_adx - 2
    assert len(changes) == 1 and "ADX" in changes[0]
    # po zmianie liczą się tylko nowe transakcje: druga runda na tych samych danych nic nie zmienia
    learning.save_state(c, state)
    state2, changes2 = learning.learn(c, pos, sh, today="2026-12-02")
    assert not changes2 and state2["values"]["min_adx"] == c.min_adx - 2
    assert learning.effective(c).min_adx == c.min_adx - 2


def test_no_change_with_too_little_data(tmp_path):
    c = lcfg(tmp_path)
    sh = [closed(i, 2.0, code="score", score=60) for i in range(5)]
    state, changes = learning.learn(c, [], sh)
    assert not changes and not state["values"]


def test_tightens_threshold_when_weak_signals_lose(tmp_path):
    c = lcfg(tmp_path)
    pos = [closed(i, -0.5, score=c.signal_threshold + 3) for i in range(16)]
    state, changes = learning.learn(c, pos, [], today="2026-12-01")
    assert state["values"]["signal_threshold"] == c.signal_threshold + 5
    assert any("próg oceny" in x for x in changes)


def test_bounds_respected(tmp_path):
    c = lcfg(tmp_path, signal_threshold=80)
    pos = [closed(i, -0.5, score=82) for i in range(16)]
    state, _ = learning.learn(c, pos, [])
    assert "signal_threshold" not in state["values"]


def test_group_block_and_unblock(tmp_path):
    c = lcfg(tmp_path)
    pos = [closed(i, -0.6, market="pl", direction="SHORT", score=90, adx=40) for i in range(20)]
    state, changes = learning.learn(c, pos, [], today="2026-12-01")
    assert ["pl", "SHORT"] in state["blocked"]
    learning.save_state(c, state)
    assert ("pl", "SHORT") in learning.blocked(c)
    sh = [closed(50 + i, 1.0, code="sito", market="pl", direction="SHORT", score=90, adx=40) for i in range(20)]
    state2, changes2 = learning.learn(c, pos, sh, today="2026-12-20")
    assert ["pl", "SHORT"] not in state2["blocked"] and any("odblokowane" in x for x in changes2)


def test_learning_disabled(tmp_path):
    c = lcfg(tmp_path)
    learning.save_state(c, {"values": {"signal_threshold": 75}, "blocked": [["us", "LONG"]]})
    c.learning = False
    assert learning.effective(c).signal_threshold == c.signal_threshold and not learning.blocked(c)


def test_scan_records_shadows(tmp_path):
    c = lcfg(tmp_path, min_avg_turnover=0, min_adx=99)  # ADX nie do spełnienia -> wszystko do cienia
    frames = {"UPCO": with_breakout(make_df(0.004, seed=1), 1), "SPY": make_df(0.003, seed=4)}
    scanner.build_universe, orig = (lambda m, e: {"UPCO": "us"}), scanner.build_universe
    try:
        res = scanner.scan(c, frames=frames, book=riskguard.Book())
    finally:
        scanner.build_universe = orig
    assert not res.signals
    assert [code for _, code in res.shadows] == ["adx"]
    sj = Journal(tmp_path / "cienie.csv")
    sj.add_signals([s for s, _ in res.shadows], [code for _, code in res.shadows])
    sj.save()
    back = Journal(tmp_path / "cienie.csv").entries[0]
    assert back.code == "adx" and back.adx and back.market_ok is True


def test_reset_archives_everything(tmp_path):
    c = lcfg(tmp_path)
    j = Journal(c.journal_path)
    j.entries.append(closed(1, 1.0))
    j.save()
    learning.save_state(c, {"values": {"signal_threshold": 70}})
    archived = learning.reset_all(c)
    assert len(archived) == 2
    assert Journal(c.journal_path).entries == []  # pusty dziennik, nie brak pliku
    assert learning.load_state(c) == {}
    assert len(list(tmp_path.glob("*_archiwum_*"))) == 2


def boot_hist(n=2000, seed=0, pattern=True):
    rng = np.random.default_rng(seed)
    from assistant import ml
    adx = rng.uniform(10, 45, n)
    win_p = np.where(adx >= 26, 0.5, 0.25) if pattern else np.full(n, 0.34)
    r = np.where(rng.random(n) < win_p, 2.0, -1.0)
    df = pd.DataFrame(0.0, index=range(n), columns=ml.FEATURES)
    df["adx"] = adx / 50
    df["zmienność"] = rng.uniform(1, 4, n)  # stop 1,5-6%
    df["zgodny_z_rynkiem"] = 1.0
    df.insert(0, "r", r)
    df.insert(0, "abs_score", rng.uniform(66, 95, n))
    df.insert(0, "date", pd.bdate_range("2020-01-01", periods=n).astype(str))
    return df


def test_bootstrap_finds_better_adx(tmp_path):
    c = lcfg(tmp_path)
    values, changes = learning.bootstrap(c, boot_hist())
    assert values.get("min_adx", 0) >= 24 and changes
    assert learning.apply_bootstrap(c, boot_hist())  # pierwszy raz: zapisuje
    assert learning.effective(c).min_adx == values["min_adx"]
    assert learning.load_state(c)["since"]["adx"]
    assert learning.apply_bootstrap(c, boot_hist()) == []  # drugi raz nic (dopiero po resecie)


def test_bootstrap_no_change_on_noise(tmp_path):
    c = lcfg(tmp_path)
    values, _ = learning.bootstrap(c, boot_hist(pattern=False, seed=5))
    assert values == {}
