"""Cel skuteczności: dobór TP/SL na historii (backtest.level_grid / choose_levels) i komenda /skutecznosc."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from assistant import backtest, telegram_bot  # noqa: E402
from test_assistant import cfg, make_df  # noqa: E402


def row(rr, sm, win, r, n=200, h1=None, h2=None, current=False):
    half = lambda w, rr_: {"transakcje": n // 2, "win_rate_%": w, "sredni_R": rr_}  # noqa: E731
    return {"ustawienia": {"reward_risk": rr, "atr_stop_mult": sm, "thesis_exit": False, "exit_mode": "fixed",
                           "max_stop_pct": 8.0},
            "obecny": current, "transakcje": n, "win_rate_%": win, "sredni_R": r, "suma_R": r * n,
            "1_polowa": h1 or half(win, r), "2_polowa": h2 or half(win, r)}


def test_choose_levels_picks_best_profitable_above_target():
    rows = [row(2.0, 1.5, 38.0, 0.10, current=True), row(1.0, 2.0, 56.0, 0.08), row(0.75, 2.5, 63.0, 0.05),
            row(1.25, 2.0, 52.0, 0.12)]
    chosen, note = backtest.choose_levels(rows, 50)
    assert chosen["reward_risk"] == 1.25 and chosen["atr_stop_mult"] == 2.0 and chosen["exit_mode"] == "fixed"
    assert "52.0%" in note


def test_choose_levels_never_trades_profit_for_win_rate():
    rows = [row(2.0, 1.5, 38.0, 0.10, current=True), row(0.75, 3.0, 70.0, -0.05)]
    chosen, note = backtest.choose_levels(rows, 50)
    assert chosen is None and "nieosiągalny" in note and "38.0%" in note


def test_choose_levels_needs_both_halves():
    bad_half = {"transakcje": 100, "win_rate_%": 40.0, "sredni_R": 0.1}
    rows = [row(2.0, 1.5, 38.0, 0.10, current=True), row(1.0, 2.0, 55.0, 0.2, h2=bad_half)]
    assert backtest.choose_levels(rows, 50)[0] is None


def test_choose_levels_keeps_current_when_already_good():
    rows = [row(1.0, 2.0, 55.0, 0.10, current=True), row(1.25, 2.0, 52.0, 0.11)]
    chosen, note = backtest.choose_levels(rows, 50)
    assert chosen is None and "bez zmian" in note


def test_level_grid_on_history():
    frames = {"UP": make_df(0.002, n=500, seed=1), "DN": make_df(-0.002, n=500, seed=2),
              "SPY": make_df(0.0005, n=500, seed=4)}
    c = cfg(min_avg_turnover=0)
    rows = backtest.level_grid(frames, {"UP": "us", "DN": "us"}, {"us": "SPY"}, c)
    assert sum(r["obecny"] for r in rows) == 1
    assert len(rows) == len(backtest.level_variants(c)) + (0 if any(
        v == rows[0]["ustawienia"] for v in backtest.level_variants(c)) else 1)
    with_trades = [r for r in rows if r.get("transakcje")]
    assert with_trades
    # bliższy TP przy tym samym SL = częściej wygrana
    by = {(r["ustawienia"]["reward_risk"], r["ustawienia"]["atr_stop_mult"], r["ustawienia"]["thesis_exit"]): r
          for r in with_trades if not r["obecny"]}
    near, far = by.get((0.75, 2.0, False)), by.get((2.0, 2.0, False))
    if near and far:
        assert near["win_rate_%"] >= far["win_rate_%"]
    text = backtest.format_levels(rows, 50, "2y")
    assert "cel 50%" in text and "TP" in text


def test_skutecznosc_command(tmp_path):
    c = cfg(output_dir=str(tmp_path))
    out = []
    telegram_bot.handle("/skutecznosc", c, None, out.append)
    assert "Jeszcze nie ma" in out[-1]
    (tmp_path / "skutecznosc.txt").write_text("🎯 tabela", encoding="utf-8")
    telegram_bot.handle("/skutecznosc", c, None, out.append)
    assert out[-1] == "🎯 tabela"


def test_retrain_chooses_levels_and_reports(tmp_path):
    from assistant import learning, ml

    frames = {f"T{i}": make_df(0.0015 * (1 if i % 2 else -1), n=700, seed=10 + i) for i in range(6)}
    frames["SPY"] = make_df(0.0004, n=700, seed=4)
    uni = {t: "us" for t in frames if t != "SPY"}
    c = cfg(output_dir=str(tmp_path), min_avg_turnover=0, learning=True, ml=True, target_win_rate=50.0)
    model = ml.retrain(c, [], frames=frames, universe=uni, benches={"us": "SPY"})
    assert model.metrics.get("poziomy")
    assert (tmp_path / "skutecznosc.txt").exists()
    lv = learning.load_state(c).get("values", {})
    if "reward_risk" in lv:  # wybrane TP/SL obowiązują w skanerze przez sito
        eff = learning.effective(c)
        assert eff.reward_risk == lv["reward_risk"] and eff.exit_mode == "fixed"
    assert "🎯" in ml.describe(c, model)


def test_hold_variants_grid():
    frames = {"UP": make_df(0.002, n=500, seed=1), "SPY": make_df(0.0005, n=500, seed=4)}
    c = cfg(min_avg_turnover=0)
    rows = backtest.level_grid(frames, {"UP": "us"}, {"us": "SPY"}, c, backtest.hold_variants(c))
    holds = sorted(r["ustawienia"]["journal_max_hold"] for r in rows)
    assert holds == sorted(set(backtest.LEVEL_HOLD) | {c.journal_max_hold})
    assert sum(r["obecny"] for r in rows) == 1
    assert all(r["ustawienia"]["reward_risk"] == c.reward_risk for r in rows)


def test_level_variants_stop_on_profit_below_tp():
    vs = backtest.level_variants(cfg())
    assert all(v["be_trigger_r"] < v["reward_risk"] for v in vs)
    assert any(v["be_trigger_r"] for v in vs) and len(vs) == len({tuple(sorted(v.items())) for v in vs})
