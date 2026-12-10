"""Wykrywanie trendu (reżim), Ichimoku i porównanie wariantów strategii."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from assistant import backtest, indicators, signals  # noqa: E402
from assistant.config import Settings  # noqa: E402
from test_assistant import make_df  # noqa: E402


def sideways(n=400, seed=3):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2023-01-02", periods=n)
    close = 100 + np.sin(np.arange(n) / 6) * 2 + rng.normal(0, 0.3, n)
    return pd.DataFrame({"Open": close, "High": close + 0.6, "Low": close - 0.6, "Close": close,
                         "Volume": 1e6}, index=idx)


def test_ichimoku_no_lookahead():
    df = make_df(0.003, seed=1)
    full = indicators.ichimoku(df)
    cut = indicators.ichimoku(df.iloc[:-30])
    # chmura pod ceną w dniu t zależy tylko od danych do t
    pd.testing.assert_series_equal(full["cloud_a"].iloc[:-30], cut["cloud_a"], check_names=False)
    assert np.isclose(full["cloud_a"].iloc[-1], full["lead_a"].iloc[-27])


def test_regime_detects_trends_and_sideways():
    up = indicators.add_indicators(make_df(0.004, seed=1))
    down = indicators.add_indicators(make_df(-0.004, seed=2))
    flat = indicators.add_indicators(sideways())
    assert up["regime"].iloc[-60:].mean() > 0.8
    assert down["regime"].iloc[-60:].mean() < -0.8
    assert (flat["regime"].iloc[-100:] == 0).mean() > 0.8
    assert set(up["regime"].unique()) <= {-2, -1, 0, 1, 2}


def test_regime_labels():
    assert indicators.regime_label(2).startswith("🌤️")
    assert indicators.regime_label(-2).startswith("⛈️")
    assert indicators.regime_label(1).startswith("🌥️") and indicators.regime_label(-1).startswith("🌧️")
    assert indicators.regime_label(0) == "konsolidacja (brak trendu)"


def test_ichimoku_points_only_in_trend():
    d = signals.score_frame(sideways(), use_ichimoku=True)
    assert (d["sc_ichimoku"][d["regime"] == 0] == 0).all()
    up = signals.score_frame(make_df(0.004, seed=1), use_ichimoku=True)
    assert up["sc_ichimoku"].iloc[-30:].mean() > 10


def test_trend_filter_blocks_counter_trend():
    assert signals.direction_from_score(80, 110, 100, 55, True, regime=0) is None
    assert signals.direction_from_score(80, 110, 100, 55, True, regime=1) == "LONG"
    assert signals.direction_from_score(-80, 90, 100, 55, True, regime=-2) == "SHORT"
    assert signals.direction_from_score(80, 110, 100, 55, True) == "LONG"  # bez filtra jak dawniej


def test_compare_variants_and_verdict():
    cfg = Settings()
    cfg.min_avg_turnover = 0
    frames = {"UP": make_df(0.003, n=700, seed=5), "DN": make_df(-0.003, n=700, seed=6), "FL": sideways(700)}
    res = backtest.compare_variants(frames, {"UP": "us", "DN": "us", "FL": "us"}, {}, cfg)
    assert list(res) == [v[0] for v in backtest.VARIANTS if v[0] != "Bez potwierdzenia tygodniowego"]  # obecna = bez filtra
    assert res["Obecna strategia"]["transakcje"] >= res["Tylko w trendzie"]["transakcje"]
    text = backtest.format_comparison(res, "3y", 3)
    assert "Porównanie strategii" in text and "Tylko w trendzie" in text


def test_verdict_requires_stable_gain():
    def st(r, n=50, dd=5, h1=None, h2=None):
        half = lambda v: {"transakcje": n // 2, "sredni_R": v}  # noqa: E731
        return {"transakcje": n, "sredni_R": r, "max_drawdown_R": dd,
                "1_polowa": half(r if h1 is None else h1), "2_polowa": half(r if h2 is None else h2)}
    base = st(0.10)
    assert backtest.verdict({"Obecna strategia": base, "Tylko w trendzie": st(0.20)}) == "Tylko w trendzie"
    # lepszy tylko w jednej połowie = przypadek
    assert backtest.verdict({"Obecna strategia": base, "Tylko w trendzie": st(0.20, h1=0.05, h2=0.35)}) is None
    # za mało transakcji
    assert backtest.verdict({"Obecna strategia": base, "Tylko w trendzie": st(0.30, n=10)}) is None
