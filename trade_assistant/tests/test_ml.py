"""Uczenie maszynowe: model uczy się prawdziwej zależności, odrzuca szum, nie zagląda w przyszłość."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from assistant import ml, riskguard, scanner  # noqa: E402
from assistant.journal import Journal  # noqa: E402
from assistant.signals import score_frame  # noqa: E402
from test_assistant import cfg, make_df, with_breakout  # noqa: E402


def synthetic(n=3000, signal=True, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 1, (n, len(ml.FEATURES)))
    if signal:  # zysk zależy od 2 cech (adx, siła względna) + szum
        logit = 1.2 * X[:, ml.FEATURES.index("adx")] + 0.8 * X[:, ml.FEATURES.index("siła_wzgl")] - 0.7
        win = rng.random(n) < 1 / (1 + np.exp(-logit))
    else:
        win = rng.random(n) < 0.35
    r = np.where(win, 2.0, -1.0) - 0.05
    dates = pd.bdate_range("2021-01-01", periods=n).astype(str)
    df = pd.DataFrame(X, columns=ml.FEATURES)
    df.insert(0, "r", r)
    df.insert(0, "abs_score", rng.uniform(45, 95, n))
    df.insert(0, "direction", "LONG")
    df.insert(0, "market", "us")
    df.insert(0, "ticker", "X")
    df.insert(0, "date", dates)
    return df


def test_model_learns_real_pattern():
    m = ml.train(synthetic(signal=True), cfg(signal_threshold=45, min_adx=0, max_stop_pct=1e9, market_filter=False))  # sam model, bez filtrów
    assert m.use, m.metrics
    assert m.metrics["auc_test"] > 0.65
    assert m.metrics["model_R"] > m.metrics["strategia_R"]
    top = set(np.argsort(-np.abs(m.w))[:2])
    assert top == {ml.FEATURES.index("adx"), ml.FEATURES.index("siła_wzgl")}


def test_model_rejects_noise():
    m = ml.train(synthetic(signal=False, seed=3), cfg())
    assert not m.use  # na czystym szumie model nie może się włączyć


def test_too_little_data_means_off():
    m = ml.train(synthetic(n=150), cfg())
    assert not m.use and "uwaga" in m.metrics


def test_chronological_split_has_embargo():
    m = ml.train(synthetic(), cfg())
    mt = m.metrics
    assert mt["trening"] + mt["walidacja"] + mt["test"] < mt["przyklady"]  # przerwy między częściami


def test_save_load_roundtrip(tmp_path):
    c = cfg(ml=True, output_dir=str(tmp_path))
    m = ml.train(synthetic(), c)
    ml.save(c, m)
    back = ml.load(c)
    x = synthetic(n=5).loc[:, ml.FEATURES].to_numpy()
    assert np.allclose(back.prob(x), m.prob(x)) and back.use == m.use
    assert "Model ML" in ml.summary_line(c) and "Test" in ml.describe(c)
    c.ml = False
    assert ml.load(c) is None


def test_features_no_lookahead_and_consistent():
    df = make_df(0.003, seed=1)
    full = ml.raw_table(score_frame(df))
    cut = ml.raw_table(score_frame(df.iloc[:-40]))
    pd.testing.assert_frame_equal(full.iloc[250:-40], cut.iloc[250:], check_exact=False, rtol=1e-6)
    d = score_frame(df)
    one = ml.raw_from_row(d.iloc[-1])
    for k, v in one.items():
        assert np.isclose(v, full.iloc[-1][k], equal_nan=True), k
    # kierunek: SHORT odwraca cechy kierunkowe
    lng, sht = ml.directed(one, "LONG", True), ml.directed(one, "SHORT", True)
    assert np.isclose(lng[0], -sht[0]) and np.isclose(lng[6], sht[6])


def test_build_dataset_and_scan_gate(tmp_path):
    c = cfg(ml=True, output_dir=str(tmp_path), min_avg_turnover=0)
    frames = {"UPCO": make_df(0.002, n=700, seed=1, vol=0.02), "DNCO": make_df(-0.002, n=700, seed=2, vol=0.02),
              "SPY": make_df(0.0005, n=700, seed=4)}
    data = ml.build_dataset(frames, {"UPCO": "us", "DNCO": "us"}, {"us": "SPY"}, c)
    assert len(data) > 20 and set(data["direction"]) <= {"LONG", "SHORT"}
    assert data[ml.FEATURES].notna().all().all()
    # model, który "zawsze odrzuca": skan musi odesłać sygnał do cienia z kodem ml
    m = ml.train(synthetic(), c)
    m.use, m.cut = True, 1.01
    ml.save(c, m)
    f2 = {"UPCO": with_breakout(make_df(0.004, seed=1), 1), "SPY": make_df(0.003, seed=4)}
    orig = scanner.build_universe
    scanner.build_universe = lambda mk, e: {"UPCO": "us"}
    try:
        res = scanner.scan(c, frames=f2, book=riskguard.Book())
    finally:
        scanner.build_universe = orig
    assert not res.signals and [code for _, code in res.shadows] == ["ml"]
    sig = res.shadows[0][0]
    assert sig.ml_prob is not None and len(sig.features) == len(ml.FEATURES)
    # cechy zapisują się w dzienniku i wracają do nauki
    j = Journal(tmp_path / "c.csv")
    j.add_signals([sig], ["ml"])
    j.entries[0].status, j.entries[0].r_multiple = "TP", 2.0
    j.save()
    live = ml.live_dataset(Journal(tmp_path / "c.csv").entries)
    assert len(live) == 1 and np.allclose(live[ml.FEATURES].to_numpy()[0], sig.features, atol=1e-4)
