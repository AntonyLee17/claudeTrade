"""Testy pobierania danych: Stooq jako zapas dla Yahoo (bez internetu)."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from assistant import data  # noqa: E402

CSV = "Date,Open,High,Low,Close,Volume\n2026-12-07,10,11,9,10.5,1000\n2026-12-08,10.5,12,10,11.5,1500\n"
CSV_NO_VOLUME = "Date,Open,High,Low,Close\n2026-12-07,4.2,4.3,4.1,4.25\n"


def test_stooq_symbol_mapping():
    assert data.stooq_symbol("AAPL") == "aapl.us"
    assert data.stooq_symbol("BRK-B") == "brk-b.us"
    assert data.stooq_symbol("PKN.WA") == "pkn"
    assert data.stooq_symbol("SAP.DE") == "sap.de"
    assert data.stooq_symbol("WIG20.WA") == "wig20"
    assert data.stooq_symbol("^GDAXI") == "^dax"
    assert data.stooq_symbol("USDPLN=X") == "usdpln"


def fake_get(responses):
    calls = []

    def get(url, params=None, **kw):
        calls.append(params["s"])
        text = responses.get(params["s"], "No data")
        return SimpleNamespace(text=text, raise_for_status=lambda: None)

    return get, calls


def test_stooq_parses_csv_and_rejects_text(monkeypatch):
    get, _ = fake_get({"aapl.us": CSV, "usdpln": CSV_NO_VOLUME, "limit.us": "Exceeded the daily hits limit"})
    monkeypatch.setattr(data.requests, "get", get)
    df = data.stooq_download("AAPL")
    assert list(df.columns) == data.REQUIRED and len(df) == 2 and df["Close"].iloc[-1] == 11.5
    fx = data.stooq_download("USDPLN=X")
    assert fx is not None and fx["Volume"].iloc[0] == 0
    assert data.stooq_download("LIMIT") is None
    assert data.stooq_download("NOPE") is None


def test_download_uses_stooq_only_for_missing(monkeypatch):
    yahoo_df = pd.DataFrame({"Open": [1.0], "High": [1.0], "Low": [1.0], "Close": [1.0], "Volume": [1.0]},
                            index=pd.to_datetime(["2026-12-08"]))
    monkeypatch.setattr(data, "yahoo_download", lambda t, p, i, c: {"MSFT": yahoo_df})
    get, calls = fake_get({"pkn": CSV})
    monkeypatch.setattr(data.requests, "get", get)
    monkeypatch.setattr(data.time, "sleep", lambda s: None)
    out = data.download(["MSFT", "PKN.WA", "GONE"], "2y", "1d")
    assert set(out) == {"MSFT", "PKN.WA"}
    assert out["MSFT"] is yahoo_df
    assert calls == ["pkn", "gone.us"]  # MSFT nie było pytane w Stooq


def test_no_stooq_for_intraday_or_when_disabled(monkeypatch):
    monkeypatch.setattr(data, "yahoo_download", lambda t, p, i, c: {})
    get, calls = fake_get({"pkn": CSV})
    monkeypatch.setattr(data.requests, "get", get)
    assert data.download(["PKN.WA"], "2y", "1h") == {}
    assert data.download(["PKN.WA"], "2y", "1d", fallback=False) == {}
    assert calls == []


def test_stooq_stops_after_consecutive_failures(monkeypatch):
    get, calls = fake_get({})
    monkeypatch.setattr(data.requests, "get", get)
    monkeypatch.setattr(data.time, "sleep", lambda s: None)
    out = data.stooq_fill([f"T{i}" for i in range(50)], "2y", max_consecutive_fail=8)
    assert out == {} and len(calls) == 8
