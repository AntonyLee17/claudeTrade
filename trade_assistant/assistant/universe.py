"""Lista spółek do skanowania (tickery w formacie Yahoo Finance).

Wszystkie są dostępne na XTB jako akcje lub CFD na akcje.
Niepoprawny lub wycofany ticker zostanie po prostu pominięty przy pobieraniu danych.
"""
from __future__ import annotations

import csv
import io
import logging

import requests

log = logging.getLogger(__name__)

# Duże, płynne spółki z USA (S&P 100 + popularne spółki wzrostowe)
US = """
AAPL MSFT NVDA AMZN GOOGL META TSLA AVGO BRK-B JPM LLY V UNH XOM MA JNJ PG HD COST MRK ABBV
CVX CRM BAC NFLX AMD PEP KO ADBE TMO WMT LIN ACN MCD CSCO ABT ORCL DIS INTC WFC DHR CMCSA
VZ TXN PM INTU AMGN IBM QCOM CAT NOW GE UNP SPGI HON AMAT ISRG LOW GS BKNG RTX ELV T
PFE SBUX BLK NEE MS DE PLD MDT LMT SYK GILD ADP MDLZ TJX ADI MMC VRTX C CVS REGN SCHW
CB BA MU LRCX PANW SNPS CDNS KLAC UBER ABNB PYPL SHOP PLTR COIN CRWD SNOW MRVL ARM SMCI
NKE F GM MO BMY UPS FDX DELL HPQ ANET TGT KHC SQ RIVN LCID SOFI HOOD MSTR DDOG ZS NET
""".split()

# GPW: WIG20 + część mWIG40
PL = """
PKO.WA PKN.WA PZU.WA PEO.WA KGH.WA LPP.WA DNP.WA ALE.WA CDR.WA SPL.WA MBK.WA CPS.WA
OPL.WA PGE.WA JSW.WA KRU.WA KTY.WA ALR.WA BDX.WA PCO.WA
TPE.WA ENA.WA ACP.WA BHW.WA CCC.WA DOM.WA XTB.WA TXT.WA ASB.WA ATT.WA GPW.WA ING.WA
MIL.WA PEP.WA 11B.WA BFT.WA EAT.WA AMC.WA
""".split()

# Niemcy: DAX 40
DE = """
SAP.DE SIE.DE ALV.DE DTE.DE AIR.DE MBG.DE MUV2.DE BAS.DE BMW.DE IFX.DE DHL.DE BAYN.DE
DB1.DE VOW3.DE ADS.DE DBK.DE RWE.DE EOAN.DE HEN3.DE MRK.DE DTG.DE HNR1.DE CBK.DE
BEI.DE SHL.DE VNA.DE CON.DE MTX.DE RHM.DE SY1.DE ZAL.DE PAH3.DE FRE.DE QIA.DE
SRT3.DE P911.DE ENR.DE HEI.DE CHG.DE G1A.DE
""".split()

# Indeksy odniesienia (siła względna)
BENCHMARKS = {"us": "SPY", "pl": "WIG20.WA", "de": "^GDAXI"}

SP500_CSV = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"


def fetch_sp500() -> list[str]:
    """Pełna lista S&P 500 (opcjonalnie: MARKETS=us_full)."""
    try:
        r = requests.get(SP500_CSV, timeout=20)
        r.raise_for_status()
        rows = csv.DictReader(io.StringIO(r.text))
        return [row["Symbol"].replace(".", "-") for row in rows]
    except Exception as exc:  # noqa: BLE001
        log.warning("Nie udało się pobrać listy S&P 500 (%s) - używam listy wbudowanej", exc)
        return US


def build_universe(markets: list[str], extra: list[str] | None = None) -> dict[str, str]:
    """Zwraca {ticker: rynek}."""
    universe: dict[str, str] = {}
    for m in markets:
        m = m.lower()
        if m == "us":
            tickers = US
        elif m == "us_full":
            tickers = sorted(set(US) | set(fetch_sp500()))
            m = "us"
        elif m == "pl":
            tickers = PL
        elif m == "de":
            tickers = DE
        else:
            log.warning("Nieznany rynek: %s (dostępne: us, us_full, pl, de)", m)
            continue
        for t in tickers:
            universe.setdefault(t, m)
    for t in extra or []:
        universe.setdefault(t, market_of(t))
    return universe


def market_of(ticker: str) -> str:
    if ticker.endswith(".WA"):
        return "pl"
    if ticker.endswith(".DE"):
        return "de"
    return "us"
