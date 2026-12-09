"""Weryfikacja newsów: waga źródeł i potwierdzenie w kilku serwisach."""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from assistant import verify  # noqa: E402
from assistant.news import Headline, split_publisher  # noqa: E402

NOW = time.time()


def test_tiers():
    assert verify.tier("Reuters") == verify.AGENCY
    assert verify.tier("PAP Biznes") == verify.AGENCY
    assert verify.tier("CNBC") == verify.MAJOR
    assert verify.tier("Bankier.pl") == verify.MAJOR
    assert verify.tier("Reddit") == verify.SOCIAL
    assert verify.tier("randomblog.xyz") == verify.OTHER
    assert verify.tier("Papa John's blog") == verify.OTHER  # "pap" tylko jako całe słowo


def test_split_google_publisher():
    assert split_publisher("Fed holds rates steady - Reuters") == ("Fed holds rates steady", "Reuters")
    assert split_publisher("Orlen tnie prognozę - Bankier.pl", "Bankier.pl") == ("Orlen tnie prognozę", "Bankier.pl")
    assert split_publisher("No publisher here") == ("No publisher here", "")


def test_confirmation_status():
    pool = [
        Headline("Nvidia shares plunge after China export ban on AI chips", "CNBC", NOW),
        Headline("Nvidia plunges as China bans AI chip exports", "MarketWatch", NOW),
        Headline("Apple unveils new iPhone colors", "CNBC", NOW),
        Headline("[r/wallstreetbets] Tesla to be acquired by Apple, trust me", "Reddit", NOW),
    ]
    src = verify.corroborating_sources(pool[0].title, "CNBC", pool)
    assert verify.status("CNBC", src) == "confirmed"
    assert verify.status("CNBC", verify.corroborating_sources(pool[2].title, "CNBC", pool)) == "single"
    assert verify.status("Reddit", verify.corroborating_sources(pool[3].title, "Reddit", pool)) == "rumor"
    assert verify.status("Reuters", ["Reuters"]) == "agency"


def test_trusted_headlines_filters_rumors_and_single():
    pool = [
        Headline("Nvidia shares plunge after China export ban on AI chips", "CNBC", NOW),
        Headline("Nvidia plunges as China bans AI chip exports", "MarketWatch", NOW),
        Headline("Fed signals rate cut in March", "Reuters", NOW),
        Headline("Small cap XYZ to triple, insiders say", "pennystocks.biz", NOW),
        Headline("[r/stocks] Nvidia plunges as China bans AI chip exports", "Reddit", NOW),
    ]
    kept = {h.source for h in verify.trusted_headlines(pool)}
    assert kept == {"CNBC", "MarketWatch", "Reuters"}
