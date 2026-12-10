"""Wysyłanie alertów: konsola, Telegram, pliki JSON/CSV/HTML."""
from __future__ import annotations

import csv
import html
import json
import logging
from pathlib import Path

import requests

from .indicators import REGIME_ICON, regime_label
from .scanner import CURRENCY, ScanResult
from .signals import Signal

log = logging.getLogger(__name__)

ICON = {"LONG": "🟢", "SHORT": "🔴"}


def format_signal(s: Signal) -> str:
    cur = CURRENCY.get(s.market, "")
    rr = abs(s.take_profit - s.price) / max(abs(s.price - s.stop_loss), 1e-9)
    lines = [
        f"{ICON[s.direction]} {s.direction} {s.ticker} {REGIME_ICON.get(s.regime, '')} | pewność {abs(s.final_score):.0f}/100",
        f"   Cena {s.price} {cur} | SL {s.stop_loss} | TP {s.take_profit} | R:R 1:{rr:.1f}" if "TP" not in s.exit_plan
        else f"   Cena {s.price} {cur} | SL {s.stop_loss} | cel orientacyjny {s.take_profit} (bez zlecenia TP)",
        f"   Pozycja: {s.position_size} szt. (ryzyko ~{s.risk_amount:.0f} PLN) | RSI {s.rsi} | ADX {s.adx}",
    ]
    if s.hold:
        lines.append(f"   ⏳ Przewidywany czas: {s.hold}")
    if s.regime:
        lines.append(f"   Trend: {regime_label(s.regime)}")
    if s.exit_plan:
        lines.append("   Wyjście: " + s.exit_plan)
    if s.reasons:
        lines.append("   Dlaczego: " + "; ".join(s.reasons))
    if s.news_summary:
        lines.append(f"   Newsy ({s.news_score:+.0f}): {s.news_summary}")
    return "\n".join(lines)


def format_report(res: ScanResult) -> str:
    ms = res.market_sentiment
    head = [
        f"📊 Skan {res.timestamp} - {res.scanned} spółek, {res.passed_liquidity} płynnych",
    ]
    if ms.source != "none":
        mood = "risk-on 📈" if ms.score > 15 else "risk-off 📉" if ms.score < -15 else "neutralnie ➖"
        head.append(f"🌍 Sytuacja na świecie: {mood} ({ms.score:+.0f}) - {ms.summary}")
    if res.risk_note:
        head.append("🛡️ " + res.risk_note.replace("\n", "\n🛡️ "))
    skipped = format_skipped(res.skipped)
    if not res.signals:
        head.append("Brak sygnałów spełniających kryteria. Czasem najlepsza pozycja to brak pozycji.")
        return "\n".join(head + ([skipped] if skipped else []))
    head.append(f"Sygnały: {len(res.signals)}\n")
    return "\n".join(head) + "\n" + "\n\n".join(format_signal(s) for s in res.signals) + \
        ("\n\n" + skipped if skipped else "") + \
        "\n\n⚠️ To nie jest porada inwestycyjna. Zawsze ustawiaj Stop Loss."


def format_skipped(skipped: list[tuple[str, str]], limit: int = 8) -> str:
    """Krótka lista sygnałów odrzuconych przez strażnika ryzyka (żeby było widać, że bot odpuszcza świadomie)."""
    if not skipped:
        return ""
    lines = [f"🚫 Odpuszczone ({len(skipped)}):"]
    lines += [f"   {t} - {why}" for t, why in skipped[:limit]]
    if len(skipped) > limit:
        lines.append(f"   … i {len(skipped) - limit} więcej")
    return "\n".join(lines)


def send_telegram(text: str, token: str, chat_id: str) -> bool:
    if not token or not chat_id:
        return False
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    ok = True
    for i in range(0, len(text), 3900):  # limit Telegrama: 4096 znaków
        try:
            r = requests.post(url, data={"chat_id": chat_id, "text": text[i : i + 3900],
                                         "disable_web_page_preview": "true"}, timeout=15)
            r.raise_for_status()
        except Exception as exc:  # noqa: BLE001
            log.warning("Telegram: %s", exc)
            ok = False
    return ok


def save(res: ScanResult, out_dir: str) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {"json": out / "signals.json", "csv": out / "signals_history.csv", "html": out / "report.html"}

    payload = {
        "timestamp": res.timestamp,
        "scanned": res.scanned,
        "market_sentiment": res.market_sentiment.__dict__,
        "global_headlines": res.global_headlines,
        "signals": [s.to_dict() for s in res.signals],
        "skipped": [{"ticker": t, "reason": r} for t, r in res.skipped],
        "risk_note": res.risk_note,
    }
    paths["json"].write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    new_file = not paths["csv"].exists()
    with paths["csv"].open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["timestamp", "ticker", "direction", "final_score", "price", "stop_loss", "take_profit", "news_score"])
        for s in res.signals:
            w.writerow([res.timestamp, s.ticker, s.direction, s.final_score, s.price, s.stop_loss, s.take_profit, s.news_score])

    paths["html"].write_text(render_html(res), encoding="utf-8")
    return paths


def render_html(res: ScanResult) -> str:
    e = html.escape
    rows = []
    for s in res.signals:
        cls = "long" if s.direction == "LONG" else "short"
        news_cell = e(s.news_summary) if s.news_summary else "-"
        heads = "".join(f"<li>{e(h)}</li>" for h in s.headlines)
        rows.append(
            f"<tr><td class='{cls}'>{s.direction}</td><td><b>{e(s.ticker)}</b></td>"
            f"<td>{abs(s.final_score):.0f}</td><td>{s.price} {CURRENCY.get(s.market, '')}</td>"
            f"<td>{s.stop_loss}</td><td>{s.take_profit}</td><td>{s.position_size}</td>"
            f"<td>{e('; '.join(s.reasons))}</td><td>{news_cell}<ul>{heads}</ul></td></tr>"
        )
    ms = res.market_sentiment
    world = f"<p><b>Sytuacja na świecie:</b> {ms.score:+.0f} - {e(ms.summary)}</p>" if ms.source != "none" else ""
    body = "\n".join(rows) or "<tr><td colspan='9'>Brak sygnałów</td></tr>"
    return f"""<!DOCTYPE html>
<html lang="pl"><head><meta charset="utf-8"><title>Sygnały - {e(res.timestamp)}</title>
<style>
body{{font-family:system-ui,sans-serif;margin:24px;background:#fafafa;color:#222}}
table{{border-collapse:collapse;width:100%;background:#fff}}
th,td{{border:1px solid #ddd;padding:6px 8px;vertical-align:top;font-size:14px}}
th{{background:#f0f0f0;text-align:left}} ul{{margin:4px 0;padding-left:18px;color:#555;font-size:12px}}
.long{{color:#0a7a2f;font-weight:700}} .short{{color:#b3261e;font-weight:700}}
.note{{color:#666;font-size:12px}}
</style></head><body>
<h1>Sygnały LONG / SHORT</h1>
<p>{e(res.timestamp)} · przeskanowano {res.scanned} spółek ({res.passed_liquidity} płynnych)</p>
{world}
<table><tr><th>Kierunek</th><th>Spółka</th><th>Pewność</th><th>Cena</th><th>Stop Loss</th><th>Take Profit</th>
<th>Ilość</th><th>Uzasadnienie</th><th>Newsy</th></tr>
{body}</table>
<p class="note">To nie jest porada inwestycyjna. Sygnały są generowane automatycznie i mogą być błędne.</p>
</body></html>"""
