"""Uczące się sito: bot sam przesuwa progi strażnika ryzyka na podstawie wyników.

Jak to działa:
  - Każdy sygnał, który sito ODRZUCIŁO, trafia do "dziennika cieni" (output/sito_dziennik.csv) z kodem powodu.
    Jest rozliczany tak samo jak prawdziwe pozycje (SL / TP / czas), więc wiadomo, co by było, gdyby bot wszedł.
  - Po każdym rozliczeniu bot porównuje:
      * cienie danego filtra (np. odrzucone za słaby ADX) z sygnałami, które przeszły sito,
        -> jeśli odrzucane wyraźnie zarabiałyby, filtr się LUZUJE o jeden krok,
      * najsłabsze sygnały, które przeszły (tuż nad progiem) -> jeśli wyraźnie tracą, filtr się ZAOSTRZA,
      * grupy rynek + kierunek (np. SHORT na GPW) -> seria strat blokuje grupę, poprawa w cieniach ją odblokowuje.
  - Bezpieczniki przed "uczeniem się szumu": minimum transakcji, jeden krok naraz, granice każdego progu,
    a po zmianie progu liczą się tylko transakcje zawarte PO zmianie (stare dane dotyczyły innych ustawień).
Stan sita: output/sito.json. Wyłączenie: LEARNING=false w .env.
"""
from __future__ import annotations

import dataclasses
import json
import logging
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np

from .config import Settings

log = logging.getLogger(__name__)

# próg: (klucz w Settings, krok, minimum, maksimum, czy "luźniej" = mniejsza wartość)
KNOBS = {
    "score": ("signal_threshold", 5, 55, 80, True),
    "adx": ("min_adx", 2, 14, 30, True),
    "stop": ("max_stop_pct", 1, 3, 15, False),
    "cost": ("max_cost_r", 0.05, 0.1, 0.4, False),
}
NAMES = {"score": "próg oceny", "adx": "minimalny ADX", "stop": "maks. odległość stopa (%)", "cost": "maks. koszt (R)",
         "market": "filtr kierunku rynku"}
CODE_NAMES = {"score": "za niska ocena", "adx": "słaby trend", "stop": "za duża zmienność",
              "market": "pod prąd indeksu", "news": "newsy przeciw", "limit": "limity portfela",
              "sito": "grupa zablokowana przez sito", "ml": "za mała szansa wg modelu ML",
              "earnings": "tuż przed wynikami kwartalnymi", "cost": "koszty zjadają zysk", "weekly": "brak potwierdzenia tygodniowego"}

MIN_SHADOWS = 20  # tyle rozliczonych cieni danego filtra, zanim go poluzujemy
MIN_EDGE = 15  # tyle słabych transakcji tuż nad progiem, zanim go zaostrzymy
WINDOW = 40  # ostatnie N transakcji (sito ma się dostosowywać do bieżącego rynku)
GAIN = 0.15  # wymagana przewaga w R (średnio na transakcję)
BUCKET_MIN = 20


def state_path(cfg: Settings) -> Path:
    return Path(cfg.output_dir) / "sito.json"


def shadow_path(cfg: Settings) -> Path:
    return Path(cfg.output_dir) / "sito_dziennik.csv"


def load_state(cfg: Settings) -> dict:
    p = state_path(cfg)
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            log.warning("Sito: uszkodzony %s - zaczynam od ustawień z .env", p)
    return {}


def save_state(cfg: Settings, state: dict) -> None:
    p = state_path(cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def effective(cfg: Settings, state: dict | None = None) -> Settings:
    """Ustawienia z progami nauczonymi przez sito (gdy LEARNING=true)."""
    if not cfg.learning:
        return cfg
    st = load_state(cfg) if state is None else state
    vals = {k: v for k, v in st.get("values", {}).items() if k in {f.name for f in dataclasses.fields(Settings)}}
    return dataclasses.replace(cfg, **vals) if vals else cfg


def blocked(cfg: Settings, state: dict | None = None) -> set[tuple[str, str]]:
    if not cfg.learning:
        return set()
    st = load_state(cfg) if state is None else state
    return {tuple(b) for b in st.get("blocked", [])}


# ------------------------------------------------------------------ nauka
def _closed(entries) -> list:
    return sorted((e for e in entries if not e.is_open and e.r_multiple is not None), key=lambda e: e.exit_date or "")


def _mean(rs: list[float]) -> float:
    return float(np.mean(rs)) if rs else 0.0


def learn(cfg: Settings, positions, shadows, today: str | None = None) -> tuple[dict, list[str]]:
    """Jedna runda nauki. positions / shadows = wpisy dziennika pozycji i dziennika cieni.
    Zwraca (nowy stan, lista opisów zmian dla użytkownika). Stan jest zapisywany przez wywołującego."""
    today = today or datetime.now().strftime("%Y-%m-%d")
    state = load_state(cfg)
    eff = effective(cfg, state)
    values = dict(state.get("values", {}))
    since = dict(state.get("since", {}))  # od kiedy liczą się dane dla danego progu (data ostatniej zmiany)
    blocked_set = {tuple(b) for b in state.get("blocked", [])}
    history = list(state.get("history", []))
    changes: list[str] = []

    pos = _closed(positions)
    sh = _closed(shadows)
    # sygnały, które przeszły sito jakości: prawdziwe pozycje + odrzucone tylko przez limity portfela
    passed = pos + [e for e in sh if e.code == "limit"]
    passed.sort(key=lambda e: e.exit_date or "")

    def after(items, key):
        start = since.get(key, "")
        return [e for e in items if (e.signal_date or "") >= start]

    def change(key: str, new, why: str):
        attr = KNOBS[key][0] if key in KNOBS else "market_filter"
        old = getattr(eff, attr)
        values[attr] = new
        since[key] = today
        txt = f"{NAMES[key]}: {old:g} → {new:g} ({why})" if key in KNOBS else \
            f"{NAMES[key]}: {'włączony' if new else 'wyłączony'} ({why})"
        changes.append(txt)
        history.append({"data": today, "zmiana": txt})

    base = _mean([e.r_multiple for e in after(passed, "base")[-WINDOW:]]) if len(passed) >= 10 else 0.0

    # 1) progi liczbowe: luzowanie (cienie zarabiają) albo zaostrzanie (najsłabsze przepuszczone tracą)
    for key, (attr, step, lo, hi, lower_is_looser) in KNOBS.items():
        cur = getattr(eff, attr)
        looser = cur - step if lower_is_looser else cur + step
        tighter = cur + step if lower_is_looser else cur - step
        sh_r = [e.r_multiple for e in after([e for e in sh if e.code == key], key)][-WINDOW:]
        if len(sh_r) >= MIN_SHADOWS and _mean(sh_r) > GAIN and _mean(sh_r) - base > GAIN and lo <= looser <= hi:
            change(key, looser, f"odrzucane średnio {_mean(sh_r):+.2f} R vs przepuszczane {base:+.2f} R, "
                                f"{len(sh_r)} transakcji")
            continue
        if key == "score":
            edge = [e for e in after(passed, key) if abs(e.score) < cur + 10]
        elif key == "adx":
            edge = [e for e in after(passed, key) if e.adx is not None and e.adx < cur + 5]
        elif key == "cost":
            from .risk import cost_pct as _cp
            edge = [e for e in after(passed, key)
                    if e.stop_pct and _cp(cfg, e.market, e.ticker) / e.stop_pct > cur - 0.05]
        else:
            edge = [e for e in after(passed, key) if e.stop_pct > cur - 2]
        edge_r = [e.r_multiple for e in edge][-WINDOW:]
        if len(edge_r) >= MIN_EDGE and _mean(edge_r) < -GAIN and lo <= tighter <= hi:
            change(key, tighter, f"sygnały tuż przy progu średnio {_mean(edge_r):+.2f} R, {len(edge_r)} transakcji")

    # 2) filtr kierunku rynku (włącz / wyłącz)
    if eff.market_filter:
        m_r = [e.r_multiple for e in after([e for e in sh if e.code == "market"], "market")][-WINDOW:]
        if len(m_r) >= MIN_SHADOWS + 10 and _mean(m_r) > GAIN and _mean(m_r) - base > GAIN:
            change("market", False, f"sygnały pod prąd indeksu średnio {_mean(m_r):+.2f} R, {len(m_r)} transakcji")
    else:
        against = [e.r_multiple for e in after(passed, "market") if not e.market_ok][-WINDOW:]
        if len(against) >= MIN_EDGE and _mean(against) < -GAIN:
            change("market", True, f"pozycje pod prąd indeksu średnio {_mean(against):+.2f} R, {len(against)} transakcji")

    # 3) grupy rynek + kierunek: blokada po serii strat, odblokowanie, gdy cienie znów zarabiają
    groups = {(e.market, e.direction) for e in passed + sh}
    for g in sorted(groups):
        if g in blocked_set:
            g_r = [e.r_multiple for e in sh if e.code == "sito" and (e.market, e.direction) == g][-BUCKET_MIN:]
            if len(g_r) >= BUCKET_MIN and _mean(g_r) > 0.1:
                blocked_set.discard(g)
                txt = f"odblokowane {g[1]} na rynku {g[0]} (w cieniu średnio {_mean(g_r):+.2f} R)"
                changes.append(txt)
                history.append({"data": today, "zmiana": txt})
        else:
            g_r = [e.r_multiple for e in passed if (e.market, e.direction) == g][-25:]
            if len(g_r) >= BUCKET_MIN and _mean(g_r) < -0.2:
                blocked_set.add(g)
                txt = f"zablokowane {g[1]} na rynku {g[0]} (ostatnie {len(g_r)} transakcji średnio {_mean(g_r):+.2f} R)"
                changes.append(txt)
                history.append({"data": today, "zmiana": txt})

    new_state = {"values": values, "since": since, "blocked": sorted([list(b) for b in blocked_set]),
                 "history": history[-50:], "updated": today,
                 "stats": rule_stats(pos, sh)}
    return new_state, changes


def rule_stats(pos, sh) -> dict:
    """Ile zarobiłyby sygnały odrzucone przez każdy filtr (do raportu /sito)."""
    out = {"przepuszczone": {"n": len(pos), "sredni_R": round(_mean([e.r_multiple for e in pos][-WINDOW:]), 2)}}
    for code in CODE_NAMES:
        rs = [e.r_multiple for e in sh if e.code == code][-WINDOW:]
        if rs:
            out[code] = {"n": len(rs), "sredni_R": round(_mean(rs), 2)}
    return out


# ------------------------------------------------------------------ szybki start na historii
BOOT_GRID = {
    "signal_threshold": [55, 60, 65, 70, 75, 80],
    "min_adx": [14, 16, 18, 20, 22, 24, 26, 28, 30],
    "max_stop_pct": [5, 6, 7, 8, 9, 10, 11, 12, 14],
    "market_filter": [True, False],
    "max_cost_r": [0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0],
}
BOOT_VERSION = 3  # 2: filtr kosztów; 3: TP/SL pod cel skuteczności i pełna GPW - start na historii jeszcze raz
BOOT_MIN_N = 150  # tyle historycznych transakcji musi przejść sito, żeby wynik był wiarygodny
BOOT_MIN_HALF = 50
BOOT_GAIN = 0.03  # wymagana poprawa w R na transakcję (w całości; w każdej połowie co najmniej połowa tego)


def bootstrap(cfg: Settings, hist) -> tuple[dict, list[str]]:
    """Startowe ustawienie sita na historii (dane do modelu ML: tysiące transakcji z cechami i wynikiem).

    Dla każdego progu po kolei (dwa przejścia) sprawdza wartości z siatki: zmiana tylko wtedy, gdy średni wynik
    transakcji, które przeszłyby sito, poprawia się o BOOT_GAIN w całym okresie i w OBU połowach historii,
    przy min. BOOT_MIN_N transakcjach. Zwraca (nowe wartości, opisy zmian)."""
    import pandas as pd

    eff = effective(cfg)
    df = hist.dropna(subset=["r"]).copy()
    if len(df) < BOOT_MIN_N * 2:
        return {}, []
    adx = df["adx"].to_numpy() * 50
    stop = df["zmienność"].to_numpy() * eff.atr_stop_mult
    mok = df["zgodny_z_rynkiem"].to_numpy() > 0.5
    score = df["abs_score"].to_numpy()
    from .risk import cost_pct as _cp
    cost = np.array([_cp(cfg, m) for m in df["market"].astype(str)]) if "market" in df else np.zeros(len(df))
    costr = np.where(stop > 0, cost / np.where(stop > 0, stop, 1), 0.0)
    r = df["r"].to_numpy(dtype=float)
    win = r > 0
    target = getattr(cfg, "target_win_rate", 0) or 0
    dates = pd.to_datetime(df["date"]).to_numpy()
    first = dates < np.sort(dates)[len(dates) // 2]

    def stats(p: dict):
        m = (score >= p["signal_threshold"]) & (adx >= p["min_adx"]) & (stop <= p["max_stop_pct"])
        if p["market_filter"]:
            m &= mok
        if p.get("max_cost_r"):
            m &= costr <= p["max_cost_r"]
        h1, h2 = m & first, m & ~first
        if m.sum() < BOOT_MIN_N or h1.sum() < BOOT_MIN_HALF or h2.sum() < BOOT_MIN_HALF:
            return None
        return float(r[m].mean()), float(r[h1].mean()), float(r[h2].mean()), int(m.sum()), float(win[m].mean() * 100)

    cur = {k: getattr(eff, k) for k in BOOT_GRID}
    start = dict(cur)
    for _ in range(2):
        for key, grid in BOOT_GRID.items():
            base = stats(cur)
            best_v, best_gain = cur[key], 0.0
            for v in grid:
                if v == cur[key]:
                    continue
                st = stats({**cur, key: v})
                if st is None:
                    continue
                # cel skuteczności: zmiana progu nie może zepchnąć skuteczności poniżej celu (gdy był osiągnięty)
                if target and base is not None and base[4] >= target and st[4] < target:
                    continue
                if base is None:  # obecne progi przepuszczają za mało transakcji: bierz najlepszy wariant na plusie
                    if st[0] > 0 and st[1] > 0 and st[2] > 0 and st[0] > best_gain:
                        best_v, best_gain = v, st[0]
                    continue
                gain = st[0] - base[0]
                if gain >= BOOT_GAIN and st[1] - base[1] >= BOOT_GAIN / 2 and st[2] - base[2] >= BOOT_GAIN / 2 \
                        and gain > best_gain:
                    best_v, best_gain = v, gain
            cur[key] = best_v
    changes = []
    b0, b1 = stats(start), stats(cur)
    names = {"signal_threshold": "próg oceny", "min_adx": "minimalny ADX", "max_stop_pct": "maks. stop (%)",
             "market_filter": "filtr rynku", "max_cost_r": "maks. koszt (R; 0 = bez filtra)"}
    for k in BOOT_GRID:
        if cur[k] != start[k]:
            fmt = (lambda v: "wł." if v else "wył.") if k == "market_filter" else (lambda v: f"{v:g}")
            changes.append(f"{names[k]}: {fmt(start[k])} → {fmt(cur[k])}")
    if changes and b0 and b1:
        changes.append(f"(historia: {b0[3]} → {b1[3]} transakcji przez sito, średnio {b0[0]:+.3f} → {b1[0]:+.3f} R, "
                       f"skuteczność {b0[4]:.0f}% → {b1[4]:.0f}%)")
    elif changes and b1:
        changes.append(f"(historia: {b1[3]} transakcji przez sito, średnio {b1[0]:+.3f} R, skuteczność {b1[4]:.0f}%)")
    return {k: v for k, v in cur.items() if v != start[k]}, changes


def apply_bootstrap(cfg: Settings, hist, today: str | None = None) -> list[str]:
    """Jednorazowo (do resetu) ustawia sito na historii. Nowe transakcje korygują je dalej (learn)."""
    if not cfg.learning:
        return []
    state = load_state(cfg)
    if state.get("bootstrap") and state.get("bootstrap_v", 1) >= BOOT_VERSION:
        return []
    today = today or datetime.now().strftime("%Y-%m-%d")
    values, changes = bootstrap(cfg, hist)
    state.setdefault("values", {}).update(values)
    since = state.setdefault("since", {})
    for key, (attr, *_rest) in KNOBS.items():
        if attr in values:
            since[key] = today  # nauka na żywo liczy się od teraz
    if "market_filter" in values:
        since["market"] = today
    state["bootstrap"] = today
    state["bootstrap_v"] = BOOT_VERSION
    txt = "start na historii: " + ("; ".join(changes) if changes else "obecne ustawienia sita są najlepsze")
    state.setdefault("history", []).append({"data": today, "zmiana": txt})
    save_state(cfg, state)
    return [txt]


# ------------------------------------------------------------------ opis i reset
def summary_line(cfg: Settings) -> str:
    if not cfg.learning:
        return "Sito: nauka wyłączona (LEARNING=false)"
    st = load_state(cfg)
    e = effective(cfg, st)
    txt = (f"Sito: ocena ≥ {e.signal_threshold:g} · ADX ≥ {e.min_adx:g} · stop ≤ {e.max_stop_pct:g}% · "
           + (f"koszt ≤ {e.max_cost_r:g} R · " if e.max_cost_r else "") +
           f"filtr rynku {'wł.' if e.market_filter else 'wył.'}")
    if st.get("blocked"):
        txt += " · zablokowane: " + ", ".join(f"{d} {m}" for m, d in st["blocked"])
    if st.get("history"):
        txt += f"\nOstatnia zmiana ({st['history'][-1]['data']}): {st['history'][-1]['zmiana']}"
    return txt


def describe(cfg: Settings) -> str:
    st = load_state(cfg)
    lines = ["🧠 Uczące się sito", "", summary_line(cfg), ""]
    stats = st.get("stats") or {}
    if stats:
        lines.append("Co by było, gdyby bot wszedł w odrzucone (średnio na transakcję):")
        p = stats.get("przepuszczone", {})
        lines.append(f"• przepuszczone przez sito: {p.get('n', 0)} rozliczonych, {p.get('sredni_R', 0):+.2f} R")
        for code, name in CODE_NAMES.items():
            if code in stats:
                lines.append(f"• {name}: {stats[code]['n']} w cieniu, {stats[code]['sredni_R']:+.2f} R")
        lines.append("Jeśli odrzucane wypadają gorzej niż przepuszczone, sito działa dobrze.")
    else:
        lines.append("Sito dopiero zbiera dane: odrzucone sygnały rozliczają się w cieniu przez kilka-kilkanaście sesji.")
    if st.get("history"):
        lines += ["", "Ostatnie zmiany:"] + [f"• {h['data']}: {h['zmiana']}" for h in st["history"][-6:]]
    lines += ["", f"Sito zmienia próg dopiero po min. {MIN_SHADOWS} rozliczonych transakcjach i zawsze o jeden krok."]
    return "\n".join(lines)


def reset_all(cfg: Settings) -> list[str]:
    """Archiwizuje dziennik pozycji, dziennik cieni i stan sita - bot zaczyna od zera.
    Nic nie jest kasowane: stare pliki dostają dopisek _archiwum_<data>."""
    from .journal import Journal

    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    done = []
    for p in (Path(cfg.journal_path), shadow_path(cfg), state_path(cfg)):
        if p.exists():
            arch = p.with_name(f"{p.stem}_archiwum_{stamp}{p.suffix}")
            shutil.move(str(p), arch)
            done.append(arch.name)
    # pusty dziennik (a nie brak pliku) - inaczej bot pobrałby stary dziennik z GitHuba (JOURNAL_URL)
    Journal(cfg.journal_path, cfg.journal_max_hold).save()
    return done
