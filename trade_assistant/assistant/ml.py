"""Uczenie maszynowe: model przewiduje, czy sygnał zarobi, i odsiewa te z małą szansą.

Zasady uczenia maszynowego, których pilnujemy:
  1. Dane: każdy przykład to sygnał z cechami z dnia sygnału (bez zaglądania w przyszłość)
     i z wynikiem rozliczonym tak samo jak w dzienniku (wejście po otwarciu następnej sesji, SL / TP / czas).
     Źródła: historia z kilku lat (tysiące transakcji) + każdy prawdziwy sygnał bota i każdy cień sita.
  2. Walidacja: podział CHRONOLOGICZNY - 60% najstarszych danych do nauki, 15% do wyboru progu,
     25% najnowszych do testu, z przerwą 30 dni między częściami (wyniki transakcji nie mogą "przeciekać").
  3. Model jest używany TYLKO, gdy na danych testowych, których nigdy nie widział, sygnały wybrane przez model
     zarabiają wyraźnie więcej niż obecna strategia. Inaczej bot działa bez niego i mówi o tym wprost.
  4. Ciągła nauka: co tydzień model jest trenowany od nowa na powiększonym zbiorze; nowe transakcje bota
     mają większą wagę, bo opisują bieżący rynek.
  5. Prosty, przejrzysty model (regresja logistyczna z regularyzacją L2) - przy szumie rynkowym mniejsze ryzyko
     przeuczenia niż przy złożonych modelach, a każdą decyzję da się wyjaśnić (które cechy pomogły, które zaszkodziły).
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from . import riskguard
from .config import Settings
from .signals import direction_from_score, score_frame

log = logging.getLogger(__name__)

FEATURES = ["trend", "momentum", "wybicie", "wolumen", "siła_wzgl", "ocena", "adx", "rsi", "zmienność",
            "odl_ema200", "odl_ema50", "zmiana_20d", "wolumen_rel", "reżim", "macd", "long", "zgodny_z_rynkiem"]
NAMES = {"trend": "trend", "momentum": "momentum", "wybicie": "wybicie", "wolumen": "wolumen",
         "siła_wzgl": "siła względna", "ocena": "siła sygnału", "adx": "siła trendu (ADX)", "rsi": "RSI",
         "zmienność": "zmienność", "odl_ema200": "odległość od EMA200", "odl_ema50": "odległość od EMA50",
         "zmiana_20d": "zmiana 20 sesji", "wolumen_rel": "wolumen vs średnia", "reżim": "reżim trendu",
         "macd": "MACD", "long": "kierunek LONG", "zgodny_z_rynkiem": "zgodność z indeksem"}
MIN_SCORE = 45  # do zbioru trafiają też słabsze sygnały - model ma się nauczyć, które z nich są dobre
LIVE_WEIGHT = 3.0  # transakcje bota (prawdziwe i cienie) ważą więcej niż historia
EMBARGO_DAYS = 30


# ------------------------------------------------------------------ cechy
def raw_table(d: pd.DataFrame) -> pd.DataFrame:
    """Cechy bez kierunku, policzone dla każdej świecy (z ramki po score_frame)."""
    c = d["Close"]
    atr = d["atr"].replace(0, np.nan)
    return pd.DataFrame({
        "trend": d["sc_trend"], "momentum": d["sc_momentum"], "wybicie": d["sc_breakout"],
        "wolumen": d["sc_volume"], "siła_wzgl": d["sc_rel"], "score": d["score"], "adx": d["adx"], "rsi": d["rsi"],
        "atrp": d["atr"] / c * 100, "d200": c / d["ema200"] - 1, "d50": c / d["ema50"] - 1, "ret20": d["ret20"],
        "lvr": np.log(d["vol_ratio"].clip(0.05, 20)), "regime": d["regime"], "macdn": d["macd_hist"] / atr,
    }, index=d.index)


def raw_from_row(row: pd.Series) -> dict:
    """To samo co raw_table, ale dla jednej świecy (sygnał ze skanu)."""
    c, atr = float(row["Close"]), float(row["atr"]) or np.nan
    return {"trend": row["sc_trend"], "momentum": row["sc_momentum"], "wybicie": row["sc_breakout"],
            "wolumen": row["sc_volume"], "siła_wzgl": row["sc_rel"], "score": row["score"], "adx": row["adx"],
            "rsi": row["rsi"], "atrp": atr / c * 100, "d200": c / row["ema200"] - 1, "d50": c / row["ema50"] - 1,
            "ret20": row["ret20"], "lvr": float(np.log(np.clip(row["vol_ratio"], 0.05, 20))), "regime": row["regime"],
            "macdn": row["macd_hist"] / atr}


def directed(raw: pd.Series | dict, direction: str, market_ok: bool) -> np.ndarray:
    """Wektor cech znormalizowany do kierunku: dla SHORT cechy kierunkowe mają odwrócony znak,
    więc model uczy się jednej zasady "sprzyja / nie sprzyja" dla obu kierunków."""
    s = 1.0 if direction == "LONG" else -1.0
    g = raw.get if isinstance(raw, dict) else raw.__getitem__
    v = [s * g("trend") / 30, s * g("momentum") / 25, s * g("wybicie") / 20, s * g("wolumen") / 10,
         s * g("siła_wzgl") / 15, abs(g("score")) / 100, g("adx") / 50, s * (g("rsi") - 50) / 50, g("atrp"),
         s * g("d200"), s * g("d50"), s * g("ret20"), g("lvr"), s * g("regime") / 2, s * g("macdn"),
         1.0 if s > 0 else 0.0, 1.0 if market_ok else 0.0]
    return np.nan_to_num(np.asarray(v, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)


# ------------------------------------------------------------------ zbiór danych z historii
def build_dataset(frames: dict[str, pd.DataFrame], universe: dict[str, str], benches: dict[str, str],
                  cfg: Settings, max_hold: int = 20, cost_pct: float | None = None) -> pd.DataFrame:
    """Historyczne sygnały (|ocena| >= MIN_SCORE) z wynikiem. Jedna pozycja na spółkę naraz, jak w realu."""
    from .backtest import exit_params, simulate_exit
    from .risk import cost_pct as risk_cost

    ep = exit_params(cfg)  # wyniki liczone tym samym sposobem wyjścia, którego używa bot
    hold = ep["max_hold"] if ep["trail_atr"] else max_hold
    rows = []
    for ticker, m in universe.items():
        df = frames.get(ticker)
        if df is None or len(df) < 260:
            continue
        b = frames.get(benches.get(m, ""))
        d = score_frame(df, b["Close"].pct_change(60) if b is not None else None)
        mk = riskguard.market_trend(b["Close"]).reindex(d.index, method="ffill") if b is not None else None
        raw = raw_table(d)
        o, h, l, c = (d[k].to_numpy(dtype=float) for k in ("Open", "High", "Low", "Close"))
        score, ema200, atr = d["score"].to_numpy(), d["ema200"].to_numpy(), d["atr"].to_numpy()
        turnover = d["turnover20"].to_numpy()
        reg = d["regime"].to_numpy(dtype=float)
        cp = cost_pct if cost_pct is not None else risk_cost(cfg, m, ticker)
        i, n = 0, len(d)
        while i < n - 1:
            if np.isnan(score[i]) or abs(score[i]) < MIN_SCORE or np.isnan(atr[i]) or atr[i] <= 0 \
                    or c[i] < cfg.min_price or not (turnover[i] >= cfg.min_avg_turnover):
                i += 1
                continue
            direction = direction_from_score(score[i], c[i], ema200[i], MIN_SCORE, cfg.allow_short)
            if direction is None:
                i += 1
                continue
            s = 1 if direction == "LONG" else -1
            m_ok = True
            if mk is not None:
                v = mk.iloc[i]["long_ok" if s > 0 else "short_ok"]
                m_ok = True if pd.isna(v) else bool(v)
            _, _, j, r, _ = simulate_exit(o, h, l, c, i, s, atr[i] * cfg.atr_stop_mult, cfg.reward_risk,
                                          hold, cp, atr, reg, ep["trail_atr"], ep["thesis"], ep["be_at"], ep["be_lock"])
            rows.append([str(d.index[i].date()), ticker, m, direction, abs(score[i]), r, j - i,
                         *directed(raw.iloc[i], direction, m_ok)])
            i = j + 1
    # sesje = ile sesji trwała pozycja (do przewidywanego czasu trzymania, assistant/hold.py)
    return pd.DataFrame(rows, columns=["date", "ticker", "market", "direction", "abs_score", "r", "sesje", *FEATURES])


def live_dataset(entries) -> pd.DataFrame:
    """Rozliczone transakcje bota (dziennik pozycji + dziennik cieni) z zapisanymi cechami."""
    rows = []
    for e in entries:
        if e.is_open or e.r_multiple is None or not getattr(e, "features", ""):
            continue
        try:
            f = json.loads(e.features)
        except (TypeError, json.JSONDecodeError):
            continue
        if len(f) != len(FEATURES):
            continue
        rows.append([e.signal_date, e.ticker, e.market, e.direction, abs(e.score), float(e.r_multiple), *f])
    return pd.DataFrame(rows, columns=["date", "ticker", "market", "direction", "abs_score", "r", *FEATURES])


# ------------------------------------------------------------------ model
@dataclass
class Model:
    mean: np.ndarray
    std: np.ndarray
    w: np.ndarray
    b: float
    cut: float = 0.0  # minimalne prawdopodobieństwo zysku, żeby wziąć sygnał
    use: bool = False  # czy model przeszedł test na danych, których nie widział
    metrics: dict | None = None
    trained: str = ""

    def prob(self, X: np.ndarray) -> np.ndarray:
        z = (np.atleast_2d(X) - self.mean) / self.std
        return 1 / (1 + np.exp(-(z @ self.w + self.b)))

    def explain(self, x: np.ndarray, top: int = 2) -> tuple[list[str], list[str]]:
        """Cechy, które najbardziej podniosły / obniżyły szansę dla tego sygnału."""
        contrib = (np.asarray(x) - self.mean) / self.std * self.w
        order = np.argsort(contrib)
        plus = [NAMES[FEATURES[k]] for k in order[::-1][:top] if contrib[k] > 0.05]
        minus = [NAMES[FEATURES[k]] for k in order[:top] if contrib[k] < -0.05]
        return plus, minus

    def to_dict(self) -> dict:
        return {"features": FEATURES, "mean": self.mean.tolist(), "std": self.std.tolist(), "w": self.w.tolist(),
                "b": self.b, "cut": self.cut, "use": self.use, "metrics": self.metrics or {}, "trained": self.trained}

    @classmethod
    def from_dict(cls, d: dict) -> "Model | None":
        if d.get("features") != FEATURES:
            return None  # zmieniły się cechy - model trzeba wytrenować od nowa
        return cls(np.array(d["mean"]), np.array(d["std"]), np.array(d["w"]), float(d["b"]), float(d["cut"]),
                   bool(d["use"]), d.get("metrics") or {}, d.get("trained", ""))


def fit(X: np.ndarray, y: np.ndarray, weights: np.ndarray | None = None, l2: float = 1.0, iters: int = 50) -> Model:
    """Regresja logistyczna z L2, metoda Newtona (IRLS). Bez zewnętrznych bibliotek."""
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std < 1e-9] = 1.0
    Z = (X - mean) / std
    n, k = Z.shape
    sw = np.ones(n) if weights is None else weights
    A = np.hstack([Z, np.ones((n, 1))])
    beta = np.zeros(k + 1)
    reg = np.eye(k + 1) * l2
    reg[-1, -1] = 0.0  # bez kary dla wyrazu wolnego
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(A @ beta)))
        grad = A.T @ (sw * (p - y)) + reg @ beta
        H = (A * (sw * p * (1 - p))[:, None]).T @ A + reg
        step = np.linalg.solve(H, grad)
        beta -= step
        if np.abs(step).max() < 1e-6:
            break
    return Model(mean, std, beta[:-1], float(beta[-1]))


def auc(y: np.ndarray, p: np.ndarray) -> float:
    pos, neg = p[y == 1], p[y == 0]
    if not len(pos) or not len(neg):
        return 0.5
    ranks = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def _choose_cut(p: np.ndarray, r: np.ndarray, min_share: float = 0.15) -> float:
    """Próg prawdopodobieństwa maksymalizujący średni R (na danych walidacyjnych), z min. udziałem sygnałów."""
    best, best_r = 0.0, -np.inf
    for q in np.linspace(0, 1 - min_share, 18):
        cut = float(np.quantile(p, q))
        sel = r[p >= cut]
        if len(sel) >= max(20, min_share * len(r)) and sel.mean() > best_r:
            best, best_r = cut, float(sel.mean())
    return best


TARGET_MARGIN = 3.0  # zapas na walidacji (pkt %), bo na nowych danych skuteczność zwykle trochę spada


def _target_cut(p: np.ndarray, r: np.ndarray, target: float, min_n: int = 20) -> float | None:
    """Najniższy próg (najwięcej sygnałów), przy którym na walidacji skuteczność >= target %, a średni wynik jest
    dodatni i nie gorszy niż bez modelu. None = takiego progu nie ma."""
    if not target or len(r) < min_n:
        return None
    base = float(r.mean())
    for q in np.linspace(0, 0.9, 37):
        cut = float(np.quantile(p, q))
        sel = r[p >= cut]
        if len(sel) < min_n:
            break
        if (sel > 0).mean() * 100 >= target + TARGET_MARGIN and sel.mean() > 0 and sel.mean() >= base:
            return cut
    return None


def filter_mask(data: pd.DataFrame, cfg: Settings) -> np.ndarray:
    """Które przykłady przeszłyby filtry bota (próg oceny, ADX, stop, kierunek rynku, koszty XTB) -
    model ocenia się na tych samych sygnałach, które bot naprawdę by rozważał."""
    from .risk import cost_pct

    n = len(data)
    m = data["abs_score"].to_numpy(dtype=float) >= cfg.signal_threshold
    if "adx" in data:
        m &= data["adx"].to_numpy(dtype=float) * 50 >= cfg.min_adx
    if "zmienność" in data:
        stop = data["zmienność"].to_numpy(dtype=float) * cfg.atr_stop_mult
        m &= stop <= cfg.max_stop_pct
        if cfg.max_cost_r and "market" in data:
            cost = np.array([cost_pct(cfg, str(x)) for x in data["market"]], dtype=float)
            m &= cost <= cfg.max_cost_r * np.where(stop > 0, stop, np.inf)
    if cfg.market_filter and "zgodny_z_rynkiem" in data:
        m &= data["zgodny_z_rynkiem"].to_numpy(dtype=float) > 0.5
    return m if len(m) == n else np.ones(n, dtype=bool)


def train(data: pd.DataFrame, cfg: Settings, weights: np.ndarray | None = None) -> Model:
    """Uczenie z walidacją chronologiczną. Zwraca model (use=True tylko, gdy przeszedł test)."""
    order = np.argsort(data["date"].astype(str).to_numpy(), kind="stable")
    data = data.iloc[order].reset_index(drop=True)
    w_all = np.ones(len(data)) if weights is None else np.asarray(weights, dtype=float)[order]
    dates = pd.to_datetime(data["date"])
    X, r = data[FEATURES].to_numpy(dtype=float), data["r"].to_numpy(dtype=float)
    y = (r > 0).astype(float)
    t1, t2 = dates.quantile(0.60), dates.quantile(0.75)
    emb = timedelta(days=EMBARGO_DAYS)
    tr = (dates <= t1).to_numpy()
    va = ((dates > t1 + emb) & (dates <= t2)).to_numpy()
    te = (dates > t2 + emb).to_numpy()
    metrics: dict = {"przyklady": int(len(data)), "trening": int(tr.sum()), "walidacja": int(va.sum()),
                     "test": int(te.sum()), "od": str(data["date"].iloc[0]) if len(data) else "",
                     "do": str(data["date"].iloc[-1]) if len(data) else ""}
    use = False
    cut = 0.0
    if tr.sum() >= 200 and va.sum() >= 60 and te.sum() >= 80:
        m = fit(X[tr], y[tr], w_all[tr])
        fm = filter_mask(data, cfg)  # model działa tylko na sygnałach, które przeszły filtry bota
        va_f = va & fm if (va & fm).sum() >= 30 else va
        p_va = m.prob(X[va_f])
        cut = _choose_cut(p_va, r[va_f])
        p_te = m.prob(X[te])
        base_mask = fm[te]  # co wzięłaby obecna strategia (próg + filtry jakości + koszty)
        if not base_mask.any():
            base_mask = data.loc[te, "abs_score"].to_numpy() >= cfg.signal_threshold
        base_r = float(r[te][base_mask].mean()) if base_mask.any() else float(r[te].mean())

        def check(c: float, min_n: int) -> tuple[bool, np.ndarray]:
            sel_ = (p_te >= c) & base_mask
            ok = bool(sel_.sum() >= min_n and r[te][sel_].mean() > 0 and r[te][sel_].mean() >= base_r + 0.05)
            return ok, sel_

        auc_te = auc(y[te], p_te)
        use, sel = check(cut, 40)
        use = use and auc_te > 0.52
        # cel skuteczności: próg modelu wybrany na walidacji tak, żeby wygrywać >= TARGET_WIN_RATE %
        target = getattr(cfg, "target_win_rate", 0) or 0
        t_cut = _target_cut(p_va, r[va_f], target) if target else None
        if target:
            t_note = "na walidacji nieosiągalny bez straty" if t_cut is None else "na teście skuteczność spadła poniżej celu"
            if t_cut is not None and t_cut != cut:
                t_ok, t_sel = check(t_cut, 30)
                t_win = float((r[te][t_sel] > 0).mean() * 100) if t_sel.any() else 0.0
                if t_ok and auc_te > 0.52 and t_win >= target:
                    cut, sel, use = t_cut, t_sel, True
                t_note = f"próg dobrany pod cel dał na teście {t_win:.1f}% przy {int(t_sel.sum())} transakcjach"
            win_now = float((r[te][sel] > 0).mean() * 100) if sel.any() else 0.0
            if use and win_now >= target:
                metrics["cel_modelu"] = f"cel {target:g}% osiągnięty na teście ({win_now:.1f}% wygranych)"
            else:
                metrics["cel_modelu"] = f"cel {target:g}% nieosiągnięty ({t_note}); zostaje próg najlepszego wyniku"
        sel_r = float(r[te][sel].mean()) if sel.any() else float("nan")
        metrics.update({
            "auc_test": round(auc_te, 3),
            "strategia_R": round(base_r, 3), "strategia_n": int(base_mask.sum()),
            "strategia_win_%": round(float((r[te][base_mask] > 0).mean() * 100), 1) if base_mask.any() else None,
            "model_R": round(sel_r, 3) if sel.any() else None, "model_n": int(sel.sum()),
            "wszystkie_R": round(float(r[te].mean()), 3),
            "trafnosc_model_%": round(float((r[te][sel] > 0).mean() * 100), 1) if sel.any() else None,
        })
    else:
        metrics["uwaga"] = "za mało danych do rzetelnego testu"
    final = fit(X, y, w_all)  # ostateczny model na wszystkich danych, z progiem wybranym na walidacji
    final.cut, final.use, final.metrics = cut, use, metrics
    final.trained = datetime.now().strftime("%Y-%m-%d %H:%M")
    return final


# ------------------------------------------------------------------ zapis / odczyt / opis
def model_path(cfg: Settings) -> Path:
    return Path(cfg.output_dir) / "model.json"


def dataset_path(cfg: Settings) -> Path:
    return Path(cfg.output_dir) / "ml_dane.csv"


def save(cfg: Settings, model: Model) -> None:
    p = model_path(cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(model.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")


def load(cfg: Settings) -> Model | None:
    p = model_path(cfg)
    if not cfg.ml or not p.exists():
        return None
    try:
        return Model.from_dict(json.loads(p.read_text(encoding="utf-8")))
    except (json.JSONDecodeError, KeyError, ValueError):
        log.warning("Model ML: uszkodzony %s", p)
        return None


def dataset_stale(cfg: Settings) -> bool:
    """Dane z historii policzone starą wersją (np. inne koszty, brak długości pozycji) - trzeba przebudować."""
    p = dataset_path(cfg)
    if not p.exists():
        return False  # jeszcze nie było treningu - tym zajmie się needs_training
    try:
        return json.loads(p.with_suffix(".json").read_text(encoding="utf-8")) != dataset_signature(cfg)
    except (OSError, ValueError):
        return True


def needs_training(cfg: Settings, now: datetime | None = None) -> bool:
    if not cfg.ml:
        return False
    m = load(cfg)
    if m is None or not m.trained or dataset_stale(cfg):
        return True
    now = now or datetime.now()
    return now - datetime.strptime(m.trained, "%Y-%m-%d %H:%M") >= timedelta(days=cfg.ml_retrain_days)


def summary_line(cfg: Settings) -> str:
    if not cfg.ml:
        return ""
    m = load(cfg)
    if m is None:
        return "Model ML: jeszcze nie wytrenowany (trening startuje sam)"
    mt = m.metrics or {}
    if m.use:
        return (f"Model ML: włączony · bierze sygnały z szansą zysku ≥ {m.cut * 100:.0f}% · na teście "
                f"{mt.get('model_R', 0):+.2f} R vs {mt.get('strategia_R', 0):+.2f} R strategii · trening {m.trained}")
    return f"Model ML: wyłączony - na teście nie poprawił wyników (trening {m.trained}, kolejny za tydzień)"


def describe(cfg: Settings, model: Model | None = None) -> str:
    m = model or load(cfg)
    if not cfg.ml:
        return "🤖 Uczenie maszynowe wyłączone (ML=false w .env)."
    if m is None:
        return ("🤖 Model jeszcze nie wytrenowany. Trening startuje sam (pierwszy raz zaraz po uruchomieniu bota, "
                "potem co tydzień) albo napisz /trenuj.")
    mt = m.metrics or {}
    lines = [f"🤖 Model uczenia maszynowego · wytrenowany {m.trained}",
             f"Dane: {mt.get('przyklady', 0)} transakcji ({mt.get('od', '')} - {mt.get('do', '')}), "
             f"nauka {mt.get('trening', 0)} / walidacja {mt.get('walidacja', 0)} / test {mt.get('test', 0)}"]
    if "auc_test" in mt:
        lines += [
            "Test na najnowszych danych, których model nie widział:",
            f"• obecna strategia (z filtrami i kosztami): {mt['strategia_n']} transakcji, średnio {mt['strategia_R']:+.3f} R"
            + (f", skuteczność {mt['strategia_win_%']}%" if mt.get("strategia_win_%") is not None else ""),
            f"• sygnały wybrane przez model: {mt['model_n']} transakcji, średnio "
            f"{mt['model_R']:+.3f} R" + (f", trafność {mt['trafnosc_model_%']}%" if mt.get('trafnosc_model_%') else "")
            if mt.get("model_R") is not None else "• model nie wybrał żadnych sygnałów",
            f"• AUC {mt['auc_test']} (0,5 = losowo, im wyżej, tym lepiej odróżnia dobre sygnały od złych)",
        ]
    elif mt.get("uwaga"):
        lines.append("Uwaga: " + mt["uwaga"])
    if mt.get("wyjscie"):
        lines.append("Wybór na historii: " + mt["wyjscie"])
    if mt.get("cel_modelu"):
        lines.append("🎯 Model: " + mt["cel_modelu"])
    if mt.get("poziomy"):
        lines.append("🎯 " + mt["poziomy"] + " (szczegóły: /skutecznosc)")
    if mt.get("sito"):
        lines.append("Sito - " + mt["sito"])
    if m.use:
        lines.append(f"✅ Model WŁĄCZONY: bot bierze tylko sygnały z szansą zysku ≥ {m.cut * 100:.0f}%.")
    else:
        lines.append("➖ Model WYŁĄCZONY: na teście nie poprawił wyników wyraźnie, więc bot działa bez niego "
                     "(to celowe - lepiej brak modelu niż model, który tylko udaje, że coś wie).")
    order = np.argsort(-np.abs(m.w))[:5]
    lines.append("Najważniejsze cechy: " + ", ".join(
        f"{NAMES[FEATURES[k]]} ({'+' if m.w[k] > 0 else '−'})" for k in order))
    return "\n".join(lines)


# ------------------------------------------------------------------ pełny cykl treningu
DATASET_VERSION = 5  # 2: koszty XTB wg rynku, potwierdzenie tygodniowe; 3: długość pozycji (sesje); 4: GPW z mWIG40 i sWIG80;
# 5: TP/SL dobierane pod cel skuteczności


def dataset_signature(cfg: Settings) -> dict:
    from .risk import cost_map
    return {"wersja": DATASET_VERSION, "koszty": cost_map(cfg), "okres": cfg.ml_period, "rynki": list(cfg.markets),
            "cel_skutecznosci": cfg.target_win_rate}


def _learned(cfg: Settings, values: dict, note: str, reset_since: bool = False) -> Settings:
    """Zapisuje ustawienia wybrane na historii w stanie sita i zwraca nowe efektywne ustawienia."""
    from . import learning

    state = learning.load_state(cfg)
    state.setdefault("values", {}).update(values)
    today = datetime.now().strftime("%Y-%m-%d")
    state.setdefault("history", []).append({"data": today, "zmiana": note})
    if reset_since:  # inne TP/SL = inne wyniki w R: nauka sita na żywo liczy się od nowa
        since = state.setdefault("since", {})
        for key in [*learning.KNOBS, "market"]:
            since[key] = today
    learning.save_state(cfg, state)
    return learning.effective(cfg)


def retrain(cfg: Settings, live_entries, frames: dict | None = None, universe: dict | None = None,
            benches: dict | None = None) -> Model:
    """Trening: historia (odświeżana co 30 dni) + transakcje bota z większą wagą. Zapisuje model."""
    from . import data
    from .universe import BENCHMARKS, build_universe

    from . import backtest, learning

    hist = None
    exit_note = ""
    level_note = ""
    p = dataset_path(cfg)
    sig_path = p.with_suffix(".json")
    sig = dataset_signature(cfg)
    try:
        same = json.loads(sig_path.read_text(encoding="utf-8")) == sig
    except (OSError, ValueError):
        same = False
    # dane z historii trzymane 30 dni; od nowa także, gdy zmieniły się koszty albo sposób liczenia
    if frames is None and same and p.exists() and datetime.now().timestamp() - p.stat().st_mtime < 30 * 86400:
        hist = pd.read_csv(p)
    if hist is None:
        universe = universe or build_universe(cfg.markets, cfg.extra_tickers)
        benches = benches or {m: BENCHMARKS[m] for m in set(universe.values()) if m in BENCHMARKS}
        if frames is None:
            log.info("ML: pobieram %s historii dla %d spółek (kilka minut)...", cfg.ml_period, len(universe))
            frames = data.download(list(universe) + list(benches.values()), cfg.ml_period, "1d",
                                   fallback=cfg.data_fallback)
        eff = learning.effective(cfg)
        if cfg.learning:  # sposób wyjścia też jest uczony: wybór na tej samej historii, zmiana tylko przy stabilnej przewadze
            target = cfg.target_win_rate
            if target <= 0:  # bez celu skuteczności: wybór sposobu wyjścia wg średniego wyniku
                chosen, exit_note = backtest.choose_exit(frames, universe, benches, eff)
                if chosen and any(getattr(eff, k) != v for k, v in chosen.items()):
                    eff = _learned(cfg, chosen, exit_note)
                elif chosen:
                    exit_note = "wyjście bez zmian (obecny sposób jest najlepszy)"
            w_chosen, w_note = backtest.choose_weekly(frames, universe, benches, eff)
            if w_chosen and any(getattr(eff, k) != v for k, v in w_chosen.items()):
                eff = _learned(cfg, w_chosen, w_note)
            exit_note = (exit_note + "; " if exit_note else "") + w_note
            if target > 0:  # TP / SL dobrane pod cel skuteczności (TARGET_WIN_RATE)
                rows = backtest.level_grid(frames, universe, benches, eff)
                lv, lv_note = backtest.choose_levels(rows, target)
                if lv and any(getattr(eff, k) != v for k, v in lv.items()):
                    eff = _learned(cfg, lv, lv_note, reset_since=True)
                # drugi krok: limit sesji w pozycji dla wybranych TP/SL
                h_rows = backtest.level_grid(frames, universe, benches, eff, backtest.hold_variants(eff))
                hv, h_note = backtest.choose_levels(h_rows, target)
                if hv and hv.get("journal_max_hold") != eff.journal_max_hold:
                    best = next(r for r in h_rows if r["ustawienia"].get("journal_max_hold") == hv["journal_max_hold"])
                    h_note = (f"limit czasu: {eff.journal_max_hold} → {hv['journal_max_hold']} sesji "
                              f"({best['win_rate_%']}% wygranych, {best['sredni_R']:+.3f} R)")
                    eff = _learned(cfg, {"journal_max_hold": hv["journal_max_hold"]}, h_note, reset_since=True)
                    lv_note += "; " + h_note
                level_note = lv_note
                try:
                    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
                    (Path(cfg.output_dir) / "skutecznosc.txt").write_text(
                        backtest.format_levels(rows, target, cfg.ml_period) + "\n\nDecyzja: " + lv_note
                        + "\n\n" + backtest.format_levels(h_rows, target, "limit czasu w pozycji"),
                        encoding="utf-8")
                except OSError:
                    pass
        hist = build_dataset(frames, universe, benches, eff)
        p.parent.mkdir(parents=True, exist_ok=True)
        hist.to_csv(p, index=False)
        sig_path.write_text(json.dumps(sig), encoding="utf-8")
    old = load(cfg)
    old_levels = (old.metrics or {}).get("poziomy", "") if old else ""
    boot = learning.apply_bootstrap(cfg, hist)  # jednorazowy szybki start sita na historii
    live = live_dataset(live_entries)
    all_data = pd.concat([hist, live], ignore_index=True)
    weights = np.concatenate([np.ones(len(hist)), np.full(len(live), LIVE_WEIGHT)])
    log.info("ML: trening na %d przykładach (%d z historii, %d z transakcji bota)", len(all_data), len(hist), len(live))
    model = train(all_data, learning.effective(cfg), weights)
    if exit_note:
        model.metrics["wyjscie"] = exit_note
    if level_note:
        model.metrics["poziomy"] = level_note
    elif old_levels:
        model.metrics["poziomy"] = old_levels
    if boot:
        model.metrics["sito"] = boot[0]
    save(cfg, model)
    return model
