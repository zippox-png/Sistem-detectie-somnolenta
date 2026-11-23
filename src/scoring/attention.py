"""Attention Score (0-100): un singur numar care rezuma cat de atent esti.

100 = complet atent, 0 = adormit / complet neatent.

Pasi:
1. fiecare indicator -> penalizare intre 0 (normal) si 1 (cel mai rau), cu o rampa liniara
2. scor brut = 100 x (1 - suma ponderata a penalizarilor)
3. plafoane pentru situatii critice (microsomn, distragere)
4. netezire in timp: scaderea e imediata, cresterea e lenta

Pragurile si ponderile sunt ipoteze initiale, de validat pe dataset in faza ML.
"""

import math

from src.features.perclos import Perclos
from src.scoring.rules import DEFAULT_THRESHOLDS

SCORE_CONFIG = {
    # ponderi (se normalizeaza automat la suma 1)
    "weights": {"perclos": 0.40, "head": 0.30, "blink": 0.15, "yawn": 0.15},
    # PERCLOS: sub 8% e normal, peste 30% e cel mai rau
    "perclos_ok": 0.08,
    "perclos_bad": 0.30,
    # clipiri pe minut: 10-25 e normal; ambele extreme sunt rele
    "blink_low_bad": 5.0,
    "blink_low_ok": 10.0,
    "blink_high_ok": 25.0,
    "blink_high_bad": 40.0,
    # cascaturi in ultimele 5 minute
    "yawn_ok": 0,
    "yawn_bad": 3,
    # deviatia capului: fractia din ultimele 60 s cu privirea in alta parte
    "head_window_s": 60.0,
    "head_ok": 0.0,
    "head_bad": 0.5,
    # plafoane
    "microsleep_s": DEFAULT_THRESHOLDS["microsleep_s"],
    "microsleep_cap": 10.0,
    "distracted_cap": 40.0,
    # netezire: constanta de timp a cresterii, in secunde
    "smoothing_s": 2.0,
    # benzi
    "band_good": 70.0,
    "band_warn": 40.0,
}

ATENT = "ATENT"
SCAZUTA = "ATENTIE SCAZUTA"
PERICOL = "PERICOL"


def ramp(value, ok, bad):
    """0 la `ok`, 1 la `bad`, liniar intre ele, limitat la [0, 1].
    Merge in ambele directii (bad > ok sau bad < ok)."""
    if value is None or bad == ok:
        return 0.0
    return min(max((value - ok) / (bad - ok), 0.0), 1.0)


def penalties(features, head_fraction, cfg=None):
    """Penalizarea (0..1) pentru fiecare indicator."""
    c = SCORE_CONFIG if cfg is None else cfg
    rate = features.get("blink_rate") or 0.0
    return {
        "perclos": ramp(features.get("perclos") or 0.0, c["perclos_ok"], c["perclos_bad"]),
        "blink": max(ramp(rate, c["blink_low_ok"], c["blink_low_bad"]),
                     ramp(rate, c["blink_high_ok"], c["blink_high_bad"])),
        "yawn": ramp(features.get("yawn_count") or 0, c["yawn_ok"], c["yawn_bad"]),
        "head": ramp(head_fraction, c["head_ok"], c["head_bad"]),
    }


def band(score, cfg=None):
    c = SCORE_CONFIG if cfg is None else cfg
    if score >= c["band_good"]:
        return ATENT
    if score >= c["band_warn"]:
        return SCAZUTA
    return PERICOL


class AttentionScorer:
    def __init__(self, config=None):
        self.config = dict(SCORE_CONFIG)
        if config:
            self.config.update(config)
        total = sum(self.config["weights"].values())
        self.weights = {k: v / total for k, v in self.config["weights"].items()}
        self.reset()

    def reset(self):
        # Perclos e de fapt "fractia din timp in care o conditie e adevarata"
        # -> o refolosesc pentru privirea in alta parte
        self.head = Perclos(window_s=self.config["head_window_s"])
        self.score = None
        self._last_ts = None

    def update(self, features, decision):
        ts = features["timestamp"]
        if features.get("calibrating"):
            return self._result(None, None, {}, None)

        head_fraction = self.head.update(decision.get("looking_away") is not None, ts)
        p = penalties(features, head_fraction, self.config)
        lost = {k: 100.0 * self.weights[k] * p[k] for k in p}
        raw = 100.0 - sum(lost.values())

        cap = None
        if (features.get("closed_duration") or 0.0) >= self.config["microsleep_s"]:
            raw, cap = min(raw, self.config["microsleep_cap"]), "microsomn"
        elif decision.get("distracted"):
            raw, cap = min(raw, self.config["distracted_cap"]), "distras"

        self._smooth(raw, ts)
        return self._result(raw, head_fraction, lost, cap)

    def _smooth(self, raw, ts):
        if self.score is None or raw <= self.score:
            self.score = raw  # scaderea e imediata
        else:
            dt = max(ts - self._last_ts, 0.0)
            alpha = 1.0 - math.exp(-dt / self.config["smoothing_s"])
            self.score += alpha * (raw - self.score)
        self._last_ts = ts

    def _result(self, raw, head_fraction, lost, cap):
        return {
            "score": self.score if raw is not None else None,
            "raw_score": raw,
            "band": band(self.score, self.config) if raw is not None else None,
            "lost_points": lost,          # cate puncte pierde scorul din cauza fiecarui indicator
            "head_away_fraction": head_fraction,
            "cap": cap,
        }
