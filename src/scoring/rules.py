"""Motorul de reguli: transforma indicatorii dintr-un cadru intr-o decizie.

- classify(features, thresholds)  -> functie pura, fara memorie (VIGILENT/OBOSIT/SOMNOLENT)
- RuleEngine.update(features)     -> adauga timere: distractie > 2 s, timp minim intr-o stare

Toate pragurile sunt ipoteze initiale, de validat pe dataset in faza ML.
"""

VIGILENT = "VIGILENT"
OBOSIT = "OBOSIT"
SOMNOLENT = "SOMNOLENT"
LEVELS = {VIGILENT: 0, OBOSIT: 1, SOMNOLENT: 2}

DEFAULT_THRESHOLDS = {
    # somnolenta / oboseala
    "perclos_tired": 0.15,          # PERCLOS peste 15% -> OBOSIT
    "perclos_drowsy": 0.30,         # PERCLOS peste 30% -> SOMNOLENT
    "microsleep_s": 1.5,            # ochi inchisi continuu > 1,5 s -> SOMNOLENT
    "blink_duration_tired": 0.40,   # durata medie a clipirilor > 400 ms -> OBOSIT
    "yawns_tired": 3,               # cel putin 3 cascaturi in ultimele 5 minute -> OBOSIT
    "hysteresis": 0.8,              # ca sa iesi dintr-o stare, valoarea trebuie sa scada sub 80% din prag
    "min_state_s": 3.0,             # o stare mai usoara trebuie sa se mentina 3 s inainte de coborare
    # distractie
    "yaw_distracted": 25.0,         # grade fata de pozitia neutra din calibrare
    "pitch_down_distracted": 20.0,  # grade in jos fata de pozitia neutra
    "pitch_down_sign": 1.0,         # pitch pozitiv = privire in jos (verificat pe camera, cu unghiuri din matricea MediaPipe)
    "distraction_s": 2.0,           # cat trebuie sa dureze privirea in alta parte
    "distraction_hold_s": 3.0,      # dupa ce revii cu privirea, DISTRAS mai ramane activ 3 s
}


class ConditionTimer:
    """Devine activ doar dupa ce conditia a fost adevarata continuu `hold_s` secunde."""

    def __init__(self, hold_s):
        self.hold_s = hold_s
        self.since = None

    def update(self, condition, timestamp):
        if condition:
            if self.since is None:
                self.since = timestamp
        else:
            self.since = None
        return self.active(timestamp)

    def active(self, timestamp):
        return self.since is not None and timestamp - self.since >= self.hold_s

    def elapsed(self, timestamp):
        return 0.0 if self.since is None else timestamp - self.since

    def reset(self):
        self.since = None


def _limit(thresholds, key, holding):
    """Pragul de intrare, sau pragul mai mic de iesire daca starea e deja activa (histerezis)."""
    value = thresholds[key]
    return value * thresholds["hysteresis"] if holding else value


def classify(features, thresholds=None, current_state=None):
    """Decide starea pe baza indicatorilor din cadrul curent.

    current_state (optional) activeaza histerezisul: daca esti deja OBOSIT,
    ramai OBOSIT pana cand PERCLOS scade sub 0,8 x 15% = 12%.
    Returneaza (stare, lista_de_motive).
    """
    th = DEFAULT_THRESHOLDS if thresholds is None else thresholds
    level = 0 if current_state is None else LEVELS[current_state]
    perclos = features.get("perclos") or 0.0
    closed_s = features.get("closed_duration") or 0.0
    blink_dur = features.get("blink_mean_duration") or 0.0
    yawns = features.get("yawn_count") or 0

    # SOMNOLENT
    reasons = []
    if closed_s >= th["microsleep_s"]:
        reasons.append(f"ochi inchisi {closed_s:.1f} s")
    limit = _limit(th, "perclos_drowsy", level >= 2)
    if perclos >= limit:
        reasons.append(f"PERCLOS {perclos:.0%} >= {limit:.0%}")
    if reasons:
        return SOMNOLENT, reasons

    # OBOSIT
    limit = _limit(th, "perclos_tired", level >= 1)
    if perclos >= limit:
        reasons.append(f"PERCLOS {perclos:.0%} >= {limit:.0%}")
    limit = _limit(th, "blink_duration_tired", level >= 1)
    if blink_dur >= limit:
        reasons.append(f"clipiri lungi {blink_dur * 1000:.0f} ms")
    if yawns >= th["yawns_tired"]:
        reasons.append(f"{yawns} cascaturi in 5 min")
    if reasons:
        return OBOSIT, reasons

    return VIGILENT, []


def looking_away(features, thresholds=None):
    """Motivul pentru care privirea e in alta parte in cadrul curent, sau None."""
    th = DEFAULT_THRESHOLDS if thresholds is None else thresholds
    if not features.get("face_detected"):
        return "fata nedetectata"
    yaw = features.get("yaw_rel")
    pitch = features.get("pitch_rel")
    if yaw is not None and abs(yaw) > th["yaw_distracted"]:
        return f"cap rotit {yaw:+.0f} grade"
    if pitch is not None and pitch * th["pitch_down_sign"] > th["pitch_down_distracted"]:
        return f"privire in jos {abs(pitch):.0f} grade"
    return None


class RuleEngine:
    """Aplica regulile cadru cu cadru, cu timere ca sa evite alarmele false.

    - urcarea spre o stare mai grava e imediata
    - coborarea spre o stare mai usoara se face doar daca se mentine `min_state_s`
    - distractia apare doar dupa `distraction_s` secunde continue
    - cat timp privirea e in alta parte, regulile pe ochi sunt suspendate
      (EAR nu e de incredere cu capul intors)
    """

    def __init__(self, thresholds=None):
        self.thresholds = dict(DEFAULT_THRESHOLDS)
        if thresholds:
            self.thresholds.update(thresholds)
        self.distraction_timer = ConditionTimer(self.thresholds["distraction_s"])
        self.downgrade_timer = ConditionTimer(self.thresholds["min_state_s"])
        self.reset()

    def reset(self):
        self.state = VIGILENT
        self.reasons = []
        self._pending = None
        self.distraction_timer.reset()
        self.downgrade_timer.reset()
        self._distracted_until = None
        self._distraction_reason = None

    def update(self, features):
        ts = features["timestamp"]

        if features.get("calibrating"):
            return self._result(ts, calibrating=True, distracted=False, away=None)

        away = looking_away(features, self.thresholds)
        distracted = self.distraction_timer.update(away is not None, ts)
        if distracted:
            # cat timp esti distras, prelungesc mereu fereastra de afisare
            self._distracted_until = ts + self.thresholds["distraction_hold_s"]
            self._distraction_reason = away
        elif self._distracted_until is not None and ts < self._distracted_until:
            distracted = True  # ai revenit, dar avertismentul mai ramane cateva secunde
        else:
            self._distracted_until = None
            self._distraction_reason = None

        if away is None:
            self._update_state(features, ts)
        else:
            # cap intors / fata pierduta: pastrez starea anterioara
            self.downgrade_timer.reset()
            self._pending = None

        return self._result(ts, calibrating=False, distracted=distracted, away=away)

    def _update_state(self, features, ts):
        candidate, reasons = classify(features, self.thresholds, self.state)

        if LEVELS[candidate] >= LEVELS[self.state]:
            self.state, self.reasons = candidate, reasons
            self.downgrade_timer.reset()
            self._pending = None
            return

        # coborare: candidatul trebuie sa ramana acelasi min_state_s secunde
        if candidate != self._pending:
            self._pending = candidate
            self.downgrade_timer.reset()
        if self.downgrade_timer.update(True, ts):
            self.state, self.reasons = candidate, reasons
            self._pending = None
            self.downgrade_timer.reset()

    def _result(self, ts, calibrating, distracted, away):
        return {
            "state": None if calibrating else self.state,
            "reasons": list(self.reasons),
            "distracted": distracted,
            "distraction_reason": self._distraction_reason if distracted else None,
            "looking_away": away,
            "looking_away_s": self.distraction_timer.elapsed(ts),
            "calibrating": calibrating,
        }
