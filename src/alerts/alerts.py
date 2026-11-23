"""Alerte: decide CAND se da o alerta si de ce tip, cu cooldown intre alerte.

Nu reda sunete si nu deseneaza nimic: doar decide. Sunetul e in sound.py
(pe thread separat), overlay-ul in overlay.py.
"""

SOMNOLENT = "somnolent"
DISTRAS = "distras"
OBOSIT = "obosit"

# prioritate: daca sunt active mai multe, se da doar cea mai grava
PRIORITY = {SOMNOLENT: 3, DISTRAS: 2, OBOSIT: 1}

DEFAULT_ALERT_CONFIG = {
    # cate secunde trebuie sa treaca intre doua alerte de acelasi tip
    "cooldown_s": {
        SOMNOLENT: 5.0,    # se repeta des: trebuie sa te trezeasca
        DISTRAS: 8.0,
        OBOSIT: 60.0,      # doar un memento, rar
    },
}


def active_alert(decision):
    """Ce tip de alerta e activ acum (cel mai grav), sau None."""
    if decision.get("state") == "SOMNOLENT":
        return SOMNOLENT
    if decision.get("distracted"):
        return DISTRAS
    if decision.get("state") == "OBOSIT":
        return OBOSIT
    return None


class AlertManager:
    def __init__(self, config=None):
        self.config = dict(DEFAULT_ALERT_CONFIG)
        if config:
            self.config.update(config)
        self.reset()

    def reset(self):
        self._last_fired = {}   # tip -> momentul ultimei alerte de acel tip
        self.active = None      # alerta activa in cadrul curent (pentru overlay)

    def update(self, timestamp, decision):
        """Returneaza alerta care trebuie data ACUM (dict) sau None.

        Alerta se da cand conditia e activa si a trecut cooldown-ul de la
        ultima alerta de acelasi tip. Daca situatia persista, alerta se repeta
        dupa fiecare cooldown.
        """
        self.active = active_alert(decision)
        if self.active is None:
            return None

        last = self._last_fired.get(self.active)
        cooldown = self.config["cooldown_s"][self.active]
        if last is not None and timestamp - last < cooldown:
            return None

        self._last_fired[self.active] = timestamp
        return {
            "type": self.active,
            "timestamp": timestamp,
            "reasons": list(decision.get("reasons") or []),
        }
