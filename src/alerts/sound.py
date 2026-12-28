"""Alerte sonore pe un thread separat.

winsound.Beep blocheaza programul cat timp suna (ex. 3 x 300 ms = ~1 s).
Daca l-am apela direct din bucla video, imaginea ar ingheta o secunda.
De aceea sunetele se pun intr-o coada, iar un thread separat le reda.
"""

import queue
import threading
import time

try:
    import winsound  # inclus in Python pe Windows
except ImportError:      # pe alte sisteme: fara sunet
    winsound = None

# (frecventa Hz, durata ms, numar de bipuri)
SOUNDS = {
    "somnolent": (1200, 300, 3),   # inalt si repetat: urgent
    "distras": (900, 200, 2),
    "obosit": (600, 400, 1),       # jos si scurt: doar un memento
}
PAUSE_MS = 100


def _default_beep(frequency, duration_ms):
    if winsound is not None:
        winsound.Beep(frequency, duration_ms)
#normal asta blocheaza ecran ul
#solutie - thread separat

class SoundPlayer:
    def __init__(self, beep=_default_beep, sounds=None):
        self._beep = beep
        self._sounds = SOUNDS if sounds is None else sounds
        # maxsize=1: daca un sunet asteapta deja, nu le adun unul dupa altul
        self._queue = queue.Queue(maxsize=1)
        self.muted = False
        # daemon=True: thread-ul se opreste singur cand se inchide programul
        self._thread = threading.Thread(target=self._worker, daemon=True)
        # thread-ul se porneste imediat, ca sa nu piarda primul sunet
        # se opreste cand opresti si programul (daemon=True)
        self._thread.start()

    def play(self, alert_type):
        """Pune sunetul in coada si revine IMEDIAT (nu asteapta sa se termine).
        Returneaza False daca sunetul a fost ignorat (mut sau coada plina)."""
        if self.muted or alert_type not in self._sounds:
            return False
        try:
            self._queue.put_nowait(alert_type)
            return True
        except queue.Full: #eroarea daca de put_nowait daca e plina coada
            return False

    def toggle_mute(self):
        self.muted = not self.muted
        return self.muted

    def stop(self):
        try:
            self._queue.put(None, timeout=1.0)   # None = semnal de oprire
        except queue.Full:
            pass
        self._thread.join(timeout=2.0) #asteapta 2 secunde sa se opreasca thread-ul 

    def _worker(self): #threadul separat care asteapta sunete in coada si le reda
        while True:
            alert_type = self._queue.get()       # asteapta pana vine un sunet
            if alert_type is None:
                break
            frequency, duration, count = self._sounds[alert_type]
            for i in range(count):
                self._beep(frequency, duration)
                if i < count - 1:
                    time.sleep(PAUSE_MS / 1000)  # pauza intre bipuri (doar thread-ul asta asteapta)
