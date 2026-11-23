import numpy as np


class Calibrator:
    """Colecteaza EAR cu privirea inainte timp de `duration_s` secunde
    si calculeaza pragul personal dupa criteriul P80 (folosit la PERCLOS):
    ochiul e "inchis" cand pleoapa acopera >= 80% din deschiderea normala.

        prag = ear_closed + (1 - closure) * (ear_open - ear_closed)

    ear_open   = EAR mediu masurat cu ochii deschisi (din calibrare)
    ear_closed = EAR aproximativ cu ochii complet inchisi (constanta, ~0.10 la MediaPipe)
    closure    = 0.8 -> P80
    """

    def __init__(self, duration_s=15.0, closure=0.8, ear_closed=0.10, min_samples=30,
                 blink_filter=0.7, threshold_range=(0.10, 0.25)):
        self.duration_s = duration_s
        self.closure = closure
        self.ear_closed = ear_closed
        self.min_samples = min_samples
        self.blink_filter = blink_filter
        self.threshold_range = threshold_range
        self.reset()

    def reset(self):
        self._ears = []
        self._pitches = []
        self._yaws = []
        self._start_ts = None
        self._last_ts = None
        self.result = None

    @property
    def done(self):
        return self.result is not None

    @property
    def progress(self):
        if self.done:
            return 1.0
        if self._start_ts is None:
            return 0.0
        return min((self._last_ts - self._start_ts) / self.duration_s, 1.0)

    def update(self, ear, timestamp, pitch=None, yaw=None):
        """Adauga un cadru. Cadrele fara fata (ear=None) nu se numara.
        Returneaza rezultatul cand calibrarea se termina, altfel None."""
        if self.done or ear is None:
            return self.result

        if self._start_ts is None:
            self._start_ts = timestamp
        self._last_ts = timestamp

        self._ears.append(ear)
        if pitch is not None and yaw is not None:
            self._pitches.append(pitch)
            self._yaws.append(yaw)

        elapsed = timestamp - self._start_ts
        if elapsed >= self.duration_s and len(self._ears) >= self.min_samples:
            self.result = self._finish()
        return self.result

    def _finish(self):
        ears = np.asarray(self._ears, dtype=np.float64)
        # Clipirile din timpul calibrarii scad media -> le elimin
        median = np.median(ears)
        open_ears = ears[ears >= self.blink_filter * median]
        ear_open = float(open_ears.mean())

        low, high = self.threshold_range
        open_range = max(ear_open - self.ear_closed, 0.0)
        threshold = self.ear_closed + (1.0 - self.closure) * open_range
        threshold = float(np.clip(threshold, low, high))

        return {
            "ear_open": ear_open,
            "ear_threshold": threshold,
            "pitch_neutral": float(np.median(self._pitches)) if self._pitches else 0.0,
            "yaw_neutral": float(np.median(self._yaws)) if self._yaws else 0.0,
            "samples": len(ears),
            "blink_samples_removed": int(len(ears) - len(open_ears)),
        }
