from collections import deque


class YawnDetector:
    """Detecteaza cascaturile din MAR (cat de deschisa e gura).

    Un cascat = gura larg deschisa (MAR peste `mar_open`) continuu cel putin
    `min_duration_s` secunde. Vorbitul deschide gura des, dar scurt si putin,
    deci nu trece de ambele conditii.

    Histerezis: faza "gura deschisa" incepe cand MAR > mar_open si se termina
    abia cand MAR < mar_close, ca sa nu se rupa un cascat in doua daca MAR
    oscileaza in jurul pragului.

    Diferenta cascat / somn: in timpul unui cascat ochii se inchid sau se
    ingusteaza. `suppress_eyes` spune cand inchiderea ochilor NU trebuie
    numarata ca somn (gura deschisa + `tail_s` secunde dupa).
    """

    def __init__(self, mar_open=0.6, mar_close=0.4, min_duration_s=1.5,
                 window_s=300.0, tail_s=1.0):
        self.mar_open = mar_open
        self.mar_close = mar_close
        self.min_duration_s = min_duration_s
        self.window_s = window_s
        self.tail_s = tail_s
        self.yawns = deque()          # (timestamp_sfarsit, durata)
        self._open_since = None       # inceputul fazei cu gura deschisa
        self._last_open_end = None    # cand s-a inchis gura ultima data
        self._last_ts = 0.0

    def update(self, mar, timestamp):
        """Returneaza durata cascatului cand acesta se termina, altfel None."""
        self._last_ts = timestamp
        finished = None

        if mar is None:
            # fata pierduta: intrerup faza fara sa numar cascatul
            self._open_since = None
        elif self._open_since is None:
            if mar > self.mar_open:
                self._open_since = timestamp
        elif mar < self.mar_close:
            duration = timestamp - self._open_since
            if duration >= self.min_duration_s:
                self.yawns.append((timestamp, duration))
                finished = duration
            self._open_since = None
            self._last_open_end = timestamp

        while self.yawns and self.yawns[0][0] < timestamp - self.window_s:
            self.yawns.popleft()
        return finished

    @property
    def mouth_open(self):
        return self._open_since is not None

    @property
    def open_duration(self):
        return 0.0 if self._open_since is None else self._last_ts - self._open_since

    @property
    def yawning(self):
        """Cascat in desfasurare (gura deschisa suficient de mult)."""
        return self.open_duration >= self.min_duration_s

    @property
    def count(self):
        """Numarul de cascaturi din ultimele `window_s` secunde."""
        return len(self.yawns)

    def suppress_eyes(self, timestamp):
        if self.mouth_open:
            return True
        return (self._last_open_end is not None
                and timestamp - self._last_open_end < self.tail_s)
