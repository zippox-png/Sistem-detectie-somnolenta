import threading
import time

import numpy as np

from src.alerts.alerts import DISTRAS, OBOSIT, SOMNOLENT, AlertManager, active_alert
from src.alerts.overlay import draw_alert_overlay
from src.alerts.sound import SoundPlayer


def decision(state="VIGILENT", distracted=False):
    return {"state": state, "distracted": distracted, "reasons": ["motiv"]}


# --- ce alerta e activa --------------------------------------------------

def test_no_alert_when_vigilent():
    assert active_alert(decision()) is None


def test_no_alert_during_calibration():
    assert active_alert(decision(state=None)) is None


def test_priority_somnolent_over_distras():
    assert active_alert(decision("SOMNOLENT", distracted=True)) == SOMNOLENT
    assert active_alert(decision("OBOSIT", distracted=True)) == DISTRAS
    assert active_alert(decision("OBOSIT")) == OBOSIT


# --- cooldown ------------------------------------------------------------

def test_first_alert_fires_immediately():
    a = AlertManager().update(0.0, decision("SOMNOLENT"))
    assert a["type"] == SOMNOLENT
    assert a["reasons"] == ["motiv"]


def test_cooldown_blocks_repeat():
    m = AlertManager({"cooldown_s": {SOMNOLENT: 5.0, DISTRAS: 8.0, OBOSIT: 60.0}})
    assert m.update(0.0, decision("SOMNOLENT")) is not None
    assert m.update(1.0, decision("SOMNOLENT")) is None
    assert m.update(4.9, decision("SOMNOLENT")) is None
    assert m.update(5.0, decision("SOMNOLENT")) is not None   # persista -> se repeta


def test_cooldown_is_per_type():
    m = AlertManager()
    assert m.update(0.0, decision("OBOSIT"))["type"] == OBOSIT
    assert m.update(1.0, decision("SOMNOLENT"))["type"] == SOMNOLENT


def test_active_is_kept_for_overlay_even_in_cooldown():
    m = AlertManager()
    m.update(0.0, decision("SOMNOLENT"))
    assert m.update(1.0, decision("SOMNOLENT")) is None
    assert m.active == SOMNOLENT
    m.update(2.0, decision())
    assert m.active is None


# --- sunet pe thread separat --------------------------------------------

def test_play_does_not_block():
    started = threading.Event()

    def slow_beep(freq, dur):
        started.set()
        time.sleep(0.5)

    player = SoundPlayer(beep=slow_beep)
    t0 = time.perf_counter()
    assert player.play(SOMNOLENT)
    assert time.perf_counter() - t0 < 0.05      # revine imediat
    assert started.wait(1.0)                     # dar sunetul chiar porneste
    player.stop()


def test_sounds_do_not_pile_up():
    calls = []
    gate = threading.Event()

    def blocking_beep(freq, dur):
        calls.append(freq)
        gate.wait(1.0)

    player = SoundPlayer(beep=blocking_beep, sounds={"x": (500, 10, 1)})
    results = [player.play("x") for _ in range(10)]
    time.sleep(0.05)
    gate.set()
    player.stop()
    assert results.count(True) <= 2              # unul suna, cel mult unul asteapta
    assert len(calls) <= 2


def test_mute():
    calls = []
    player = SoundPlayer(beep=lambda f, d: calls.append(f))
    player.toggle_mute()
    assert not player.play(SOMNOLENT)
    player.stop()
    assert calls == []


# --- overlay -------------------------------------------------------------

def test_overlay_tints_frame_red():
    frame = np.full((100, 100, 3), 128, np.uint8)
    draw_alert_overlay(frame, SOMNOLENT, 0.0)
    b, g, r = frame[50, 50]
    assert r > 128 and b < 128 and g < 128
    assert tuple(frame[0, 0]) == (0, 0, 255)     # chenar rosu


def test_no_overlay_without_alert():
    frame = np.full((100, 100, 3), 128, np.uint8)
    draw_alert_overlay(frame, None, 0.0)
    assert (frame == 128).all()


def test_tired_has_only_border():
    frame = np.full((100, 100, 3), 128, np.uint8)
    draw_alert_overlay(frame, OBOSIT, 0.0)
    assert (frame[50, 50] == 128).all()
    assert tuple(frame[0, 0]) == (0, 165, 255)
