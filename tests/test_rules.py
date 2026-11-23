import pytest

from src.scoring.rules import (
    OBOSIT,
    SOMNOLENT,
    VIGILENT,
    ConditionTimer,
    RuleEngine,
    classify,
)


def frame(ts, **overrides):
    f = {
        "timestamp": ts,
        "face_detected": True,
        "calibrating": False,
        "perclos": 0.05,
        "closed_duration": 0.0,
        "blink_mean_duration": 0.15,
        "yaw_rel": 0.0,
        "pitch_rel": 0.0,
    }
    f.update(overrides)
    return f


def run(engine, seconds, fps=30.0, start=0.0, **overrides):
    result = None
    for i in range(int(seconds * fps)):
        result = engine.update(frame(start + i / fps, **overrides))
    return result


# --- ConditionTimer -------------------------------------------------------

def test_timer_needs_continuous_condition():
    t = ConditionTimer(2.0)
    assert not t.update(True, 0.0)
    assert not t.update(True, 1.9)
    assert t.update(True, 2.0)
    assert not t.update(False, 2.1)
    assert not t.update(True, 2.2)


# --- classify (fara memorie) ---------------------------------------------

def test_classify_vigilent():
    assert classify(frame(0))[0] == VIGILENT


@pytest.mark.parametrize("overrides,expected", [
    ({"perclos": 0.18}, OBOSIT),
    ({"blink_mean_duration": 0.45}, OBOSIT),
    ({"perclos": 0.35}, SOMNOLENT),
    ({"closed_duration": 2.0}, SOMNOLENT),
])
def test_classify_levels(overrides, expected):
    state, reasons = classify(frame(0, **overrides))
    assert state == expected
    assert reasons


def test_classify_hysteresis():
    f = frame(0, perclos=0.13)
    assert classify(f)[0] == VIGILENT
    assert classify(f, current_state=OBOSIT)[0] == OBOSIT
    assert classify(frame(0, perclos=0.11), current_state=OBOSIT)[0] == VIGILENT


# --- RuleEngine: distractie ----------------------------------------------

def test_short_glance_is_not_distraction():
    r = run(RuleEngine(), 1.0, yaw_rel=35.0)
    assert not r["distracted"]


def test_long_head_turn_is_distraction():
    r = run(RuleEngine(), 2.5, yaw_rel=-35.0)
    assert r["distracted"]
    assert "rotit" in r["distraction_reason"]


def test_looking_down_is_distraction():
    r = run(RuleEngine(), 2.5, pitch_rel=30.0)
    assert r["distracted"]
    assert "jos" in r["distraction_reason"]


def test_looking_up_is_not_distraction():
    assert not run(RuleEngine(), 2.5, pitch_rel=-30.0)["distracted"]


def test_face_missing_is_distraction():
    r = run(RuleEngine(), 2.5, face_detected=False, yaw_rel=None, pitch_rel=None)
    assert r["distracted"]


def test_distraction_stays_visible_after_looking_back():
    e = RuleEngine()
    run(e, 2.5, yaw_rel=35.0)
    r = run(e, 2.5, start=2.5)
    assert r["distracted"]
    assert "rotit" in r["distraction_reason"]
    assert not run(e, 1.0, start=5.0)["distracted"]


def test_distraction_resets_when_looking_back():
    e = RuleEngine()
    run(e, 1.5, yaw_rel=35.0)
    run(e, 0.5, start=1.5)
    assert not run(e, 1.5, start=2.0, yaw_rel=35.0)["distracted"]


# --- RuleEngine: stari ---------------------------------------------------

def test_microsleep_escalates_immediately():
    e = RuleEngine()
    r = e.update(frame(0.0, closed_duration=1.6))
    assert r["state"] == SOMNOLENT


def test_downgrade_needs_min_time():
    e = RuleEngine()
    e.update(frame(0.0, perclos=0.35))
    assert run(e, 2.0, start=0.1)["state"] == SOMNOLENT
    assert run(e, 1.5, start=2.1)["state"] == VIGILENT


def test_eye_rules_suspended_while_looking_away():
    e = RuleEngine()
    r = run(e, 3.0, yaw_rel=40.0, perclos=0.5, closed_duration=3.0)
    assert r["state"] == VIGILENT
    assert r["distracted"]


def test_no_state_during_calibration():
    r = RuleEngine().update(frame(0.0, calibrating=True, perclos=0.5))
    assert r["state"] is None


def test_custom_thresholds():
    e = RuleEngine({"distraction_s": 0.5})
    assert run(e, 1.0, yaw_rel=35.0)["distracted"]


def test_repeated_yawns_mean_tired():
    state, reasons = classify(frame(0, yawn_count=3))
    assert state == OBOSIT
    assert "cascaturi" in reasons[0]
    assert classify(frame(0, yawn_count=2))[0] == VIGILENT


def test_eye_closure_test_does_not_keep_you_tired():
    """Scenariul de pe camera: o inchidere de 3 s nu mai tine starea OBOSIT
    prin durata medie a clipirilor."""
    from src.features.blink import BlinkDetector
    d = BlinkDetector(ear_threshold=0.2)
    fps = 30.0
    ears = ([0.3] * 25 + [0.1] * 5) * 6 + [0.1] * 90 + ([0.3] * 25 + [0.1] * 5) * 6
    for i, e in enumerate(ears):
        d.update(e, i / fps)
    state, reasons = classify(frame(0, blink_mean_duration=d.mean_duration))
    assert state == VIGILENT, reasons
