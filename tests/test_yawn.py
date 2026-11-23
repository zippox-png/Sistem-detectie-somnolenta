import pytest

from src.features.yawn import YawnDetector


def feed(d, mars, fps=30.0, start=0.0):
    events = []
    for i, mar in enumerate(mars):
        events.append(d.update(mar, start + i / fps))
    return events


def done(events):
    return [e for e in events if e is not None]


def test_long_wide_opening_is_a_yawn():
    d = YawnDetector()
    events = feed(d, [0.05] * 10 + [0.9] * 90 + [0.05] * 10)  # 3 s gura deschisa
    assert len(done(events)) == 1
    assert done(events)[0] == pytest.approx(3.0, abs=0.05)
    assert d.count == 1


def test_talking_is_not_a_yawn():
    # deschideri scurte si mici, ca la vorbit
    d = YawnDetector()
    events = feed(d, ([0.3] * 5 + [0.05] * 5) * 30)
    assert done(events) == []


def test_short_wide_opening_is_not_a_yawn():
    d = YawnDetector()
    events = feed(d, [0.05] * 5 + [0.9] * 20 + [0.05] * 5)  # ~0,7 s
    assert done(events) == []


def test_hysteresis_keeps_one_yawn():
    # MAR coboara la 0.5 (intre 0.4 si 0.6) la mijloc -> tot un singur cascat
    d = YawnDetector()
    events = feed(d, [0.9] * 30 + [0.5] * 10 + [0.9] * 30 + [0.05] * 5)
    assert len(done(events)) == 1


def test_yawning_flag_during_yawn():
    d = YawnDetector(min_duration_s=1.5)
    feed(d, [0.9] * 30)
    assert d.mouth_open and not d.yawning
    feed(d, [0.9] * 30, start=1.0)
    assert d.yawning


def test_suppress_eyes_during_and_after_yawn():
    d = YawnDetector(tail_s=1.0)
    feed(d, [0.9] * 90)
    assert d.suppress_eyes(3.0)
    d.update(0.05, 3.0)
    assert d.suppress_eyes(3.5)
    assert not d.suppress_eyes(4.5)


def test_old_yawns_leave_window():
    d = YawnDetector(window_s=300.0)
    feed(d, [0.9] * 90 + [0.05])
    assert d.count == 1
    d.update(0.05, 400.0)
    assert d.count == 0


def test_face_lost_cancels_yawn():
    d = YawnDetector()
    events = feed(d, [0.9] * 60 + [None] + [0.9] * 10 + [0.05])
    assert done(events) == []
