import pytest

from src.features.blink import BlinkDetector


def feed(detector, ears, fps=30.0, start=0.0):
    events = []
    for i, ear in enumerate(ears):
        events.append(detector.update(ear, start + i / fps))
    return events


def test_two_closed_frames_make_a_blink():
    d = BlinkDetector(ear_threshold=0.21, min_frames=2)
    events = feed(d, [0.3, 0.3, 0.1, 0.1, 0.3, 0.3])
    assert len([e for e in events if e is not None]) == 1
    assert d.mean_duration == pytest.approx(2 / 30)


def test_single_closed_frame_is_noise():
    d = BlinkDetector(min_frames=2)
    events = feed(d, [0.3, 0.1, 0.3, 0.3])
    assert all(e is None for e in events)
    assert len(d.blinks) == 0


def test_long_closure_is_not_a_blink():
    d = BlinkDetector(min_frames=2, max_blink_s=1.0)
    events = feed(d, [0.3] + [0.05] * 60 + [0.3])   # ~2 s ochi inchisi
    assert all(e is None for e in events)
    assert len(d.blinks) == 0
    assert len(d.long_closures) == 1
    assert d.long_closures[0][1] > 1.5


def test_long_closure_does_not_spoil_mean_duration():
    d = BlinkDetector(min_frames=2, max_blink_s=1.0)
    normal = [0.3] * 20 + [0.05] * 5 + [0.3] * 5        # clipire de ~170 ms
    feed(d, normal * 4 + [0.05] * 90 + [0.3] * 5)       # + o inchidere de 3 s
    assert len(d.blinks) == 4
    assert d.mean_duration < 0.25


def test_long_closures_leave_the_window():
    d = BlinkDetector(window_s=60.0)
    feed(d, [0.3] + [0.05] * 60 + [0.3])
    d.update(0.3, 100.0)
    assert len(d.long_closures) == 0


def test_closed_duration_while_eyes_are_closed():
    d = BlinkDetector()
    feed(d, [0.3] + [0.05] * 31)
    assert d.closed_duration == pytest.approx(30 / 30, abs=0.05)


def test_old_blinks_leave_the_window():
    d = BlinkDetector(window_s=60.0)
    feed(d, [0.3, 0.1, 0.1, 0.3], start=0.0)
    assert len(d.blinks) == 1
    d.update(0.3, 100.0)
    assert len(d.blinks) == 0


def test_face_lost_interrupts_closure():
    d = BlinkDetector(min_frames=2)
    feed(d, [0.1, 0.1, None, 0.3, 0.3])
    assert len(d.blinks) == 0