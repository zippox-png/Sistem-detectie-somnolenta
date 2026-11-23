import pytest

from src.features.calibration import Calibrator


def feed(cal, ears, fps=30.0, start=0.0):
    result = None
    for i, ear in enumerate(ears):
        result = cal.update(ear, start + i / fps)
    return result


def test_threshold_is_p80_of_open_range():
    cal = Calibrator(duration_s=15.0, closure=0.8, ear_closed=0.10)
    result = feed(cal, [0.35] * (16 * 30))
    assert result["ear_open"] == pytest.approx(0.35)
    # 0.10 + 0.2 * (0.35 - 0.10) = 0.15
    assert result["ear_threshold"] == pytest.approx(0.15)


def test_squinting_stays_above_threshold():
    result = feed(Calibrator(), [0.37] * (16 * 30))
    assert 0.21 > result["ear_threshold"]


def test_not_done_before_duration():
    cal = Calibrator(duration_s=15.0)
    assert feed(cal, [0.3] * (10 * 30)) is None
    assert not cal.done
    assert cal.progress == pytest.approx(10 / 15, abs=0.01)


def test_blinks_do_not_lower_the_mean():
    ears = ([0.30] * 28 + [0.08, 0.08]) * 18
    result = feed(Calibrator(), ears)
    assert result["ear_open"] == pytest.approx(0.30)
    assert result["blink_samples_removed"] > 0


def test_frames_without_face_are_ignored():
    cal = Calibrator(duration_s=15.0, min_samples=30)
    feed(cal, [None] * 300)
    assert cal.progress == 0.0
    assert feed(cal, [0.3] * (16 * 30), start=10.0) is not None


def test_threshold_is_clamped():
    high = feed(Calibrator(threshold_range=(0.10, 0.25)), [2.0] * (16 * 30))
    assert high["ear_threshold"] == pytest.approx(0.25)
    low = feed(Calibrator(threshold_range=(0.10, 0.25)), [0.05] * (16 * 30))
    assert low["ear_threshold"] == pytest.approx(0.10)


def test_reset_starts_over():
    cal = Calibrator()
    feed(cal, [0.3] * (16 * 30))
    cal.reset()
    assert not cal.done and cal.progress == 0.0
