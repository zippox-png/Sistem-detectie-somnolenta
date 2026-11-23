import numpy as np
import pytest

from src.features.extractor import FeatureExtractor
from tests.helpers import make_face_with_eyes

W, H = 640, 480


def landmarks(open_height):
    """Puncte sintetice in pixeli -> coordonate normalizate ca la MediaPipe."""
    pixels = make_face_with_eyes(open_height) + np.array([250.0, 200.0])
    norm = pixels / np.array([W, H])
    return np.hstack([norm, np.zeros((len(norm), 1))])


def run(extractor, heights, fps=30.0, start=0.0):
    out = []
    for i, h in enumerate(heights):
        lm = None if h is None else landmarks(h)
        out.append(extractor.update(lm, start + i / fps))
    return out


def test_returns_all_keys():
    f = FeatureExtractor(W, H).update(landmarks(10), 0.0)
    for key in ("ear", "mar", "pitch", "yaw", "roll", "blink_rate",
                "perclos", "eyes_closed", "calibrating", "ear_threshold"):
        assert key in f
    assert f["ear"] == pytest.approx(10 / 30)


def test_no_face_gives_none_values():
    f = FeatureExtractor(W, H).update(None, 0.0)
    assert f["face_detected"] is False
    assert f["ear"] is None and f["mar"] is None and f["eyes_closed"] is None


def test_calibration_sets_personal_threshold():
    ex = FeatureExtractor(W, H, calibration_s=15.0)
    frames = run(ex, [9] * (16 * 30))
    assert frames[0]["calibrating"]
    assert not frames[-1]["calibrating"]
    assert ex.ear_threshold == pytest.approx(0.10 + 0.2 * (9 / 30 - 0.10))


def test_fixed_threshold_skips_calibration():
    ex = FeatureExtractor(W, H, ear_threshold=0.2)
    f = ex.update(landmarks(10), 0.0)
    assert not f["calibrating"]
    assert f["ear_threshold"] == 0.2


def test_blink_and_perclos_after_calibration():
    ex = FeatureExtractor(W, H, ear_threshold=0.2)
    heights = ([10] * 25 + [1] * 5) * 60 + [10]
    frames = run(ex, heights)
    assert sum(f["blink"] is not None for f in frames) == 60
    assert frames[-1]["blink_rate"] == pytest.approx(60, abs=3)
    assert frames[-1]["perclos"] == pytest.approx(5 / 30, abs=0.02)


def test_head_pose_comes_from_transform():
    ex = FeatureExtractor(W, H, ear_threshold=0.2)
    assert ex.update(landmarks(10), 0.0)["pitch"] is None

    matrix = np.eye(4)
    a = np.radians(10)
    # rotatie de 10 grade in jurul axei x, exprimata in sistemul MediaPipe
    matrix[:3, :3] = [[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]
    f = ex.update(landmarks(10), 0.1, transform=matrix)
    assert f["pitch"] == pytest.approx(10, abs=0.01)
    assert f["yaw"] == pytest.approx(0, abs=0.01)
    assert f["pitch_rel"] == pytest.approx(10, abs=0.01)


def test_recalibrate():
    ex = FeatureExtractor(W, H, ear_threshold=0.2)
    ex.recalibrate()
    assert ex.calibrating


def set_mouth(lm, opening_px):
    """Gura lata de 40 px; deschiderea in pixeli -> MAR = opening / 40."""
    cx, cy = 300.0, 300.0
    lm[78, :2] = ((cx - 20) / W, cy / H)
    lm[308, :2] = ((cx + 20) / W, cy / H)
    lm[13, :2] = (cx / W, (cy - opening_px / 2) / H)
    lm[14, :2] = (cx / W, (cy + opening_px / 2) / H)
    return lm


def test_eyes_closed_during_yawn_is_not_sleep():
    ex = FeatureExtractor(W, H, ear_threshold=0.2)
    fps = 30.0
    frames = []
    for i in range(int(4 * fps)):  # 4 s: gura larg deschisa + ochi inchisi
        frames.append(ex.update(set_mouth(landmarks(1), 40), i / fps))
    last = frames[-1]
    assert last["yawning"]
    assert last["eyes_suppressed"]
    assert last["closed_duration"] == 0.0   # nu e microsomn
    assert last["perclos"] == 0.0


def test_eyes_closed_with_mouth_closed_is_sleep():
    ex = FeatureExtractor(W, H, ear_threshold=0.2)
    fps = 30.0
    f = None
    for i in range(int(4 * fps)):
        f = ex.update(set_mouth(landmarks(1), 0), i / fps)
    assert not f["yawning"]
    assert f["closed_duration"] > 3.5
    assert f["perclos"] > 0.9


def test_yawn_is_counted():
    ex = FeatureExtractor(W, H, ear_threshold=0.2)
    fps = 30.0
    f = None
    openings = [0] * 10 + [40] * 90 + [0] * 10
    for i, o in enumerate(openings):
        f = ex.update(set_mouth(landmarks(10), o), i / fps)
    assert f["yawn_count"] == 1
