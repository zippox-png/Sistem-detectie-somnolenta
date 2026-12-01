import cv2
import numpy as np
import pytest

from src.ml.dataset import (FRAME_COLUMNS, discover_videos, extract_frames, frames_path,
                            load_frames, save_frames)
from tests.helpers import make_face_with_eyes


def touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")


def test_discover_videos_reads_subject_label_and_fold(tmp_path):
    touch(tmp_path / "Fold1_part1" / "01" / "0.mp4")
    touch(tmp_path / "Fold1_part1" / "01" / "10.MOV")
    touch(tmp_path / "Fold3_part2" / "37" / "5.mov")
    touch(tmp_path / "Fold3_part2" / "37" / "extra.mp4")
    touch(tmp_path / "Fold3_part2" / "37" / "notes.txt")

    videos, skipped = discover_videos(tmp_path)
    found = {(v["video_id"], v["subject_id"], v["label"], v["fold"]) for v in videos}
    assert found == {("01_0", "01", 0, 1), ("01_10", "01", 2, 1), ("37_5", "37", 1, 3)}
    assert [p.name for p in skipped] == ["extra.mp4"]


def test_discover_videos_rejects_duplicates(tmp_path):
    touch(tmp_path / "Fold1_part1" / "01" / "0.mp4")
    touch(tmp_path / "Fold1_part2" / "01" / "0.mov")
    with pytest.raises(ValueError):
        discover_videos(tmp_path)


class FakeDetector:
    """Returneaza o fata cu ochii deschisi; ochii inchisi in [3 s, 3.5 s)."""

    def __init__(self):
        self.last_transform = None
        self.closed = False
        self.calls = []

    def detect(self, frame, ts):
        self.calls.append((ts, frame.shape))
        height = 2 if 3.0 <= ts < 3.5 else 10
        pixels = make_face_with_eyes(height) + np.array([250.0, 200.0])
        norm = pixels / np.array([640, 480])
        return np.hstack([norm, np.zeros((len(norm), 1))])

    def close(self):
        self.closed = True


def write_video(path, seconds, fps=30, size=(1280, 960)):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    if not writer.isOpened():
        pytest.skip("OpenCV nu poate scrie video aici")
    frame = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    for _ in range(int(seconds * fps)):
        writer.write(frame)
    writer.release()


def test_extract_frames_subsamples_resizes_and_tracks_features(tmp_path):
    video = tmp_path / "0.avi"
    write_video(video, seconds=6)
    detectors = []

    def factory():
        detectors.append(FakeDetector())
        return detectors[-1]

    df = extract_frames(video, target_fps=10, max_width=640, calibration_s=2.0,
                        detector_factory=factory)

    det = detectors[0]
    assert det.closed
    assert list(df.columns) == FRAME_COLUMNS
    assert 55 <= len(df) <= 62                       # ~6 s la 10 fps, nu 180 cadre
    assert all(shape == (480, 640, 3) for _, shape in det.calls)
    assert df["timestamp"].is_monotonic_increasing
    assert df["calibrating"].iloc[0] and not df["calibrating"].iloc[-1]
    # dupa calibrare inchiderea de 0.5 s de la 3 s apare ca ochi inchisi + o clipire
    after = df[~df["calibrating"]]
    assert after.loc[(after["timestamp"] >= 3.0) & (after["timestamp"] < 3.5), "eyes_closed"].eq(1.0).all()
    assert after["blink"].notna().sum() == 1
    assert df["eyes_closed"].dtype == float


def test_save_and_load_frames_roundtrip(tmp_path):
    video = tmp_path / "0.avi"
    write_video(video, seconds=2, size=(320, 240))
    df = extract_frames(video, target_fps=None, calibration_s=1.0, detector_factory=FakeDetector)
    meta = {"subject_id": "05", "video_id": "05_0", "fold": 1, "label": 0}
    path = frames_path(tmp_path / "out", "05_0")
    save_frames(df, meta, path)

    loaded_meta, loaded = load_frames(path)
    assert loaded_meta == meta
    assert len(loaded) == len(df)
    assert not path.with_suffix(".tmp").exists()
