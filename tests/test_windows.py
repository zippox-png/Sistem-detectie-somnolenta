import numpy as np
import pandas as pd
import pytest

from src.ml.windows import (META_COLUMNS, build_windows, closure_episodes, feature_columns,
                            video_windows, window_features)

FPS = 10.0


def make_frames(duration_s, calib_s=0.0, closed=None, face=None, blinks=(), yawns=()):
    """Tabel de cadre sintetic, cu aceleasi coloane ca extract_frames."""
    n = int(duration_s * FPS)
    ts = np.arange(n) / FPS
    closed = np.zeros(n) if closed is None else np.asarray(closed, dtype=float)
    face = np.ones(n, dtype=bool) if face is None else np.asarray(face, dtype=bool)
    df = pd.DataFrame({
        "timestamp": ts,
        "face_detected": face,
        "ear": np.where(closed == 1, 0.1, 0.3),
        "mar": 0.2,
        "pitch_rel": 2.0, "yaw_rel": -3.0, "roll": 1.0,
        "eyes_closed": closed,
        "blink": np.nan,
        "yawn": np.nan,
        "yawning": False,
        "eyes_suppressed": False,
        "perclos": 0.1,
        "ear_threshold": 0.2,
        "calibrating": ts < calib_s,
    })
    for t, d in blinks:
        df.loc[int(t * FPS), "blink"] = d
    for t, d in yawns:
        df.loc[int(t * FPS), "yawn"] = d
    df.loc[~face, ["ear", "mar", "pitch_rel", "yaw_rel", "roll", "eyes_closed"]] = np.nan
    return df


def test_closure_episodes():
    ts = np.arange(10) / FPS
    closed = [0, 1, 1, 1, 0, np.nan, 1, 1, 0, 1]
    # 0.1 -> 0.4, 0.6 -> 0.8, si ultimul taiat la capat (0 s)
    assert closure_episodes(ts, closed) == pytest.approx([0.3, 0.2, 0.0])


def test_window_count_and_calibration_dropped():
    # 15 s calibrare + 150 s utile -> ferestre de 60 s cu pas 30: start 0, 30, 60, 90
    rows = video_windows(make_frames(165, calib_s=15), window_s=60, step_s=30)
    assert [r["win_start"] for r in rows] == [0, 30, 60, 90]
    assert all(r["n_frames"] == 600 for r in rows)


def test_short_video_gives_no_windows():
    assert video_windows(make_frames(50), window_s=60) == []


def test_blinks_yawns_and_closures():
    closed = np.zeros(600)
    closed[100:120] = 1   # 2 s inchis -> microsomn
    closed[300:312] = 1   # 1.2 s -> inchidere lunga, nu microsomn
    f = window_features(make_frames(60, closed=closed, blinks=[(5, 0.2), (40, 0.4)],
                                    yawns=[(50, 2.0)]), 60)
    assert f["blink_count"] == 2
    assert f["blink_rate"] == pytest.approx(2.0)
    assert f["blink_dur_mean"] == pytest.approx(0.3)
    assert f["yawn_count"] == 1
    assert f["max_closed_s"] == pytest.approx(2.0)
    assert f["n_long_closures"] == 2
    assert f["n_microsleeps"] == 1
    assert f["closed_frac"] == pytest.approx(32 / 600)
    assert f["ear_rel_mean"] == pytest.approx((568 * 1.5 + 32 * 0.5) / 600)


def test_no_blinks_gives_nan_duration():
    f = window_features(make_frames(60), 60)
    assert f["blink_count"] == 0
    assert np.isnan(f["blink_dur_mean"])


def test_windows_with_lost_face_are_dropped():
    face = np.ones(1200, dtype=bool)
    face[:300] = False   # primele 30 s fara fata -> prima fereastra are 50% lipsa
    rows = video_windows(make_frames(120, face=face), window_s=60, step_s=30, max_face_lost=0.3)
    assert [r["win_start"] for r in rows] == [30, 60]
    assert rows[0]["face_lost_frac"] == pytest.approx(0.0)


def test_build_windows_keeps_meta_and_separates_features():
    meta = {"subject_id": "07", "video_id": "07_10", "fold": 2, "label": 2, "path": "x"}
    df = build_windows([(meta, make_frames(120))], window_s=60, step_s=60)
    assert len(df) == 2
    assert set(df["subject_id"]) == {"07"} and set(df["label"]) == {2}
    assert "path" not in df.columns
    features = feature_columns(df)
    assert not set(features) & set(META_COLUMNS)
    assert "perclos_mean" in features and "n_frames" not in features
