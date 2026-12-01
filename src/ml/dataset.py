"""Construirea setului de date din videoclipurile UTA-RLDD.

Structura asteptata (numele folderelor de fold nu conteaza, doar ca incep cu "Fold"):

    RLDD/Fold1_part1/01/0.mp4    -> subiect 01, alert        -> VIGILENT  (0)
    RLDD/Fold1_part1/01/5.mov    -> subiect 01, low vigilant -> OBOSIT    (1)
    RLDD/Fold1_part1/01/10.mp4   -> subiect 01, drowsy       -> SOMNOLENT (2)

Pasul 1 (`extract_frames`): fiecare video trece prin FaceDetector + FeatureExtractor,
exact ca in main.py, si rezulta un tabel cu un rand pe cadru.
Pasul 2 (`windows.build_windows`): tabelul se agrega in ferestre.
"""

import re
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.capture.camera import Camera
from src.features.extractor import FeatureExtractor

LABEL_NAMES = ["VIGILENT", "OBOSIT", "SOMNOLENT"]
RLDD_LABELS = {"0": 0, "5": 1, "10": 2}
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".wmv"}

# ce pastram din dictionarul returnat de FeatureExtractor.update()
FRAME_COLUMNS = [
    "timestamp", "face_detected", "ear", "ear_left", "ear_right", "mar",
    "pitch", "yaw", "roll", "pitch_rel", "yaw_rel", "eyes_closed",
    "blink", "closed_duration", "blink_rate", "blink_mean_duration", "long_closures",
    "yawn", "yawning", "yawn_count", "eyes_suppressed", "perclos",
    "ear_threshold", "calibrating",
]


def discover_videos(root):
    """Gaseste videoclipurile RLDD de sub `root`.

    Returneaza (videos, skipped): videos e o lista de dict-uri cu
    subject_id, video_id, fold, label, path; skipped sunt fisierele video
    al caror nume nu e 0 / 5 / 10.
    """
    root = Path(root)
    videos, skipped, seen = [], [], set()
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in VIDEO_EXTS:
            continue
        stem = path.stem.strip()
        if stem not in RLDD_LABELS:
            skipped.append(path)
            continue

        subject = path.parent.name.strip()
        subject_id = f"{int(subject):02d}" if subject.isdigit() else subject
        video_id = f"{subject_id}_{stem}"
        if video_id in seen:
            raise ValueError(f"Video duplicat pentru {video_id}: {path}")
        seen.add(video_id)

        fold = None
        for parent in path.parents:
            m = re.match(r"fold\s*(\d+)", parent.name, re.IGNORECASE)
            if m:
                fold = int(m.group(1))
                break

        videos.append({"subject_id": subject_id, "video_id": video_id, "fold": fold,
                       "label": RLDD_LABELS[stem], "path": str(path)})
    return videos, skipped


def _default_detector():
    from src.landmarks.face_detector import FaceDetector  # importa mediapipe doar la nevoie
    return FaceDetector()


def extract_frames(path, target_fps=15.0, max_width=640, calibration_s=15.0,
                   detector_factory=_default_detector, log_every_s=None):
    """Ruleaza un video prin detector + FeatureExtractor -> DataFrame (un rand pe cadru).

    - target_fps: pastreaza cel mult atatea cadre pe secunda (None = toate).
      La 15 fps procesarea e de ~2x mai rapida, iar o clipire tot are >= 2 cadre.
    - max_width: cadrele mai late se micsoreaza (landmark-urile sunt normalizate,
      deci EAR / MAR nu se schimba, dar MediaPipe merge mult mai repede).
    - un FeatureExtractor nou pe fiecare video: calibrarea se face pe primele
      `calibration_s` secunde, ca la pornirea sistemului live.
    """
    detector = detector_factory()
    extractor = None
    rows = []
    min_dt = 0.0 if not target_fps else 1.0 / target_fps
    last_kept = None
    last_ts = None
    started = time.perf_counter()
    next_log = log_every_s

    try:
        with Camera(str(path), flip=False) as cam:
            nominal_fps = cam.cap.get(cv2.CAP_PROP_FPS) or 30.0
            while True:
                frame, ts = cam.read()
                if frame is None:
                    break
                # unele fisiere au timestamp-uri lipsa / nemonotone: le reparam
                if ts is None or (last_ts is not None and ts <= last_ts):
                    ts = (last_ts or 0.0) + 1.0 / nominal_fps
                last_ts = ts
                if last_kept is not None and ts - last_kept < min_dt - 1e-6:
                    continue
                last_kept = ts

                h, w = frame.shape[:2]
                if max_width and w > max_width:
                    scale = max_width / w
                    frame = cv2.resize(frame, (max_width, int(round(h * scale))),
                                       interpolation=cv2.INTER_AREA)
                    h, w = frame.shape[:2]
                if extractor is None:
                    extractor = FeatureExtractor(w, h, calibration_s=calibration_s)

                landmarks = detector.detect(frame, ts)
                features = extractor.update(landmarks, ts, getattr(detector, "last_transform", None))
                rows.append({k: features[k] for k in FRAME_COLUMNS})

                if next_log is not None and ts >= next_log:
                    print(f"    {ts:7.0f} s video  ({time.perf_counter() - started:.0f} s)")
                    next_log += log_every_s
    finally:
        close = getattr(detector, "close", None)
        if close:
            close()

    df = pd.DataFrame(rows, columns=FRAME_COLUMNS)
    return _clean_types(df)


def _clean_types(df):
    """Tipuri fixe, ca tabelul sa se poata salva in parquet."""
    df = df.copy()
    for col in ("face_detected", "yawning", "eyes_suppressed", "calibrating"):
        df[col] = df[col].astype(bool)
    # eyes_closed poate fi True / False / None -> 1.0 / 0.0 / NaN
    df["eyes_closed"] = df["eyes_closed"].map({True: 1.0, False: 0.0}).astype(float)
    for col in FRAME_COLUMNS:
        if col not in ("face_detected", "yawning", "eyes_suppressed", "calibrating", "eyes_closed"):
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    return df


def frames_path(out_dir, video_id):
    return Path(out_dir) / "frames" / f"{video_id}.parquet"


def save_frames(df, meta, path):
    """Salveaza atomic (intai .tmp, apoi redenumire): o rulare intrerupta nu lasa fisiere stricate."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = df.assign(subject_id=meta["subject_id"], video_id=meta["video_id"],
                   fold=meta["fold"], label=meta["label"])
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def load_frames(path):
    """Citeste un fisier de cadre -> (meta, frames)."""
    df = pd.read_parquet(path)
    if df.empty:
        return None, df
    first = df.iloc[0]
    fold = first["fold"]
    meta = {"subject_id": str(first["subject_id"]), "video_id": str(first["video_id"]),
            "fold": None if pd.isna(fold) else int(fold), "label": int(first["label"])}
    return meta, df


def process_video(meta, out_dir, target_fps=15.0, max_width=640, overwrite=False,
                  log_every_s=None):
    """Pasul 1 pentru un singur video. Functie la nivel de modul ca sa mearga cu multiprocessing."""
    path = frames_path(out_dir, meta["video_id"])
    if path.exists() and not overwrite:
        return meta["video_id"], "exista deja", 0.0
    started = time.perf_counter()
    df = extract_frames(meta["path"], target_fps=target_fps, max_width=max_width,
                        log_every_s=log_every_s)
    save_frames(df, meta, path)
    found = df["face_detected"].mean() if len(df) else np.nan
    return meta["video_id"], f"{len(df)} cadre, fata in {found:.0%}", time.perf_counter() - started
