"""Agregarea indicatorilor cadru-cu-cadru in ferestre de timp.

Un model ML nu poate decide dintr-un singur cadru, asa ca impartim fiecare
videoclip in ferestre (implicit 60 s, cu pas de 30 s) si calculam statistici
pe fiecare fereastra. Un rand din rezultat = un exemplu de antrenare.

Intrare: tabelul produs de `src.ml.dataset.extract_frames` (un rand pe cadru).
Iesire: un rand pe fereastra, cu coloanele META_COLUMNS + trasaturile.

Valorile care nu se pot calcula (ex. durata medie a clipirilor intr-o
fereastra fara clipiri) raman NaN: XGBoost / LightGBM le trateaza nativ,
iar pentru Logistic Regression se pune un SimpleImputer in pipeline.
"""

import numpy as np
import pandas as pd

# coloane care descriu fereastra, dar NU intra in model
# (n_frames depinde de camera -> ar dezvalui subiectul, nu starea lui)
META_COLUMNS = ["subject_id", "video_id", "fold", "label", "win_start", "n_frames"]

LONG_CLOSURE_S = 1.0   # ca BlinkDetector.max_blink_s: peste asta nu mai e clipire
MICROSLEEP_S = 1.5     # ca rules.DEFAULT_THRESHOLDS["microsleep_s"]


def _stats(values, prefix, which):
    """Statistici pe o serie; NaN daca seria e goala."""
    v = pd.Series(values, dtype=float).dropna()
    out = {}
    for name in which:
        key = f"{prefix}_{name}"
        if v.empty:
            out[key] = np.nan
        elif name == "mean":
            out[key] = v.mean()
        elif name == "std":
            out[key] = v.std(ddof=0)
        elif name == "min":
            out[key] = v.min()
        elif name == "max":
            out[key] = v.max()
        elif name.startswith("p"):
            out[key] = v.quantile(int(name[1:]) / 100)
        else:
            raise ValueError(name)
    return out


def closure_episodes(timestamps, closed):
    """Duratele (s) inchiderilor continue de ochi dintr-o fereastra.

    `closed` e 1 / 0 / NaN pe cadru. Un episod se termina la primul cadru cu
    ochii deschisi sau fara masuratoare (NaN: fata pierduta, cascat).
    Un episod care ajunge la capatul ferestrei e taiat acolo.
    """
    ts = np.asarray(timestamps, dtype=float)
    c = np.asarray(closed, dtype=float)
    durations = []
    start = None
    for i in range(len(ts)):
        if c[i] == 1.0:
            if start is None:
                start = ts[i]
        elif start is not None:
            durations.append(ts[i] - start)
            start = None
    if start is not None:
        durations.append(ts[-1] - start)
    return durations


def window_features(w, window_s):
    """Trasaturile unei singure ferestre (DataFrame cu cadrele ei, sortate dupa timp)."""
    face = w[w["face_detected"].astype(bool)]
    # in timpul unui cascat EAR scade, dar nu e somn: il excludem (ca extractorul)
    eyes = face[~face["eyes_suppressed"].astype(bool)]
    ear = eyes["ear"]
    ear_rel = ear / eyes["ear_threshold"]

    f = {}
    f.update(_stats(ear, "ear", ["mean", "std", "min", "p10", "p50"]))
    f.update(_stats(ear_rel, "ear_rel", ["mean", "p10"]))
    f.update(_stats(face["mar"], "mar", ["mean", "p90", "max"]))

    # PERCLOS: valoarea din extractor (fereastra glisanta de 60 s) + cea a ferestrei
    f.update(_stats(w["perclos"], "perclos", ["mean", "max"]))
    closed = w["eyes_closed"].astype(float)
    f["closed_frac"] = closed.mean() if closed.notna().any() else np.nan

    episodes = closure_episodes(w["timestamp"], closed)
    f["max_closed_s"] = max(episodes, default=0.0)
    f["n_long_closures"] = sum(d > LONG_CLOSURE_S for d in episodes)
    f["n_microsleeps"] = sum(d >= MICROSLEEP_S for d in episodes)

    blinks = w["blink"].dropna()
    f["blink_count"] = len(blinks)
    f["blink_rate"] = len(blinks) * 60.0 / window_s
    f.update(_stats(blinks, "blink_dur", ["mean", "p90"]))

    f["yawn_count"] = int(w["yawn"].notna().sum())
    f["yawning_frac"] = w["yawning"].astype(float).mean()

    f.update(_stats(face["pitch_rel"], "pitch_rel", ["mean", "std", "p90"]))
    f.update(_stats(face["yaw_rel"].abs(), "yaw_rel_abs", ["mean", "p90"]))
    f.update(_stats(face["yaw_rel"], "yaw_rel", ["std"]))
    f.update(_stats(face["roll"], "roll", ["std"]))

    f["face_lost_frac"] = 1.0 - w["face_detected"].astype(float).mean()
    return f


def video_windows(frames, window_s=60.0, step_s=30.0, max_face_lost=0.3, meta=None):
    """Ferestrele unui singur videoclip.

    - cadrele de calibrare (primele ~15 s) se elimina, ca in sistemul live
    - se pastreaza doar ferestre complete (nu taiem una la finalul clipului)
    - ferestrele in care fata lipseste in peste `max_face_lost` din cadre se elimina
    """
    frames = frames[~frames["calibrating"].astype(bool)].sort_values("timestamp")
    if frames.empty:
        return []

    meta = meta or {}
    ts = frames["timestamp"].to_numpy()
    # ultimul cadru acopera inca un interval de cadru (la 10 fps, cadrul de la 119.9 s tine pana la 120 s)
    frame_dt = float(np.median(np.diff(ts))) if len(ts) > 1 else 0.0
    t0, t_end = ts[0], ts[-1] + frame_dt
    rows = []
    start = t0
    while start + window_s <= t_end + 1e-6:
        mask = (ts >= start) & (ts < start + window_s)
        w = frames[mask]
        if len(w) > 0:
            f = window_features(w, window_s)
            if f["face_lost_frac"] <= max_face_lost:
                rows.append({**meta, "win_start": round(start - t0, 3),
                             "n_frames": len(w), **f})
        start += step_s
    return rows


def build_windows(frames_by_video, window_s=60.0, step_s=30.0, max_face_lost=0.3):
    """frames_by_video: iterabil de (meta, frames_df) -> DataFrame cu toate ferestrele.

    `meta` contine subject_id, video_id, fold, label (vezi dataset.discover_videos).
    """
    rows = []
    for meta, frames in frames_by_video:
        meta = {k: meta[k] for k in ("subject_id", "video_id", "fold", "label")}
        rows.extend(video_windows(frames, window_s, step_s, max_face_lost, meta))
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=META_COLUMNS)
    return df


def feature_columns(df):
    """Coloanele care intra in model (tot ce nu e META)."""
    return [c for c in df.columns if c not in META_COLUMNS]
